from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_test_contracts

from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.models import (
    EntryQuotes,
    ExitReason,
    IntentType,
    OptionType,
    OrderSlot,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    StranglePhase,
    Tick,
)
from algotrader.risk_guard import (
    DailyRiskGuard,
    RateLimitExceeded,
    TokenBucketRateLimiter,
    verify_static_ip,
)
from algotrader.strategy import StrangleEngine


def _enter_active_strangle(engine: StrangleEngine, t_entry: int) -> tuple:
    ce, pe = make_test_contracts()
    state = engine.initial_state("2026-12-15")
    quotes = EntryQuotes(
        ce,
        pe,
        Tick(ce.token, 10_000, 9_980, 10_020, 1_000, t_entry),
        Tick(pe.token, 10_000, 9_980, 10_020, 1_000, t_entry),
        8_000_000,
    )
    state, intents = engine.request_entry(state, quotes)
    state = engine.attach_order_id(state, OptionType.CE, "ORD_CE_1", OrderSlot.ENTRY)
    state = engine.attach_order_id(state, OptionType.PE, "ORD_PE_1", OrderSlot.ENTRY)
    state, sl_ce = engine.on_order_update(
        state, OrderUpdate("ORD_CE_1", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2_000)
    )
    state, sl_pe = engine.on_order_update(
        state, OrderUpdate("ORD_PE_1", pe.token, OrderStatus.COMPLETE, 20, 10_000, 2_100)
    )
    state = engine.attach_order_id(state, OptionType.CE, "SL_CE_1", OrderSlot.SL)
    state = engine.attach_order_id(state, OptionType.PE, "SL_PE_1", OrderSlot.SL)
    return state, intents, sl_ce, sl_pe


def test_rate_limiter_enforces_below_10_ops() -> None:
    now_ns = 10_000_000_000
    limiter = TokenBucketRateLimiter(max_ops=8, clock_ns=lambda: now_ns)
    for _ in range(8):
        assert limiter.try_acquire() is True
    assert limiter.try_acquire() is False
    with pytest.raises(RateLimitExceeded):
        limiter.acquire_or_raise()

    # Strict 1-second sliding window: still blocked at +0.5s (no burst doubling!)
    now_ns += 500_000_000
    assert limiter.try_acquire() is False

    # Window clears at +1.0s -> full budget available again
    now_ns += 500_000_000
    for _ in range(8):
        assert limiter.try_acquire() is True
    assert limiter.try_acquire() is False


def test_static_ip_and_daily_risk_guard(tmp_path: Path) -> None:
    verify_static_ip("203.0.113.10", "203.0.113.10", require_for_live=True)
    with pytest.raises(PermissionError, match="Static IP"):
        verify_static_ip("203.0.113.10", "198.51.100.7", require_for_live=True)
    with pytest.raises(PermissionError, match="Invalid actual IPv4"):
        verify_static_ip("203.0.113.10", "not-an-ip", require_for_live=True)

    kill_file = tmp_path / "KILL_SWITCH"
    guard = DailyRiskGuard(
        RiskConfig(
            max_daily_loss_paise=100_000,
            max_trades_per_day=1,
            kill_switch_file=str(kill_file),
        )
    )
    assert guard.can_open_trade(0, 0, 50_000)
    assert not guard.can_open_trade(-100_000, 0, 50_000)
    assert not guard.can_open_trade(0, 1, 50_000)

    kill_file.write_text("STOP", encoding="utf-8")
    assert guard.is_kill_switch_active(force=True) is True


def test_entry_sl_placement_move_to_cost_and_winner_tp() -> None:
    ce, pe = make_test_contracts()
    cfg = StrategyConfig(sl_pct=0.50, tp_multiplier=4.0, move_winner_sl_to_cost=True)
    engine = StrangleEngine(cfg, CostConfig())
    t_entry = parse_ist_time_sec("09:21:00")
    state, intents, sl_ce, _ = _enter_active_strangle(engine, t_entry)

    assert len(intents) == 2 and all(i.transaction_type is Side.BUY for i in intents)
    assert sl_ce[0].order_type is OrderType.STOPLOSS_LIMIT
    assert sl_ce[0].trigger_paise == 5_000 and sl_ce[0].price_paise == 4_750
    assert state.phase is StranglePhase.ACTIVE_BOTH

    # Neutral tick preserves exact state identity (zero allocations)
    neutral = Tick(ce.token, 9_500, 9_480, 9_520, 3_000_000, t_entry + 60)
    next_state, tick_intents = engine.on_option_tick(state, neutral)
    assert next_state is state and tick_intents == ()

    # PE rallies, then CE stops out -> moves PE SL up to entry cost
    state, _ = engine.on_option_tick(
        state, Tick(pe.token, 15_000, 14_980, 15_020, 4_000_000, t_entry + 120)
    )
    state, mod_intents = engine.on_order_update(
        state,
        OrderUpdate(
            "SL_CE_1", ce.token, OrderStatus.COMPLETE, 20, 5_000, 5_000_000, OrderVariety.STOPLOSS
        ),
    )
    assert state.phase is StranglePhase.CE_STOPPED_PE_ACTIVE
    assert (
        mod_intents[0].intent_type is IntentType.MODIFY_SL
        and mod_intents[0].trigger_paise == 10_000
    )

    # PE hits 4x target -> cancels SL + market exit
    state, tp_intents = engine.on_option_tick(
        state, Tick(pe.token, 40_000, 39_900, 40_100, 6_000_000, t_entry + 300)
    )
    assert state.phase is StranglePhase.EXITING
    assert [i.intent_type for i in tp_intents] == [IntentType.CANCEL_ORDER, IntentType.EXIT_MARKET]
    assert tp_intents[1].reason == ExitReason.TARGET_PROFIT


def test_orphan_unwind_and_halt_cancels_pending_entries() -> None:
    ce, pe = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(), CostConfig())
    t_entry = parse_ist_time_sec("09:22:00")
    state = engine.initial_state("2026-12-15")
    quotes = EntryQuotes(
        ce,
        pe,
        Tick(ce.token, 10_000, 9_980, 10_020, 0, t_entry),
        Tick(pe.token, 10_000, 9_980, 10_020, 0, t_entry),
        8_000_000,
    )
    state, _ = engine.request_entry(state, quotes)
    state = engine.attach_order_id(state, OptionType.CE, "ORD_CE_1", OrderSlot.ENTRY)
    state = engine.attach_order_id(state, OptionType.PE, "ORD_PE_1", OrderSlot.ENTRY)

    # Kill switch while both legs are ENTRY_PENDING cancels both pending orders & preserves legs
    halted_state, cancel_intents = engine.force_squareoff(state, ExitReason.KILL_SWITCH)
    assert halted_state.phase is StranglePhase.HALTED
    assert [i.intent_type for i in cancel_intents] == [
        IntentType.CANCEL_ORDER,
        IntentType.CANCEL_ORDER,
    ]

    # Late fill arriving in HALTED must trigger immediate EMERGENCY_UNWIND
    halted_state, unwind = engine.on_order_update(
        halted_state, OrderUpdate("ORD_CE_1", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2_000)
    )
    assert [i.intent_type for i in unwind] == [IntentType.EMERGENCY_UNWIND]


def test_trailing_sl_gap_escalation_at_ts0_and_eod_squareoff() -> None:
    ce, pe = make_test_contracts()
    cfg = StrategyConfig(
        sl_pct=0.50,
        trail_activate_pct=1.0,
        trail_distance_pct=0.25,
        trail_step_ticks=10,
        sl_fill_grace_ns=1_000_000_000,
    )
    engine = StrangleEngine(cfg, CostConfig())
    t_entry = parse_ist_time_sec("09:22:00")
    state, _, _, _ = _enter_active_strangle(engine, t_entry)

    # Zero/negative glitch ticks ignored
    unchanged, zero_intents = engine.on_option_tick(state, Tick(pe.token, 0, 0, 0, 100, t_entry))
    assert unchanged is state and zero_intents == ()

    # CE doubles to 20,000 -> trailing activates (trigger -> 15,000)
    state, trail_intents = engine.on_option_tick(
        state, Tick(ce.token, 20_000, 19_980, 20_020, 10_000_000, t_entry + 60)
    )
    assert (
        trail_intents[0].intent_type is IntentType.MODIFY_SL
        and trail_intents[0].trigger_paise == 15_000
    )

    # Gap skip starting at ts_ns == 0 must arm properly and escalate after grace
    state, gap_init = engine.on_option_tick(
        state, Tick(pe.token, 3_500, 3_450, 3_550, 0, t_entry + 120)
    )
    assert gap_init == ()
    state, gap_esc = engine.on_option_tick(
        state, Tick(pe.token, 3_400, 3_350, 3_450, 1_500_000_000, t_entry + 122)
    )
    assert gap_esc[1].reason == ExitReason.GAP_ESCALATION
    state = engine.attach_order_id(state, OptionType.PE, "EX_PE_1", OrderSlot.EXIT)

    # EOD squareoff still closes open CE leg even when PE is already EXIT_PENDING with active exit
    t_sq = parse_ist_time_sec("15:10:00")
    state, sq_intents = engine.on_option_tick(
        state, Tick(ce.token, 18_000, 17_950, 18_050, 30_000_000_000, t_sq)
    )
    assert [i.intent_type for i in sq_intents] == [IntentType.CANCEL_ORDER, IntentType.EXIT_MARKET]
    assert sq_intents[1].reason == ExitReason.TIME_SQUAREOFF


def test_sl_rejection_duplicate_complete_and_trailing_reason() -> None:
    ce, pe = make_test_contracts()
    cfg = StrategyConfig(trail_activate_pct=1.0, trail_distance_pct=0.25, max_exit_retries=2)
    engine = StrangleEngine(cfg, CostConfig())
    state, _, _, _ = _enter_active_strangle(engine, parse_ist_time_sec("09:22:00"))

    # Duplicate COMPLETE on entry is ignored
    dup_state, dup_intents = engine.on_order_update(
        state, OrderUpdate("ORD_CE_1", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2_000)
    )
    assert dup_state is state and dup_intents == ()

    # SL rejected on open PE leg -> immediately exits at market
    state, sl_rej_intents = engine.on_order_update(
        state,
        OrderUpdate("SL_PE_1", pe.token, OrderStatus.REJECTED, 0, 0, 5_000, OrderVariety.STOPLOSS),
    )
    assert [i.intent_type for i in sl_rej_intents] == [IntentType.EXIT_MARKET]
    assert sl_rej_intents[0].reason == ExitReason.SL_REJECTED_EXIT

    # CE trails and then fills -> ExitReason.TRAILING_SL (and duplicate SL fill ignored)
    state, _ = engine.on_option_tick(
        state,
        Tick(ce.token, 20_000, 19_980, 20_020, 6_000, parse_ist_time_sec("10:00:00")),
    )
    state, _ = engine.on_order_update(
        state,
        OrderUpdate(
            "SL_CE_1",
            ce.token,
            OrderStatus.COMPLETE,
            20,
            15_000,
            7_000,
            OrderVariety.STOPLOSS,
        ),
    )
    assert state.ce_leg is not None and state.ce_leg.exit_reason is ExitReason.TRAILING_SL
    pnl_before = state.realized_pnl_paise
    state, _ = engine.on_order_update(
        state,
        OrderUpdate(
            "SL_CE_1",
            ce.token,
            OrderStatus.COMPLETE,
            20,
            15_000,
            7_100,
            OrderVariety.STOPLOSS,
        ),
    )
    assert state.realized_pnl_paise == pnl_before
