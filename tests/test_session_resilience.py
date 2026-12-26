from __future__ import annotations

import logging
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader import cli
from algotrader.broker import (
    PaperBroker,
    _SecretRedactingFilter,
    dispatch_intents_safe,
    validate_bfo_order_intent,
)
from algotrader.broker_errors import (
    BrokerAmbiguousOrderError,
    BrokerAuthError,
    BrokerTransientError,
    classify_smartapi_response,
)
from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.models import (
    DepthLevel,
    EntryQuotes,
    ExitReason,
    IntentType,
    LegStatus,
    OptionType,
    OrderIntent,
    OrderSlot,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.move_gate import Bar5m, score_live_day
from algotrader.paper_sim import PaperSimConfig
from algotrader.reconcile import reconcile_full_broker_snapshot
from algotrader.risk_guard import DailyRiskGuard
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.strategy import StrangleEngine

_IST = timezone(timedelta(hours=5, minutes=30))


def _activate_strangle(engine: StrangleEngine, t0: int) -> StrangleState:
    ce, pe = make_test_contracts()
    st = engine.initial_state("2026-12-28")
    st, _ = engine.request_entry(
        st,
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 10_000, 9_980, 10_020, 1_000, t0),
            Tick(pe.token, 10_000, 9_980, 10_020, 1_000, t0),
            8_000_000,
        ),
    )
    st = engine.attach_order_id(st, OptionType.CE, "E_CE", OrderSlot.ENTRY)
    st = engine.attach_order_id(st, OptionType.PE, "E_PE", OrderSlot.ENTRY)
    st, _ = engine.on_order_update(
        st, OrderUpdate("E_CE", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2_000)
    )
    st = engine.attach_order_id(st, OptionType.CE, "SL_CE", OrderSlot.SL)
    st, _ = engine.on_order_update(
        st, OrderUpdate("E_PE", pe.token, OrderStatus.COMPLETE, 20, 10_000, 2_100)
    )
    return engine.attach_order_id(st, OptionType.PE, "SL_PE", OrderSlot.SL)


def test_transient_outage_never_crashes_runner_and_retries_sl() -> None:
    ce, pe = make_test_contracts()
    costs = CostConfig()
    s_cfg = StrategyConfig(entry_start_ist="09:20:00", entry_end_ist="09:30:00")

    class _FlakyBroker(PaperBroker):
        def __init__(self) -> None:
            super().__init__(costs)
            self.fail_polls = 2
            self.fail_sl = 1

        def poll_order_updates(self, order_ids: object) -> list[OrderUpdate]:
            del order_ids
            if self.fail_polls > 0:
                self.fail_polls -= 1
                raise BrokerTransientError("502 Bad Gateway")
            return []

        def submit_intent(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
            if intent.intent_type is IntentType.PLACE_SL and self.fail_sl > 0:
                self.fail_sl -= 1
                raise BrokerTransientError("DNS timeout")
            return super().submit_intent(intent, ts_ns)

    broker = _FlakyBroker()
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 15), s_cfg, costs, RiskConfig()),
        make_test_master(),
        broker,
    )
    t0 = parse_ist_time_sec("09:21:00")
    runner.process_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000, t0))
    runner.process_tick(Tick(pe.token, 10_000, 9_990, 10_010, 1_000, t0))
    runner.process_tick(Tick("99919000", 8_000_000, 0, 0, 2_000, t0))

    # First SL failed transiently -> runner survived and queued retry instead of crashing
    assert runner.health.broker_errors >= 1
    assert runner.health.pending_retries_enqueued >= 1

    # Poll outages never crash either
    runner.poll_open_orders(now_ns=3_000)
    runner.poll_open_orders(now_ns=4_000)
    assert runner.health.broker_errors >= 3

    # Once backoff expires, pending retry places the missing exchange SL cleanly
    runner._drain_pending_intents(now_ns=2_000_000_000)
    assert runner.health.pending_retries_succeeded >= 1
    assert runner.state.ce_leg is not None and runner.state.ce_leg.sl_order_id is not None


def test_ambiguous_write_defers_to_reconcile_without_duplicate_order() -> None:
    ce, pe = make_test_contracts()
    costs = CostConfig()

    class _AmbiguousEntryBroker(PaperBroker):
        def __init__(self) -> None:
            super().__init__(costs)
            self.calls = 0

        def submit_intent(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
            if intent.intent_type is IntentType.PLACE_ENTRY and intent.leg_side is OptionType.CE:
                self.calls += 1
                raise BrokerAmbiguousOrderError("Read timeout after write")
            return super().submit_intent(intent, ts_ns)

    broker = _AmbiguousEntryBroker()
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 15), StrategyConfig(), costs, RiskConfig()),
        make_test_master(),
        broker,
    )
    t0 = parse_ist_time_sec("09:21:00")
    runner.process_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000, t0))
    runner.process_tick(Tick(pe.token, 10_000, 9_990, 10_010, 1_000, t0))
    runner.process_tick(Tick("99919000", 8_000_000, 0, 0, 2_000, t0))

    assert broker.calls == 1
    assert runner.health.ambiguous_orders == 1
    assert runner._reconcile_needed is True
    assert runner._pending.has_key(OptionType.CE, IntentType.PLACE_ENTRY) is False


def test_dispatch_isolates_ce_cancel_failure_and_stops_async_double_sell() -> None:
    ce, pe = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(), CostConfig())
    t0 = parse_ist_time_sec("09:21:00")
    state = _activate_strangle(engine, t0)
    halted, intents = engine.force_squareoff(state, ExitReason.KILL_SWITCH)

    # (a) CE cancel throws -> CE does NOT blind-exit, yet PE STILL cancels & exits!
    class _CeCancelFailsBroker(PaperBroker):
        def __init__(self) -> None:
            super().__init__(CostConfig())
            self.submitted: list[tuple[OptionType, IntentType]] = []

        def submit_intent(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
            self.submitted.append((intent.leg_side, intent.intent_type))
            if intent.leg_side is OptionType.CE and intent.intent_type is IntentType.CANCEL_ORDER:
                raise BrokerTransientError("cancel timeout")
            if intent.intent_type is IntentType.CANCEL_ORDER:
                assert intent.order_id is not None
                return [
                    OrderUpdate(
                        intent.order_id,
                        intent.contract.token,
                        OrderStatus.CANCELLED,
                        0,
                        0,
                        ts_ns,
                        OrderVariety.STOPLOSS,
                    )
                ]
            return []

    b1 = _CeCancelFailsBroker()
    out_state, failures = dispatch_intents_safe(engine, b1, halted, intents, ts_ns=5_000)
    assert len(failures) == 1
    assert (OptionType.CE, IntentType.EMERGENCY_UNWIND) not in b1.submitted
    assert (OptionType.PE, IntentType.CANCEL_ORDER) in b1.submitted
    assert (OptionType.PE, IntentType.EMERGENCY_UNWIND) in b1.submitted
    assert out_state.ce_leg is not None and out_state.ce_leg.pending_cancel_order_id == "SL_CE"

    # (b) Realistic PaperBroker with 300ms cancel latency -> NO blind EXIT_MARKET double-sell!
    pb = PaperBroker(
        CostConfig(),
        sim_config=PaperSimConfig.realistic_live(latency_ms=350, cancel_latency_ms=300),
    )
    pb.on_tick(Tick(ce.token, 10_000, 9_980, 10_020, 1_000, t0))
    pb.on_tick(Tick(pe.token, 10_000, 9_980, 10_020, 1_000, t0))
    pb.submit_intent(
        OrderIntent(
            IntentType.PLACE_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=4_750,
            trigger_paise=5_000,
        ),
        ts_ns=1_000,
    )
    sl_oid = pb.last_order_id
    assert sl_oid is not None
    single = replace_sl_id(state, sl_oid)
    sq_state, sq_intents = engine.force_squareoff(single, ExitReason.KILL_SWITCH)
    ce_only = tuple(i for i in sq_intents if i.leg_side is OptionType.CE)
    after, errs = dispatch_intents_safe(engine, pb, sq_state, ce_only, ts_ns=2_000_000_000)
    assert errs == []
    assert after.ce_leg is not None and after.ce_leg.pending_cancel_order_id == sl_oid
    assert after.ce_leg.exit_order_id is None


def replace_sl_id(state: StrangleState, sl_oid: str) -> StrangleState:
    from dataclasses import replace

    assert state.ce_leg is not None
    return replace(state, ce_leg=replace(state.ce_leg, sl_order_id=sl_oid))


def test_scoped_modify_sl_rollback_preserves_sibling_closure_and_pnl() -> None:
    ce, pe = make_test_contracts()
    engine = StrangleEngine(
        StrategyConfig(move_winner_sl_to_cost=True),
        CostConfig(),
    )
    t0 = parse_ist_time_sec("09:21:00")
    state = _activate_strangle(engine, t0)
    state, _ = engine.on_option_tick(
        state, Tick(pe.token, 15_000, 14_980, 15_020, 4_000_000, t0 + 60)
    )
    prev_pe = state.pe_leg
    assert prev_pe is not None

    after_ce_sl, mod_intents = engine.on_order_update(
        state,
        OrderUpdate(
            "SL_CE", ce.token, OrderStatus.COMPLETE, 20, 5_000, 5_000_000, OrderVariety.STOPLOSS
        ),
    )
    assert after_ce_sl.ce_leg is not None and after_ce_sl.ce_leg.status is LegStatus.CLOSED
    assert mod_intents[0].intent_type is IntentType.MODIFY_SL
    pnl_after_ce = after_ce_sl.realized_pnl_paise

    rolled = engine.rollback_modify_sl(after_ce_sl, OptionType.PE, prev_pe)
    # CE stays CLOSED and P&L is preserved! Only PE's SL fields roll back.
    assert rolled.ce_leg is not None and rolled.ce_leg.status is LegStatus.CLOSED
    assert rolled.realized_pnl_paise == pnl_after_ce
    assert rolled.pe_leg is not None and rolled.pe_leg.sl_trigger_paise == prev_pe.sl_trigger_paise


def test_gap_escalation_bid_breach_zero_grace_and_wall_clock_freeze() -> None:
    ce, pe = make_test_contracts()
    t0 = parse_ist_time_sec("09:21:00")

    # (a) Zero grace fires immediately on first breach tick WITH force_market=True
    eng0 = StrangleEngine(
        StrategyConfig(sl_fill_grace_ns=0, exit_order_type="LIMIT"),
        CostConfig(),
    )
    st0 = _activate_strangle(eng0, t0)
    st0, ints0 = eng0.on_option_tick(st0, Tick(ce.token, 4_800, 4_400, 4_900, 10_000, t0 + 10))
    assert ints0[-1].intent_type is IntentType.EXIT_MARKET
    assert ints0[-1].order_type is OrderType.MARKET
    assert ints0[-1].reason == ExitReason.GAP_ESCALATION

    # (b) Single crash tick followed by frozen feed escalates via check_gap_escalation_timeouts
    eng = StrangleEngine(StrategyConfig(sl_fill_grace_ns=1_000_000_000), CostConfig())
    st = _activate_strangle(eng, t0)
    st, early = eng.on_option_tick(st, Tick(ce.token, 4_900, 4_000, 5_000, 10_000_000, t0 + 10))
    assert early == ()  # armed by bid <= sl_limit (4000 <= 4750)
    st, still_waiting = eng.check_gap_escalation_timeouts(st, 500_000_000)
    assert still_waiting == ()
    st, esc = eng.check_gap_escalation_timeouts(st, 1_050_000_000)
    assert [i.intent_type for i in esc] == [IntentType.CANCEL_ORDER, IntentType.EXIT_MARKET]
    assert esc[1].reason == ExitReason.GAP_ESCALATION


def test_avg_price_zero_guard_and_cumulative_open_partials() -> None:
    ce, pe = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(), CostConfig())
    t0 = parse_ist_time_sec("09:21:00")
    st = engine.initial_state("2026-12-28")
    st, _ = engine.request_entry(
        st,
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 10_000, 9_980, 10_020, 1_000, t0),
            Tick(pe.token, 10_000, 9_980, 10_020, 1_000, t0),
            8_000_000,
        ),
    )
    st = engine.attach_order_id(st, OptionType.CE, "E_CE", OrderSlot.ENTRY)
    st = engine.attach_order_id(st, OptionType.PE, "E_PE", OrderSlot.ENTRY)

    # COMPLETE with avg_price_paise=0 must NOT place a Rs 0.05 SL!
    bad_st, bad_ints = engine.on_order_update(
        st, OrderUpdate("E_CE", ce.token, OrderStatus.COMPLETE, 20, 0, 2_000)
    )
    assert bad_ints == ()
    assert bad_st.ce_leg is not None and bad_st.ce_leg.status is LegStatus.ENTRY_PENDING

    # Cumulative OPEN partial fills on exit must NOT double-count qty!
    st = _activate_strangle(engine, t0)
    st, _ = engine.on_order_update(
        st, OrderUpdate("SL_CE", ce.token, OrderStatus.OPEN, 10, 5_000, 3_000)
    )
    st, _ = engine.on_order_update(
        st, OrderUpdate("SL_CE", ce.token, OrderStatus.OPEN, 10, 5_000, 3_100)
    )
    assert st.ce_leg is not None and st.ce_leg.qty == 10
    st, _ = engine.on_order_update(
        st, OrderUpdate("SL_CE", ce.token, OrderStatus.COMPLETE, 20, 4_800, 3_200)
    )
    assert st.ce_leg is not None and st.ce_leg.status is LegStatus.CLOSED
    assert st.ce_leg.qty == 20


def test_triple_source_reconcile_manual_close_untracked_and_short() -> None:
    ce, pe = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(), CostConfig())
    active = _activate_strangle(engine, parse_ist_time_sec("09:21:00"))

    # (a) Untracked broker position on fresh IDLE state -> HALTED
    idle = engine.initial_state("2026-12-28")
    halted_idle, _ = reconcile_full_broker_snapshot(
        idle,
        [],
        [],
        [{"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": "802", "netqty": "20"}],
    )
    assert halted_idle.phase is StranglePhase.HALTED
    assert halted_idle.halt_reason == "UNTRACKED_BROKER_POSITION"

    # (b) Accidental short -> HALTED
    short_st, _ = reconcile_full_broker_snapshot(
        active,
        [],
        [],
        [{"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": "802", "netqty": "-20"}],
    )
    assert short_st.phase is StranglePhase.HALTED
    assert short_st.halt_reason == "UNEXPECTED_SHORT_POSITION"

    # (c) Manual phone close (netqty=0) cancels resting SL_CE and closes leg locally as MANUAL
    closed_ce, intents = reconcile_full_broker_snapshot(
        active,
        [{"orderid": "SL_CE", "status": "trigger pending", "filledshares": "0"}],
        [
            {
                "orderid": "M_EX",
                "symboltoken": "802",
                "transactiontype": "SELL",
                "fillsize": "20",
                "fillprice": "120.00",
            }
        ],
        [
            {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": "802", "netqty": "0"},
            {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": "803", "netqty": "20"},
        ],
    )
    assert closed_ce.ce_leg is not None and closed_ce.ce_leg.status is LegStatus.CLOSED
    assert closed_ce.ce_leg.exit_reason == ExitReason.MANUAL
    assert any(i.intent_type is IntentType.CANCEL_ORDER and i.order_id == "SL_CE" for i in intents)
    assert not any(i.intent_type is IntentType.EXIT_MARKET for i in intents)


def test_security_redaction_auth_code_kill_switch_date_fees_and_cli_gate(tmp_path: Path) -> None:
    # (a) Secret redactor scrubs headers & tracebacks
    rec = logging.LogRecord(
        "test", logging.ERROR, "", 1, "x-api-key: SECRET123 x-feed-token=FT99", (), None
    )
    assert _SecretRedactingFilter().filter(rec)
    assert "SECRET123" not in rec.getMessage() and "FT99" not in rec.getMessage()

    # (b) AG8001 with status=None classified as BrokerAuthError (never silent [])
    err = classify_smartapi_response(
        {"status": None, "errorcode": "AG8001", "message": "Invalid Token"}, "orderBook"
    )
    assert isinstance(err, BrokerAuthError)

    # (c) 2027-01-01 BSE transaction fee flip (325 -> 355 ppm)
    assert CostConfig.for_trade_date(date(2026, 12, 28)).exchange_txn_ppm == 325
    assert CostConfig.for_trade_date(date(2027, 1, 1)).exchange_txn_ppm == 355

    # (d) Live CLI refuses without explicit verbatim confirmation token
    assert cli.main(["trade", "--mode", "live"]) == 2

    # (e) Ghost depth cleared on empty tuple; crossed book rejected even when require_bid_ask=False
    ce, pe = make_test_contracts()
    pb = PaperBroker(CostConfig())
    pb.update_depth(ce.token, (DepthLevel(5_000, 20),), (DepthLevel(5_100, 20),))
    pb.update_depth(ce.token, (), ())
    assert pb._depth_bids[ce.token] == () and pb._depth_asks[ce.token] == ()

    eng = StrangleEngine(StrategyConfig(require_bid_ask_quotes=False), CostConfig())
    t0 = parse_ist_time_sec("09:21:00")
    with pytest.raises(ValueError, match="Crossed"):
        eng.request_entry(
            eng.initial_state("2026-12-28"),
            EntryQuotes(
                ce,
                pe,
                Tick(ce.token, 10_000, 10_500, 9_900, 1_000, t0),
                Tick(pe.token, 10_000, 9_980, 10_020, 1_000, t0),
                8_000_000,
            ),
        )

    # (f) BFO validator rejects variety/order_type mismatch & non-zero MARKET price
    with pytest.raises(ValueError, match="MARKET"):
        validate_bfo_order_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                ce,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.MARKET,
                20,
                price_paise=100,
            )
        )

    # (g) DailyRiskGuard refuses symlink trigger overwrite
    link = tmp_path / "KILL_LINK"
    target = tmp_path / "victim.txt"
    target.write_text("SAFE", encoding="utf-8")
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("OS does not grant symlink creation privilege")
    guard = DailyRiskGuard(RiskConfig(kill_switch_file=str(link)))
    with pytest.raises(PermissionError, match="symlink"):
        guard.trigger_kill_switch()
    assert target.read_text(encoding="utf-8") == "SAFE"

    # (h) Causal live move-gate helper works on synthetic Bar5m history
    bars: list[Bar5m] = []
    d0 = date(2025, 1, 6)
    for off in range(420):
        d = d0 + timedelta(days=off)
        if d.weekday() >= 5:
            continue
        for k in range(75):
            minute = 15 + k * 5
            hh, mm = divmod(minute, 60)
            bars.append(
                Bar5m(
                    ts_ist=datetime(d.year, d.month, d.day, 9 + hh, mm, tzinfo=_IST),
                    open=80_000.0,
                    high=80_600.0 if (k == 5 and off % 2 == 0) else 80_100.0,
                    low=79_900.0,
                    close=80_050.0,
                )
            )
    today_or5 = Bar5m(
        datetime(2026, 12, 28, 9, 15, tzinfo=_IST), 82_000.0, 82_200.0, 81_900.0, 82_150.0
    )
    dec = score_live_day(
        bars, date(2026, 12, 28), today_or5, threshold_bps=50, cutoff=0.50, min_train_days=200
    )
    assert dec.train_days >= 200 and 0.0 <= dec.p_move <= 1.0
    assert dec.reason in ("GATE_PASS", "GATE_BELOW_CUTOFF")
