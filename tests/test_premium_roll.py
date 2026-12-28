from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from algotrader.broker import PaperBroker
from algotrader.broker_errors import BrokerAmbiguousOrderError, BrokerStaticIpError
from algotrader.cli import _build_session_configs, build_parser
from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.models import (
    IntentType,
    LegPosition,
    LegStatus,
    OptionType,
    OrderIntent,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    StranglePhase,
    Tick,
)
from algotrader.paper_sim import PaperSimConfig
from algotrader.premium_roll import (
    TargetPremiumRollConfig,
    compute_capped_buy_limit_paise,
    select_next_roll_contract,
    should_roll_entry_order,
)
from algotrader.premium_roll_pair import RollCancelIntent, RollWatchStatus
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.scrip_master import SensexScripMaster
from algotrader.state_store import JsonStateStore


def _make_chain_master() -> SensexScripMaster:
    rows: list[dict[str, object]] = []
    for tok_i, strike in enumerate((83_900, 84_000, 84_100, 84_200, 84_300), start=1):
        rows.append(
            {
                "token": f"C{tok_i}",
                "symbol": f"SENSEX26DEC{strike}CE",
                "name": "SENSEX",
                "expiry": "31DEC2026",
                "strike": f"{strike * 100:.6f}",
                "lotsize": "20",
                "instrumenttype": "OPTIDX",
                "exch_seg": "BFO",
                "tick_size": "5.000000",
            }
        )
    for tok_i, strike in enumerate((80_700, 80_800, 80_900, 81_000, 81_100), start=1):
        rows.append(
            {
                "token": f"P{tok_i}",
                "symbol": f"SENSEX26DEC{strike}PE",
                "name": "SENSEX",
                "expiry": "31DEC2026",
                "strike": f"{strike * 100:.6f}",
                "lotsize": "20",
                "instrumenttype": "OPTIDX",
                "exch_seg": "BFO",
                "tick_size": "5.000000",
            }
        )
    return SensexScripMaster.from_records(rows)


def _make_roll_runner(
    tmp_path: Path,
    *,
    roll_cfg: TargetPremiumRollConfig | None = None,
    broker: PaperBroker | None = None,
    lots: int = 1,
    max_combined_premium_paise: int = 2_000_000,
    kill_switch_file: str | None = None,
    entry_end_ist: str = "11:30:00",
) -> tuple[TradingSessionRunner, SensexScripMaster, JsonStateStore, PaperBroker]:
    master = _make_chain_master()
    r_cfg = roll_cfg or TargetPremiumRollConfig(
        target_premium_paise=4_000,
        target_min_paise=3_500,
        entry_limit_cap_paise=5_000,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        roll_buffer_bps=200,
        max_rolls_per_leg=3,
        modify_cooldown_ns=0,
    )
    s_cfg = StrategyConfig(
        lots=lots,
        entry_start_ist="11:00:00",
        entry_end_ist=entry_end_ist,
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        entry_mode="target_premium_roll",
        premium_roll=r_cfg,
    )
    risk = RiskConfig(
        max_combined_premium_paise=max_combined_premium_paise,
        kill_switch_file=kill_switch_file or str(tmp_path / "KILL_SWITCH"),
    )
    costs = CostConfig.for_trade_date(date(2026, 12, 28))
    pb = broker or PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0))
    store = JsonStateStore(tmp_path / "roll_state.json")
    sess = SessionConfig(
        trade_date=date(2026, 12, 28),
        strategy=s_cfg,
        costs=costs,
        risk=risk,
        enforce_market_hours=True,
    )
    return TradingSessionRunner(sess, master, pb, store), master, store, pb


def _seed_resting_roll_entry(
    runner: TradingSessionRunner,
    master: SensexScripMaster,
    *,
    ist: int,
    t1: int,
    ce_ask: int = 5_100,
    pe_ask: int = 5_100,
) -> None:
    """Enter via coordinator with resting non-marketable BUY LIMIT orders (ask > Rs 50)."""
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_410_000, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(8_080_000, OptionType.PE)]
    spot_t = Tick("99919000", 8_248_000, 8_248_000, 8_248_000, t1, ist)
    ce_q = Tick("C3", 4_900, ce_ask - 20, ce_ask, t1, ist)
    pe_q = Tick("P2", 4_900, pe_ask - 20, pe_ask, t1, ist)
    runner._last_ist_sec = ist
    runner._quotes["99919000"] = spot_t
    runner._quotes["C3"] = ce_q
    runner._quotes["P2"] = pe_q
    runner._feed_broker_option_tick(ce_q)
    runner._feed_broker_option_tick(pe_q)
    runner._start_roll_pair_entry(ce, pe, 1, ce_q, pe_q, 5_000, 5_000, spot_t)


def test_premium_roll_config_and_buy_limit_math() -> None:
    cfg = TargetPremiumRollConfig()
    assert compute_capped_buy_limit_paise(4_190, 5, cfg, is_rolled=False) == 5_000
    assert compute_capped_buy_limit_paise(4_950, 5, cfg, is_rolled=False) == 5_000
    assert compute_capped_buy_limit_paise(4_100, 5, cfg, is_rolled=True) == 5_000
    assert compute_capped_buy_limit_paise(5_200, 5, cfg, is_rolled=True) == 5_305
    assert compute_capped_buy_limit_paise(5_750, 5, cfg, is_rolled=True) == 5_800
    with pytest.raises(ValueError, match="roll_trigger_paise > entry_limit_cap_paise"):
        TargetPremiumRollConfig(entry_limit_cap_paise=5_000, roll_trigger_paise=5_000)


def test_select_next_roll_contract_walks_further_otm_and_respects_spread() -> None:
    master = _make_chain_master()
    exp = date(2026, 12, 31)
    cfg = TargetPremiumRollConfig()
    cur_ce = master._contracts_by_expiry[exp][(8_410_000, OptionType.CE)]
    quotes = {
        "C4": Tick("C4", 5_100, 5_080, 5_120, 100, 40_000),
        "C5": Tick("C5", 4_100, 4_080, 4_120, 100, 40_000),
    }
    picked = select_next_roll_contract(
        master,
        exp,
        cur_ce,
        8_248_000,
        quotes,
        now_ns=200,
        max_age_ns=10_000,
        min_option_premium_paise=500,
        max_spread_bps=500,
        cfg=cfg,
    )
    assert picked is not None and picked[0].strike_paise == 8_430_000


def test_sync_cancel_rolls_without_unwinding_healthy_sibling(tmp_path: Path) -> None:
    """CRITICAL-1: PaperBroker(cancel_latency_ns=0) sync CANCELLED(0) rolls cleanly."""
    runner, master, store, _ = _make_roll_runner(tmp_path)
    ist = parse_ist_time_sec("11:10:00")
    t1 = 1_000_000_000
    _seed_resting_roll_entry(runner, master, ist=ist, t1=t1)
    assert runner._roll_state is not None
    pe_oid = runner._roll_state.pe_watch.active_order_id
    ce_oid = runner._roll_state.ce_watch.active_order_id
    assert pe_oid and ce_oid

    # Seed 84200CE @ 42.00 (fills immediately on roll!) and spike 84100CE to 60.00.
    t2 = t1 + 1_000_000_000
    runner.process_tick(Tick("C4", 4_200, 4_180, 4_200, t2, ist + 1))
    assert runner._cfg.premium_roll is not None
    assert not should_roll_entry_order(
        runner._state.ce_leg,
        Tick("C3", 5_900, 5_880, 5_920, t2, ist + 1),
        runner._cfg.premium_roll,
        roll_attempts=0,
        ist_sec=ist + 1,
        entry_end_sec=runner._cfg.entry_end_sec,
        roll_pending=False,
    )
    runner.process_tick(Tick("C3", 6_000, 5_980, 6_020, t2, ist + 1))

    # CE rolled to 84200CE and filled; PE stayed resting (NOT unwound!).
    assert runner._state.ce_leg is not None
    assert runner._state.ce_leg.contract.strike_paise == 8_420_000
    assert runner._state.ce_leg.status is LegStatus.OPEN
    assert runner._state.pe_leg is not None
    assert runner._state.pe_leg.status is LegStatus.ENTRY_PENDING
    assert runner._state.pe_leg.entry_order_id == pe_oid
    assert runner._roll_state is not None
    assert runner._roll_state.ce_watch.roll_attempts == 1
    assert ce_oid in runner._roll_state.ce_watch.retired_order_ids
    assert store.load_roll_pair() is not None


def test_restart_mid_cancel_pending_reconciles_to_rolling_without_halt(tmp_path: Path) -> None:
    """CRITICAL-2: sidecar persists roll_attempts & CANCEL_PENDING across runner restart."""
    runner, master, store, pb = _make_roll_runner(tmp_path)
    ist = parse_ist_time_sec("11:10:00")
    t1 = 1_000_000_000
    _seed_resting_roll_entry(runner, master, ist=ist, t1=t1)
    assert runner._roll_state is not None
    ce_oid = runner._roll_state.ce_watch.active_order_id
    pe_oid = runner._roll_state.pe_watch.active_order_id
    assert ce_oid and pe_oid
    # Simulate CANCEL_PENDING mid-roll persisted on disk before crash
    assert runner._roll_coord is not None
    pair_cp = replace(
        runner._roll_state,
        ce_watch=replace(
            runner._roll_state.ce_watch,
            status=RollWatchStatus.CANCEL_PENDING,
            roll_pending_oid=ce_oid,
            cancel_intent=RollCancelIntent.ROLL_NEXT,
        ),
    )
    store.save_roll_pair(pair_cp)
    store.save(runner._state)

    # Broker snapshot shows CE_1 cancelled(0), PE_1 open -> restart MUST NOT unwind PE or halt!
    class _RestartBroker(PaperBroker):
        def fetch_order_book(self):
            return [
                {
                    "orderid": ce_oid,
                    "symboltoken": "C3",
                    "status": "cancelled",
                    "filledshares": "0",
                    "averageprice": "0",
                    "exchange": "BFO",
                    "producttype": "INTRADAY",
                },
                {
                    "orderid": pe_oid,
                    "symboltoken": "P2",
                    "status": "open",
                    "filledshares": "0",
                    "averageprice": "0",
                    "exchange": "BFO",
                    "producttype": "INTRADAY",
                },
            ]

        def fetch_trade_book(self):
            return []

        def fetch_positions(self):
            return []

    sess = SessionConfig(
        trade_date=date(2026, 12, 28),
        strategy=runner._cfg,
        costs=runner._costs,
        risk=runner._risk_cfg,
    )
    restarted = TradingSessionRunner(sess, master, _RestartBroker(runner._costs), store)
    assert restarted.state.phase is StranglePhase.ENTERING
    assert restarted._roll_state is not None
    assert restarted._roll_state.ce_watch.status is RollWatchStatus.ROLLING
    assert restarted._roll_state.ce_watch.roll_attempts == 1
    assert restarted.state.pe_leg is not None
    assert restarted.state.pe_leg.status is LegStatus.ENTRY_PENDING
    # Reconciling again while CE is ROLLING must NOT trigger ENTRY_ORDER_ID_MISSING.
    restarted.run_reconcile(t1 + 5_000_000_000)
    assert restarted.state.phase is StranglePhase.ENTERING
    assert restarted.state.halt_reason == ""


def test_racing_complete_clears_pending_cancel_and_timeouts_unwind_orphan(tmp_path: Path) -> None:
    """HIGH-1 & HIGH-2: racing COMPLETE clears pending_cancel_order_id; silent timeout unwinds."""
    roll_cfg = TargetPremiumRollConfig(pair_fill_timeout_sec=10, modify_cooldown_ns=0)
    runner, master, _, _ = _make_roll_runner(tmp_path, roll_cfg=roll_cfg)
    ist = parse_ist_time_sec("11:10:00")
    t1 = 1_000_000_000
    _seed_resting_roll_entry(runner, master, ist=ist, t1=t1)
    assert runner._state.ce_leg is not None
    ce_oid = runner._state.ce_leg.entry_order_id
    assert ce_oid
    runner._state = replace(
        runner._state,
        ce_leg=replace(
            runner._state.ce_leg, pending_cancel_order_id=ce_oid, pending_cancel_sent_ns=t1
        ),
    )
    runner._apply_order_update(OrderUpdate(ce_oid, "C3", OrderStatus.COMPLETE, 20, 4_950, t1 + 100))
    assert runner._state.ce_leg is not None
    assert runner._state.ce_leg.status is LegStatus.OPEN
    assert runner._state.ce_leg.pending_cancel_order_id is None

    # Advance past pair_fill_timeout_sec=10 with silent feed -> PE cancelled, CE unwound
    runner._run_cycle_timeouts(ist + 12, t1 + 12_000_000_000)
    assert runner._state.ce_leg.status in (LegStatus.EXIT_PENDING, LegStatus.CLOSED)
    assert runner._state.pe_leg is not None and runner._state.pe_leg.status is LegStatus.CLOSED


def test_static_ip_error_and_save_failure_unwind_healthy_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HIGH-4: StaticIpError or pre-write save failure on leg 2 aborts pair cleanly."""
    runner, master, _, pb = _make_roll_runner(tmp_path)
    ist = parse_ist_time_sec("11:10:00")
    t1 = 1_000_000_000
    _seed_resting_roll_entry(runner, master, ist=ist, t1=t1)
    assert runner._roll_state is not None
    pe_oid = runner._roll_state.pe_watch.active_order_id
    assert pe_oid
    runner._apply_order_update(OrderUpdate(pe_oid, "P2", OrderStatus.COMPLETE, 20, 4_000, t1 + 100))

    # Spike CE to roll -> fail rolled PLACE_ENTRY with BrokerStaticIpError
    orig_submit = pb.submit_intent

    def _fail_place(intent: OrderIntent, ts_ns: int):
        if intent.intent_type is IntentType.PLACE_ENTRY and intent.leg_side is OptionType.CE:
            raise BrokerStaticIpError("IP mismatch")
        return orig_submit(intent, ts_ns)

    monkeypatch.setattr(pb, "submit_intent", _fail_place)
    runner.process_tick(Tick("C4", 4_200, 4_180, 4_200, t1 + 200, ist + 1))
    runner.process_tick(Tick("C3", 6_000, 5_980, 6_020, t1 + 200, ist + 1))
    assert runner._state.ce_leg is not None and runner._state.ce_leg.status is LegStatus.CLOSED
    assert runner._state.pe_leg is not None and runner._state.pe_leg.status in (
        LegStatus.EXIT_PENDING,
        LegStatus.CLOSED,
    )

    # Save failure before roll PLACE_ENTRY aborts too
    runner2, master2, _, _ = _make_roll_runner(tmp_path / "s2")
    _seed_resting_roll_entry(runner2, master2, ist=ist, t1=t1)
    monkeypatch.setattr(runner2, "_save_roll_pair_state", lambda: False)
    runner2.process_tick(Tick("C4", 4_200, 4_180, 4_200, t1 + 200, ist + 1))
    runner2.process_tick(Tick("C3", 6_000, 5_980, 6_020, t1 + 200, ist + 1))
    assert runner2._state.phase is StranglePhase.CLOSED


def test_ambiguous_place_corrupt_sidecar_and_kill_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ambiguous PLACE_ENTRY flags reconcile_needed and prevents duplicate order
    runner, master, _, pb = _make_roll_runner(tmp_path / "amb")
    ist = parse_ist_time_sec("11:10:00")
    t1 = 1_000_000_000
    orig_submit = pb.submit_intent

    def _amb_place(intent: OrderIntent, ts_ns: int):
        if intent.intent_type is IntentType.PLACE_ENTRY and intent.leg_side is OptionType.CE:
            raise BrokerAmbiguousOrderError("timeout")
        return orig_submit(intent, ts_ns)

    monkeypatch.setattr(pb, "submit_intent", _amb_place)
    _seed_resting_roll_entry(runner, master, ist=ist, t1=t1)
    assert runner._reconcile_needed is True
    assert runner._roll_state is not None and runner._roll_state.ce_watch.ambiguous_place is True

    # Corrupt sidecar with ENTRY_PENDING halts fail-closed
    c_store = JsonStateStore(tmp_path / "corrupt" / "s.json")
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_410_000, OptionType.CE)]
    c_store._roll_pair_path().parent.mkdir(parents=True, exist_ok=True)
    c_store._roll_pair_path().write_text("{corrupt", encoding="utf-8")
    c_store.save(
        replace(
            runner._state,
            phase=StranglePhase.ENTERING,
            ce_leg=LegPosition(ce, 20, status=LegStatus.ENTRY_PENDING, entry_order_id="X1"),
        )
    )
    halted_runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), runner._cfg, runner._costs, runner._risk_cfg),
        master,
        PaperBroker(runner._costs),
        c_store,
    )
    assert halted_runner.state.phase is StranglePhase.HALTED
    assert halted_runner.state.halt_reason == "ROLL_PAIR_RESTORE_FAILED"

    # KILL_SWITCH cancels active roll pair cleanly
    ks_path = tmp_path / "ks" / "KILL_SWITCH"
    ks_runner, ks_master, _, _ = _make_roll_runner(tmp_path / "ks", kill_switch_file=str(ks_path))
    _seed_resting_roll_entry(ks_runner, ks_master, ist=ist, t1=t1)
    ks_path.write_text("STOP", encoding="utf-8")
    ks_runner._run_kill_switch_cycle(t1 + 500)
    assert ks_runner._state.phase is StranglePhase.HALTED
    assert ks_runner._state.halt_reason == "KILL_SWITCH"
    assert ks_runner._roll_state is None
    assert (
        ks_runner._state.ce_leg is not None and ks_runner._state.ce_leg.status is LegStatus.CLOSED
    )
    assert (
        ks_runner._state.pe_leg is not None and ks_runner._state.pe_leg.status is LegStatus.CLOSED
    )


def test_budget_reserve_target_preference_expired_retry_and_cli_flags(tmp_path: Path) -> None:
    # MED-1: Reserve uses roll_max_buy_limit_paise=5800 (20*58*2 = 2320 > 2200 cap -> blocked).
    runner, master, _, _ = _make_roll_runner(tmp_path, max_combined_premium_paise=220_000)
    ist = parse_ist_time_sec("11:10:00")
    t1 = 1_000_000_000
    spot = Tick("99919000", 8_248_000, 8_248_000, 8_248_000, t1, ist)
    runner._quotes["99919000"] = spot
    runner._quotes["C3"] = Tick("C3", 4_000, 3_980, 4_020, t1, ist)
    runner._quotes["P2"] = Tick("P2", 4_000, 3_980, 4_020, t1, ist)
    assert runner._try_build_spot_entry(spot) == ()
    assert runner._roll_state is None

    # MED-2: symmetric selector prefers target_premium_paise=4000 inside [3500, 5000]
    exp = date(2026, 12, 31)
    ce_p, pe_p = master.select_symmetric_target_premium_contracts(
        exp,
        8_248_000,
        3_500,
        5_000,
        {"C3": 4_900, "C4": 4_050, "P2": 4_020, "P3": 4_900},
        target_premium_paise=4_000,
    )
    assert ce_p.strike_paise == 8_420_000 and pe_p.strike_paise == 8_080_000

    # MED-3: _should_skip_pending_intent skips PLACE_ENTRY past entry_end_sec
    ce = master._contracts_by_expiry[exp][(8_410_000, OptionType.CE)]
    runner._state = replace(runner._state, phase=StranglePhase.ENTERING)
    runner._last_ist_sec = runner._cfg.entry_end_sec + 1
    assert runner._should_skip_pending_intent(
        LegPosition(ce, 20, status=LegStatus.ENTRY_PENDING),
        OrderIntent(
            IntentType.PLACE_ENTRY,
            OptionType.CE,
            ce,
            Side.BUY,
            OrderVariety.NORMAL,
            OrderType.LIMIT,
            20,
            price_paise=5_000,
        ),
    )

    # CLI flags parse & construct TargetPremiumRollConfig cleanly
    args = build_parser().parse_args(
        [
            "paper-live",
            "--entry-mode",
            "target_premium_roll",
            "--roll-limit-mode",
            "step_down",
            "--roll-passive-step-inr",
            "5",
            "--roll-passive-discount-bps",
            "1000",
            "--roll-trigger-mode",
            "either",
            "--roll-spike-pct-bps",
            "2000",
            "--roll-max-match-skew-inr",
            "5",
            "--roll-pair-fill-timeout-sec",
            "90",
            "--roll-chase-after-sec",
            "30",
            "--roll-cancel-timeout-sec",
            "6",
        ]
    )
    s_cfg, _, _, _ = _build_session_configs(args, is_live=False, static_v4=None, static_v6=None)
    assert s_cfg.premium_roll is not None
    assert s_cfg.premium_roll.limit_mode == "step_down"
    assert s_cfg.premium_roll.roll_trigger_mode == "either"
    assert s_cfg.premium_roll.pair_fill_timeout_sec == 90
    assert s_cfg.premium_roll.chase_after_sec == 30
    assert s_cfg.premium_roll.cancel_confirm_timeout_sec == 6


def test_review_critical_and_high_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covers review CRIT-1, CRIT-2, HIGH-1, HIGH-2, HIGH-3, HIGH-4, MED-5."""
    from algotrader.broker_errors import BrokerRejectedError, BrokerTransientError

    # CRIT-1: CE rejected/ambiguous on initial entry MUST NOT submit PE!
    for idx, exc in enumerate((BrokerRejectedError("bad"), BrokerAmbiguousOrderError("timeout"))):
        r, master, _, pb = _make_roll_runner(tmp_path / f"crit1_{idx}")
        seen_sides: list[OptionType] = []
        orig_submit = pb.submit_intent

        def _intercept(intent: OrderIntent, ts_ns: int, _e=exc, _s=seen_sides, _o=orig_submit):
            if intent.intent_type is IntentType.PLACE_ENTRY:
                _s.append(intent.leg_side)
                if intent.leg_side is OptionType.CE:
                    raise _e
            return _o(intent, ts_ns)

        monkeypatch.setattr(pb, "submit_intent", _intercept)
        _seed_resting_roll_entry(r, master, ist=parse_ist_time_sec("11:10:00"), t1=1_000_000_000)
        assert seen_sides == [OptionType.CE]

    # CRIT-2: retried roll CANCEL_ORDER in _drain_pending_intents uses on_cancel_update!
    r2, master2, _, pb2 = _make_roll_runner(tmp_path / "crit2")
    ist = parse_ist_time_sec("11:10:00")
    t1 = 1_000_000_000
    _seed_resting_roll_entry(r2, master2, ist=ist, t1=t1)
    assert r2._roll_state is not None
    pe_oid = r2._roll_state.pe_watch.active_order_id
    first_cancel = True
    orig_submit2 = pb2.submit_intent

    def _flaky_cancel(intent: OrderIntent, ts_ns: int):
        nonlocal first_cancel
        if intent.intent_type is IntentType.CANCEL_ORDER and first_cancel:
            first_cancel = False
            raise BrokerTransientError("blip")
        return orig_submit2(intent, ts_ns)

    monkeypatch.setattr(pb2, "submit_intent", _flaky_cancel)
    r2.process_tick(Tick("C4", 4_200, 4_180, 4_200, t1 + 100, ist + 1))
    r2.process_tick(Tick("C3", 6_000, 5_980, 6_020, t1 + 100, ist + 1))
    assert r2._reconcile_needed is True
    r2._reconcile_needed = False
    # Refresh C4 quote at retry time so quote freshness guard allows immediate roll.
    r2._quotes["C4"] = Tick("C4", 4_200, 4_180, 4_200, t1 + 2_000_000_000, ist + 2)
    r2._drain_pending_intents(t1 + 2_000_000_000, kill_active=False)
    assert r2._state.pe_leg is not None
    assert r2._state.pe_leg.status is LegStatus.ENTRY_PENDING
    assert r2._state.pe_leg.entry_order_id == pe_oid
    assert r2._state.ce_leg is not None
    assert r2._state.ce_leg.contract.strike_paise == 8_420_000

    # HIGH-1: restart sync before first tick keeps first_fill_ist_sec == -1 (no midnight timeout!)
    r3, master3, store3, _ = _make_roll_runner(tmp_path / "high1")
    _seed_resting_roll_entry(r3, master3, ist=ist, t1=t1)
    assert r3._roll_state is not None
    ce3_oid = r3._roll_state.ce_watch.active_order_id
    pe3_oid = r3._roll_state.pe_watch.active_order_id
    store3.save_roll_pair(r3._roll_state)
    store3.save(r3._state)

    class _FilledCEBroker(PaperBroker):
        def fetch_order_book(self):
            return [
                {
                    "orderid": ce3_oid,
                    "symboltoken": "C3",
                    "status": "complete",
                    "filledshares": "20",
                    "averageprice": "40.00",
                    "exchange": "BFO",
                    "producttype": "INTRADAY",
                },
                {
                    "orderid": pe3_oid,
                    "symboltoken": "P2",
                    "status": "open",
                    "filledshares": "0",
                    "averageprice": "0",
                    "exchange": "BFO",
                    "producttype": "INTRADAY",
                },
            ]

        def fetch_trade_book(self):
            return []

        def fetch_positions(self):
            return []

    restarted3 = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), r3._cfg, r3._costs, r3._risk_cfg),
        master3,
        _FilledCEBroker(r3._costs),
        store3,
    )
    assert restarted3._roll_state is not None
    assert restarted3._roll_state.first_fill_ist_sec == -1
    assert restarted3._roll_state.first_fill_ts_ns > 0

    # HIGH-2: _maybe_unwind_roll_orphan skips squareoff while _reconcile_needed is True
    r4, master4, _, pb4 = _make_roll_runner(tmp_path / "high2")
    _seed_resting_roll_entry(r4, master4, ist=ist, t1=t1)
    assert r4._roll_state is not None
    r4._roll_state = replace(r4._roll_state, status=r4._roll_state.status.UNWINDING_ORPHAN)
    r4._reconcile_needed = True
    r4._maybe_unwind_roll_orphan(t1 + 500)
    assert r4._roll_state is not None

    # HIGH-3: handed-off CE closing via SL immediately cancels resting PE
    r5, master5, _, _ = _make_roll_runner(tmp_path / "high3")
    _seed_resting_roll_entry(r5, master5, ist=ist, t1=t1)
    assert r5._roll_state is not None
    ce5_oid = r5._roll_state.ce_watch.active_order_id
    assert ce5_oid
    r5._apply_order_update(OrderUpdate(ce5_oid, "C3", OrderStatus.COMPLETE, 20, 4_000, t1 + 100))
    assert r5._state.ce_leg is not None and r5._state.ce_leg.sl_order_id is not None
    sl_oid = r5._state.ce_leg.sl_order_id
    r5._apply_order_update(OrderUpdate(sl_oid, "C3", OrderStatus.COMPLETE, 20, 2_000, t1 + 200))
    assert r5._state.ce_leg.status is LegStatus.CLOSED
    assert r5._state.pe_leg is not None and r5._state.pe_leg.status is LegStatus.CLOSED

    # HIGH-4: corrupt sidecar passes allow_repairs=False (zero repair orders emitted!)
    c_store = JsonStateStore(tmp_path / "high4" / "s.json")
    exp = date(2026, 12, 31)
    ce_c = master5._contracts_by_expiry[exp][(8_410_000, OptionType.CE)]
    c_store._roll_pair_path().parent.mkdir(parents=True, exist_ok=True)
    c_store._roll_pair_path().write_text("{bad", encoding="utf-8")
    c_store.save(
        replace(
            r5._state,
            phase=StranglePhase.ENTERING,
            ce_leg=LegPosition(ce_c, 20, status=LegStatus.ENTRY_PENDING, entry_order_id="H4"),
            pe_leg=None,
        )
    )
    repair_calls: list[OrderIntent] = []

    class _RepairSpyBroker(PaperBroker):
        def fetch_order_book(self):
            return [
                {
                    "orderid": "H4",
                    "symboltoken": "C3",
                    "status": "complete",
                    "filledshares": "20",
                    "averageprice": "40.00",
                    "exchange": "BFO",
                    "producttype": "INTRADAY",
                },
            ]

        def fetch_trade_book(self):
            return []

        def fetch_positions(self):
            return []

        def submit_intent(self, intent: OrderIntent, ts_ns: int):
            repair_calls.append(intent)
            return super().submit_intent(intent, ts_ns)

    h4_runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), r5._cfg, r5._costs, r5._risk_cfg),
        master5,
        _RepairSpyBroker(r5._costs),
        c_store,
    )
    assert repair_calls == []
    assert h4_runner.state.phase is StranglePhase.HALTED
    assert h4_runner.state.halt_reason == "ROLL_PAIR_RESTORE_FAILED"

    # MED-5: _entry_allowed rejects exact entry_end_sec for target_premium_roll
    assert not r5._entry_allowed(
        Tick("99919000", 8_250_000, 8_250_000, 8_250_000, t1, r5._cfg.entry_end_sec)
    )
