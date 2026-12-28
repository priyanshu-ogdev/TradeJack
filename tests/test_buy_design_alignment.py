from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from algotrader.broker import PaperBroker, dispatch_intents_safe
from algotrader.broker_errors import (
    BrokerAmbiguousOrderError,
    BrokerRejectedError,
    BrokerTransientError,
)
from algotrader.cli import main as cli_main
from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.dynamic_entry import DynamicEntryConfig
from algotrader.dynamic_pair import DynamicPairConfig, DynamicPairCoordinator, PairStatus
from algotrader.models import (
    DepthLevel,
    ExitReason,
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
from algotrader.premium_roll import TargetPremiumRollConfig
from algotrader.premium_roll_pair import (
    PremiumRollPairCoordinator,
    RollCancelIntent,
    RollPairStatus,
    RollWatchStatus,
)
from algotrader.risk_guard import RateLimitExceeded, TokenBucketRateLimiter
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.runtime import (
    LegCooldownGate,
    LiveTelemetry,
    OrderPriority,
    PendingIntentQueue,
)
from algotrader.scrip_master import SensexScripMaster
from algotrader.state_store import JsonStateStore
from algotrader.strategy import StrangleEngine


def _make_chain_master() -> SensexScripMaster:
    rows: list[dict[str, object]] = []
    for i, strike in enumerate(range(79_000, 81_200, 100), start=1):
        rows.append(
            {
                "token": f"P{i}",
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
    for i, strike in enumerate(range(80_000, 82_200, 100), start=1):
        rows.append(
            {
                "token": f"C{i}",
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
    return SensexScripMaster.from_records(rows)


def _sample_intent(
    master: SensexScripMaster,
    side: OptionType,
    intent_type: IntentType,
    *,
    oid: str | None = None,
) -> OrderIntent:
    exp = date(2026, 12, 31)
    strike = 8_050_000 if side is OptionType.CE else 7_950_000
    c = master._contracts_by_expiry[exp][(strike, side)]
    return OrderIntent(
        intent_type=intent_type,
        leg_side=side,
        contract=c,
        transaction_type=Side.BUY if intent_type is IntentType.PLACE_ENTRY else Side.SELL,
        variety=OrderVariety.NORMAL,
        order_type=OrderType.LIMIT,
        qty=20,
        price_paise=4_000,
        order_id=oid,
    )


def test_ops_priority_headroom_and_pending_queue_ordering() -> None:
    now = [1_000_000_000]
    lim = TokenBucketRateLimiter(max_ops=8, clock_ns=lambda: now[0])
    for _ in range(5):
        lim.acquire_with_priority(int(OrderPriority.ENTRY_PLACE_OR_MOD), max_wait_sec=0.0)
    # Headroom=3 reserves slots 6..8 for emergency writes!
    with pytest.raises(RateLimitExceeded):
        lim.acquire_with_priority(int(OrderPriority.ENTRY_PLACE_OR_MOD), max_wait_sec=0.0)
    assert lim.free_slots(reserve_headroom=3) == 0
    lim.acquire_with_priority(int(OrderPriority.CANCEL_PROTECT), max_wait_sec=0.0)
    lim.acquire_with_priority(int(OrderPriority.PROTECT_SL), max_wait_sec=0.0)
    lim.acquire_with_priority(int(OrderPriority.EMERGENCY_EXIT), max_wait_sec=0.0)
    used, max_ops, _waits, rejects = lim.snapshot()
    assert (used, max_ops, rejects) == (8, 8, 1)

    master = _make_chain_master()
    q = PendingIntentQueue()
    t0 = 1_000_000_000
    q.enqueue(_sample_intent(master, OptionType.CE, IntentType.PLACE_ENTRY), t0)
    q.enqueue(_sample_intent(master, OptionType.CE, IntentType.PLACE_SL), t0)
    q.enqueue(_sample_intent(master, OptionType.PE, IntentType.CANCEL_ORDER, oid="C1"), t0)
    q.enqueue(_sample_intent(master, OptionType.CE, IntentType.EXIT_MARKET), t0)
    # Upgrading EXIT_MARKET -> EMERGENCY_UNWIND schedules immediately at t0 + 0s!
    q.enqueue(_sample_intent(master, OptionType.CE, IntentType.EMERGENCY_UNWIND), t0)
    due = q.pop_due(t0 + 2_000_000_000)
    assert [d.intent.intent_type for d in due] == [
        IntentType.EMERGENCY_UNWIND,
        IntentType.CANCEL_ORDER,
        IntentType.PLACE_SL,
        IntentType.PLACE_ENTRY,
    ]
    orig_ts = due[0].next_retry_ns
    orig_attempt = due[0].attempt
    q.requeue_immediately(due[:1])
    repop = q.pop_due(t0 + 2_000_000_000)
    assert repop[0].next_retry_ns == orig_ts and repop[0].attempt == orig_attempt


def test_live_telemetry_and_leg_cooldown_gate() -> None:
    tel = LiveTelemetry()
    t0 = 5_000_000_000
    tel.record_tick(is_rest=False, now_ns=t0)
    tel.record_tick(is_rest=False, now_ns=t0 + 100_000_000)
    tel.record_tick(is_rest=True, now_ns=t0 + 200_000_000)
    tel.record_write(t0 + 200_000_000)
    tel.record_read(t0 + 200_000_000)
    snap = tel.snapshot(
        t0 + 300_000_000,
        {"99919000": Tick("99919000", 8_000_000, 0, 0, t0 + 100_000_000, 36_000)},
        "99919000",
        [],
        (1, 8, 0, 0),
        (250, 0),
        2,
        queue_depth=3,
    )
    assert snap.ws_tps_1s == pytest.approx(2.0)
    assert snap.order_writes_1s == 1 and snap.order_reads_1s == 1
    assert snap.spot_age_ms == pytest.approx(200.0)
    assert snap.queue_depth == 3

    cd = LegCooldownGate()
    cd.mark_acted(OptionType.CE, t0)
    assert not cd.can_act(
        OptionType.CE, OrderPriority.ENTRY_PLACE_OR_MOD, t0 + 100_000_000, 500_000_000
    )
    assert cd.can_act(OptionType.CE, OrderPriority.PROTECT_SL, t0 + 100_000_000, 500_000_000)
    assert cd.can_act(
        OptionType.PE, OrderPriority.ENTRY_PLACE_OR_MOD, t0 + 100_000_000, 500_000_000
    )


def test_paper_broker_depth_no_replenish_and_limit_modify() -> None:
    master = _make_chain_master()
    ce = master._contracts_by_expiry[date(2026, 12, 31)][(8_050_000, OptionType.CE)]
    costs = CostConfig()
    pb = PaperBroker(costs, sim_config=PaperSimConfig.realistic_live(latency_ms=0))
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), StrategyConfig(), costs, RiskConfig()),
        master,
        pb,
    )
    asks = (DepthLevel(5_000, 20),)
    t1 = Tick(ce.token, 4_950, 4_900, 5_000, 1_000, 36_000, asks=asks)
    runner._feed_broker_option_tick(t1)
    intent = OrderIntent(
        IntentType.PLACE_ENTRY,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.LIMIT,
        40,
        price_paise=4_900,
    )
    assert pb.submit_intent(intent, 1_000) == []
    oid = pb.last_order_id
    assert oid
    mod = replace(intent, intent_type=IntentType.MODIFY_ENTRY, order_id=oid, price_paise=5_100)
    pb.submit_intent(mod, 2_000)
    upds = pb.on_tick(Tick(ce.token, 5_000, 4_900, 5_000, 3_000, 36_000, asks=asks))
    assert len(upds) == 1 and upds[0].filled_qty == 20
    # Re-broadcasting the identical WS depth snapshot must NOT replenish consumed ask qty!
    runner._feed_broker_option_tick(Tick(ce.token, 5_000, 4_900, 5_000, 4_000, 36_000, asks=asks))
    assert pb.on_tick(Tick(ce.token, 5_000, 4_900, 5_000, 5_000, 36_000, asks=asks)) == []


def test_symmetric_strike_tiebreak_and_lot_flip_cli(capsys: pytest.CaptureFixture[str]) -> None:
    master = _make_chain_master()
    ce, pe = master.select_strangle_contracts(date(2026, 12, 31), 8_005_000, "points", 500)
    # Spot 80050 +/- 500 -> targets 80550 & 79550 -> symmetric outward 80600 (550) & 79500 (550)!
    assert ce.strike_paise - 8_005_000 == 8_005_000 - pe.strike_paise == 55_000

    assert (
        cli_main(
            [
                "plan-allocation",
                "--capital-inr",
                "10000",
                "--ce-price",
                "40",
                "--pe-price",
                "40",
                "--trade-date",
                "2026-12-28",
                "--expiry-date",
                "2027-01-07",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "ce_qty=100" in out or "ce_qty=125" in out
    assert int(out.split("ce_qty=")[1].split()[0]) % 25 == 0


def test_dynamic_pair_c1_h1_h4_h5_h6_h7_h8_and_immediate_h2_h9(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    master = _make_chain_master()
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_050_000, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(7_950_000, OptionType.PE)]
    costs = CostConfig.for_trade_date(date(2026, 12, 28))

    # H8: dynamic pair partial fill latches ONE_FILLED_WAITING & first_fill_ist_sec
    d_cfg = DynamicPairConfig(
        entry=DynamicEntryConfig(modify_cooldown_ns=0, entry_end_sec=41_400),
        require_bid_ask_quotes=True,
    )
    d_coord = DynamicPairCoordinator(d_cfg)
    pair = d_coord.start_pair(ce, pe, 40, 40, trade_date="2026-12-28")
    pair = d_coord.attach_order_id(pair, OptionType.CE, "D_CE")
    pair = d_coord.attach_order_id(pair, OptionType.PE, "D_PE")
    pair_pf, _, _ = d_coord.on_order_update(
        pair, OrderUpdate("D_CE", ce.token, OrderStatus.OPEN, 20, 4_000, 100), 40_000, 100
    )
    assert pair_pf.status is PairStatus.ONE_FILLED_WAITING
    assert pair_pf.first_fill_ist_sec == 40_000

    # H7: unplaced WATCHING leg is protected from false ENTRY_ORDER_ID_MISSING
    pair_watch = d_coord.start_pair(ce, pe, 20, 20, trade_date="2026-12-28")
    assert d_coord.skip_orphan_sides(pair_watch) == frozenset({OptionType.CE, OptionType.PE})

    # H5: corrupt *_pair.json halts fail-closed on restart with ENTRY_PENDING
    p_store = JsonStateStore(tmp_path / "dyn_corrupt" / "s.json")
    p_store._pair_path().parent.mkdir(parents=True, exist_ok=True)
    p_store._pair_path().write_text("{corrupt", encoding="utf-8")
    s_cfg = StrategyConfig(entry_mode="dynamic_buy_stop", dynamic_pair=d_cfg)
    p_store.save(
        replace(
            StrangleEngine(s_cfg, costs).initial_state("2026-12-28"),
            phase=StranglePhase.ENTERING,
            ce_leg=LegPosition(ce, 20, status=LegStatus.ENTRY_PENDING, entry_order_id="DX"),
        )
    )
    dr = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        PaperBroker(costs),
        p_store,
    )
    assert dr.state.phase is StranglePhase.HALTED and dr.state.halt_reason == "PAIR_RESTORE_FAILED"

    # C1 + H6: missing order_id marks ambiguous_place; BrokerRejectedError aborts sibling
    pb = PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0))
    dr2 = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        pb,
        JsonStateStore(tmp_path / "dyn_c1" / "s.json"),
    )
    t1 = 1_000_000_000
    ist = parse_ist_time_sec("09:22:00")
    dr2._pair_state = d_coord.start_pair(ce, pe, 20, 20, trade_date="2026-12-28")
    dr2._state = replace(
        dr2._state,
        phase=StranglePhase.ENTERING,
        ce_leg=LegPosition(ce, 20, status=LegStatus.ENTRY_PENDING),
        pe_leg=LegPosition(pe, 20, status=LegStatus.ENTRY_PENDING),
        trades_today=1,
    )
    monkeypatch.setattr(pb, "submit_intent", lambda intent, ts: [])
    monkeypatch.setattr(pb, "_last_order_id", None)
    dr2._dispatch_pair_intents(
        (_sample_intent(master, OptionType.CE, IntentType.PLACE_ENTRY),),
        t1,
        prev_pair=dr2._pair_state,
    )
    assert dr2._reconcile_needed is True
    assert dr2._pair_state is not None and dr2._pair_state.ce_watch.ambiguous_place is True

    # H9(b): dispatch_intents_safe stops before submitting PE after ambiguous CE PLACE_ENTRY
    seen: list[OptionType] = []

    class _AmbBroker(PaperBroker):
        def submit_intent(self, intent: OrderIntent, ts_ns: int):
            seen.append(intent.leg_side)
            if intent.leg_side is OptionType.CE:
                raise BrokerAmbiguousOrderError("timeout")
            return []

    imm_cfg = StrategyConfig(entry_mode="immediate")
    eng = StrangleEngine(imm_cfg, costs)
    st = replace(
        eng.initial_state("2026-12-28"),
        phase=StranglePhase.ENTERING,
        ce_leg=LegPosition(ce, 20, status=LegStatus.ENTRY_PENDING),
        pe_leg=LegPosition(pe, 20, status=LegStatus.ENTRY_PENDING),
    )
    dispatch_intents_safe(
        eng,
        _AmbBroker(costs),
        st,
        (
            _sample_intent(master, OptionType.CE, IntentType.PLACE_ENTRY),
            _sample_intent(master, OptionType.PE, IntentType.PLACE_ENTRY),
        ),
        ts_ns=t1,
    )
    assert seen == [OptionType.CE]

    # H2: immediate mode cancels resting PE when filled CE stops out via SL
    st_open = replace(
        st,
        ce_leg=LegPosition(
            ce, 20, status=LegStatus.OPEN, entry_price_paise=4_000, sl_order_id="S1"
        ),
        pe_leg=LegPosition(pe, 20, status=LegStatus.ENTRY_PENDING, entry_order_id="PE_E1"),
    )
    nxt, followups = eng.on_order_update(
        st_open, OrderUpdate("S1", ce.token, OrderStatus.COMPLETE, 20, 2_000, t1 + 10)
    )
    assert nxt.ce_leg is not None and nxt.ce_leg.status is LegStatus.CLOSED
    assert nxt.pe_leg is not None and nxt.pe_leg.exit_reason is ExitReason.ORPHAN_UNWIND
    assert len(followups) == 1 and followups[0].intent_type is IntentType.CANCEL_ORDER
    assert followups[0].order_id == "PE_E1"

    # Roll: attach_order_id preserves CANCEL_PENDING; transient initial error rolls back.
    r_cfg = TargetPremiumRollConfig(modify_cooldown_ns=0)
    r_coord = PremiumRollPairCoordinator(r_cfg)
    r_pair = r_coord.start_pair(
        "2026-12-28", ce, pe, 20, 20, 4_000, 4_000, 5_000, 5_000, now_ist_sec=ist, now_ns=t1
    )
    cp_pair = replace(
        r_pair,
        ce_watch=replace(
            r_pair.ce_watch,
            status=RollWatchStatus.CANCEL_PENDING,
            cancel_intent=RollCancelIntent.ABORT_CANCEL,
            cancel_reason="KILL_SWITCH",
            cancel_is_expiry=True,
        ),
    )
    attached = r_coord.attach_order_id(
        cp_pair, OptionType.CE, "LATE_OID", now_ist_sec=ist, now_ns=t1
    )
    assert attached.ce_watch.status is RollWatchStatus.CANCEL_PENDING
    assert attached.ce_watch.cancel_reason == "KILL_SWITCH"
    assert attached.ce_watch.cancel_is_expiry is True
    assert attached.ce_watch.active_order_id == "LATE_OID"

    # Transient initial PLACE_ENTRY error does NOT abort sibling leg!
    r_runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(entry_mode="target_premium_roll", premium_roll=r_cfg),
            costs,
            RiskConfig(),
        ),
        master,
        PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0)),
        JsonStateStore(tmp_path / "roll_tr" / "s.json"),
    )
    r_runner._roll_state = r_pair
    r_runner._state = replace(
        r_runner._state,
        phase=StranglePhase.ENTERING,
        ce_leg=LegPosition(ce, 20, status=LegStatus.ENTRY_PENDING),
        pe_leg=LegPosition(pe, 20, status=LegStatus.ENTRY_PENDING),
        trades_today=1,
    )
    r_runner._handle_roll_place_error(
        _sample_intent(master, OptionType.CE, IntentType.PLACE_ENTRY),
        BrokerTransientError("502"),
        t1,
        r_pair.ce_watch,
        r_runner._state,
    )
    assert r_runner._roll_state is not None
    assert r_runner._roll_state.status is RollPairStatus.WATCHING
    assert r_runner._roll_state.ce_watch.status is RollWatchStatus.WATCHING

    # Non-retryable reject DOES abort pair cleanly
    r_runner._handle_roll_place_error(
        _sample_intent(master, OptionType.CE, IntentType.PLACE_ENTRY),
        BrokerRejectedError("bad"),
        t1,
        r_pair.ce_watch,
        r_runner._state,
    )
    assert r_runner._state.phase is StranglePhase.CLOSED


def test_signoff_fixes_squareoff_phase_retired_cancel_and_watching_retry(tmp_path: Path) -> None:
    master = _make_chain_master()
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_050_000, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(7_950_000, OptionType.PE)]
    costs = CostConfig.for_trade_date(date(2026, 12, 28))
    r_cfg = TargetPremiumRollConfig(modify_cooldown_ns=0)
    s_cfg = StrategyConfig(entry_mode="target_premium_roll", premium_roll=r_cfg)
    pb = PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0))
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        pb,
        JsonStateStore(tmp_path / "signoff.json"),
    )
    ist = parse_ist_time_sec("09:22:00")
    t1 = 1_000_000_000
    assert runner._roll_coord is not None
    pair = runner._roll_coord.start_pair(
        "2026-12-28", ce, pe, 20, 20, 4_000, 4_000, 5_000, 5_000, now_ist_sec=ist, now_ns=t1
    )
    pair = replace(
        pair,
        ce_watch=replace(
            pair.ce_watch, retired_order_ids=("OLD_CE",), needs_retry=True, last_action_ts_ns=t1
        ),
    )
    runner._roll_state = pair
    runner._state = replace(
        runner._state,
        phase=StranglePhase.ENTERING,
        ce_leg=LegPosition(ce, 20, status=LegStatus.ENTRY_PENDING),
        pe_leg=LegPosition(pe, 20, status=LegStatus.ENTRY_PENDING),
        trades_today=1,
    )
    # 1. Retired cancel retry returns True without calling broker or overwriting pending_cancel.
    assert runner._try_retry_roll_cancel(
        _sample_intent(master, OptionType.CE, IntentType.CANCEL_ORDER, oid="OLD_CE"), 1, t1 + 100
    )
    assert pb.stats.orders_submitted == 0

    # 2. plan_rolling_places retries WATCHING leg rolled back by transient error (last_action>=0).
    runner._last_ist_sec = ist
    runner._quotes["99919000"] = Tick("99919000", 8_000_000, 8_000_000, 8_000_000, t1 + 100, ist)
    ce_rest_q = Tick(ce.token, 5_100, 5_080, 5_120, t1 + 100, ist)
    runner._quotes[ce.token] = ce_rest_q
    pb.on_tick(ce_rest_q)
    runner._maybe_plan_rolling_places(t1 + 100)
    assert runner._roll_state is not None
    assert runner._roll_state.ce_watch.status is RollWatchStatus.ORDER_RESTING
    assert pb.stats.orders_submitted == 1

    # 3. Non-KILL_SWITCH TIME_SQUAREOFF preserves ENTERING/EXITING (never corrupts to IDLE!).
    runner._squareoff_preserving_roll_entries(ExitReason.TIME_SQUAREOFF, t1 + 200)
    assert runner._state.phase is not StranglePhase.IDLE
