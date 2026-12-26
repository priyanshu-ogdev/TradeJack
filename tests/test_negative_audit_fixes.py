from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader import cli
from algotrader.broker import PaperBroker, SmartAPIBroker, SmartAPIDeps, _SecretRedactingFilter
from algotrader.broker_errors import (
    BrokerAmbiguousOrderError,
    BrokerRejectedError,
    BrokerStaticIpError,
    BrokerTransientError,
    classify_broker_exception,
)
from algotrader.config import BrokerConfig, CostConfig, RiskConfig, StrategyConfig
from algotrader.costs import compute_order_charges_paise
from algotrader.ledger import TradeLedger, _sanitize_csv_value
from algotrader.models import (
    IntentType,
    LegPosition,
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
from algotrader.move_gate import (
    Bar5m,
    _clamped_exp,
    _recent_day_history,
    _solve_linear,
    fit_ridge,
    load_5m_bars_csv,
    prepare_live_move_gate,
    score_live_day,
    score_prepared_gate,
)
from algotrader.paper_sim import DepthLevel, PaperSimConfig, walk_order_book
from algotrader.reconcile import reconcile_full_broker_snapshot
from algotrader.risk_guard import TokenBucketRateLimiter
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.runtime import build_order_tag
from algotrader.sizing import allocate_strangle_lots, slice_intent
from algotrader.state_store import JsonStateStore, reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine

_IST = timezone(timedelta(hours=5, minutes=30))


def _make_day_bars(d: date, base: float, move: float, *, count: int = 75) -> list[Bar5m]:
    bars: list[Bar5m] = []
    start = datetime(d.year, d.month, d.day, 9, 15, tzinfo=_IST)
    for i in range(count):
        ts = start + timedelta(minutes=5 * i)
        o = base + (move * i / max(1, count))
        c = o + (move / max(1, count))
        hi = max(o, c) + (15.0 if i == 0 else 8.0)
        lo = min(o, c) - (15.0 if i == 0 else 8.0)
        bars.append(Bar5m(ts_ist=ts, open=o, high=hi, low=lo, close=c))
    return bars


def test_broker_error_classification_and_static_ip_precedence() -> None:
    decode_err = json.JSONDecodeError("bad json", "{", 1)
    assert isinstance(
        classify_broker_exception(decode_err, "orderBook", is_write=False), BrokerTransientError
    )
    assert isinstance(
        classify_broker_exception(decode_err, "placeOrder", is_write=True),
        BrokerAmbiguousOrderError,
    )
    assert isinstance(
        classify_broker_exception(RuntimeError("boom"), "placeOrder", is_write=True),
        BrokerAmbiguousOrderError,
    )

    cfg = BrokerConfig(api_key="k", client_code="c", pin="1", totp_secret="s")
    risk = RiskConfig(expected_static_ipv4="203.0.113.10", require_static_ip_for_live=True)
    broker = SmartAPIBroker(
        cfg,
        risk,
        TokenBucketRateLimiter(8),
        deps=SmartAPIDeps(ip_fetcher=lambda: "198.51.100.99"),
    )
    with pytest.raises(BrokerStaticIpError):
        broker.connect()


def test_secret_redactor_scrubs_stack_info() -> None:
    rec = logging.LogRecord(
        "test",
        logging.ERROR,
        "",
        1,
        "msg",
        (),
        None,
        sinfo="x-api-key: SECRET_STACK_KEY x-feed-token=FT_STACK_99",
    )
    assert _SecretRedactingFilter().filter(rec)
    assert rec.stack_info is not None
    assert "SECRET_STACK_KEY" not in rec.stack_info
    assert "FT_STACK_99" not in rec.stack_info


def test_paper_broker_vwap_triggered_latch_and_crossed_sl_rejection() -> None:
    ce, _ = make_test_contracts()
    with pytest.raises(ValueError, match="limit_paise"):
        walk_order_book((DepthLevel(100, 20),), 20, Side.BUY, limit_paise=-1)
    with pytest.raises(ValueError, match="tick_size_paise"):
        walk_order_book((DepthLevel(100, 20),), 20, Side.BUY, tick_size_paise=0)
    # Zero-adj sweep falls back to 1 tick when residual_sweep_bps > 0
    qty, vwap = walk_order_book(
        (DepthLevel(100, 20),), 40, Side.BUY, limit_paise=0, residual_sweep_bps=1, tick_size_paise=5
    )
    assert qty == 40 and vwap == 103  # ceil((20*100 + 20*105) / 40) = ceil(102.5) = 103

    sim = PaperSimConfig.realistic_live(latency_ms=0, cancel_latency_ms=0)
    pb = PaperBroker(CostConfig(), sim_config=sim)
    pb.on_tick(Tick(ce.token, 5_000, 4_990, 5_010, 1_000, 34_000))

    # Crossed SELL SL-L (trigger >= LTP) must be rejected when validate_bfo_rules=True
    with pytest.raises(BrokerRejectedError):
        pb.submit_intent(
            OrderIntent(
                IntentType.PLACE_SL,
                OptionType.CE,
                ce,
                Side.SELL,
                OrderVariety.STOPLOSS,
                OrderType.STOPLOSS_LIMIT,
                40,
                price_paise=4_800,
                trigger_paise=5_000,
            ),
            ts_ns=2_000,
        )

    pb.submit_intent(
        OrderIntent(
            IntentType.PLACE_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            40,
            price_paise=4_000,
            trigger_paise=4_500,
        ),
        ts_ns=3_000,
    )
    sl_id = pb.last_order_id
    assert sl_id is not None

    # Gap below limit triggers stop -> emits OPEN 0-fill & latches, rejecting trigger modify
    gap_u = pb.on_tick(Tick(ce.token, 3_900, 3_890, 3_910, 4_000, 34_001))
    assert len(gap_u) == 1 and gap_u[0].status is OrderStatus.OPEN and gap_u[0].filled_qty == 0
    with pytest.raises(BrokerRejectedError, match="already-triggered"):
        pb.submit_intent(
            OrderIntent(
                IntentType.MODIFY_SL,
                OptionType.CE,
                ce,
                Side.SELL,
                OrderVariety.STOPLOSS,
                OrderType.STOPLOSS_LIMIT,
                40,
                price_paise=4_200,
                trigger_paise=4_800,
                order_id=sl_id,
            ),
            ts_ns=5_000,
        )

    # Multi-tranche fills emit cumulative VWAP (not slice price!)
    pb.update_depth(ce.token, (DepthLevel(4_100, 20),), ())
    u1 = pb.on_tick(Tick(ce.token, 4_100, 4_100, 4_120, 6_000, 34_002))
    assert len(u1) == 1 and u1[0].filled_qty == 20 and u1[0].avg_price_paise == 4_100
    pb.update_depth(ce.token, (DepthLevel(4_300, 20),), ())
    u2 = pb.on_tick(Tick(ce.token, 4_300, 4_300, 4_320, 7_000, 34_003))
    assert len(u2) == 1 and u2[0].filled_qty == 40 and u2[0].avg_price_paise == 4_200


def test_partial_exit_single_brokerage_zero_avg_px_guard_and_cost_for_date() -> None:
    custom = CostConfig(brokerage_per_order_paise=1500, exchange_txn_ppm=325)
    assert custom.for_date(date(2027, 1, 5)).brokerage_per_order_paise == 1500
    assert custom.for_date(date(2027, 1, 5)).exchange_txn_ppm == 355

    ce, pe = make_test_contracts()
    costs = CostConfig()
    engine = StrangleEngine(StrategyConfig(), costs)
    state = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce,
            qty=40,
            status=LegStatus.OPEN,
            entry_price_paise=5_000,
            entry_order_id="E1",
            sl_order_id="SL1",
            entry_filled_qty=40,
            entry_filled_value_paise=200_000,
            buy_order_count=1,
        ),
        pe_leg=LegPosition(
            contract=pe,
            qty=40,
            status=LegStatus.OPEN,
            entry_price_paise=5_000,
            entry_order_id="E2",
            sl_order_id="SL2",
            entry_filled_qty=40,
            entry_filled_value_paise=200_000,
            buy_order_count=1,
        ),
    )

    # First partial exit of 20 @ 40.00, then final 20 @ 38.00 (cumulative avg 39.00)
    s1, _ = engine.on_order_update(
        state, OrderUpdate("SL1", ce.token, OrderStatus.OPEN, 20, 4_000, 1_000)
    )
    # Zero average price COMPLETE must be ignored (no fake -100% loss)
    s_ignored, _ = engine.on_order_update(
        s1, OrderUpdate("SL1", ce.token, OrderStatus.COMPLETE, 40, 0, 1_500)
    )
    assert s_ignored.ce_leg is not None and s_ignored.ce_leg.status is LegStatus.OPEN
    s2, _ = engine.on_order_update(
        s1, OrderUpdate("SL1", ce.token, OrderStatus.COMPLETE, 40, 3_900, 2_000)
    )
    assert s2.ce_leg is not None and s2.ce_leg.status is LegStatus.CLOSED
    expected_chg = compute_order_charges_paise(
        Side.SELL, 40 * 3_900, costs, include_flat_brokerage=True
    )
    assert abs(s2.charges_paise - expected_chg) <= 2  # single flat brokerage, zero double charge
    assert s2.ce_leg.sell_order_count == 1
    assert s2.realized_pnl_paise == 40 * (3_900 - 5_000)


def test_reconcile_lag_unknown_close_and_partial_no_false_double_fill(tmp_path: Path) -> None:
    ce, pe = make_test_contracts()
    active = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce,
            qty=40,
            status=LegStatus.OPEN,
            entry_price_paise=5_000,
            entry_order_id="E1",
            sl_order_id="SL1",
            sl_filled_qty=20,
            sl_filled_value_paise=90_000,
            closed_exit_qty=20,
            closed_exit_value_paise=90_000,
        ),
        pe_leg=LegPosition(
            contract=pe,
            qty=40,
            status=LegStatus.OPEN,
            entry_price_paise=5_000,
            entry_order_id="E2",
            sl_order_id="SL2",
        ),
    )

    # Partial exit already booked (20 of original 60): cumulative 20 SL + 40 exit = NO double fill
    active_ex = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce,
            qty=40,
            status=LegStatus.EXIT_PENDING,
            entry_price_paise=5_000,
            entry_order_id="E1",
            sl_order_id="SL1",
            exit_order_id="EX1",
            sl_filled_qty=20,
            sl_filled_value_paise=90_000,
            closed_exit_qty=20,
            closed_exit_value_paise=90_000,
        ),
        pe_leg=active.pe_leg,
    )
    rec, repair = reconcile_with_broker_snapshot(
        active_ex,
        [
            {
                "orderid": "SL1",
                "status": "cancelled",
                "filledshares": "20",
                "averageprice": "45.00",
            },
            {"orderid": "EX1", "status": "open", "filledshares": "0", "averageprice": "0"},
        ],
    )
    assert rec.phase is not StranglePhase.HALTED
    assert not repair

    # Missing position row must NOT cancel live SL
    rec_lag, lag_repairs = reconcile_full_broker_snapshot(active, [], [], [])
    assert rec_lag.phase is not StranglePhase.HALTED
    assert not lag_repairs

    # Explicit netqty == 0 with NO corroborating sell fill halts EXTERNAL_CLOSE_PRICE_UNKNOWN
    rec_unk, _ = reconcile_full_broker_snapshot(
        active,
        [],
        [],
        [
            {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": ce.token, "netqty": "0"},
            {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": pe.token, "netqty": "40"},
        ],
    )
    assert rec_unk.phase is StranglePhase.HALTED
    assert rec_unk.halt_reason == "EXTERNAL_CLOSE_PRICE_UNKNOWN"

    # Schema version > 1 rejected cleanly
    bad_store = tmp_path / "future.json"
    bad_store.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        JsonStateStore(bad_store).load()


def test_sizing_log_n_speed_and_order_tag_forwarding() -> None:
    ce, pe = make_test_contracts()
    t0 = time.perf_counter()
    alloc = allocate_strangle_lots(
        10_000_000_000,  # Rs 10 crore
        ce,
        pe,
        5,  # Rs 0.05 tick option price
        5,
        CostConfig(),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0
    assert alloc.can_enter and alloc.ce_lots > 1000

    intent = OrderIntent(
        IntentType.PLACE_ENTRY,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.LIMIT,
        2500,
        price_paise=5_000,
        order_tag=build_order_tag("2026-12-28", OptionType.CE, OrderSlot.ENTRY, 1, "abcd"),
    )
    slices = slice_intent(intent)
    assert len(slices) == 3
    assert all(
        len(s.order_tag) <= 20 and f"S{i}" in s.order_tag for i, s in enumerate(slices, start=1)
    )


def test_move_gate_hardening_and_prepared_latency(tmp_path: Path) -> None:
    assert _clamped_exp(1000.0) == pytest.approx(_clamped_exp(12.0))
    with pytest.raises(ValueError, match="Singular"):
        _solve_linear([[1.0, 2.0], [2.0, 4.0]], [3.0, 6.0])

    # Fit ridge centering produces exact intercept with large X offset
    b, w = fit_ridge([[1000.0], [1001.0], [1002.0]], [10.0, 12.0, 14.0], l2_reg=1e-6)
    assert w[0] == pytest.approx(2.0, abs=1e-3)
    assert b + w[0] * 1001.0 == pytest.approx(12.0, abs=1e-3)

    # BOM + duplicate timestamp + bad OHLC/inf filtering
    csv_path = tmp_path / "bars.csv"
    csv_path.write_text(
        "\ufefftimestamp,open,high,low,close\n"
        "2026-01-01T09:15:00+05:30,80000,80050,79950,80010\n"
        "2026-01-01T09:15:00+05:30,80000,80050,79950,80020\n"
        "2026-01-01T09:20:00+05:30,inf,80050,79950,80010\n"
        "2026-01-01T09:25:00+05:30,80000,79900,80100,80010\n",
        encoding="utf-8",
    )
    loaded = load_5m_bars_csv(csv_path)
    assert len(loaded) == 1 and loaded[0].close == 80020.0

    # Partial (<10 bar) prior day excluded from _recent_day_history
    bars: list[Bar5m] = []
    cur = date(2025, 1, 1)
    days_added = 0
    while days_added < 280:
        if cur.weekday() < 5:
            bars.extend(
                _make_day_bars(cur, 80_000.0 + days_added, 180.0 if days_added % 2 else 20.0)
            )
            days_added += 1
        cur += timedelta(days=1)
    while cur.weekday() >= 5:
        cur += timedelta(days=1)
    partial_day = cur
    bars.extend(_make_day_bars(partial_day, 81_000.0, 500.0, count=3))
    hist = _recent_day_history(bars, min_bars=10, limit=20)
    assert len(hist) == 20 and hist[-1][0] != 81_000.0

    target_day = partial_day + timedelta(days=1)
    while target_day.weekday() >= 5:
        target_day += timedelta(days=1)
    or5 = _make_day_bars(target_day, 80_500.0, 120.0, count=1)[0]
    prep = prepare_live_move_gate(bars, target_day, threshold_bps=50, cutoff=0.60)
    assert prep is not None
    d_fast = score_prepared_gate(prep, or5)
    d_full = score_live_day(bars, target_day, or5, threshold_bps=50, cutoff=0.60)
    assert d_fast == d_full


def test_runner_tag_persisted_before_dispatch_and_kill_switch_polls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ce, pe = make_test_contracts()
    master = make_test_master()
    store = JsonStateStore(tmp_path / "state.json")
    checked_slots: list[tuple[str, str]] = []
    polled_under_kill: list[list[str]] = []
    kill_path = tmp_path / "KILL_SWITCH"
    clock_ns = [10_000_000_000]
    monkeypatch.setattr("algotrader.runner.time.monotonic_ns", lambda: clock_ns[0])

    class _CheckingBroker(PaperBroker):
        is_connected = True
        hold_cancels = False

        def submit_intent(self, intent: OrderIntent, ts_ns: int = 0) -> list[OrderUpdate]:
            saved = store.load()
            assert saved is not None
            leg = saved.ce_leg if intent.leg_side is OptionType.CE else saved.pe_leg
            assert leg is not None
            if intent.intent_type is IntentType.PLACE_ENTRY:
                assert leg.entry_tag == intent.order_tag and intent.order_tag
                checked_slots.append((intent.leg_side.value, "ENTRY"))
            elif intent.intent_type is IntentType.PLACE_SL:
                assert leg.sl_tag == intent.order_tag and intent.order_tag
                checked_slots.append((intent.leg_side.value, "SL"))
            elif intent.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
                assert leg.exit_tag == intent.order_tag and intent.order_tag
                checked_slots.append((intent.leg_side.value, "EXIT"))
            if self.hold_cancels and intent.intent_type is IntentType.CANCEL_ORDER:
                self._last_order_id = intent.order_id
                return []
            return super().submit_intent(intent, ts_ns)

        def poll_order_updates(self, order_ids):  # type: ignore[no-untyped-def]
            polled_under_kill.append(list(order_ids))
            return []

    broker = _CheckingBroker(CostConfig())
    runner = TradingSessionRunner(
        SessionConfig(
            trade_date=date(2026, 12, 15),
            strategy=StrategyConfig(),
            costs=CostConfig(),
            risk=RiskConfig(kill_switch_file=str(kill_path)),
            enforce_market_hours=False,
            order_poll_interval_sec=1.0,
        ),
        master,
        broker,
        store,
    )
    runner.process_tick(Tick(ce.token, 5_000, 4_990, 5_010, clock_ns[0], 33_660))
    runner.process_tick(Tick(pe.token, 5_000, 4_990, 5_010, clock_ns[0], 33_660))
    runner.process_tick(Tick("99919000", 8_000_000, 0, 0, clock_ns[0], 33_660))
    assert ("CE", "ENTRY") in checked_slots and ("PE", "ENTRY") in checked_slots
    assert ("CE", "SL") in checked_slots and ("PE", "SL") in checked_slots

    # Hold cancels so KILL_SWITCH organically leaves pending_cancel_order_id in flight.
    broker.hold_cancels = True
    kill_path.write_text("halt", encoding="utf-8")
    polled_under_kill.clear()
    clock_ns[0] = 12_000_000_000
    runner.drain_queue(now_ist_sec=33_700)
    assert runner.state.phase is StranglePhase.HALTED
    assert runner.state.ce_leg is not None and runner.state.ce_leg.pending_cancel_order_id
    sl_id = runner.state.ce_leg.pending_cancel_order_id
    clock_ns[0] = 14_000_000_000
    runner.drain_queue(now_ist_sec=33_702)
    assert any(sl_id in ids for ids in polled_under_kill)


def test_ledger_csv_sanitization_and_cli_validation(tmp_path: Path) -> None:
    assert _sanitize_csv_value("  =1+1") == "'  =1+1"
    assert _sanitize_csv_value("\t+cmd") == "'\t+cmd"

    ledger_path = tmp_path / "ledger.jsonl"
    ledger_path.write_text("{bad json line\n", encoding="utf-8")
    assert TradeLedger(ledger_path).count_corrupt_lines() == 1
    assert cli.main(["tax-report", "--ledger", str(ledger_path), "--fy", "FY2026-27"]) == 2
    assert cli.main(["tax-report", "--ledger", str(ledger_path), "--fy", "2026"]) == 1
    assert (
        cli.main(
            [
                "sweep",
                "--csv",
                "x.csv",
                "--scrip-master",
                "y.json",
                "--stagnation-secs",
                "-10",
            ]
        )
        == 1
    )
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["move-gate", "--include-friday", "--skip-friday"])
