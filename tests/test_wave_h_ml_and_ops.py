from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader import cli
from algotrader.backtest import Backtester, HistoricalTickRow
from algotrader.broker import PaperBroker
from algotrader.broker_errors import (
    BrokerAmbiguousOrderError,
    BrokerRejectedError,
    BrokerStaticIpError,
    BrokerTransientError,
    classify_broker_exception,
    classify_smartapi_response,
)
from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.ledger import TradeLedger
from algotrader.models import (
    IntentType,
    LegPosition,
    LegStatus,
    OptionType,
    OrderIntent,
    OrderType,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.move_gate import (
    Bar5m,
    LiveGateDecision,
    PreparedMoveGate,
    audit_recent_window,
    collect_walk_forward_predictions,
    fit_ridge,
    load_5m_bars_csv,
    prepare_live_move_gate,
    score_prepared_gate,
)
from algotrader.paper_sim import PaperSimConfig
from algotrader.risk_guard import DailyRiskGuard
from algotrader.runner import MoveGateConfig, SessionConfig, TradingSessionRunner
from algotrader.state_store import JsonStateStore

_IST = timezone(timedelta(hours=5, minutes=30))


def test_co_high_1_2_med_5_broker_errors_http_framing_write_and_redaction() -> None:
    # Prices containing 502/503/504/429 must remain terminal BrokerRejectedError!
    assert isinstance(
        classify_smartapi_response({"status": False, "message": "Price 502.50 outside range"}, "p"),
        BrokerRejectedError,
    )
    assert isinstance(
        classify_smartapi_response({"status": False, "message": "Price 429.00 outside range"}, "p"),
        BrokerRejectedError,
    )
    assert isinstance(
        classify_smartapi_response({"status": False, "message": "HTTP 504 Gateway Timeout"}, "p"),
        BrokerTransientError,
    )
    # Write-path gateway timeout / non-mapping MUST escalate to BrokerAmbiguousOrderError.
    assert isinstance(
        classify_smartapi_response(
            {"status": False, "message": "HTTP 504 Gateway Timeout"}, "placeOrder", is_write=True
        ),
        BrokerAmbiguousOrderError,
    )
    assert isinstance(
        classify_smartapi_response("corrupt", "modifyOrder", is_write=True),
        BrokerAmbiguousOrderError,
    )
    # Credential redaction on ValueError & PermissionError, and is_write beats PermissionError.
    ve = classify_broker_exception(ValueError("bad pin=1234"), "ctx")
    assert "1234" not in str(ve) and "[REDACTED]" in str(ve)
    pe = classify_broker_exception(PermissionError("bad api_key=SECRET99"), "ctx")
    assert isinstance(pe, BrokerStaticIpError)
    assert "SECRET99" not in str(pe) and "[REDACTED]" in str(pe)
    pw = classify_broker_exception(PermissionError("write perm"), "placeOrder", is_write=True)
    assert isinstance(pw, BrokerAmbiguousOrderError)


def test_co_high_3_drain_pending_preserves_remaining_items_on_ambiguous() -> None:
    ce, pe = make_test_contracts()

    class _AmbOnceBroker(PaperBroker):
        def submit_intent(self, intent: OrderIntent, ts_ns: int):  # type: ignore[override]
            del intent, ts_ns
            raise BrokerAmbiguousOrderError("timeout")

    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 15), StrategyConfig(), CostConfig(), RiskConfig()),
        make_test_master(),
        _AmbOnceBroker(CostConfig()),
    )
    runner._state = StrangleState(  # noqa: SLF001
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-15",
        ce_leg=LegPosition(ce, 20, LegStatus.OPEN, sl_order_id="SL_C"),
        pe_leg=LegPosition(pe, 20, LegStatus.OPEN, sl_order_id="SL_P"),
        trades_today=1,
    )
    c1 = OrderIntent(
        IntentType.CANCEL_ORDER,
        OptionType.CE,
        ce,
        Side.SELL,
        OrderVariety.STOPLOSS,
        OrderType.STOPLOSS_LIMIT,
        20,
        order_id="SL_C",
    )
    c2 = OrderIntent(
        IntentType.CANCEL_ORDER,
        OptionType.PE,
        pe,
        Side.SELL,
        OrderVariety.STOPLOSS,
        OrderType.STOPLOSS_LIMIT,
        20,
        order_id="SL_P",
    )
    runner._pending.enqueue(c1, 100)  # noqa: SLF001
    runner._pending.enqueue(c2, 100)  # noqa: SLF001
    runner._drain_pending_intents(10_000_000_000)  # noqa: SLF001
    assert runner._reconcile_needed is True  # noqa: SLF001
    assert len(runner._pending) == 1  # noqa: SLF001
    assert runner._pending.has_key(OptionType.PE, IntentType.CANCEL_ORDER, "SL_P")  # noqa: SLF001


def test_ml_high_1_2_3_stale_ws_snapshot_sidecar_validation_and_degraded_or5(
    tmp_path: Path,
) -> None:
    store = JsonStateStore(tmp_path / "state.json")
    # ML-HIGH-3: strict gate sidecar rejects missing keys, bool("false"), and NaN.
    gate_path = tmp_path / "state_gate.json"
    gate_path.write_text('{"trade_date":"2026-12-28"}', encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        store.load_gate_decision(date(2026, 12, 28))

    bad_bool = {
        "schema_version": 1,
        "trade_date": "2026-12-28",
        "threshold_bps": 50,
        "cutoff": 0.6,
        "p_move": 0.7,
        "expected_excursion_bps": 65.0,
        "allow_trade": "false",
        "train_days": 300,
        "reason": "GATE_BELOW_CUTOFF",
    }
    gate_path.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(ValueError, match="allow_trade must be bool"):
        store.load_gate_decision(date(2026, 12, 28))

    # Corrupt sidecar must NOT crash runner init!
    gate_path.write_text("{}", encoding="utf-8")
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("timestamp,open,high,low,close,volume\n", encoding="utf-8")
    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(),
            CostConfig(),
            RiskConfig(),
            move_gate=MoveGateConfig(history_csv=str(csv_path)),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
        store,
    )
    assert runner.gate_decision is None
    assert any("GATE_RESTORE_FAILED" in a for a in runner.health.alerts)

    # ML-HIGH-2: incompatible config (cutoff mismatch or SKIPPED_WEEKDAY) is ignored on restore.
    store.save_gate_decision(
        LiveGateDecision(date(2026, 12, 28), 50, 0.50, 0.55, 60.0, True, 300, "GATE_PASS")
    )
    r_strict = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(),
            CostConfig(),
            RiskConfig(),
            move_gate=MoveGateConfig(history_csv=str(csv_path), cutoff=0.75),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
        store,
    )
    assert r_strict.gate_decision is None

    # Friday skip_weekdays enforced directly in _entry_allowed even if sidecar says GATE_PASS!
    fri = date(2026, 12, 25)
    store.save_gate_decision(LiveGateDecision(fri, 50, 0.60, 0.80, 90.0, True, 300, "GATE_PASS"))
    r_fri = TradingSessionRunner(
        SessionConfig(
            fri,
            StrategyConfig(),
            CostConfig(),
            RiskConfig(),
            move_gate=MoveGateConfig(history_csv=str(csv_path), skip_weekdays=(4,)),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
        store,
    )
    assert r_fri.gate_decision is None
    t_entry = parse_ist_time_sec("09:22:00")
    assert r_fri._entry_allowed(Tick("99919000", 8_000_000, 0, 0, 1_000, t_entry)) is False  # noqa: SLF001

    # ML-HIGH-1: stale prior-day WS snapshot exchange_ts_ms is dropped and does NOT lock OR5.
    yesterday_ms = int(datetime(2026, 12, 24, 15, 29, 59, tzinfo=_IST).timestamp() * 1000)
    r_or5 = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(),
            CostConfig(),
            RiskConfig(),
            move_gate=MoveGateConfig(history_csv=str(csv_path)),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
        JsonStateStore(tmp_path / "or5.json"),
    )
    r_or5.process_tick(
        Tick(
            "99919000",
            8_000_000,
            0,
            0,
            1_000_000_000,
            parse_ist_time_sec("15:29:59"),
            exchange_ts_ms=yesterday_ms,
        )
    )
    assert r_or5.gate_decision is None and r_or5.health.ticks_processed == 0

    # Degraded 1-tick OR5 refuses to score and is NOT persisted to *_gate.json.
    r_deg = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(),
            CostConfig(),
            RiskConfig(),
            move_gate=MoveGateConfig(history_csv=str(csv_path)),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
        JsonStateStore(tmp_path / "deg.json"),
    )
    r_deg._gate_history = [Bar5m(datetime(2026, 12, 24, 9, 15, tzinfo=_IST), 100, 101, 99, 100)]  # noqa: SLF001
    r_deg._prepared_gate = PreparedMoveGate(  # noqa: SLF001
        date(2026, 12, 28),
        50,
        0.6,
        (),
        300,
        (0.0,) * 13,
        (1.0,) * 13,
        0.0,
        (0.0,) * 13,
        0.0,
        (0.0,) * 13,
        (),
    )
    r_deg.process_tick(Tick("99919000", 8_000_000, 0, 0, 1_000, parse_ist_time_sec("09:19:50")))
    r_deg.process_tick(Tick("99919000", 8_001_000, 0, 0, 2_000, parse_ist_time_sec("09:20:01")))
    assert r_deg.gate_decision is not None
    assert r_deg.gate_decision.reason == "DEGRADED_OR5_DATA"
    assert not (tmp_path / "deg_gate.json").exists()


def test_ml_med_10_11_12_and_cli_validation(tmp_path: Path) -> None:
    # Bad CSV missing headers raises ValueError (never KeyError/AttributeError).
    bad_csv = tmp_path / "bad5m.csv"
    bad_csv.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_5m_bars_csv(bad_csv)

    # score_prepared_gate rejects out-of-order OHLC.
    prep = PreparedMoveGate(
        date(2026, 12, 28),
        50,
        0.6,
        (),
        300,
        (0.0,) * 13,
        (1.0,) * 13,
        0.0,
        (0.0,) * 13,
        0.0,
        (0.0,) * 13,
        ((100, 101, 99, 100, 100),) * 20,
    )
    with pytest.raises(ValueError, match="out-of-order OHLC"):
        score_prepared_gate(
            prep, Bar5m(datetime(2026, 12, 28, 9, 15, tzinfo=_IST), 100.0, 99.0, 101.0, 100.0)
        )

    # fit_ridge & walk-forward bounds checks.
    with pytest.raises(ValueError, match="fit_ridge"):
        fit_ridge([[1.0]], [1.0, 2.0])
    with pytest.raises(ValueError, match="purge_days"):
        collect_walk_forward_predictions([], 50, purge_days=-1)
    with pytest.raises(ValueError, match="cutoff"):
        audit_recent_window([], cutoff=1.5, window_start=date(2026, 1, 1))
    with pytest.raises(ValueError, match="threshold_bps"):
        prepare_live_move_gate([], date(2026, 12, 28), threshold_bps=True)  # type: ignore[arg-type]

    # CLI rejects orphan --move-gate-* flags, empty --move-gate-csv, and bad --audit-cutoff.
    assert cli.main(["paper-live", "--move-gate-skip-friday"]) == 1
    assert cli.main(["paper-live", "--move-gate-csv", "   "]) == 1
    assert cli.main(["paper-live", "--capital-inr", "inf"]) == 1
    assert cli.main(["move-gate", "--csv", str(bad_csv), "--audit-cutoff", "1.5"]) == 1


def test_ml_med_6_fetch_history_canonical_tz_and_interval_guard() -> None:
    import scripts.fetch_sensex_history as fsh

    # Aware Z and +05:30 normalize to identical canonical IST string; naive rejected.
    r1 = fsh._validate_candle_row("2026-12-01T09:15:00+05:30", 100, 105, 95, 102, 0)  # noqa: SLF001
    r2 = fsh._validate_candle_row("2026-12-01T03:45:00Z", 100, 105, 95, 102, 0)  # noqa: SLF001
    assert r1 is not None and r2 is not None and r1[0] == r2[0]
    assert fsh._validate_candle_row("2026-12-01T09:15:00", 100, 105, 95, 102, 0) is None  # noqa: SLF001
    assert fsh._validate_candle_row("2026-12-01", 100, 105, 95, 102, 0) is None  # noqa: SLF001
    with pytest.raises(ValueError, match="Unsupported interval"):
        fsh.fetch_sensex_history(
            date(2026, 12, 1), date(2026, 12, 1), Path("x.csv"), interval="BOGUS"
        )


def test_co_med_6_8_low_12_13_backtest_flush_ledger_types_and_kill_tmp(tmp_path: Path) -> None:
    # CO-MED-6: Backtester EOD squareoff flushes resting latency order instead of 0 gross P&L.
    master = make_test_master()
    cfg = StrategyConfig(sl_pct=0.90)
    rows = [
        HistoricalTickRow("2026-12-15", "09:20:00", 8_000_000, 10_000, 10_000),
        HistoricalTickRow("2026-12-15", "10:00:00", 8_050_000, 18_000, 2_000),
        HistoricalTickRow("2026-12-15", "15:09:00", 8_050_000, 18_000, 2_000),
    ]
    sim = PaperSimConfig.realistic_live(latency_ms=300)
    rep = Backtester(cfg, CostConfig(), master, sim_config=sim).run(rows)
    assert rep.total_trades == 1
    assert rep.trades[0].gross_pnl_paise != 0 or rep.trades[0].charges_paise > 0

    # CO-MED-8 & CO-LOW-12: Ledger rejects stringified int field & tax-report skips CSV overwrite.
    lp = tmp_path / "l.jsonl"
    bad_row = {
        "trade_date": "2026-12-15",
        "financial_year": "FY2026-27",
        "mode": "PAPER",
        "strategy_tag": "TJ",
        "symbol": "SENSEX",
        "exchange": "BFO",
        "option_type": "CE",
        "qty": 20,
        "entry_order_id": "E1",
        "exit_order_id": "X1",
        "entry_price_paise": 10000,
        "exit_price_paise": 12000,
        "exit_reason": "MANUAL",
        "gross_pnl_paise": "40000",
        "brokerage_paise": 4000,
        "stt_paise": 10,
        "exchange_fee_paise": 10,
        "sebi_fee_paise": 1,
        "stamp_duty_paise": 1,
        "gst_paise": 100,
        "total_charges_paise": 4122,
        "net_pnl_paise": 35878,
        "abs_pnl_turnover_paise": 40000,
        "option_sell_premium_paise": 240000,
    }
    lp.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    ledger = TradeLedger(lp)
    assert ledger.count_corrupt_lines() == 1
    out_csv = tmp_path / "out.csv"
    rc = cli.main(
        ["tax-report", "--ledger", str(lp), "--fy", "FY2026-27", "--export-csv", str(out_csv)]
    )
    assert rc == 2
    assert not out_csv.exists()

    # CO-LOW-13: DailyRiskGuard.trigger_kill_switch leaves no leftover tmp files.
    kill_f = tmp_path / "KILL"
    DailyRiskGuard(RiskConfig(kill_switch_file=str(kill_f))).trigger_kill_switch()
    assert kill_f.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_ml_high_4_and_co_low_11_spot_silence_and_mtm_alert_throttle(
    caplog: pytest.LogCaptureFixture,
) -> None:
    polled: list[str] = []

    class _SpotStallMD:
        ws_last_tick_ns = 9_900_000_000  # Option ticks fresh!
        ws_last_spot_tick_ns = 1_000_000_000  # Spot stalled!
        ws_reconnect_count = 0

        def fetch_ltp_paise(self, _ex: str, _sym: str, tok: str) -> int:
            polled.append(tok)
            return 8_000_000

    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(),
            CostConfig(),
            RiskConfig(),
            rest_fallback_after_sec=2.0,
            rest_fallback_interval_sec=1.0,
            market_data_client=_SpotStallMD(),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
    )
    runner._check_ws_and_rest_fallback(parse_ist_time_sec("09:22:00"), 10_000_000_000)  # noqa: SLF001
    assert "99919000" in polled

    # CO-LOW-11: repeated MTM_STALE_QUOTE alerts coalesce inside 60s window.
    ce, _ = make_test_contracts()
    runner._state = StrangleState(  # noqa: SLF001
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-28",
        ce_leg=LegPosition(ce, 20, LegStatus.OPEN, entry_price_paise=10_000),
        trades_today=1,
    )
    with caplog.at_level(logging.WARNING):
        for i in range(10):
            runner._compute_unrealized_pnl_paise(10_000_000_000 + i * 1_000_000_000)  # noqa: SLF001
    mtm_alerts = [a for a in runner.health.alerts if a.startswith("MTM_STALE_QUOTE")]
    assert len(mtm_alerts) == 1
