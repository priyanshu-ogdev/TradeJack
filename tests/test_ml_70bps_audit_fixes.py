from __future__ import annotations

import importlib
import logging
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import pytest

from algotrader import cli
from algotrader.move_gate import (
    BSE_TRADING_HOLIDAYS_2026_2027,
    DEFAULT_BSE_TRADING_HOLIDAYS,
    DEFAULT_MOVE_GATE_CUTOFF,
    DEFAULT_MOVE_GATE_THRESHOLD_BPS,
    FEATURE_NAMES,
    Bar5m,
    PreparedMoveGate,
    _pick_best_fhalf_cutoff,
    build_daily_samples,
    collect_walk_forward_variance_series,
    evaluate_walk_forward_threshold,
    evaluate_walk_forward_variance,
    is_sensex_weekly_expiry_day,
    load_5m_bars_csv,
    prepare_live_move_gate,
    score_prepared_gate,
)
from algotrader.move_gate_eval import (
    compute_calibration_diagnostics,
    evaluate_lognormal_aci_intervals,
)
from algotrader.runner import MoveGateConfig, SessionConfig, TradingSessionRunner

_IST = timezone(timedelta(hours=5, minutes=30))


def _make_full_day(d: date, base: float = 80_000.0, high_bump: float = 80.0) -> list[Bar5m]:
    bars: list[Bar5m] = []
    for k in range(75):
        hh, mm = divmod(9 * 60 + 15 + k * 5, 60)
        bars.append(
            Bar5m(
                ts_ist=datetime(d.year, d.month, d.day, hh, mm, tzinfo=_IST),
                open=base,
                high=base + high_bump if k == 2 else base + 20.0,
                low=base - 20.0,
                close=base + 5.0,
            )
        )
    return bars


def test_70bps_defaults_cli_sentinel_and_aliases(tmp_path: Path) -> None:
    assert DEFAULT_MOVE_GATE_THRESHOLD_BPS == 70
    assert math.isclose(DEFAULT_MOVE_GATE_CUTOFF, 0.50, abs_tol=1e-9)
    mg_default = MoveGateConfig(history_csv=str(tmp_path / "h.csv"))
    assert mg_default.threshold_bps == 70
    assert math.isclose(mg_default.cutoff, 0.50, abs_tol=1e-9)

    parser = cli.build_parser()
    # Passing --move-gate-csv alone uses 70 / 0.50 defaults without triggering orphan check.
    args = parser.parse_args(["paper-live", "--move-gate-csv", str(tmp_path / "h.csv")])
    _, _, _, mg_cfg = cli._build_session_configs(  # noqa: SLF001
        args, is_live=False, static_v4=None, static_v6=None
    )
    assert mg_cfg is not None
    assert mg_cfg.threshold_bps == 70
    assert math.isclose(mg_cfg.cutoff, 0.50, abs_tol=1e-9)

    # Explicitly overriding with legacy 50 / 0.60 without --move-gate-csv MUST now fail!
    orphan_50 = parser.parse_args(["paper-live", "--move-gate-threshold-bps", "50"])
    with pytest.raises(ValueError, match="require --move-gate-csv"):
        cli._build_session_configs(  # noqa: SLF001
            orphan_50, is_live=False, static_v4=None, static_v6=None
        )
    orphan_70 = parser.parse_args(["paper-live", "--move-gate-threshold-bps", "70"])
    with pytest.raises(ValueError, match="require --move-gate-csv"):
        cli._build_session_configs(  # noqa: SLF001
            orphan_70, is_live=False, static_v4=None, static_v6=None
        )

    # move-gate subcommand accepts both --audit-* and short --threshold-bps / --cutoff aliases.
    mg_args = parser.parse_args(["move-gate", "--threshold-bps", "70", "--cutoff", "0.65"])
    assert mg_args.audit_threshold_bps == 70
    assert math.isclose(mg_args.audit_cutoff, 0.65, abs_tol=1e-9)


def test_pick_best_fhalf_cutoff_prefers_active_cutoff_over_zero_trade_high() -> None:
    # No probability reaches 0.60/0.70; 0.30..0.40 produce trades with f_half > 0.
    y = [1, 0, 1, 0, 1, 0]
    p = [0.42, 0.31, 0.39, 0.25, 0.37, 0.20]
    assert _pick_best_fhalf_cutoff(y, p, (0.30, 0.35, 0.50, 0.60, 0.70)) in (0.30, 0.35)
    # When all cutoffs have zero trades, fall back to lowest cutoff instead of highest.
    assert _pick_best_fhalf_cutoff([1, 0], [0.10, 0.20], (0.40, 0.60, 0.75)) == 0.40


def test_holidays_shifted_expiries_and_prepared_gate_preserves_custom_holidays() -> None:
    assert date(2026, 1, 15) in BSE_TRADING_HOLIDAYS_2026_2027
    assert is_sensex_weekly_expiry_day(date(2026, 1, 15)) is False
    assert is_sensex_weekly_expiry_day(date(2026, 1, 14)) is True
    for shifted_exp, hol in (
        (date(2024, 1, 25), date(2024, 1, 26)),
        (date(2024, 3, 7), date(2024, 3, 8)),
        (date(2024, 3, 28), date(2024, 3, 29)),
        (date(2024, 10, 31), date(2024, 11, 1)),
        (date(2024, 11, 14), date(2024, 11, 15)),
        (date(2025, 10, 1), date(2025, 10, 2)),
        (date(2025, 12, 24), date(2025, 12, 25)),
    ):
        assert hol in DEFAULT_BSE_TRADING_HOLIDAYS
        assert is_sensex_weekly_expiry_day(shifted_exp) is True
        assert is_sensex_weekly_expiry_day(hol) is False

    # Build history ending right before a Thursday where a custom Friday holiday shifts expiry.
    bars: list[Bar5m] = []
    start = date(2025, 6, 2)
    for off in range(380):
        d = start + timedelta(days=off)
        if d.weekday() < 5:
            bars.extend(_make_full_day(d, high_bump=120.0 if off % 2 == 0 else 40.0))
    last_d = bars[-1].ts_ist.date()
    custom_hols = frozenset({last_d + timedelta(days=1)})
    prep = prepare_live_move_gate(
        bars,
        last_d + timedelta(days=1),
        min_train_days=60,
        holidays=custom_hols,
    )
    assert prep is not None
    assert prep.holidays == custom_hols
    or5 = Bar5m(
        datetime(last_d.year, last_d.month, last_d.day, 9, 15, tzinfo=_IST),
        80_000.0,
        80_100.0,
        79_950.0,
        80_050.0,
    )
    dec = score_prepared_gate(prep, or5)
    assert math.isfinite(dec.p_move)


def test_missing_trading_days_guard_catches_gap_but_allows_holiday_weekend() -> None:
    bars: list[Bar5m] = []
    start = date(2025, 12, 1)
    cur = start
    while cur <= date(2026, 12, 24):
        if cur.weekday() < 5 and cur not in DEFAULT_BSE_TRADING_HOLIDAYS:
            bars.extend(_make_full_day(cur, high_bump=120.0 if cur.day % 2 == 0 else 40.0))
        cur += timedelta(days=1)

    # Dec 25 (Fri) is Christmas holiday, Dec 26-27 weekend -> Mon 2026-12-28 has 0 missing days!
    ok_prep = prepare_live_move_gate(
        bars,
        date(2026, 12, 28),
        min_train_days=60,
        max_history_age_days=6,
        max_missing_trading_days=0,
    )
    assert ok_prep is not None

    # Tue 2026-12-29 is missing Mon 2026-12-28 -> MUST fail even though calendar age is 5 <= 6!
    with pytest.raises(ValueError, match="missing 1 trading day"):
        prepare_live_move_gate(
            bars,
            date(2026, 12, 29),
            min_train_days=60,
            max_history_age_days=6,
            max_missing_trading_days=0,
        )


def test_real_csv_70bps_logistic_converges_without_false_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    csv_path = Path("data/history/sensex_5m.csv")
    if not csv_path.exists():
        pytest.skip("data/history/sensex_5m.csv not present")
    bars = load_5m_bars_csv(csv_path)
    samples = build_daily_samples(bars)
    with caplog.at_level(logging.WARNING, logger="algotrader.move_gate"):
        ev = evaluate_walk_forward_threshold(samples, 70)
        vr = evaluate_walk_forward_variance(samples)
    assert not any("fit_logistic_l2" in rec.message for rec in caplog.records)
    assert 0.0 < ev.roc_auc_rv20_rule < ev.roc_auc
    assert ev.brier_rv20_rule > ev.brier_model
    assert 0.0 < vr.mae_unsmeared_bps <= vr.mae_bps + 1.0
    assert ev.roc_auc >= 0.74
    assert vr.r2 >= 0.195
    acts, _, _, _, mu_logs, sig_logs = collect_walk_forward_variance_series(samples)
    aci90 = evaluate_lognormal_aci_intervals(acts, mu_logs, sig_logs, alpha=0.10)
    assert 0.85 <= aci90.coverage <= 0.95
    cal = compute_calibration_diagnostics([1, 0, 1, 0], [0.8, 0.2, 0.7, 0.3])
    assert 0.0 <= cal.ece <= 0.25 and cal.log_loss > 0.0
    assert "prev_signed_ret_bps" in FEATURE_NAMES and "is_friday" not in FEATURE_NAMES


def test_or5_mid_window_outage_rejected_and_rotated_logs_scanned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from conftest import make_test_master

    from algotrader.broker import PaperBroker
    from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
    from algotrader.models import Tick
    from algotrader.state_store import JsonStateStore

    costs = CostConfig()
    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 29),
            StrategyConfig(entry_start_ist="09:20:00", entry_end_ist="10:00:00"),
            costs,
            RiskConfig(),
            move_gate=MoveGateConfig(history_csv=str(tmp_path / "m.csv"), or5_max_tick_gap_sec=30),
        ),
        make_test_master(),
        PaperBroker(costs),
        JsonStateStore(tmp_path / "gap.json"),
    )
    runner._gate_history_loaded = True  # noqa: SLF001
    runner._prepared_gate = PreparedMoveGate(  # noqa: SLF001
        date(2026, 12, 29),
        70,
        0.50,
        (),
        300,
        (0.0,) * len(FEATURE_NAMES),
        (1.0,) * len(FEATURE_NAMES),
        0.0,
        (0.0,) * len(FEATURE_NAMES),
        0.0,
        (0.0,) * len(FEATURE_NAMES),
        (),
    )
    # Tick at 09:15:01 and 09:19:56 (4m55s outage) must be rejected as DEGRADED_OR5_DATA!
    runner.process_tick(Tick("99919000", 8_000_000, 0, 0, 1_000, parse_ist_time_sec("09:15:01")))
    runner.process_tick(Tick("99919000", 8_001_000, 0, 0, 2_000, parse_ist_time_sec("09:19:56")))
    runner.process_tick(Tick("99919000", 8_002_000, 0, 0, 3_000, parse_ist_time_sec("09:20:01")))
    assert runner.gate_decision is not None
    assert runner.gate_decision.reason == "DEGRADED_OR5_DATA"

    # summarize_iv_gate_log scans rotated files past .5 and deduplicates identical lines.
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.syspath_prepend(str(repo_root / "scripts"))
    sig = importlib.import_module("summarize_iv_gate_log")
    line = (
        "2026-12-20 09:20:01 INFO entry_iv_vs_gate combined_prem_bps=50.0 "
        "strangle_be_bps=100.0 exp_exc_bps=70.0 be_ratio=1.43 p_move=0.600\n"
    )
    base_log = tmp_path / "tj.log"
    base_log.write_text(line, encoding="utf-8")
    (tmp_path / "tj.log.7").write_text(
        line.replace("2026-12-20", "2026-12-19") + line, encoding="utf-8"
    )
    recs = sig.parse_iv_gate_records(base_log)
    assert [r["date"] for r in recs] == ["2026-12-19", "2026-12-20"]


def test_fetch_sensex_history_safety_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.syspath_prepend(str(repo_root / "scripts"))
    fsh = importlib.import_module("fetch_sensex_history")

    # 1. Interval mismatch refuses merging 1m bars into 5m CSV.
    rows_5m = {
        "2026-12-28T09:15:00+05:30": (80000.0, 80010.0, 79990.0, 80005.0, 0.0),
        "2026-12-28T09:20:00+05:30": (80005.0, 80015.0, 79995.0, 80010.0, 0.0),
    }
    with pytest.raises(ValueError, match="Refusing to merge ONE_MINUTE"):
        fsh._check_merge_interval_match(rows_5m, "ONE_MINUTE")  # noqa: SLF001
    fsh._check_merge_interval_match(rows_5m, "FIVE_MINUTE")  # noqa: SLF001

    # 2. fromdate == today is pulled back 1 day to bypass SmartAPI v2 fake rate limit.
    today = date(2026, 12, 29)
    assert fsh._effective_fromdate(today, today, today) == date(2026, 12, 28)  # noqa: SLF001
    assert fsh._effective_fromdate(date(2026, 12, 28), today, today) == date(2026, 12, 28)  # noqa: SLF001

    seen_payloads: list[dict[str, str]] = []

    class _OkClient:
        def getCandleData(self, payload: dict[str, str], /) -> object:
            seen_payloads.append(dict(payload))
            return {"status": True, "data": []}

    fsh._fetch_chunk(  # noqa: SLF001
        cast(Any, _OkClient()), today, today, "FIVE_MINUTE", 0.0, today_ist=today
    )
    assert seen_payloads[0]["fromdate"].startswith("2026-12-28 ")

    # 3. Incomplete today fetch blocked before 15:35 IST unless allow_partial_today=True.
    with pytest.raises(ValueError, match="before 15:35 IST"):
        fsh.fetch_sensex_history(
            date(2026, 12, 28),
            today,
            tmp_path / "out.csv",
            now_ist=datetime(2026, 12, 29, 11, 0, tzinfo=_IST),
        )

    # 4. _ingest_chunk_rows filters out prior-day overlap rows added by the v2 clamp.
    dest: dict[str, tuple[object, object, object, object, object]] = {}
    batch = [
        ["2026-12-28T15:25:00+05:30", 80000, 80010, 79990, 80005, 0],
        ["2026-12-29T09:15:00+05:30", 80005, 80020, 79995, 80010, 0],
    ]
    assert fsh._ingest_chunk_rows(batch, dest, today) == 0  # noqa: SLF001
    assert list(dest.keys()) == ["2026-12-29T09:15:00+05:30"]


def test_summarize_iv_gate_parses_legacy_and_new_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "tradejack.log"
    log_path.write_text(
        "2026-12-28 09:20:01 INFO entry_iv_vs_gate combined_prem_bps=50.0 "
        "strangle_be_bps=102.0 exp_exc_bps=70.0 be_ratio=1.46 p_move=0.610\n"
        "2026-12-29 09:20:01 INFO entry_iv_vs_gate combined_prem_bps=48.0 "
        "strangle_be_bps=98.0 exp_exc_bps=69.4 be_ratio=1.41 p_move=0.339 "
        "thr_bps=70 cut=0.50 reason=GATE_BELOW_CUTOFF\n",
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.syspath_prepend(str(repo_root / "scripts"))
    sig = importlib.import_module("summarize_iv_gate_log")
    recs = sig.parse_iv_gate_records(log_path)
    assert len(recs) == 2
    assert recs[0]["thr_bps"] == "n/a"
    assert (recs[1]["thr_bps"], recs[1]["cut"], recs[1]["reason"]) == (
        "70",
        "0.50",
        "GATE_BELOW_CUTOFF",
    )
