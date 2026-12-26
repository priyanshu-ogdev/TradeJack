from __future__ import annotations

import importlib.util
import logging
import math
import subprocess
import sys
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest
from conftest import make_test_master

from algotrader import cli
from algotrader.broker_errors import redact_secret_text
from algotrader.config import CostConfig
from algotrader.decision_math import (
    black76_greeks,
    black76_price,
    compute_dynamic_buy_stop_preview,
    compute_midtrade_snapshot,
    compute_strangle_decision_card,
    default_sensex_lot_size,
    solve_black76_iv,
)
from algotrader.dynamic_entry import DynamicEntryConfig
from algotrader.models import OptionType
from algotrader.runtime import SessionHealthStats

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str) -> ModuleType:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_black76_analytical_theta_units_and_bounds() -> None:
    fwd, strike, t_yr, rate, sigma = 80_000.0, 80_500.0, 5.0 / 365.0, 0.065, 0.16
    c = black76_price(fwd, strike, t_yr, sigma, OptionType.CE, rate=rate)
    p = black76_price(fwd, strike, t_yr, sigma, OptionType.PE, rate=rate)
    assert math.isclose(c - p, math.exp(-rate * t_yr) * (fwd - strike), abs_tol=1e-6)

    gc = black76_greeks(fwd, strike, t_yr, sigma, OptionType.CE, rate=rate)
    gp = black76_greeks(fwd, strike, t_yr, sigma, OptionType.PE, rate=rate)
    # Exact calendar-year consistency: 24 * theta_per_hour == theta_per_day (no 5.56x inflation!)
    assert math.isclose(gc.theta_per_hour * 24.0, gc.theta_per_day, rel_tol=1e-9)
    assert math.isclose(gp.theta_per_hour * 24.0, gp.theta_per_day, rel_tol=1e-9)
    assert gc.theta_per_day < 0.0 and gp.theta_per_day < 0.0

    # Near-expiry 0-DTE theta must NOT collapse to 0.0
    g_0dte = black76_greeks(fwd, fwd, 0.0001 / 365.0, sigma, OptionType.CE, rate=rate)
    assert g_0dte.theta_per_hour < -100.0

    # NaN / arbitrage bound violations return None cleanly
    assert solve_black76_iv(100.0, fwd, fwd, float("nan"), OptionType.CE) is None
    assert solve_black76_iv(fwd * 2.0, fwd, fwd, t_yr, OptionType.CE) is None
    with pytest.raises(ValueError, match="positive"):
        black76_greeks(0.0, strike, t_yr, sigma, OptionType.CE)


def test_decision_card_cap_custom_costs_unreachable_be_and_validation() -> None:
    # Buy charges push total_buy_cost over cap even when premium alone fits
    card_cap = compute_strangle_decision_card(
        date(2026, 12, 28),
        8_000_000,
        8_050_000,
        7_950_000,
        49_900,
        49_900,
        lots=1,
        lot_size=20,
        base_costs=CostConfig(),
        max_combined_premium_paise=2_000_000,
    )
    assert card_cap.ce_premium_paise + card_cap.pe_premium_paise < 2_000_000
    assert card_cap.total_buy_cost_paise > 2_000_000
    assert card_cap.within_max_combined_premium is False

    # Custom CostConfig override preserved via .for_date() (not wiped by .for_trade_date())
    card_zero_brok = compute_strangle_decision_card(
        date(2026, 12, 28),
        8_000_000,
        8_050_000,
        7_950_000,
        20_000,
        20_000,
        lots=1,
        lot_size=20,
        base_costs=CostConfig(brokerage_per_order_paise=0),
    )
    assert card_zero_brok.total_buy_charges_paise < 1_000

    # Unreachable lower breakeven returns None (never clamps silently to 0)
    card_unreach = compute_strangle_decision_card(
        date(2026, 12, 28),
        10_000_000,
        10_500_000,
        5_000_000,
        4_000_000,
        4_000_000,
        lots=1,
        lot_size=20,
        base_costs=CostConfig(),
    )
    assert card_unreach.lower_breakeven_paise is None
    assert card_unreach.required_down_bps is None

    # Rollover default lot size
    assert default_sensex_lot_size(date(2026, 12, 31)) == 20
    assert default_sensex_lot_size(date(2027, 1, 1)) == 25

    # Invalid mid-trade marks & odd qty fail loudly
    with pytest.raises(ValueError, match="non-negative"):
        compute_midtrade_snapshot(
            date(2026, 12, 28), 20_000, 20_000, -100, 20_000, 20, 20, CostConfig()
        )
    with pytest.raises(ValueError, match="multiple"):
        compute_midtrade_snapshot(
            date(2026, 12, 28), 20_000, 20_000, 20_000, 20_000, 25, 20, CostConfig()
        )


def test_dynamic_preview_step_ticks_and_spread_fail_closed() -> None:
    dcfg = DynamicEntryConfig(
        rebound_bps=0,
        min_rebound_ticks=2,
        step_ticks=20,
        min_entry_price_paise=500,
        cancel_on_floor_breach=False,
    )
    steps = compute_dynamic_buy_stop_preview(5_000, dcfg, dip_pcts=(0.0, 1.0, 95.0))
    assert steps[0].status == "ARMED"
    assert steps[1].status == "HELD_STEP_TICKS"
    assert steps[1].trigger_paise == steps[0].trigger_paise
    assert steps[2].status == "HELD_BELOW_FLOOR"
    assert steps[2].trigger_paise == steps[0].trigger_paise

    # _is_spread_acceptable fails closed on missing, zero, negative, and crossed quotes
    master = make_test_master()
    assert master._is_spread_acceptable("X", {"Y": (100, 105)}, 500) is False  # noqa: SLF001
    assert master._is_spread_acceptable("X", {"X": (0, 500)}, 500) is False  # noqa: SLF001
    assert master._is_spread_acceptable("X", {"X": (-100, 50)}, 500) is False  # noqa: SLF001
    assert master._is_spread_acceptable("X", {"X": (200, 100)}, 500) is False  # noqa: SLF001


def test_alert_logging_redaction_triage_and_scripts(tmp_path: Path) -> None:
    bare_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdef123456"
    raw = f"err {bare_jwt} X-ClientPublicIP: 203.0.113.5 X-MACAddress=AA:BB:CC:DD:EE:FF"
    scrubbed = redact_secret_text(raw)
    assert bare_jwt not in scrubbed
    assert "203.0.113.5" not in scrubbed
    assert "AA:BB:CC:DD:EE:FF" not in scrubbed

    # Real SessionHealthStats.record_alert() writes into log handler for triage_log_scan
    log_path = tmp_path / "tradejack.log"
    rot_path = tmp_path / "tradejack.log.1"
    rot_path.write_text(
        "2026-12-28 09:20:01 INFO algotrader.runner: entry_iv_vs_gate "
        "combined_prem_bps=50.0 strangle_be_bps=113.1 exp_exc_bps=68.0 "
        "be_ratio=1.66 p_move=0.642\n",
        encoding="utf-8",
    )
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    rt_logger = logging.getLogger("algotrader.runtime")
    rt_logger.addHandler(handler)
    rt_logger.setLevel(logging.WARNING)
    try:
        SessionHealthStats().record_alert(f"DOUBLE_FILL_DETECTED {bare_jwt}")
        handler.flush()
    finally:
        rt_logger.removeHandler(handler)
        handler.close()

    triage_mod = _load_script("scripts/triage_log_scan.py")
    counts, recent = triage_mod.scan_log_alerts(log_path, max_recent=0)
    assert counts["DOUBLE_FILL_DETECTED"] == 1
    assert recent == []
    counts2, recent2 = triage_mod.scan_log_alerts(log_path, max_recent=5)
    assert counts2["DOUBLE_FILL_DETECTED"] == 1
    assert bare_jwt not in recent2[0]

    iv_mod = _load_script("scripts/summarize_iv_gate_log.py")
    rows = iv_mod.parse_iv_gate_records(log_path)
    assert len(rows) == 1
    assert rows[0]["strangle_be_bps"] == "113.1"
    assert rows[0]["be_ratio"] == "1.66"

    # CLI subprocess smoke tests verify sys.path bootstrap works standalone
    r1 = subprocess.run(  # noqa: S603 — trusted repo script with sys.executable
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "calc_strangle_card.py"),
            "--spot",
            "80000",
            "--ce-strike",
            "80500",
            "--pe-strike",
            "79500",
            "--ce-price",
            "200",
            "--pe-price",
            "200",
            "--trade-date",
            "2027-01-07",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "lot=25" in r1.stdout and "be_ratio=n/a" in r1.stdout

    r2 = subprocess.run(  # noqa: S603 — trusted repo script with sys.executable
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "triage_log_scan.py"),
            "--log-file",
            str(log_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 1  # critical DOUBLE_FILL_DETECTED tag

    r3 = subprocess.run(  # noqa: S603 — trusted repo script with sys.executable
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "triage_log_scan.py"),
            "--log-file",
            str(tmp_path / "missing.log"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert r3.returncode == 2

    # CLI validation checks
    parser = cli.build_parser()
    for bad_argv in (
        ["paper-live", "--duration-sec", "-5"],
        ["paper-live", "--trail-distance-pct", "0.20"],
        ["paper-live", "--ledger", "   "],
    ):
        bad_args = parser.parse_args(bad_argv)
        with pytest.raises(ValueError):
            cli._build_session_configs(bad_args, is_live=False, static_v4=None, static_v6=None)  # noqa: SLF001
