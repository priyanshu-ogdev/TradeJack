from __future__ import annotations

import importlib.util
import math
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest

from algotrader import cli
from algotrader.config import CostConfig
from algotrader.decision_math import (
    black76_greeks,
    black76_price,
    compute_dynamic_buy_stop_preview,
    compute_midtrade_snapshot,
    compute_strangle_decision_card,
    solve_black76_iv,
)
from algotrader.dynamic_entry import DynamicEntryConfig
from algotrader.models import OptionType

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str) -> ModuleType:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_black76_put_call_parity_iv_inversion_and_greeks() -> None:
    fwd, strike, t_yr, rate, sigma = 80_000.0, 80_500.0, 5.0 / 365.0, 0.065, 0.16
    c = black76_price(fwd, strike, t_yr, sigma, OptionType.CE, rate=rate)
    p = black76_price(fwd, strike, t_yr, sigma, OptionType.PE, rate=rate)
    # Put-call parity: C - P = exp(-rT) * (F - K)
    assert math.isclose(c - p, math.exp(-rate * t_yr) * (fwd - strike), abs_tol=1e-6)

    iv_c = solve_black76_iv(c, fwd, strike, t_yr, OptionType.CE, rate=rate)
    iv_p = solve_black76_iv(p, fwd, strike, t_yr, OptionType.PE, rate=rate)
    assert iv_c is not None and math.isclose(iv_c, sigma, abs_tol=1e-4)
    assert iv_p is not None and math.isclose(iv_p, sigma, abs_tol=1e-4)
    assert solve_black76_iv(10.0, fwd, 80_500.0, t_yr, OptionType.PE, rate=rate) is None

    gc = black76_greeks(fwd, strike, t_yr, sigma, OptionType.CE, rate=rate)
    gp = black76_greeks(fwd, strike, t_yr, sigma, OptionType.PE, rate=rate)
    assert 0.0 < gc.delta < 1.0
    assert -1.0 < gp.delta < 0.0
    assert gc.gamma > 0.0 and math.isclose(gc.gamma, gp.gamma, rel_tol=1e-6)
    assert gc.vega_per_1pct > 0.0 and gc.theta_per_day < 0.0 and gc.theta_per_hour < 0.0


def test_strangle_decision_card_post_charge_breakeven_and_midtrade() -> None:
    card = compute_strangle_decision_card(
        date(2026, 12, 28),
        8_000_000,  # 80,000
        8_050_000,  # 80,500 CE
        7_950_000,  # 79,500 PE
        20_000,  # Rs 200
        20_000,  # Rs 200
        lots=1,
        lot_size=20,
        base_costs=CostConfig(),
        t_years=3.0 / 365.0,
        max_combined_premium_paise=2_000_000,
    )
    assert card.qty_per_leg == 20
    assert card.within_max_combined_premium is True
    # Post-charge breakevens must be strictly wider than naive strike +/- combined premium
    assert card.upper_breakeven_paise > 8_050_000 + 40_000
    assert card.lower_breakeven_paise < 7_950_000 - 40_000
    assert card.both_sl_at_limit_net_paise < card.both_sl_at_trigger_net_paise < 0
    assert card.full_wipeout_loss_paise < card.both_sl_at_limit_net_paise
    assert card.theta_per_15m_inr < 0.0 and card.theta_per_hour_inr < 0.0

    # Jan 2027 rollover uses 355 ppm BSE txn fee (higher cost than Dec 2026)
    card_2027 = compute_strangle_decision_card(
        date(2027, 1, 7),
        8_000_000,
        8_050_000,
        7_950_000,
        20_000,
        20_000,
        lots=1,
        lot_size=25,
        base_costs=CostConfig(),
        t_years=1.0 / 365.0,
    )
    assert card_2027.qty_per_leg == 25
    assert card_2027.total_buy_charges_paise > card.total_buy_charges_paise

    snap = compute_midtrade_snapshot(
        date(2026, 12, 28),
        20_000,
        20_000,
        21_000,
        19_000,
        qty_per_leg=20,
        lot_size=20,
        base_costs=CostConfig(),
        tp_multiplier=2.0,
        trail_activate_pct=0.50,
    )
    assert snap.net_liquidation_pnl_paise < 0  # flat gross minus round-trip fees
    assert snap.ce_tp_price_paise == 40_000
    assert snap.ce_trail_activate_paise == 30_000
    assert snap.in_stagnation_band is True
    assert snap.ce_gap_exposure_paise > 0


def test_dynamic_buy_stop_preview_and_new_cli_flags() -> None:
    dcfg = DynamicEntryConfig(
        rebound_bps=500,
        buy_limit_buffer_bps=200,
        max_entry_price_paise=7_000,
        min_entry_price_paise=5_000,
    )
    steps = compute_dynamic_buy_stop_preview(8_000, dcfg, dip_pcts=(0.0, 25.0, 50.0))
    assert steps[0].status == "BLOCKED_BY_CEILING"
    assert steps[1].status == "ARMED" and steps[1].trigger_paise is not None
    assert steps[2].status == "BELOW_FLOOR"

    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "paper-live",
            "--sl-limit-buffer-bps",
            "600",
            "--trail-activate-pct",
            "0.40",
            "--trail-distance-pct",
            "0.20",
            "--max-combined-premium-inr",
            "15000",
        ]
    )
    assert args.entry_limit_slippage_bps == 100
    assert args.sl_limit_buffer_bps == 600
    assert args.trail_activate_pct == 0.40
    assert args.trail_distance_pct == 0.20
    assert args.max_combined_premium_inr == 15_000.0
    s_cfg, r_cfg, _, _ = cli._build_session_configs(  # noqa: SLF001
        args, is_live=False, static_v4=None, static_v6=None
    )
    assert s_cfg.trail_activate_pct == 0.40
    assert s_cfg.sl_limit_buffer_bps == 600
    assert r_cfg.max_combined_premium_paise == 1_500_000

    bad = parser.parse_args(["paper-live", "--max-combined-premium-inr", "-10"])
    with pytest.raises(ValueError, match="max-combined-premium-inr"):
        cli._build_session_configs(bad, is_live=False, static_v4=None, static_v6=None)  # noqa: SLF001


def test_triage_and_iv_gate_log_parsers_redact_secrets(tmp_path: Path) -> None:
    log = tmp_path / "tj.log"
    log.write_text(
        "\n".join(
            [
                "2026-12-28 09:20:01 INFO algotrader.runner: entry_iv_vs_gate "
                "combined_prem_bps=52.3 exp_exc_bps=68.0 be_ratio=0.77 p_move=0.642",
                "2026-12-28 09:25:00 WARNING algotrader.runner: "
                "AMBIGUOUS_ORDER token=super_secret_jwt_123",
                "2026-12-28 09:30:00 INFO algotrader.runner: normal heartbeat",
            ]
        ),
        encoding="utf-8",
    )
    triage_mod = _load_script("scripts/triage_log_scan.py")
    counts, recent = triage_mod.scan_log_alerts(log)
    assert counts["AMBIGUOUS_ORDER"] == 1
    assert "super_secret_jwt_123" not in recent[0]

    iv_mod = _load_script("scripts/summarize_iv_gate_log.py")
    rows = iv_mod.parse_iv_gate_records(log)
    assert len(rows) == 1
    assert rows[0]["be_ratio"] == "0.77"
    assert rows[0]["p_move"] == "0.642"
