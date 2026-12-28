#!/usr/bin/env python3
"""Pre-trade on-the-spot Strangle Decision Card & dynamic buy-stop preview (pure stdlib)."""

from __future__ import annotations

import argparse
import math
import sys
from datetime import date
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from algotrader.config import CostConfig  # noqa: E402
from algotrader.decision_math import (  # noqa: E402
    compute_dynamic_buy_stop_preview,
    compute_strangle_decision_card,
    default_sensex_lot_size,
)
from algotrader.dynamic_entry import DynamicEntryConfig  # noqa: E402
from algotrader.move_gate import (  # noqa: E402
    compute_strangle_breakeven_metrics,
    is_sensex_weekly_expiry_day,
)
from algotrader.runtime import now_ist_datetime  # noqa: E402
from algotrader.sizing import compute_total_sell_cost_paise  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute post-charge TradeJack pre-trade decision card")
    p.add_argument("--spot", type=float, required=True, help="Current Sensex spot (INR/pts)")
    p.add_argument("--ce-strike", type=float, required=True, help="OTM Call strike")
    p.add_argument("--pe-strike", type=float, required=True, help="OTM Put strike")
    p.add_argument("--ce-price", type=float, required=True, help="CE buy price (INR)")
    p.add_argument("--pe-price", type=float, required=True, help="PE buy price (INR)")
    p.add_argument("--lots", type=int, default=1)
    p.add_argument(
        "--lot-size",
        type=int,
        default=None,
        help="Default: auto by --trade-date (20 Dec 2026 / 25 Jan 2027+)",
    )
    p.add_argument("--freeze-qty", type=int, default=1000)
    p.add_argument("--sl-pct", type=float, default=0.50)
    p.add_argument("--sl-limit-buffer-bps", type=int, default=500)
    p.add_argument("--dte-days", type=float, default=2.0, help="Time to expiry in calendar days")
    p.add_argument(
        "--expected-exc-bps", type=float, default=None, help="Optional move-gate exp bps"
    )
    p.add_argument("--max-combined-premium-inr", type=float, default=20_000.0)
    p.add_argument("--trade-date", default=None, help="YYYY-MM-DD (default: today IST)")
    p.add_argument("--dyn-rebound-bps", type=int, default=0, help=">0 prints dip-trailing preview")
    p.add_argument(
        "--expiry-date",
        default=None,
        help="Optional YYYY-MM-DD expiry date (20->25 lot flip on 2027-01-07)",
    )
    p.add_argument("--dyn-buy-limit-buffer-bps", type=int, default=200)
    p.add_argument("--dyn-max-entry-price-inr", type=float, default=0.0)
    p.add_argument("--dyn-min-entry-price-inr", type=float, default=5.0)
    return p


def _print_dynamic_preview(label: str, price_paise: int, dcfg: DynamicEntryConfig) -> None:
    print(f"--- dynamic_buy_stop preview ({label} price anchor) ---")
    for step in compute_dynamic_buy_stop_preview(price_paise, dcfg):
        trig_s = f"{step.trigger_paise / 100:.2f}" if step.trigger_paise is not None else "-"
        lim_s = f"{step.limit_paise / 100:.2f}" if step.limit_paise is not None else "-"
        print(
            f"dip={step.dip_pct:4.0f}% low={step.low_ltp_paise / 100:6.2f} "
            f"trigger={trig_s} limit={lim_s} status={step.status}"
        )


def main() -> int:
    args = _build_parser().parse_args()
    if not math.isfinite(args.dte_days) or args.dte_days <= 0.0:
        raise ValueError(f"--dte-days must be finite > 0, got {args.dte_days}")
    if args.dyn_rebound_bps < 0:
        raise ValueError(f"--dyn-rebound-bps must be >= 0, got {args.dyn_rebound_bps}")
    if not math.isfinite(args.max_combined_premium_inr) or args.max_combined_premium_inr <= 0:
        raise ValueError("--max-combined-premium-inr must be finite > 0")
    if args.expected_exc_bps is not None and (
        not math.isfinite(args.expected_exc_bps) or args.expected_exc_bps <= 0
    ):
        raise ValueError("--expected-exc-bps must be finite > 0")
    trade_d = date.fromisoformat(args.trade_date) if args.trade_date else now_ist_datetime().date()
    expiry_d = date.fromisoformat(args.expiry_date) if args.expiry_date else None
    lot_size = (
        args.lot_size
        if args.lot_size is not None
        else default_sensex_lot_size(trade_d, expiry_date=expiry_d)
    )
    spot_p = round(args.spot * 100)
    k_ce_p, k_pe_p = round(args.ce_strike * 100), round(args.pe_strike * 100)
    ce_p, pe_p = round(args.ce_price * 100), round(args.pe_price * 100)
    card = compute_strangle_decision_card(
        trade_d,
        spot_p,
        k_ce_p,
        k_pe_p,
        ce_p,
        pe_p,
        args.lots,
        lot_size,
        CostConfig.for_trade_date(trade_d),
        freeze_qty=args.freeze_qty,
        sl_pct=args.sl_pct,
        sl_limit_buffer_bps=args.sl_limit_buffer_bps,
        t_years=args.dte_days / 365.0,
        max_combined_premium_paise=round(args.max_combined_premium_inr * 100),
    )
    is_exp = is_sensex_weekly_expiry_day(trade_d)
    hard_exit = "12:00:00 IST" if is_exp else "15:10:00 IST"
    exp_bps = args.expected_exc_bps if args.expected_exc_bps is not None else 0.0
    req_cands = [v for v in (card.required_up_bps, card.required_down_bps) if v is not None]
    if req_cands:
        strangle_bps = max(req_cands)
    else:
        day_costs = CostConfig.for_trade_date(trade_d)
        _, ce_sell_chg = compute_total_sell_cost_paise(
            card.qty_per_leg, ce_p, lot_size, args.freeze_qty, day_costs
        )
        _, pe_sell_chg = compute_total_sell_cost_paise(
            card.qty_per_leg, pe_p, lot_size, args.freeze_qty, day_costs
        )
        strangle_bps = compute_strangle_breakeven_metrics(
            spot_p,
            ce_p,
            pe_p,
            exp_bps,
            ce_strike_paise=k_ce_p,
            pe_strike_paise=k_pe_p,
            round_trip_charges_paise=card.total_buy_charges_paise + ce_sell_chg + pe_sell_chg,
            qty_per_leg=card.qty_per_leg,
        )[0]
    be_ratio_s = (
        f"{strangle_bps / exp_bps:.2f}"
        if (
            args.expected_exc_bps is not None
            and exp_bps > 0.0
            and card.lower_breakeven_paise is not None
        )
        else (
            "n/a (lower_be unreachable)"
            if (args.expected_exc_bps is not None and exp_bps > 0.0)
            else "n/a"
        )
    )
    print(f"date={card.trade_date} expiry_day={is_exp} hard_exit={hard_exit}")
    print(f"qty={card.qty_per_leg}/leg (lot={card.lot_size}) slices={list(card.ce_slices)}")
    print(
        f"ce_prem_inr={card.ce_premium_paise / 100:.2f} "
        f"pe_prem_inr={card.pe_premium_paise / 100:.2f} "
        f"buy_chg_inr={card.total_buy_charges_paise / 100:.2f} "
        f"total_buy_cost_inr={card.total_buy_cost_paise / 100:.2f} "
        f"within_cap={card.within_max_combined_premium}"
    )
    print(
        f"ce_sl={card.sl_trigger_ce_paise / 100:.2f}/{card.sl_limit_ce_paise / 100:.2f} "
        f"pe_sl={card.sl_trigger_pe_paise / 100:.2f}/{card.sl_limit_pe_paise / 100:.2f}"
    )
    print(
        f"both_sl_at_trig_inr={card.both_sl_at_trigger_net_paise / 100:.2f} "
        f"both_sl_at_lim_inr={card.both_sl_at_limit_net_paise / 100:.2f} "
        f"one_sl_one_cost_trig_inr={card.one_sl_one_cost_net_paise / 100:.2f} "
        f"full_wipeout_inr={card.full_wipeout_loss_paise / 100:.2f}"
    )
    up_s = (
        f"{card.upper_breakeven_paise / 100:.2f} ({card.required_up_bps:+.1f} bps)"
        if card.upper_breakeven_paise is not None and card.required_up_bps is not None
        else "n/a"
    )
    dn_s = (
        f"{card.lower_breakeven_paise / 100:.2f} ({-card.required_down_bps:+.1f} bps)"
        if card.lower_breakeven_paise is not None and card.required_down_bps is not None
        else "n/a"
    )
    print(
        f"upper_be={up_s} lower_be={dn_s} strangle_be_bps={strangle_bps:.1f} be_ratio={be_ratio_s}"
    )
    ce_iv_s = f"{card.ce_iv:.1%}" if card.ce_iv is not None else "n/a"
    pe_iv_s = f"{card.pe_iv:.1%}" if card.pe_iv is not None else "n/a"
    delta_s = f"{card.net_delta:+.3f}" if card.net_delta is not None else "n/a"
    gamma_s = f"{card.net_gamma:.6f}" if card.net_gamma is not None else "n/a"
    vega_s = (
        f"{card.net_vega_per_1pct_inr:+.2f}" if card.net_vega_per_1pct_inr is not None else "n/a"
    )
    th15_s = f"{card.theta_per_15m_inr:+.2f}" if card.theta_per_15m_inr is not None else "n/a"
    th1h_s = f"{card.theta_per_hour_inr:+.2f}" if card.theta_per_hour_inr is not None else "n/a"
    print(
        f"ce_iv={ce_iv_s} pe_iv={pe_iv_s} delta={delta_s} gamma={gamma_s} "
        f"vega_1pct_inr={vega_s} theta_15m_inr={th15_s} theta_1h_inr={th1h_s}"
    )
    if args.dyn_rebound_bps > 0:
        dcfg = DynamicEntryConfig(
            rebound_bps=args.dyn_rebound_bps,
            buy_limit_buffer_bps=args.dyn_buy_limit_buffer_bps,
            max_entry_price_paise=round(args.dyn_max_entry_price_inr * 100),
            min_entry_price_paise=round(args.dyn_min_entry_price_inr * 100),
        )
        _print_dynamic_preview("CE", ce_p, dcfg)
        _print_dynamic_preview("PE", pe_p, dcfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
