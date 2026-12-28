#!/usr/bin/env python3
"""On-the-spot mid-trade net liquidation P&L, SL gap risk, TP, trail & stagnation band."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from algotrader.config import CostConfig  # noqa: E402
from algotrader.decision_math import (  # noqa: E402
    compute_midtrade_snapshot,
    default_sensex_lot_size,
)
from algotrader.runtime import now_ist_datetime  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute TradeJack mid-trade payoff snapshot")
    p.add_argument("--ce-entry", type=float, required=True)
    p.add_argument("--pe-entry", type=float, required=True)
    p.add_argument("--ce-mark", type=float, required=True, help="Live CE bid for net liquidation")
    p.add_argument("--pe-mark", type=float, required=True, help="Live PE bid for net liquidation")
    p.add_argument("--ce-ltp", type=float, default=None, help="Live CE LTP for stagnation band")
    p.add_argument("--pe-ltp", type=float, default=None, help="Live PE LTP for stagnation band")
    p.add_argument("--qty", type=int, required=True, help="Contracts per leg (e.g. 20 or 25)")
    p.add_argument(
        "--lot-size",
        type=int,
        default=None,
        help="Default: auto by --trade-date (20 Dec 2026 / 25 Jan 2027+)",
    )
    p.add_argument("--freeze-qty", type=int, default=1000)
    p.add_argument("--sl-pct", type=float, default=0.50)
    p.add_argument("--sl-limit-buffer-bps", type=int, default=500)
    p.add_argument("--tp-multiplier", type=float, default=None)
    p.add_argument("--trail-activate-pct", type=float, default=None)
    p.add_argument("--trade-date", default=None)
    p.add_argument(
        "--expiry-date",
        default=None,
        help="Optional YYYY-MM-DD expiry date (20->25 lot flip on 2027-01-07)",
    )
    return p


def main() -> int:
    args = _build_parser().parse_args()
    trade_d = date.fromisoformat(args.trade_date) if args.trade_date else now_ist_datetime().date()
    expiry_d = date.fromisoformat(args.expiry_date) if args.expiry_date else None
    lot_size = (
        args.lot_size
        if args.lot_size is not None
        else default_sensex_lot_size(trade_d, expiry_date=expiry_d)
    )
    if args.qty <= 0 or args.qty % lot_size != 0:
        raise ValueError(
            f"--qty ({args.qty}) must be a positive multiple of --lot-size ({lot_size}; "
            "note Sensex rollover 20 -> 25 from 07JAN2027)"
        )
    snap = compute_midtrade_snapshot(
        trade_d,
        round(args.ce_entry * 100),
        round(args.pe_entry * 100),
        round(args.ce_mark * 100),
        round(args.pe_mark * 100),
        args.qty,
        lot_size,
        CostConfig.for_trade_date(trade_d),
        freeze_qty=args.freeze_qty,
        sl_pct=args.sl_pct,
        sl_limit_buffer_bps=args.sl_limit_buffer_bps,
        tp_multiplier=args.tp_multiplier,
        trail_activate_pct=args.trail_activate_pct,
        ce_ltp_paise=round(args.ce_ltp * 100) if args.ce_ltp is not None else None,
        pe_ltp_paise=round(args.pe_ltp * 100) if args.pe_ltp is not None else None,
    )
    print(
        f"net_liq_pnl_inr={snap.net_liquidation_pnl_paise / 100:+.2f} "
        f"est_sell_chg_inr={snap.est_sell_charges_paise / 100:.2f} "
        f"gross_pnl_bps={snap.pnl_bps_of_cost:+d} in_stagnation_band={snap.in_stagnation_band}"
    )
    print(
        f"ce_sl={snap.ce_sl_trigger_paise / 100:.2f}/{snap.ce_sl_limit_paise / 100:.2f} "
        f"(trig_to_lim_inr={snap.ce_gap_exposure_paise / 100:.2f}) "
        f"pe_sl={snap.pe_sl_trigger_paise / 100:.2f}/{snap.pe_sl_limit_paise / 100:.2f} "
        f"(trig_to_lim_inr={snap.pe_gap_exposure_paise / 100:.2f})"
    )
    ce_tp = f"{snap.ce_tp_price_paise / 100:.2f}" if snap.ce_tp_price_paise is not None else "-"
    pe_tp = f"{snap.pe_tp_price_paise / 100:.2f}" if snap.pe_tp_price_paise is not None else "-"
    ce_tr = (
        f"{snap.ce_trail_activate_paise / 100:.2f}"
        if snap.ce_trail_activate_paise is not None
        else "-"
    )
    pe_tr = (
        f"{snap.pe_trail_activate_paise / 100:.2f}"
        if snap.pe_trail_activate_paise is not None
        else "-"
    )
    print(
        f"tp={ce_tp}/{pe_tp} trail_activate={ce_tr}/{pe_tr} "
        f"move_to_cost={snap.ce_cost_trigger_paise / 100:.2f}/"
        f"{snap.pe_cost_trigger_paise / 100:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
