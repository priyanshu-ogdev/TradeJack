#!/usr/bin/env python3
"""On-the-spot mid-trade net liquidation P&L, SL gap risk, TP, trail & stagnation band."""

from __future__ import annotations

import argparse
from datetime import date

from algotrader.config import CostConfig
from algotrader.decision_math import compute_midtrade_snapshot
from algotrader.runtime import now_ist_datetime


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute TradeJack mid-trade payoff snapshot")
    p.add_argument("--ce-entry", type=float, required=True)
    p.add_argument("--pe-entry", type=float, required=True)
    p.add_argument("--ce-mark", type=float, required=True, help="Live CE bid (or LTP fallback)")
    p.add_argument("--pe-mark", type=float, required=True, help="Live PE bid (or LTP fallback)")
    p.add_argument("--qty", type=int, required=True, help="Contracts per leg (e.g. 20 or 25)")
    p.add_argument("--lot-size", type=int, default=20)
    p.add_argument("--freeze-qty", type=int, default=1000)
    p.add_argument("--sl-pct", type=float, default=0.50)
    p.add_argument("--sl-limit-buffer-bps", type=int, default=500)
    p.add_argument("--tp-multiplier", type=float, default=None)
    p.add_argument("--trail-activate-pct", type=float, default=None)
    p.add_argument("--trade-date", default=None)
    return p


def main() -> int:
    args = _build_parser().parse_args()
    trade_d = date.fromisoformat(args.trade_date) if args.trade_date else now_ist_datetime().date()
    snap = compute_midtrade_snapshot(
        trade_d,
        round(args.ce_entry * 100),
        round(args.pe_entry * 100),
        round(args.ce_mark * 100),
        round(args.pe_mark * 100),
        args.qty,
        args.lot_size,
        CostConfig(),
        freeze_qty=args.freeze_qty,
        sl_pct=args.sl_pct,
        sl_limit_buffer_bps=args.sl_limit_buffer_bps,
        tp_multiplier=args.tp_multiplier,
        trail_activate_pct=args.trail_activate_pct,
    )
    print(
        f"net_liq_pnl_inr={snap.net_liquidation_pnl_paise / 100:+.2f} "
        f"est_sell_chg_inr={snap.est_sell_charges_paise / 100:.2f} "
        f"pnl_bps={snap.pnl_bps_of_cost:+d} in_stagnation_band={snap.in_stagnation_band}"
    )
    print(
        f"ce_sl={snap.ce_sl_trigger_paise / 100:.2f}/{snap.ce_sl_limit_paise / 100:.2f} "
        f"(gap_inr={snap.ce_gap_exposure_paise / 100:.2f}) "
        f"pe_sl={snap.pe_sl_trigger_paise / 100:.2f}/{snap.pe_sl_limit_paise / 100:.2f} "
        f"(gap_inr={snap.pe_gap_exposure_paise / 100:.2f})"
    )
    ce_tp = f"{snap.ce_tp_price_paise / 100:.2f}" if snap.ce_tp_price_paise else "-"
    pe_tp = f"{snap.pe_tp_price_paise / 100:.2f}" if snap.pe_tp_price_paise else "-"
    ce_tr = f"{snap.ce_trail_activate_paise / 100:.2f}" if snap.ce_trail_activate_paise else "-"
    pe_tr = f"{snap.pe_trail_activate_paise / 100:.2f}" if snap.pe_trail_activate_paise else "-"
    print(
        f"tp={ce_tp}/{pe_tp} trail_activate={ce_tr}/{pe_tr} "
        f"move_to_cost={snap.ce_cost_trigger_paise / 100:.2f}/"
        f"{snap.pe_cost_trigger_paise / 100:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
