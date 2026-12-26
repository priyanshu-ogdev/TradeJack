#!/usr/bin/env python3
"""Compare actual Angel One contract-note charges against TradeJack CostConfig."""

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
from algotrader.costs import compute_order_charges_breakdown  # noqa: E402
from algotrader.models import Side  # noqa: E402


def _req_nonneg_float(name: str, val: float | None) -> None:
    if val is not None and (not math.isfinite(val) or val < 0.0):
        raise ValueError(f"{name} must be finite >= 0, got {val}")


def main() -> int:
    p = argparse.ArgumentParser(description="Audit Angel One contract-note charges vs CostConfig")
    p.add_argument("--trade-date", required=True, help="YYYY-MM-DD")
    p.add_argument("--buy-turnover-inr", type=float, required=True)
    p.add_argument("--sell-turnover-inr", type=float, required=True)
    p.add_argument("--buy-orders", type=int, default=2)
    p.add_argument("--sell-orders", type=int, default=2)
    p.add_argument("--actual-brokerage-inr", type=float, default=None)
    p.add_argument("--actual-stt-inr", type=float, default=None)
    p.add_argument("--actual-exch-inr", type=float, default=None)
    p.add_argument("--actual-sebi-inr", type=float, default=None)
    p.add_argument("--actual-stamp-inr", type=float, default=None)
    p.add_argument("--actual-gst-inr", type=float, default=None)
    args = p.parse_args()

    for label, val in (
        ("--buy-turnover-inr", args.buy_turnover_inr),
        ("--sell-turnover-inr", args.sell_turnover_inr),
        ("--actual-brokerage-inr", args.actual_brokerage_inr),
        ("--actual-stt-inr", args.actual_stt_inr),
        ("--actual-exch-inr", args.actual_exch_inr),
        ("--actual-sebi-inr", args.actual_sebi_inr),
        ("--actual-stamp-inr", args.actual_stamp_inr),
        ("--actual-gst-inr", args.actual_gst_inr),
    ):
        _req_nonneg_float(label, val)
    if args.buy_orders < 0 or args.sell_orders < 0:
        raise ValueError("--buy-orders and --sell-orders must be >= 0")
    if args.buy_turnover_inr > 0 and args.buy_orders == 0:
        raise ValueError("--buy-orders must be > 0 when --buy-turnover-inr > 0")
    if args.sell_turnover_inr > 0 and args.sell_orders == 0:
        raise ValueError("--sell-orders must be > 0 when --sell-turnover-inr > 0")

    costs = CostConfig().for_date(date.fromisoformat(args.trade_date))
    buy_to = round(args.buy_turnover_inr * 100)
    sell_to = round(args.sell_turnover_inr * 100)
    buy_bd = compute_order_charges_breakdown(Side.BUY, buy_to, costs, include_flat_brokerage=False)
    sell_bd = compute_order_charges_breakdown(
        Side.SELL, sell_to, costs, include_flat_brokerage=False
    )
    est_brok = (args.buy_orders + args.sell_orders) * costs.brokerage_per_order_paise
    est_exch = buy_bd.exchange_fee_paise + sell_bd.exchange_fee_paise
    est_sebi = buy_bd.sebi_fee_paise + sell_bd.sebi_fee_paise
    est_stt = sell_bd.stt_paise
    est_stamp = buy_bd.stamp_duty_paise
    est_gst = ((est_brok + est_exch + est_sebi) * costs.gst_bps) // 10_000
    est_total = est_brok + est_stt + est_exch + est_sebi + est_stamp + est_gst

    rows = (
        ("brokerage", est_brok, args.actual_brokerage_inr),
        ("stt", est_stt, args.actual_stt_inr),
        ("exchange_txn", est_exch, args.actual_exch_inr),
        ("sebi_fee", est_sebi, args.actual_sebi_inr),
        ("stamp_duty", est_stamp, args.actual_stamp_inr),
        ("gst", est_gst, args.actual_gst_inr),
    )
    print(
        f"schedule date={args.trade_date} stt_ppm={costs.stt_sell_ppm} "
        f"exch_ppm={costs.exchange_txn_ppm} (day-level floor-paise estimate)"
    )
    for label, est_p, actual in rows:
        if actual is None:
            print(f"{label:12s} est_inr={est_p / 100:8.2f}")
        else:
            diff_inr = actual - (est_p / 100.0)
            print(
                f"{label:12s} est_inr={est_p / 100:8.2f} "
                f"actual_inr={actual:8.2f} diff_inr={diff_inr:+7.2f}"
            )
    actual_vals = [r[2] for r in rows]
    if all(v is not None for v in actual_vals):
        act_total = sum(v for v in actual_vals if v is not None)
        print(
            f"{'total':12s} est_inr={est_total / 100:8.2f} "
            f"actual_inr={act_total:8.2f} diff_inr={act_total - est_total / 100:+7.2f}"
        )
    else:
        print(f"{'total':12s} est_inr={est_total / 100:8.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
