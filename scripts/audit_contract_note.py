#!/usr/bin/env python3
"""Compare actual Angel One contract-note charges against TradeJack CostConfig."""

from __future__ import annotations

import argparse
from datetime import date

from algotrader.config import CostConfig
from algotrader.costs import compute_order_charges_breakdown
from algotrader.models import Side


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

    costs = CostConfig().for_trade_date(date.fromisoformat(args.trade_date))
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
        f"exch_ppm={costs.exchange_txn_ppm}"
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
