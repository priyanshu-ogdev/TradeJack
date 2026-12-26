#!/usr/bin/env python3
"""Compare actual Angel One contract-note charges against TradeJack CostConfig."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from algotrader.config import CostConfig  # noqa: E402


def _parse_nonneg_paise(name: str, raw: str | None) -> int | None:
    if raw is None:
        return None
    try:
        dec = Decimal(raw.strip().replace(",", ""))
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a valid decimal >= 0, got {raw!r}") from exc
    if not dec.is_finite() or dec < 0:
        raise ValueError(f"{name} must be finite >= 0, got {raw!r}")
    return int((dec * Decimal(100)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _nearest_rupee_paise(paise: int) -> int:
    rupees = (Decimal(paise) / Decimal(100)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return int(rupees) * 100


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audit Angel One contract-note charges vs CostConfig")
    p.add_argument("--trade-date", required=True, help="YYYY-MM-DD")
    p.add_argument("--buy-turnover-inr", required=True, help="Positive buy turnover in INR")
    p.add_argument("--sell-turnover-inr", required=True, help="Positive sell turnover in INR")
    p.add_argument("--buy-orders", type=int, default=2, help="Unique executed BUY order IDs")
    p.add_argument("--sell-orders", type=int, default=2, help="Unique executed SELL order IDs")
    p.add_argument("--actual-brokerage-inr", default=None)
    p.add_argument("--actual-stt-inr", default=None)
    p.add_argument("--actual-exch-inr", default=None)
    p.add_argument("--actual-sebi-inr", default=None)
    p.add_argument("--actual-stamp-inr", default=None)
    p.add_argument("--actual-gst-inr", default=None)
    p.add_argument(
        "--tolerance-inr",
        default=None,
        help="Optional max allowed |actual - est| total diff in INR (exit 2 if exceeded)",
    )
    return p


def _validate_turnovers(buy_to: int, sell_to: int, buy_orders: int, sell_orders: int) -> None:
    if buy_orders < 0 or sell_orders < 0:
        raise ValueError("--buy-orders and --sell-orders must be >= 0")
    if (buy_to > 0) != (buy_orders > 0):
        raise ValueError("--buy-turnover-inr and --buy-orders must both be > 0 or both be 0")
    if (sell_to > 0) != (sell_orders > 0):
        raise ValueError("--sell-turnover-inr and --sell-orders must both be > 0 or both be 0")


def main() -> int:
    args = _build_parser().parse_args()
    buy_to = _parse_nonneg_paise("--buy-turnover-inr", args.buy_turnover_inr)
    sell_to = _parse_nonneg_paise("--sell-turnover-inr", args.sell_turnover_inr)
    if buy_to is None or sell_to is None:
        raise ValueError("Turnovers are required")
    _validate_turnovers(buy_to, sell_to, args.buy_orders, args.sell_orders)
    tol_p = _parse_nonneg_paise("--tolerance-inr", args.tolerance_inr)

    act_brok = _parse_nonneg_paise("--actual-brokerage-inr", args.actual_brokerage_inr)
    act_stt = _parse_nonneg_paise("--actual-stt-inr", args.actual_stt_inr)
    act_exch = _parse_nonneg_paise("--actual-exch-inr", args.actual_exch_inr)
    act_sebi = _parse_nonneg_paise("--actual-sebi-inr", args.actual_sebi_inr)
    act_stamp = _parse_nonneg_paise("--actual-stamp-inr", args.actual_stamp_inr)
    act_gst = _parse_nonneg_paise("--actual-gst-inr", args.actual_gst_inr)

    costs = CostConfig().for_date(date.fromisoformat(args.trade_date))
    total_to = buy_to + sell_to
    est_brok = (args.buy_orders + args.sell_orders) * costs.brokerage_per_order_paise
    est_exch = (total_to * costs.exchange_txn_ppm) // 1_000_000
    est_sebi = (total_to * costs.sebi_turnover_ppm) // 1_000_000
    est_stt = (sell_to * costs.stt_sell_ppm) // 1_000_000
    est_stamp = (buy_to * costs.stamp_duty_buy_ppm) // 1_000_000
    est_gst = ((est_brok + est_exch + est_sebi) * costs.gst_bps) // 10_000
    est_total = est_brok + est_stt + est_exch + est_sebi + est_stamp + est_gst
    ref_stt_rupee = _nearest_rupee_paise(est_stt)
    ref_stamp_rupee = _nearest_rupee_paise(est_stamp)

    rows = (
        ("brokerage", est_brok, act_brok),
        ("stt", est_stt, act_stt),
        ("exchange_txn", est_exch, act_exch),
        ("sebi_fee", est_sebi, act_sebi),
        ("stamp_duty", est_stamp, act_stamp),
        ("gst", est_gst, act_gst),
    )
    print(
        f"schedule date={args.trade_date} stt_ppm={costs.stt_sell_ppm} "
        f"exch_ppm={costs.exchange_txn_ppm} (day-level combined-turnover estimate)"
    )
    for label, est_p, actual_p in rows:
        extra = ""
        if label == "stt":
            extra = f" nearest_rupee={ref_stt_rupee / 100:.2f}"
        elif label == "stamp_duty":
            extra = f" nearest_rupee={ref_stamp_rupee / 100:.2f}"
        if actual_p is None:
            print(f"{label:12s} est_inr={est_p / 100:8.2f}{extra}")
        else:
            diff_p = actual_p - est_p
            print(
                f"{label:12s} est_inr={est_p / 100:8.2f} "
                f"actual_inr={actual_p / 100:8.2f} diff_inr={diff_p / 100:+7.2f}{extra}"
            )
    actual_vals = [r[2] for r in rows]
    if all(v is not None for v in actual_vals):
        act_total = sum(v for v in actual_vals if v is not None)
        diff_total = act_total - est_total
        print(
            f"{'total':12s} est_inr={est_total / 100:8.2f} "
            f"actual_inr={act_total / 100:8.2f} diff_inr={diff_total / 100:+7.2f}"
        )
        if tol_p is not None and abs(diff_total) > tol_p:
            print(
                f"error=FEE_DIFF_EXCEEDS_TOLERANCE diff_inr={diff_total / 100:+.2f} "
                f"tol_inr={tol_p / 100:.2f}",
                file=sys.stderr,
            )
            return 2
    else:
        print(f"{'total':12s} est_inr={est_total / 100:8.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
