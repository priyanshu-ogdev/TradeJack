#!/usr/bin/env python3
"""Pre-trade on-the-spot Strangle Decision Card & dynamic buy-stop preview (pure stdlib)."""

from __future__ import annotations

import argparse
from datetime import date

from algotrader.config import CostConfig
from algotrader.decision_math import (
    compute_dynamic_buy_stop_preview,
    compute_strangle_decision_card,
)
from algotrader.dynamic_entry import DynamicEntryConfig
from algotrader.move_gate import compute_strangle_breakeven_metrics, is_sensex_weekly_expiry_day
from algotrader.runtime import now_ist_datetime


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute post-charge TradeJack pre-trade decision card")
    p.add_argument("--spot", type=float, required=True, help="Current Sensex spot (INR/pts)")
    p.add_argument("--ce-strike", type=float, required=True, help="OTM Call strike")
    p.add_argument("--pe-strike", type=float, required=True, help="OTM Put strike")
    p.add_argument("--ce-price", type=float, required=True, help="CE buy price (INR)")
    p.add_argument("--pe-price", type=float, required=True, help="PE buy price (INR)")
    p.add_argument("--lots", type=int, default=1)
    p.add_argument("--lot-size", type=int, default=20, help="20 (Dec 2026) or 25 (Jan 2027+)")
    p.add_argument("--freeze-qty", type=int, default=1000)
    p.add_argument("--sl-pct", type=float, default=0.50)
    p.add_argument("--sl-limit-buffer-bps", type=int, default=500)
    p.add_argument("--dte-days", type=float, default=2.0, help="Time to expiry in calendar days")
    p.add_argument("--expected-exc-bps", type=float, default=0.0, help="Optional move-gate exp bps")
    p.add_argument("--max-combined-premium-inr", type=float, default=20_000.0)
    p.add_argument("--trade-date", default=None, help="YYYY-MM-DD (default: today IST)")
    p.add_argument("--dyn-rebound-bps", type=int, default=0, help=">0 prints dip-trailing preview")
    p.add_argument("--dyn-buy-limit-buffer-bps", type=int, default=200)
    p.add_argument("--dyn-max-entry-price-inr", type=float, default=0.0)
    p.add_argument("--dyn-min-entry-price-inr", type=float, default=5.0)
    return p


def main() -> int:
    args = _build_parser().parse_args()
    trade_d = date.fromisoformat(args.trade_date) if args.trade_date else now_ist_datetime().date()
    t_years = max(args.dte_days, 0.001) / 365.0
    card = compute_strangle_decision_card(
        trade_d,
        round(args.spot * 100),
        round(args.ce_strike * 100),
        round(args.pe_strike * 100),
        round(args.ce_price * 100),
        round(args.pe_price * 100),
        args.lots,
        args.lot_size,
        CostConfig(),
        freeze_qty=args.freeze_qty,
        sl_pct=args.sl_pct,
        sl_limit_buffer_bps=args.sl_limit_buffer_bps,
        t_years=t_years,
        max_combined_premium_paise=round(args.max_combined_premium_inr * 100),
    )
    is_exp = is_sensex_weekly_expiry_day(trade_d)
    hard_exit = "12:00:00 IST" if is_exp else "15:10:00 IST"
    prem_bps, be_ratio = compute_strangle_breakeven_metrics(
        round(args.spot * 100),
        round(args.ce_price * 100),
        round(args.pe_price * 100),
        args.expected_exc_bps,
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
        f"one_sl_one_cost_inr={card.one_sl_one_cost_net_paise / 100:.2f} "
        f"full_wipeout_inr={card.full_wipeout_loss_paise / 100:.2f}"
    )
    print(
        f"upper_be={card.upper_breakeven_paise / 100:.2f} (+{card.required_up_bps:.1f} bps) "
        f"lower_be={card.lower_breakeven_paise / 100:.2f} (-{card.required_down_bps:.1f} bps) "
        f"comb_prem_bps={prem_bps:.1f} be_ratio={be_ratio:.2f}"
    )
    ce_iv_s = f"{card.ce_iv:.1%}" if card.ce_iv is not None else "n/a"
    pe_iv_s = f"{card.pe_iv:.1%}" if card.pe_iv is not None else "n/a"
    print(
        f"ce_iv={ce_iv_s} pe_iv={pe_iv_s} delta={card.net_delta:+.3f} "
        f"gamma={card.net_gamma:.5f} vega_1pct_inr={card.net_vega_per_1pct_inr:+.2f} "
        f"theta_15m_inr={card.theta_per_15m_inr:+.2f} theta_1h_inr={card.theta_per_hour_inr:+.2f}"
    )
    if args.dyn_rebound_bps > 0:
        dcfg = DynamicEntryConfig(
            rebound_bps=args.dyn_rebound_bps,
            buy_limit_buffer_bps=args.dyn_buy_limit_buffer_bps,
            max_entry_price_paise=round(args.dyn_max_entry_price_inr * 100),
            min_entry_price_paise=round(args.dyn_min_entry_price_inr * 100),
        )
        print("--- dynamic_buy_stop preview (CE price anchor) ---")
        for step in compute_dynamic_buy_stop_preview(round(args.ce_price * 100), dcfg):
            trig_s = f"{step.trigger_paise / 100:.2f}" if step.trigger_paise else "-"
            lim_s = f"{step.limit_paise / 100:.2f}" if step.limit_paise else "-"
            print(
                f"dip={step.dip_pct:4.0f}% low={step.low_ltp_paise / 100:6.2f} "
                f"trigger={trig_s} limit={lim_s} status={step.status}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
