from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from algotrader.models import Side

if TYPE_CHECKING:
    from algotrader.config import CostConfig


@dataclass(frozen=True, slots=True)
class ChargeBreakdown:
    """Itemized BSE options statutory and brokerage charges in integer paise."""

    brokerage_paise: int = 0
    stt_paise: int = 0
    exchange_fee_paise: int = 0
    sebi_fee_paise: int = 0
    stamp_duty_paise: int = 0
    gst_paise: int = 0

    @property
    def total_paise(self) -> int:
        return (
            self.brokerage_paise
            + self.stt_paise
            + self.exchange_fee_paise
            + self.sebi_fee_paise
            + self.stamp_duty_paise
            + self.gst_paise
        )


def round_to_tick(
    price_paise: int,
    tick_size_paise: int = 5,
    mode: Literal["nearest", "down", "up"] = "nearest",
) -> int:
    """Round an integer price in paise to a valid positive exchange tick increment."""
    if tick_size_paise <= 0:
        raise ValueError(f"tick_size_paise must be > 0, got {tick_size_paise}")
    if mode not in ("nearest", "down", "up"):
        raise ValueError(f"Invalid tick rounding mode: {mode}")
    if price_paise <= tick_size_paise:
        return tick_size_paise

    rem = price_paise % tick_size_paise
    if rem == 0:
        return price_paise

    if mode == "down":
        rounded = price_paise - rem
    elif mode == "up":
        rounded = price_paise + (tick_size_paise - rem)
    else:
        half = tick_size_paise // 2
        if rem > half or (rem == half and tick_size_paise % 2 == 0):
            rounded = price_paise + (tick_size_paise - rem)
        else:
            rounded = price_paise - rem

    return rounded if rounded >= tick_size_paise else tick_size_paise


def compute_sl_limit_paise(
    trigger_paise: int,
    buffer_bps: int,
    min_ticks: int,
    tick_size_paise: int = 5,
) -> int:
    """Compute a tick-aligned SELL SL-Limit execution price below trigger_paise."""
    bps_drop = (trigger_paise * buffer_bps) // 10_000
    min_drop = min_ticks * tick_size_paise
    drop = bps_drop if bps_drop >= min_drop else min_drop
    raw_limit = trigger_paise - drop
    return round_to_tick(raw_limit, tick_size_paise, mode="down")


def compute_order_charges_breakdown(
    side: Side,
    turnover_paise: int,
    config: CostConfig,
    *,
    include_flat_brokerage: bool = True,
) -> ChargeBreakdown:
    """Compute itemized integer BSE options charges (paise) for accounting & tax ledgers.

    Note: STT and stamp duty use per-order floor-paise integer division; actual broker
    contract notes apply day-level nearest-rupee rounding.
    """
    if turnover_paise <= 0:
        return ChargeBreakdown()
    brokerage = config.brokerage_per_order_paise if include_flat_brokerage else 0
    exchange_fee = (turnover_paise * config.exchange_txn_ppm) // 1_000_000
    sebi_fee = (turnover_paise * config.sebi_turnover_ppm) // 1_000_000
    stt = (turnover_paise * config.stt_sell_ppm) // 1_000_000 if side is Side.SELL else 0
    stamp = (turnover_paise * config.stamp_duty_buy_ppm) // 1_000_000 if side is Side.BUY else 0
    gst = ((brokerage + exchange_fee + sebi_fee) * config.gst_bps) // 10_000
    return ChargeBreakdown(
        brokerage_paise=brokerage,
        stt_paise=stt,
        exchange_fee_paise=exchange_fee,
        sebi_fee_paise=sebi_fee,
        stamp_duty_paise=stamp,
        gst_paise=gst,
    )


def compute_order_charges_paise(
    side: Side,
    turnover_paise: int,
    config: CostConfig,
    *,
    include_flat_brokerage: bool = True,
) -> int:
    """Compute exact integer BSE options order charges (paise) including taxes and GST."""
    return compute_order_charges_breakdown(
        side, turnover_paise, config, include_flat_brokerage=include_flat_brokerage
    ).total_paise


def apply_slippage_paise(
    price_paise: int,
    side: Side,
    slippage_bps: int,
    slippage_ticks: int,
    tick_size_paise: int = 5,
) -> int:
    """Apply adverse market-impact slippage in integer paise and align to tick size."""
    bps_adj = (price_paise * slippage_bps) // 10_000
    tick_adj = slippage_ticks * tick_size_paise
    total_adj = bps_adj + tick_adj
    if side is Side.BUY:
        return round_to_tick(price_paise + total_adj, tick_size_paise, mode="up")
    return round_to_tick(price_paise - total_adj, tick_size_paise, mode="down")


def _order_charges_for_count_paise(
    side: Side,
    turnover_paise: int,
    config: CostConfig,
    order_count: int,
) -> int:
    if turnover_paise <= 0:
        return 0
    n = max(1, order_count)
    brokerage = n * config.brokerage_per_order_paise
    exchange_fee = (turnover_paise * config.exchange_txn_ppm) // 1_000_000
    sebi_fee = (turnover_paise * config.sebi_turnover_ppm) // 1_000_000
    stt = (turnover_paise * config.stt_sell_ppm) // 1_000_000 if side is Side.SELL else 0
    stamp = (turnover_paise * config.stamp_duty_buy_ppm) // 1_000_000 if side is Side.BUY else 0
    gst = ((brokerage + exchange_fee + sebi_fee) * config.gst_bps) // 10_000
    return brokerage + stt + exchange_fee + sebi_fee + stamp + gst


def compute_net_breakeven_exit_paise(
    winner_qty: int,
    winner_entry_paise: int,
    loser_entry_qty: int,
    loser_entry_paise: int,
    loser_exit_value_paise: int,
    config: CostConfig,
    *,
    tick_size_paise: int = 5,
    min_net_profit_paise: int = 0,
    winner_buy_orders: int = 1,
    loser_buy_orders: int = 1,
    winner_sell_orders: int = 1,
    loser_sell_orders: int = 1,
) -> int:
    """Solve minimum tick-aligned winner SELL price (paise) covering loser + all charges."""
    if winner_qty <= 0 or winner_entry_paise <= 0:
        return 0
    w_buy_val = winner_qty * winner_entry_paise
    l_buy_val = max(0, loser_entry_qty) * max(0, loser_entry_paise)
    l_sell_val = max(0, loser_exit_value_paise)
    w_buy_chg = _order_charges_for_count_paise(Side.BUY, w_buy_val, config, winner_buy_orders)
    l_buy_chg = _order_charges_for_count_paise(Side.BUY, l_buy_val, config, loser_buy_orders)
    l_sell_chg = (
        _order_charges_for_count_paise(Side.SELL, l_sell_val, config, loser_sell_orders)
        if l_sell_val > 0
        else 0
    )
    target_net = (
        w_buy_val
        + l_buy_val
        - l_sell_val
        + w_buy_chg
        + l_buy_chg
        + l_sell_chg
        + max(0, min_net_profit_paise)
    )
    lo = tick_size_paise
    hi = max(tick_size_paise * 2, ((max(0, target_net) * 2) // winner_qty) + 10_000)
    while lo < hi:
        mid = (lo + hi) // 2
        w_sell_val = mid * winner_qty
        w_sell_chg = _order_charges_for_count_paise(
            Side.SELL, w_sell_val, config, winner_sell_orders
        )
        if w_sell_val - w_sell_chg >= target_net:
            hi = mid
        else:
            lo = mid + 1
    return round_to_tick(lo, tick_size_paise, mode="up")
