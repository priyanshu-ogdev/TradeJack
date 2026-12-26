from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from algotrader.costs import round_to_tick
from algotrader.models import DepthLevel, Side

__all__ = [
    "DepthLevel",
    "PaperExecutionStats",
    "PaperSimConfig",
    "apply_size_impact_paise",
    "walk_order_book",
]


@dataclass(frozen=True, slots=True)
class PaperSimConfig:
    """Realism controls bringing PaperBroker execution close to live BSE BFO."""

    order_latency_ns: int = 0
    cancel_latency_ns: int = 0
    impact_bps_per_lot: int = 0
    residual_sweep_bps: int = 0
    half_spread_fallback_bps: int = 0
    post_trigger_slippage_ticks: int = 0
    depth_book_enabled: bool = False
    require_trade_through_for_limit: bool = False
    validate_bfo_rules: bool = False
    reject_market_orders: bool = False
    max_ops: int | None = None
    id_prefix: str = ""

    def __post_init__(self) -> None:
        if self.order_latency_ns < 0 or self.cancel_latency_ns < 0:
            raise ValueError("Latency settings must be non-negative")
        if (
            self.impact_bps_per_lot < 0
            or self.residual_sweep_bps < 0
            or self.half_spread_fallback_bps < 0
            or self.post_trigger_slippage_ticks < 0
        ):
            raise ValueError("Impact, spread, and slippage settings must be non-negative")
        if self.max_ops is not None and not (1 <= self.max_ops <= 9):
            raise ValueError(f"max_ops must be in [1, 9], got {self.max_ops}")

    @classmethod
    def realistic_live(
        cls,
        *,
        latency_ms: int = 350,
        cancel_latency_ms: int = 300,
        id_prefix: str = "",
    ) -> PaperSimConfig:
        """Preset matching observed Angel One SmartAPI v2 RTT & BFO option impact."""
        return cls(
            order_latency_ns=max(0, latency_ms) * 1_000_000,
            cancel_latency_ns=max(0, cancel_latency_ms) * 1_000_000,
            impact_bps_per_lot=15,
            residual_sweep_bps=100,
            half_spread_fallback_bps=150,
            post_trigger_slippage_ticks=2,
            depth_book_enabled=True,
            require_trade_through_for_limit=True,
            validate_bfo_rules=True,
            max_ops=8,
            id_prefix=id_prefix,
        )


@dataclass(frozen=True, slots=True)
class PaperExecutionStats:
    """Realism telemetry summarizing fills, latency, impact, and races."""

    orders_submitted: int
    fills: int
    partial_fills: int
    cancel_races_lost: int
    gap_skips: int
    avg_latency_ms: float
    avg_impact_bps: float
    total_slippage_paise: int


def _compute_sweep_price(
    last_px: int,
    side: Side,
    residual_sweep_bps: int,
    tick_size_paise: int,
) -> int:
    adj = (last_px * residual_sweep_bps) // 10_000
    if residual_sweep_bps > 0 and adj == 0:
        adj = tick_size_paise
    if side is Side.BUY:
        return round_to_tick(last_px + adj, tick_size_paise, mode="up")
    return round_to_tick(max(tick_size_paise, last_px - adj), tick_size_paise, mode="down")


def _level_exceeds_limit(level_px: int, side: Side, limit_paise: int) -> bool:
    if limit_paise <= 0:
        return False
    return (side is Side.BUY and level_px > limit_paise) or (
        side is Side.SELL and level_px < limit_paise
    )


def walk_order_book(
    levels: Sequence[DepthLevel],
    qty: int,
    side: Side,
    *,
    limit_paise: int = 0,
    residual_sweep_bps: int = 0,
    tick_size_paise: int = 5,
) -> tuple[int, int]:
    """Walk 5-level depth to compute (filled_qty, vwap_paise).

    For LIMIT / SL-L orders (limit_paise > 0), only eligible levels up to the limit
    fill, returning partial filled_qty if visible depth runs out. For MARKET orders
    (limit_paise == 0), any quantity exceeding the 5 visible levels fills at the
    worst visible price plus an adverse residual_sweep_bps penalty.
    """
    if limit_paise < 0:
        raise ValueError(f"limit_paise must be >= 0, got {limit_paise}")
    if tick_size_paise <= 0:
        raise ValueError(f"tick_size_paise must be > 0, got {tick_size_paise}")
    if qty <= 0 or not levels:
        return 0, 0
    valid = [lv for lv in levels if lv.price_paise > 0 and lv.qty > 0]
    if not valid:
        return 0, 0
    # Ensure best price first: lowest ask for BUY, highest bid for SELL.
    ordered = sorted(valid, key=lambda lv: lv.price_paise, reverse=(side is Side.SELL))

    remaining = qty
    filled = 0
    value = 0
    last_px = ordered[0].price_paise
    for lv in ordered:
        if remaining <= 0 or _level_exceeds_limit(lv.price_paise, side, limit_paise):
            break
        take = min(remaining, lv.qty)
        filled += take
        value += take * lv.price_paise
        remaining -= take
        last_px = lv.price_paise

    if remaining > 0 and limit_paise == 0:
        sweep_px = _compute_sweep_price(last_px, side, residual_sweep_bps, tick_size_paise)
        filled += remaining
        value += remaining * sweep_px

    if filled <= 0:
        return 0, 0
    vwap = (value + filled - 1) // filled if side is Side.BUY else value // filled
    return filled, vwap


def apply_size_impact_paise(
    price_paise: int,
    qty: int,
    lot_size: int,
    side: Side,
    impact_bps_per_lot: int,
    tick_size_paise: int,
) -> int:
    """Apply extra adverse market impact proportional to order size above 1 lot."""
    if tick_size_paise <= 0:
        raise ValueError(f"tick_size_paise must be > 0, got {tick_size_paise}")
    if impact_bps_per_lot <= 0 or lot_size <= 0 or qty <= lot_size:
        return price_paise
    extra_lots = max(0, (qty - 1) // lot_size)
    adj_bps = extra_lots * impact_bps_per_lot
    adj = (price_paise * adj_bps) // 10_000
    raw = (
        max(tick_size_paise, price_paise + adj)
        if side is Side.BUY
        else max(tick_size_paise, price_paise - adj)
    )
    return round_to_tick(raw, tick_size_paise, mode="up" if side is Side.BUY else "down")
