from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

from algotrader.costs import round_to_tick
from algotrader.models import (
    IntentType,
    OptionContract,
    OrderIntent,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
)


class WatchStatus(StrEnum):
    WATCHING = "WATCHING"
    ORDER_RESTING = "ORDER_RESTING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


@dataclass(frozen=True, slots=True)
class DynamicEntryConfig:
    """Parameters for dynamic dip-trailing BUY STOPLOSS_LIMIT entry on BSE BFO."""

    rebound_bps: int = 500  # Trigger sits 5% above lowest seen LTP
    min_rebound_ticks: int = 2
    buy_limit_buffer_bps: int = 200  # Limit buffer 2% above trigger price
    buy_limit_min_ticks: int = 2
    max_entry_price_paise: int = 0  # 0 disables ceiling; >0 caps max buy price
    min_entry_price_paise: int = 500  # Rs 5 floor (avoids chasing dead penny wings)
    step_ticks: int = 2  # Min downward ticks before modifying exchange trigger
    modify_cooldown_ns: int = 500_000_000  # 500ms cooldown protects <10 OPS cap
    entry_end_sec: int = 9 * 3600 + 30 * 60
    cancel_on_floor_breach: bool = True

    def __post_init__(self) -> None:
        if not (0 <= self.rebound_bps < 10_000):
            raise ValueError(f"rebound_bps must be in [0, 10000), got {self.rebound_bps}")
        if self.min_rebound_ticks < 1 or self.buy_limit_min_ticks < 1:
            raise ValueError("min_rebound_ticks and buy_limit_min_ticks must be >= 1")
        if not (0 <= self.buy_limit_buffer_bps < 10_000):
            raise ValueError("buy_limit_buffer_bps must be in [0, 10000)")
        if self.max_entry_price_paise < 0 or self.min_entry_price_paise <= 0:
            raise ValueError("Invalid min/max entry price bounds")
        if (
            self.max_entry_price_paise > 0
            and self.max_entry_price_paise < self.min_entry_price_paise
        ):
            raise ValueError("max_entry_price_paise must be >= min_entry_price_paise")
        if self.step_ticks < 1 or self.modify_cooldown_ns < 0:
            raise ValueError("step_ticks >= 1 and modify_cooldown_ns >= 0 required")


@dataclass(frozen=True, slots=True)
class LegEntryWatch:
    """Immutable state tracking one option leg's dynamic downward-trailing buy stop."""

    contract: OptionContract
    qty: int
    status: WatchStatus
    lowest_ltp_paise: int = 0
    trigger_paise: int = 0
    limit_paise: int = 0
    order_id: str | None = None
    last_modify_ts_ns: int = -1
    filled_qty: int = 0
    avg_fill_paise: int = 0
    order_triggered: bool = False


def compute_buy_stop_prices(
    lowest_ltp_paise: int,
    tick_size_paise: int,
    cfg: DynamicEntryConfig,
) -> tuple[int, int] | None:
    """Compute (trigger_paise, limit_paise) strictly above lowest_ltp and under ceiling.

    Returns None if a legal BUY STOPLOSS_LIMIT cannot fit beneath max_entry_price_paise.
    """
    if lowest_ltp_paise <= 0 or tick_size_paise <= 0:
        return None
    bps_rebound = (lowest_ltp_paise * cfg.rebound_bps) // 10_000
    min_rebound = cfg.min_rebound_ticks * tick_size_paise
    raw_trigger = lowest_ltp_paise + max(bps_rebound, min_rebound)
    trigger = round_to_tick(raw_trigger, tick_size_paise, mode="up")
    if trigger <= lowest_ltp_paise:
        trigger = lowest_ltp_paise + tick_size_paise

    if cfg.max_entry_price_paise > 0 and trigger > cfg.max_entry_price_paise:
        return None

    bps_buf = (trigger * cfg.buy_limit_buffer_bps) // 10_000
    min_buf = cfg.buy_limit_min_ticks * tick_size_paise
    raw_limit = trigger + max(bps_buf, min_buf)
    limit = round_to_tick(raw_limit, tick_size_paise, mode="up")
    if cfg.max_entry_price_paise > 0 and limit > cfg.max_entry_price_paise:
        clamped = round_to_tick(cfg.max_entry_price_paise, tick_size_paise, mode="down")
        min_required = trigger + cfg.buy_limit_min_ticks * tick_size_paise
        if clamped < min_required:
            return None
        limit = clamped
    return trigger, limit


class DynamicBuyWatchEngine:
    """Pure state machine: ratchet BUY STOPLOSS_LIMIT downward on dips, buy on rebound."""

    def __init__(self, config: DynamicEntryConfig) -> None:
        self._cfg = config

    def start_watch(
        self,
        contract: OptionContract,
        qty: int,
        initial_ltp_paise: int = 0,
    ) -> LegEntryWatch:
        if qty <= 0 or qty % contract.lot_size != 0:
            raise ValueError(f"qty ({qty}) must be a positive multiple of {contract.lot_size}")
        if qty > contract.freeze_qty:
            raise ValueError(
                f"qty ({qty}) exceeds BFO freeze_qty ({contract.freeze_qty}); slice before watching"
            )
        return LegEntryWatch(
            contract=contract,
            qty=qty,
            status=WatchStatus.WATCHING,
            lowest_ltp_paise=max(0, initial_ltp_paise),
        )

    def attach_order_id(self, watch: LegEntryWatch, order_id: str) -> LegEntryWatch:
        if not order_id or watch.status in (
            WatchStatus.FILLED,
            WatchStatus.CANCELLED,
            WatchStatus.EXPIRED,
        ):
            return watch
        return replace(watch, order_id=order_id, status=WatchStatus.ORDER_RESTING)

    def rollback_modify(
        self,
        prev_watch: LegEntryWatch,
        lowest_ltp_paise: int,
        *,
        failed_ts_ns: int = -1,
    ) -> LegEntryWatch:
        """Restore prior exchange-side trigger/limit while retaining low & cooldown."""
        kept_low = (
            min(prev_watch.lowest_ltp_paise, lowest_ltp_paise)
            if prev_watch.lowest_ltp_paise > 0 and lowest_ltp_paise > 0
            else (lowest_ltp_paise or prev_watch.lowest_ltp_paise)
        )
        kept_ts = max(prev_watch.last_modify_ts_ns, failed_ts_ns)
        return replace(prev_watch, lowest_ltp_paise=kept_low, last_modify_ts_ns=kept_ts)

    def check_expiry(
        self,
        watch: LegEntryWatch,
        now_ist_sec: int,
    ) -> tuple[LegEntryWatch, tuple[OrderIntent, ...]]:
        """Clock-driven window expiry so silent feeds never leave resting BUY stops alive."""
        if watch.status in (WatchStatus.WATCHING, WatchStatus.ORDER_RESTING) and (
            now_ist_sec >= self._cfg.entry_end_sec
        ):
            return self.force_cancel(watch, reason="ENTRY_WINDOW_EXPIRED", expired=True)
        return watch, ()

    def force_cancel(
        self,
        watch: LegEntryWatch,
        reason: str = "ENTRY_CANCELLED",
        *,
        expired: bool = False,
    ) -> tuple[LegEntryWatch, tuple[OrderIntent, ...]]:
        if watch.status in (WatchStatus.FILLED, WatchStatus.CANCELLED, WatchStatus.EXPIRED):
            return watch, ()
        next_status = WatchStatus.EXPIRED if expired else WatchStatus.CANCELLED
        if watch.status is WatchStatus.ORDER_RESTING and watch.order_id is not None:
            intent = OrderIntent(
                intent_type=IntentType.CANCEL_ORDER,
                leg_side=watch.contract.option_type,
                contract=watch.contract,
                transaction_type=Side.BUY,
                variety=OrderVariety.STOPLOSS,
                order_type=OrderType.STOPLOSS_LIMIT,
                qty=watch.qty,
                order_id=watch.order_id,
                reason=reason,
            )
            return replace(watch, status=next_status), (intent,)
        return replace(watch, status=next_status), ()

    def on_tick(
        self,
        watch: LegEntryWatch,
        ltp_paise: int,
        ts_ns: int,
        ist_sec_of_day: int,
    ) -> tuple[LegEntryWatch, tuple[OrderIntent, ...]]:
        if watch.status not in (WatchStatus.WATCHING, WatchStatus.ORDER_RESTING):
            return watch, ()
        if ltp_paise <= 0:
            return watch, ()
        if ist_sec_of_day >= self._cfg.entry_end_sec:
            return self.force_cancel(watch, reason="ENTRY_WINDOW_EXPIRED", expired=True)

        if ltp_paise < self._cfg.min_entry_price_paise:
            if self._cfg.cancel_on_floor_breach and watch.status is WatchStatus.ORDER_RESTING:
                return self.force_cancel(watch, reason="BELOW_MIN_PREMIUM_FLOOR")
            return watch, ()

        new_low = (
            ltp_paise
            if watch.lowest_ltp_paise <= 0 or ltp_paise < watch.lowest_ltp_paise
            else watch.lowest_ltp_paise
        )
        prices = compute_buy_stop_prices(new_low, watch.contract.tick_size_paise, self._cfg)
        if prices is None:
            return (
                replace(watch, lowest_ltp_paise=new_low)
                if new_low != watch.lowest_ltp_paise
                else watch
            ), ()

        new_trigger, new_limit = prices
        # BSE BFO rule: BUY STOPLOSS_LIMIT trigger must remain strictly above current LTP.
        if new_trigger <= ltp_paise:
            return (
                replace(watch, lowest_ltp_paise=new_low)
                if new_low != watch.lowest_ltp_paise
                else watch
            ), ()

        if watch.status is WatchStatus.WATCHING:
            intent = OrderIntent(
                intent_type=IntentType.PLACE_ENTRY,
                leg_side=watch.contract.option_type,
                contract=watch.contract,
                transaction_type=Side.BUY,
                variety=OrderVariety.STOPLOSS,
                order_type=OrderType.STOPLOSS_LIMIT,
                qty=watch.qty,
                price_paise=new_limit,
                trigger_paise=new_trigger,
                reason="DYNAMIC_BUY_STOP_PLACE",
            )
            return (
                replace(
                    watch,
                    status=WatchStatus.ORDER_RESTING,
                    lowest_ltp_paise=new_low,
                    trigger_paise=new_trigger,
                    limit_paise=new_limit,
                    last_modify_ts_ns=ts_ns,
                ),
                (intent,),
            )

        step_paise = self._cfg.step_ticks * watch.contract.tick_size_paise
        cooled_down = watch.last_modify_ts_ns < 0 or (
            ts_ns >= watch.last_modify_ts_ns
            and (ts_ns - watch.last_modify_ts_ns) >= self._cfg.modify_cooldown_ns
        )
        if (
            not watch.order_triggered
            and new_trigger <= watch.trigger_paise - step_paise
            and cooled_down
            and watch.order_id
        ):
            intent = OrderIntent(
                intent_type=IntentType.MODIFY_ENTRY,
                leg_side=watch.contract.option_type,
                contract=watch.contract,
                transaction_type=Side.BUY,
                variety=OrderVariety.STOPLOSS,
                order_type=OrderType.STOPLOSS_LIMIT,
                qty=watch.qty,
                price_paise=new_limit,
                trigger_paise=new_trigger,
                order_id=watch.order_id,
                reason="DYNAMIC_BUY_STOP_LOWER",
            )
            return (
                replace(
                    watch,
                    lowest_ltp_paise=new_low,
                    trigger_paise=new_trigger,
                    limit_paise=new_limit,
                    last_modify_ts_ns=ts_ns,
                ),
                (intent,),
            )

        return (
            replace(watch, lowest_ltp_paise=new_low) if new_low != watch.lowest_ltp_paise else watch
        ), ()

    def on_order_update(self, watch: LegEntryWatch, update: OrderUpdate) -> LegEntryWatch:
        if watch.order_id is None or update.order_id != watch.order_id:
            return watch
        if update.status is OrderStatus.OPEN:
            return replace(
                watch,
                order_triggered=True,
                filled_qty=max(watch.filled_qty, update.filled_qty),
                avg_fill_paise=(
                    update.avg_price_paise if update.avg_price_paise > 0 else watch.avg_fill_paise
                ),
            )
        if update.status is OrderStatus.COMPLETE or (
            update.status in (OrderStatus.CANCELLED, OrderStatus.REJECTED) and update.filled_qty > 0
        ):
            if update.filled_qty > 0 and update.avg_price_paise <= 0:
                return watch
            qty = update.filled_qty if update.filled_qty > 0 else watch.qty
            return replace(
                watch,
                status=WatchStatus.FILLED,
                filled_qty=qty,
                avg_fill_paise=update.avg_price_paise,
            )
        if update.status in (OrderStatus.CANCELLED, OrderStatus.REJECTED):
            if watch.filled_qty > 0:
                return watch
            return replace(watch, status=WatchStatus.CANCELLED, order_id=None)
        return watch
