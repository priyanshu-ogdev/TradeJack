from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from enum import StrEnum

from algotrader.costs import round_to_tick
from algotrader.models import (
    IntentType,
    OptionContract,
    OptionType,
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
    CANCEL_PENDING = "CANCEL_PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


_TERMINAL_WATCH_STATUSES = (WatchStatus.FILLED, WatchStatus.CANCELLED, WatchStatus.EXPIRED)
_ACTIVE_WATCH_STATUSES = (WatchStatus.WATCHING, WatchStatus.ORDER_RESTING)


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
    pending_cancel_reason: str = ""
    filled_value_paise: int = 0
    cancel_is_expiry: bool = False
    ambiguous_place: bool = False
    pending_place_tag: str = ""
    retired_order_ids: tuple[str, ...] = ()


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
        if (
            not order_id
            or watch.status in _TERMINAL_WATCH_STATUSES
            or order_id in watch.retired_order_ids
        ):
            return watch
        if watch.status is WatchStatus.CANCEL_PENDING:
            return (
                replace(watch, order_id=order_id, pending_place_tag="", ambiguous_place=False)
                if watch.order_id is None
                else watch
            )
        return replace(
            watch,
            order_id=order_id,
            status=WatchStatus.ORDER_RESTING,
            pending_place_tag="",
            ambiguous_place=False,
        )

    def rollback_place(
        self,
        watch: LegEntryWatch,
        *,
        failed_ts_ns: int = -1,
    ) -> LegEntryWatch:
        """Restore WATCHING after a definite place failure while retaining low & cooldown."""
        if (
            watch.status in (*_TERMINAL_WATCH_STATUSES, WatchStatus.CANCEL_PENDING)
            or watch.filled_qty > 0
        ):
            return watch
        return replace(
            watch,
            status=WatchStatus.WATCHING,
            trigger_paise=0,
            limit_paise=0,
            order_id=None,
            order_triggered=False,
            pending_place_tag="",
            ambiguous_place=False,
            last_modify_ts_ns=max(watch.last_modify_ts_ns, failed_ts_ns),
        )

    def reset_monotonic_timers(self, watch: LegEntryWatch) -> LegEntryWatch:
        """Clear monotonic nanosecond cooldown timestamps for restart/reboot safety."""
        if watch.last_modify_ts_ns == -1:
            return watch
        return replace(watch, last_modify_ts_ns=-1)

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
        *,
        confirm_immediately: bool = True,
    ) -> tuple[LegEntryWatch, tuple[OrderIntent, ...]]:
        """Clock-driven window expiry so silent feeds never leave resting BUY stops alive."""
        if watch.status in _ACTIVE_WATCH_STATUSES and now_ist_sec >= self._cfg.entry_end_sec:
            return self.force_cancel(
                watch,
                reason="ENTRY_WINDOW_EXPIRED",
                expired=True,
                confirm_immediately=confirm_immediately,
            )
        return watch, ()

    def force_cancel(
        self,
        watch: LegEntryWatch,
        reason: str = "ENTRY_CANCELLED",
        *,
        expired: bool = False,
        confirm_immediately: bool = True,
    ) -> tuple[LegEntryWatch, tuple[OrderIntent, ...]]:
        if watch.status in (*_TERMINAL_WATCH_STATUSES, WatchStatus.CANCEL_PENDING):
            return watch, ()
        terminal_status = WatchStatus.EXPIRED if expired else WatchStatus.CANCELLED
        if watch.status is WatchStatus.ORDER_RESTING:
            if watch.order_id is None:
                # Ambiguous resting order without an attached order_id must be reconciled first.
                return (
                    replace(
                        watch,
                        status=WatchStatus.CANCEL_PENDING,
                        pending_cancel_reason=reason,
                        cancel_is_expiry=expired,
                    ),
                    (),
                )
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
            if confirm_immediately and watch.filled_qty <= 0:
                return (
                    replace(
                        watch,
                        status=terminal_status,
                        pending_cancel_reason="",
                        cancel_is_expiry=expired,
                    ),
                    (intent,),
                )
            return (
                replace(
                    watch,
                    status=WatchStatus.CANCEL_PENDING,
                    pending_cancel_reason=reason,
                    cancel_is_expiry=expired,
                ),
                (intent,),
            )
        return (
            replace(
                watch,
                status=terminal_status,
                pending_cancel_reason="",
                cancel_is_expiry=expired,
            ),
            (),
        )

    def on_tick(
        self,
        watch: LegEntryWatch,
        ltp_paise: int,
        ts_ns: int,
        ist_sec_of_day: int,
        *,
        is_rest_fallback: bool = False,
        confirm_immediately: bool = True,
    ) -> tuple[LegEntryWatch, tuple[OrderIntent, ...]]:
        if is_rest_fallback or ltp_paise <= 0 or watch.status not in _ACTIVE_WATCH_STATUSES:
            return watch, ()
        if ist_sec_of_day >= self._cfg.entry_end_sec:
            return self.force_cancel(
                watch,
                reason="ENTRY_WINDOW_EXPIRED",
                expired=True,
                confirm_immediately=confirm_immediately,
            )

        if ltp_paise < self._cfg.min_entry_price_paise:
            if self._cfg.cancel_on_floor_breach and watch.status is WatchStatus.ORDER_RESTING:
                return self.force_cancel(
                    watch,
                    reason="BELOW_MIN_PREMIUM_FLOOR",
                    confirm_immediately=confirm_immediately,
                )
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

        step_paise = self._cfg.step_ticks * watch.contract.tick_size_paise
        cooled_down = watch.last_modify_ts_ns < 0 or (
            ts_ns >= watch.last_modify_ts_ns
            and (ts_ns - watch.last_modify_ts_ns) >= self._cfg.modify_cooldown_ns
        )
        if watch.status is WatchStatus.WATCHING:
            if not cooled_down:
                return (
                    replace(watch, lowest_ltp_paise=new_low)
                    if new_low != watch.lowest_ltp_paise
                    else watch
                ), ()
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
        if update.token and update.token != watch.contract.token:
            return watch
        if watch.status is WatchStatus.FILLED:
            return watch
        if update.status is OrderStatus.OPEN:
            new_qty = max(watch.filled_qty, update.filled_qty)
            accept_avg = update.avg_price_paise > 0 and (
                update.filled_qty >= watch.filled_qty or watch.avg_fill_paise <= 0
            )
            eff_avg = update.avg_price_paise if accept_avg else watch.avg_fill_paise
            new_val = (
                new_qty * eff_avg
                if accept_avg and new_qty > 0
                else (
                    max(watch.filled_value_paise, new_qty * eff_avg)
                    if new_qty > 0 and eff_avg > 0
                    else watch.filled_value_paise
                )
            )
            return replace(
                watch,
                order_triggered=True,
                filled_qty=new_qty,
                avg_fill_paise=eff_avg,
                filled_value_paise=new_val,
            )
        if update.status is OrderStatus.COMPLETE or (
            update.status in (OrderStatus.CANCELLED, OrderStatus.REJECTED) and update.filled_qty > 0
        ):
            eff_qty = max(watch.filled_qty, update.filled_qty)
            if update.filled_qty > watch.filled_qty and update.avg_price_paise <= 0:
                return watch
            accept_avg = update.avg_price_paise > 0 and (
                update.filled_qty >= watch.filled_qty or watch.avg_fill_paise <= 0
            )
            eff_avg = update.avg_price_paise if accept_avg else watch.avg_fill_paise
            if (eff_qty > 0 or update.status is OrderStatus.COMPLETE) and eff_avg <= 0:
                return watch
            qty = eff_qty if eff_qty > 0 else watch.qty
            new_val = qty * eff_avg if eff_avg > 0 else watch.filled_value_paise
            return replace(
                watch,
                status=WatchStatus.FILLED,
                filled_qty=qty,
                avg_fill_paise=eff_avg,
                filled_value_paise=new_val,
                pending_cancel_reason="",
            )
        if update.status in (OrderStatus.CANCELLED, OrderStatus.REJECTED):
            return self._handle_cancelled_update(watch, update)
        return watch

    @staticmethod
    def _handle_cancelled_update(watch: LegEntryWatch, update: OrderUpdate) -> LegEntryWatch:
        if watch.filled_qty > 0:
            return watch
        retired = (
            watch.retired_order_ids
            if update.order_id in watch.retired_order_ids
            else (*watch.retired_order_ids, update.order_id)
        )
        terminal = WatchStatus.EXPIRED if watch.cancel_is_expiry else WatchStatus.CANCELLED
        return replace(
            watch,
            status=terminal,
            order_id=None,
            pending_cancel_reason="",
            retired_order_ids=retired,
        )


def _parse_strict_int(raw: object, name: str) -> int:
    if isinstance(raw, bool) or raw is None or raw == "":
        raise ValueError(f"Invalid integer field {name}")
    return int(str(raw))


def _parse_strict_bool(raw: object, name: str) -> bool:
    if not isinstance(raw, bool):
        raise ValueError(f"Invalid boolean field {name}")
    return raw


def _contract_from_dict(raw: Mapping[str, object]) -> OptionContract:
    symbol = str(raw["symbol"]).strip()
    token = str(raw["token"]).strip()
    expiry = str(raw["expiry"]).strip()
    exchange = str(raw.get("exchange", "BFO")).strip().upper()
    lot_size = _parse_strict_int(raw["lot_size"], "lot_size")
    tick_size_paise = _parse_strict_int(raw["tick_size_paise"], "tick_size_paise")
    freeze_qty = _parse_strict_int(raw.get("freeze_qty", 1000), "freeze_qty")
    strike_paise = _parse_strict_int(raw["strike_paise"], "strike_paise")
    if (
        not symbol
        or not token
        or not expiry
        or exchange != "BFO"
        or lot_size <= 0
        or tick_size_paise <= 0
        or freeze_qty < lot_size
        or strike_paise <= 0
    ):
        raise ValueError("Invalid persisted BFO contract invariants")
    return OptionContract(
        symbol=symbol,
        token=token,
        expiry=expiry,
        strike_paise=strike_paise,
        option_type=OptionType(str(raw["option_type"])),
        lot_size=lot_size,
        tick_size_paise=tick_size_paise,
        exchange=exchange,
        freeze_qty=freeze_qty,
    )


def watch_to_dict(watch: LegEntryWatch) -> dict[str, object]:
    """Serialize a LegEntryWatch into a JSON-compatible dictionary."""
    data = asdict(watch)
    data["status"] = watch.status.value
    data["contract"]["option_type"] = watch.contract.option_type.value
    data["retired_order_ids"] = list(watch.retired_order_ids)
    return data


def _parse_retired_oids(raw: Mapping[str, object], order_id: str | None) -> tuple[str, ...]:
    retired_raw = raw.get("retired_order_ids", [])
    if not isinstance(retired_raw, list) or not all(isinstance(x, str) and x for x in retired_raw):
        raise ValueError("Invalid retired_order_ids field")
    if order_id is not None and order_id in retired_raw:
        raise ValueError("Persisted order_id cannot appear in retired_order_ids")
    return tuple(retired_raw)


def _validate_watch_fields(
    qty: int,
    contract: OptionContract,
    status: WatchStatus,
    lowest_ltp_paise: int,
    trigger_paise: int,
    limit_paise: int,
    last_modify_ts_ns: int,
    filled_qty: int,
    avg_fill_paise: int,
    filled_value_paise: int,
) -> None:
    if qty <= 0 or qty % contract.lot_size != 0 or qty > contract.freeze_qty:
        raise ValueError("Invalid persisted watch qty invariants")
    if (
        lowest_ltp_paise < 0
        or trigger_paise < 0
        or limit_paise < 0
        or filled_qty < 0
        or filled_qty > qty
        or avg_fill_paise < 0
        or filled_value_paise < 0
        or last_modify_ts_ns < -1
    ):
        raise ValueError("Invalid persisted watch numeric invariants")
    if trigger_paise > 0 and limit_paise < trigger_paise:
        raise ValueError("Invalid persisted BUY SL limit below trigger")
    if status in (WatchStatus.CANCELLED, WatchStatus.EXPIRED) and filled_qty > 0:
        raise ValueError("Persisted cancelled/expired watch cannot hold filled_qty > 0")
    if status is WatchStatus.FILLED and (filled_qty <= 0 or avg_fill_paise <= 0):
        raise ValueError("Persisted FILLED watch requires positive filled_qty and avg_fill_paise")


def watch_from_dict(raw: Mapping[str, object]) -> LegEntryWatch:
    """Deserialize and validate a persisted LegEntryWatch payload."""
    contract_raw = raw["contract"]
    if not isinstance(contract_raw, Mapping):
        raise ValueError("Invalid persisted watch contract payload")
    contract = _contract_from_dict(contract_raw)
    qty = _parse_strict_int(raw["qty"], "qty")
    status = WatchStatus(str(raw["status"]))
    lowest_ltp_paise = _parse_strict_int(raw.get("lowest_ltp_paise", 0), "lowest_ltp_paise")
    trigger_paise = _parse_strict_int(raw.get("trigger_paise", 0), "trigger_paise")
    limit_paise = _parse_strict_int(raw.get("limit_paise", 0), "limit_paise")
    last_modify_ts_ns = _parse_strict_int(raw.get("last_modify_ts_ns", -1), "last_modify_ts_ns")
    filled_qty = _parse_strict_int(raw.get("filled_qty", 0), "filled_qty")
    avg_fill_paise = _parse_strict_int(raw.get("avg_fill_paise", 0), "avg_fill_paise")
    filled_value_paise = _parse_strict_int(raw.get("filled_value_paise", 0), "filled_value_paise")
    order_triggered = _parse_strict_bool(raw.get("order_triggered", False), "order_triggered")
    cancel_is_expiry = _parse_strict_bool(raw.get("cancel_is_expiry", False), "cancel_is_expiry")
    _validate_watch_fields(
        qty,
        contract,
        status,
        lowest_ltp_paise,
        trigger_paise,
        limit_paise,
        last_modify_ts_ns,
        filled_qty,
        avg_fill_paise,
        filled_value_paise,
    )
    order_id_raw = raw.get("order_id")
    order_id = str(order_id_raw) if isinstance(order_id_raw, str) and order_id_raw else None
    pending_reason_raw = raw.get("pending_cancel_reason", "")
    if not isinstance(pending_reason_raw, str):
        raise ValueError("Invalid pending_cancel_reason field")
    ambiguous_place = _parse_strict_bool(raw.get("ambiguous_place", False), "ambiguous_place")
    pending_place_tag_raw = raw.get("pending_place_tag", "")
    if not isinstance(pending_place_tag_raw, str):
        raise ValueError("Invalid pending_place_tag field")
    retired_oids = _parse_retired_oids(raw, order_id)
    return LegEntryWatch(
        contract=contract,
        qty=qty,
        status=status,
        lowest_ltp_paise=lowest_ltp_paise,
        trigger_paise=trigger_paise,
        limit_paise=limit_paise,
        order_id=order_id,
        last_modify_ts_ns=last_modify_ts_ns,
        filled_qty=filled_qty,
        avg_fill_paise=avg_fill_paise,
        order_triggered=order_triggered,
        pending_cancel_reason=pending_reason_raw,
        filled_value_paise=filled_value_paise,
        cancel_is_expiry=cancel_is_expiry,
        ambiguous_place=ambiguous_place,
        pending_place_tag=pending_place_tag_raw,
        retired_order_ids=retired_oids,
    )
