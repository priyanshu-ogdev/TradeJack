from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class OptionType(StrEnum):
    CE = "CE"
    PE = "PE"


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderVariety(StrEnum):
    NORMAL = "NORMAL"
    STOPLOSS = "STOPLOSS"


class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOPLOSS_LIMIT = "STOPLOSS_LIMIT"


class OrderStatus(StrEnum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    TRIGGER_PENDING = "TRIGGER_PENDING"
    COMPLETE = "COMPLETE"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class OrderSlot(StrEnum):
    ENTRY = "ENTRY"
    SL = "SL"
    EXIT = "EXIT"


class LegStatus(StrEnum):
    ENTRY_PENDING = "ENTRY_PENDING"
    OPEN = "OPEN"
    EXIT_PENDING = "EXIT_PENDING"
    CLOSED = "CLOSED"


class StranglePhase(StrEnum):
    IDLE = "IDLE"
    ENTERING = "ENTERING"
    ACTIVE_BOTH = "ACTIVE_BOTH"
    CE_STOPPED_PE_ACTIVE = "CE_STOPPED_PE_ACTIVE"
    PE_STOPPED_CE_ACTIVE = "PE_STOPPED_CE_ACTIVE"
    EXITING = "EXITING"
    CLOSED = "CLOSED"
    HALTED = "HALTED"


class ExitReason(StrEnum):
    STOP_LOSS = "STOP_LOSS"
    TRAILING_SL = "TRAILING_SL"
    TARGET_PROFIT = "TARGET_PROFIT"
    GAP_ESCALATION = "GAP_ESCALATION"
    TIME_SQUAREOFF = "TIME_SQUAREOFF"
    ORPHAN_UNWIND = "ORPHAN_UNWIND"
    SL_REJECTED_EXIT = "SL_REJECTED_EXIT"
    STAGNATION_EXIT = "STAGNATION_EXIT"
    COMBINED_SL = "COMBINED_SL"
    MAX_HOLD_EXIT = "MAX_HOLD_EXIT"
    KILL_SWITCH = "KILL_SWITCH"
    MANUAL = "MANUAL"


class IntentType(StrEnum):
    PLACE_ENTRY = "PLACE_ENTRY"
    MODIFY_ENTRY = "MODIFY_ENTRY"
    PLACE_SL = "PLACE_SL"
    MODIFY_SL = "MODIFY_SL"
    CANCEL_ORDER = "CANCEL_ORDER"
    EXIT_MARKET = "EXIT_MARKET"
    EMERGENCY_UNWIND = "EMERGENCY_UNWIND"


@dataclass(frozen=True, slots=True)
class OptionContract:
    symbol: str
    token: str
    expiry: str
    strike_paise: int
    option_type: OptionType
    lot_size: int
    tick_size_paise: int = 5
    exchange: str = "BFO"
    freeze_qty: int = 1000


@dataclass(frozen=True, slots=True)
class DepthLevel:
    """Single bid/ask level from SmartWebSocketV2 mode=3 best-5 depth."""

    price_paise: int
    qty: int


@dataclass(frozen=True, slots=True)
class Tick:
    token: str
    ltp_paise: int
    bid_paise: int
    ask_paise: int
    ts_ns: int
    ist_sec_of_day: int
    bids: tuple[DepthLevel, ...] = ()
    asks: tuple[DepthLevel, ...] = ()
    is_rest_fallback: bool = False
    exchange_ts_ms: int = 0
    open_interest: int = 0
    volume: int = 0
    vwap_paise: int = 0
    total_buy_qty: int = 0
    total_sell_qty: int = 0


@dataclass(frozen=True, slots=True)
class EntryQuotes:
    ce_contract: OptionContract
    pe_contract: OptionContract
    ce_tick: Tick
    pe_tick: Tick
    spot_paise: int


@dataclass(frozen=True, slots=True)
class LegPosition:
    contract: OptionContract
    qty: int
    status: LegStatus
    entry_order_id: str | None = None
    entry_price_paise: int = 0
    highest_ltp_paise: int = 0
    sl_order_id: str | None = None
    sl_trigger_paise: int = 0
    sl_limit_paise: int = 0
    sl_breached_ts_ns: int = -1
    sl_triggered: bool = False
    exit_order_id: str | None = None
    exit_price_paise: int = 0
    exit_reason: ExitReason | None = None
    trail_active: bool = False
    exit_retries: int = 0
    closed_exit_qty: int = 0
    closed_exit_value_paise: int = 0
    exit_order_is_limit: bool = False
    entry_filled_qty: int = 0
    entry_filled_value_paise: int = 0
    sl_filled_qty: int = 0
    sl_filled_value_paise: int = 0
    exit_filled_qty: int = 0
    exit_filled_value_paise: int = 0
    entry_tag: str = ""
    sl_tag: str = ""
    exit_tag: str = ""
    pending_cancel_order_id: str | None = None
    pending_cancel_sent_ns: int = -1
    pending_cancel_reason: ExitReason | None = None
    buy_order_count: int = 0
    sell_order_count: int = 0
    accrued_charges_paise: int = 0
    entry_ladder_step: int = 0
    entry_order_sent_ns: int = -1
    exit_ladder_step: int = 0
    exit_order_sent_ns: int = -1
    lowest_ltp_paise: int = 0
    loser_tighten_active: bool = False
    loser_ref_paise: int = 0


@dataclass(frozen=True, slots=True)
class OrderIntent:
    intent_type: IntentType
    leg_side: OptionType
    contract: OptionContract
    transaction_type: Side
    variety: OrderVariety
    order_type: OrderType
    qty: int
    price_paise: int = 0
    trigger_paise: int = 0
    order_id: str | None = None
    reason: str = ""
    order_tag: str = ""


@dataclass(frozen=True, slots=True)
class OrderUpdate:
    order_id: str
    token: str
    status: OrderStatus
    filled_qty: int
    avg_price_paise: int
    ts_ns: int
    variety: OrderVariety = OrderVariety.NORMAL
    rejection_reason: str = ""


@dataclass(frozen=True, slots=True)
class StrangleState:
    phase: StranglePhase
    trade_date: str
    ce_leg: LegPosition | None = None
    pe_leg: LegPosition | None = None
    spot_at_entry_paise: int = 0
    realized_pnl_paise: int = 0
    charges_paise: int = 0
    entry_ts_ns: int = 0
    trades_today: int = 0
    halt_reason: str = ""
    is_expiry_day: bool = False
    max_spot_move_bps: int = 0
    entry_epoch_ms: int = 0
    last_closed_ist_sec: int = -1
    last_exit_reason: ExitReason | None = None
