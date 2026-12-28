from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum

from algotrader.dynamic_entry import _contract_from_dict
from algotrader.limit_ladder import LimitLadderConfig
from algotrader.models import (
    IntentType,
    OptionContract,
    OptionType,
    OrderIntent,
    OrderType,
    OrderVariety,
    Side,
    Tick,
)
from algotrader.scrip_master import SensexScripMaster


class RollPairStatus(StrEnum):
    WATCHING = "WATCHING"
    ONE_FILLED_WAITING = "ONE_FILLED_WAITING"
    UNWINDING_ORPHAN = "UNWINDING_ORPHAN"
    BOTH_FILLED = "BOTH_FILLED"
    ABORTED = "ABORTED"


class RollWatchStatus(StrEnum):
    WATCHING = "WATCHING"
    ORDER_RESTING = "ORDER_RESTING"
    CANCEL_PENDING = "CANCEL_PENDING"
    ROLLING = "ROLLING"
    PARTIAL_FILL = "PARTIAL_FILL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


class RollCancelIntent(StrEnum):
    NONE = ""
    ROLL_NEXT = "ROLL_NEXT"
    REPRICE_MATCH = "REPRICE_MATCH"
    REANCHOR_DOWN = "REANCHOR_DOWN"
    CHASE_MARKETABLE = "CHASE_MARKETABLE"
    PARTIAL_STOP_REMAINDER = "PARTIAL_STOP_REMAINDER"
    ABORT_CANCEL = "ABORT_CANCEL"


class RollTargetPhase(StrEnum):
    PASSIVE_LIMIT = "PASSIVE_LIMIT"
    CHASE_MARKETABLE = "CHASE_MARKETABLE"


class BuyLinkEventKind(StrEnum):
    LEG_FILLED = "LEG_FILLED"
    BOTH_FILLED = "BOTH_FILLED"
    ORPHAN_EXPOSURE = "ORPHAN_EXPOSURE"
    IMBALANCED_EXPOSURE = "IMBALANCED_EXPOSURE"
    QTY_LOCKED = "QTY_LOCKED"


_ACTIVE_WATCH = (
    RollWatchStatus.WATCHING,
    RollWatchStatus.ORDER_RESTING,
    RollWatchStatus.CANCEL_PENDING,
    RollWatchStatus.ROLLING,
    RollWatchStatus.PARTIAL_FILL,
)
_CANCELLED_WATCH = (RollWatchStatus.CANCELLED, RollWatchStatus.EXPIRED)
_TERMINAL_PAIR = (RollPairStatus.BOTH_FILLED, RollPairStatus.ABORTED)
_NON_ABORT_INTENTS = (
    RollCancelIntent.ROLL_NEXT,
    RollCancelIntent.REPRICE_MATCH,
    RollCancelIntent.REANCHOR_DOWN,
    RollCancelIntent.CHASE_MARKETABLE,
)


@dataclass(frozen=True, slots=True)
class BuyLinkEvent:
    """Typed boundary event emitted by the PE/CE buy link (keeps sell/SL decoupled)."""

    kind: BuyLinkEventKind
    side: OptionType | None = None
    qty: int = 0
    reason: str = ""


@dataclass(frozen=True, slots=True)
class RollMarketCtx:
    """Immutable market snapshot passed into pure coordinator transitions."""

    master: SensexScripMaster
    expiry: date
    spot_paise: int
    quotes_by_token: Mapping[str, Tick]
    now_ist_sec: int
    now_ns: int
    max_age_ns: int
    min_option_premium_paise: int
    max_spread_bps: int
    entry_end_sec: int
    require_bid_ask_quotes: bool = False
    limit_ladder: LimitLadderConfig | None = None
    rem_budget_paise: int = 0


@dataclass(frozen=True, slots=True)
class RollLegWatch:
    """Per-leg state for paired target-premium BUY LIMIT entry with spike-roll."""

    contract: OptionContract
    qty: int
    status: RollWatchStatus
    initial_ref_paise: int = 0
    passive_limit_paise: int = 0
    roll_trigger_paise: int = 0
    target_phase: RollTargetPhase = RollTargetPhase.PASSIVE_LIMIT
    phase_entered_ist_sec: int = -1
    phase_entered_ts_ns: int = -1
    active_order_id: str | None = None
    roll_pending_oid: str | None = None
    pending_place_tag: str = ""
    ambiguous_place: bool = False
    needs_retry: bool = False
    transient_retry_count: int = 0
    retired_order_ids: tuple[str, ...] = ()
    roll_attempts: int = 0
    match_attempts: int = 0
    reanchor_attempts: int = 0
    chase_steps: int = 0
    spike_confirm_count: int = 0
    cancel_intent: RollCancelIntent = RollCancelIntent.NONE
    cancel_reason: str = ""
    cancel_is_expiry: bool = False
    cancel_sent_ist_sec: int = -1
    cancel_sent_ns: int = -1
    rolling_since_ist_sec: int = -1
    rolling_since_ts_ns: int = -1
    last_action_ts_ns: int = -1
    filled_qty: int = 0
    avg_fill_paise: int = 0
    filled_value_paise: int = 0


@dataclass(frozen=True, slots=True)
class RollPairState:
    """Immutable paired CE/PE state persisted in *_roll_pair.json sidecar."""

    trade_date: str
    status: RollPairStatus
    ce_watch: RollLegWatch
    pe_watch: RollLegWatch
    first_fill_ist_sec: int = -1
    first_fill_ts_ns: int = -1
    matched_ref_paise: int = 0
    entry_spot_paise: int = 0
    rem_budget_paise: int = 0
    locked_qty: int = 0
    abort_reason: str = ""
    ce_handed_off: bool = False
    pe_handed_off: bool = False
    schema_version: int = 1


def _watch_for(pair: RollPairState, side: OptionType) -> RollLegWatch:
    return pair.ce_watch if side is OptionType.CE else pair.pe_watch


def _with_watch(pair: RollPairState, side: OptionType, watch: RollLegWatch) -> RollPairState:
    return replace(pair, ce_watch=watch) if side is OptionType.CE else replace(pair, pe_watch=watch)


def _derive_pair_status(
    prev: RollPairStatus,
    ce_w: RollLegWatch,
    pe_w: RollLegWatch,
    reason: str,
    *,
    orphan_on_pending: bool = False,
) -> tuple[RollPairStatus, str]:
    ce_s, pe_s = ce_w.status, pe_w.status
    if ce_s is RollWatchStatus.FILLED and pe_s is RollWatchStatus.FILLED:
        if prev is RollPairStatus.UNWINDING_ORPHAN:
            return RollPairStatus.UNWINDING_ORPHAN, reason or "ORPHAN_RACE_FILLED"
        if ce_w.filled_qty != pe_w.filled_qty:
            return RollPairStatus.BOTH_FILLED, reason or "IMBALANCED_FILL_QTY"
        return RollPairStatus.BOTH_FILLED, ""
    if ce_s in _CANCELLED_WATCH and pe_s in _CANCELLED_WATCH:
        return RollPairStatus.ABORTED, reason or "BOTH_CANCELLED"
    has_fill = (
        ce_s in (RollWatchStatus.FILLED, RollWatchStatus.PARTIAL_FILL)
        or pe_s in (RollWatchStatus.FILLED, RollWatchStatus.PARTIAL_FILL)
        or ce_w.filled_qty > 0
        or pe_w.filled_qty > 0
    )
    if has_fill:
        if ce_s in _CANCELLED_WATCH or pe_s in _CANCELLED_WATCH:
            return RollPairStatus.UNWINDING_ORPHAN, reason or "ORPHAN_SIBLING_CANCELLED"
        if prev is RollPairStatus.UNWINDING_ORPHAN or (
            orphan_on_pending
            and (ce_s is RollWatchStatus.CANCEL_PENDING or pe_s is RollWatchStatus.CANCEL_PENDING)
        ):
            return RollPairStatus.UNWINDING_ORPHAN, reason
        return RollPairStatus.ONE_FILLED_WAITING, reason
    return RollPairStatus.WATCHING, reason


def _make_cancel_intent(watch: RollLegWatch, reason: str) -> OrderIntent:
    assert watch.active_order_id is not None  # noqa: S101 — guarded by caller
    return OrderIntent(
        intent_type=IntentType.CANCEL_ORDER,
        leg_side=watch.contract.option_type,
        contract=watch.contract,
        transaction_type=Side.BUY,
        variety=OrderVariety.NORMAL,
        order_type=OrderType.LIMIT,
        qty=watch.qty,
        order_id=watch.active_order_id,
        reason=reason,
    )


def _make_place_intent(watch: RollLegWatch, limit_px: int, reason: str) -> OrderIntent:
    return OrderIntent(
        intent_type=IntentType.PLACE_ENTRY,
        leg_side=watch.contract.option_type,
        contract=watch.contract,
        transaction_type=Side.BUY,
        variety=OrderVariety.NORMAL,
        order_type=OrderType.LIMIT,
        qty=watch.qty,
        price_paise=limit_px,
        reason=reason,
    )


def _cooled(watch: RollLegWatch, now_ns: int, cooldown_ns: int) -> bool:
    if cooldown_ns <= 0 or watch.last_action_ts_ns < 0:
        return True
    return now_ns >= watch.last_action_ts_ns and (now_ns - watch.last_action_ts_ns) >= cooldown_ns


def _retire_oid(retired: tuple[str, ...], oid: str | None) -> tuple[str, ...]:
    if not oid or oid in retired:
        return retired
    return (*retired, oid)


def _update_pair_status(
    pair: RollPairState,
    reason: str,
    *,
    orphan_on_pending: bool = False,
) -> RollPairState:
    st, r = _derive_pair_status(
        pair.status,
        pair.ce_watch,
        pair.pe_watch,
        reason,
        orphan_on_pending=orphan_on_pending,
    )
    return replace(pair, status=st, abort_reason=r)


def _token_side(pair: RollPairState, token: str) -> OptionType | None:
    if token == pair.ce_watch.contract.token:
        return OptionType.CE
    if token == pair.pe_watch.contract.token:
        return OptionType.PE
    return None


def _order_side(pair: RollPairState, order_id: str) -> OptionType | None:
    if pair.ce_watch.active_order_id == order_id:
        return OptionType.CE
    if pair.pe_watch.active_order_id == order_id:
        return OptionType.PE
    return None


def _contract_to_dict(c: OptionContract) -> dict[str, object]:
    return {
        "symbol": c.symbol,
        "token": c.token,
        "expiry": c.expiry,
        "strike_paise": c.strike_paise,
        "option_type": c.option_type.value,
        "lot_size": c.lot_size,
        "tick_size_paise": c.tick_size_paise,
        "exchange": c.exchange,
        "freeze_qty": c.freeze_qty,
    }


def limit_px_safe(candidate: int, fallback: int) -> int:
    return candidate if candidate > 0 else fallback


def _watch_to_dict(w: RollLegWatch) -> dict[str, object]:
    return {
        "contract": _contract_to_dict(w.contract),
        "qty": w.qty,
        "status": w.status.value,
        "initial_ref_paise": w.initial_ref_paise,
        "passive_limit_paise": w.passive_limit_paise,
        "roll_trigger_paise": w.roll_trigger_paise,
        "target_phase": w.target_phase.value,
        "phase_entered_ist_sec": w.phase_entered_ist_sec,
        "phase_entered_ts_ns": w.phase_entered_ts_ns,
        "active_order_id": w.active_order_id,
        "roll_pending_oid": w.roll_pending_oid,
        "pending_place_tag": w.pending_place_tag,
        "ambiguous_place": w.ambiguous_place,
        "needs_retry": w.needs_retry,
        "transient_retry_count": w.transient_retry_count,
        "retired_order_ids": list(w.retired_order_ids),
        "roll_attempts": w.roll_attempts,
        "match_attempts": w.match_attempts,
        "reanchor_attempts": w.reanchor_attempts,
        "chase_steps": w.chase_steps,
        "spike_confirm_count": w.spike_confirm_count,
        "cancel_intent": w.cancel_intent.value,
        "cancel_reason": w.cancel_reason,
        "cancel_is_expiry": w.cancel_is_expiry,
        "cancel_sent_ist_sec": w.cancel_sent_ist_sec,
        "cancel_sent_ns": w.cancel_sent_ns,
        "rolling_since_ist_sec": w.rolling_since_ist_sec,
        "rolling_since_ts_ns": w.rolling_since_ts_ns,
        "last_action_ts_ns": w.last_action_ts_ns,
        "filled_qty": w.filled_qty,
        "avg_fill_paise": w.avg_fill_paise,
        "filled_value_paise": w.filled_value_paise,
    }


def _req_int(
    raw: Mapping[str, object],
    key: str,
    *,
    min_val: int = 0,
    default: int | None = None,
) -> int:
    if key not in raw:
        if default is not None:
            return default
        raise ValueError(f"Missing roll-pair int field {key!r}")
    val = raw.get(key)
    if not isinstance(val, int) or isinstance(val, bool) or val < min_val:
        raise ValueError(f"Invalid roll-pair int field {key!r}: {val!r}")
    return val


def _req_bool(raw: Mapping[str, object], key: str, *, default: bool = False) -> bool:
    if key not in raw:
        return default
    val = raw.get(key)
    if not isinstance(val, bool):
        raise ValueError(f"Invalid roll-pair bool field {key!r}: {val!r}")
    return val


def _req_str(raw: Mapping[str, object], key: str, *, default: str = "") -> str:
    if key not in raw:
        return default
    val = raw.get(key)
    if not isinstance(val, str):
        raise ValueError(f"Invalid roll-pair str field {key!r}: {val!r}")
    return val


def _validate_watch_invariants(w: RollLegWatch) -> None:
    if w.active_order_id is not None and w.active_order_id in w.retired_order_ids:
        raise ValueError("active_order_id cannot appear in retired_order_ids")
    if w.filled_qty > w.qty:
        raise ValueError("filled_qty cannot exceed target qty")
    if w.status in (*_CANCELLED_WATCH, RollWatchStatus.ROLLING) and w.filled_qty > 0:
        raise ValueError(f"Watch status {w.status} cannot hold filled_qty > 0")
    if w.status is RollWatchStatus.FILLED and (w.filled_qty <= 0 or w.avg_fill_paise <= 0):
        raise ValueError("FILLED watch requires positive filled_qty and avg_fill_paise")


def _watch_from_dict(raw: object) -> RollLegWatch:
    if not isinstance(raw, Mapping):
        raise ValueError("Roll watch must be a JSON object")
    c_raw = raw.get("contract")
    if not isinstance(c_raw, Mapping):
        raise ValueError("Roll watch missing contract object")
    retired_raw = raw.get("retired_order_ids", [])
    if not isinstance(retired_raw, list) or not all(isinstance(x, str) and x for x in retired_raw):
        raise ValueError("retired_order_ids must be a list of non-empty strings")
    active_oid = raw.get("active_order_id")
    pend_oid = raw.get("roll_pending_oid")
    if active_oid is not None and (not isinstance(active_oid, str) or not active_oid):
        raise ValueError("active_order_id must be str or None")
    if pend_oid is not None and (not isinstance(pend_oid, str) or not pend_oid):
        raise ValueError("roll_pending_oid must be str or None")
    w = RollLegWatch(
        contract=_contract_from_dict(c_raw),
        qty=_req_int(raw, "qty", min_val=1),
        status=RollWatchStatus(str(raw["status"])),
        initial_ref_paise=_req_int(raw, "initial_ref_paise"),
        passive_limit_paise=_req_int(raw, "passive_limit_paise"),
        roll_trigger_paise=_req_int(raw, "roll_trigger_paise"),
        target_phase=RollTargetPhase(str(raw.get("target_phase", RollTargetPhase.PASSIVE_LIMIT))),
        phase_entered_ist_sec=_req_int(raw, "phase_entered_ist_sec", min_val=-1),
        phase_entered_ts_ns=_req_int(raw, "phase_entered_ts_ns", min_val=-1),
        active_order_id=active_oid,
        roll_pending_oid=pend_oid,
        pending_place_tag=_req_str(raw, "pending_place_tag"),
        ambiguous_place=_req_bool(raw, "ambiguous_place"),
        needs_retry=_req_bool(raw, "needs_retry", default=False),
        transient_retry_count=_req_int(raw, "transient_retry_count", default=0),
        retired_order_ids=tuple(retired_raw),
        roll_attempts=_req_int(raw, "roll_attempts"),
        match_attempts=_req_int(raw, "match_attempts", default=0),
        reanchor_attempts=_req_int(raw, "reanchor_attempts", default=0),
        chase_steps=_req_int(raw, "chase_steps", default=0),
        spike_confirm_count=_req_int(raw, "spike_confirm_count", default=0),
        cancel_intent=RollCancelIntent(_req_str(raw, "cancel_intent")),
        cancel_reason=_req_str(raw, "cancel_reason"),
        cancel_is_expiry=_req_bool(raw, "cancel_is_expiry"),
        cancel_sent_ist_sec=_req_int(raw, "cancel_sent_ist_sec", min_val=-1, default=-1),
        cancel_sent_ns=_req_int(raw, "cancel_sent_ns", min_val=-1),
        rolling_since_ist_sec=_req_int(raw, "rolling_since_ist_sec", min_val=-1, default=-1),
        rolling_since_ts_ns=_req_int(raw, "rolling_since_ts_ns", min_val=-1, default=-1),
        last_action_ts_ns=_req_int(raw, "last_action_ts_ns", min_val=-1),
        filled_qty=_req_int(raw, "filled_qty"),
        avg_fill_paise=_req_int(raw, "avg_fill_paise"),
        filled_value_paise=_req_int(raw, "filled_value_paise"),
    )
    _validate_watch_invariants(w)
    return w


def roll_pair_to_dict(pair: RollPairState) -> dict[str, object]:
    """Serialize a RollPairState into a JSON-compatible dictionary."""
    return {
        "schema_version": pair.schema_version,
        "trade_date": pair.trade_date,
        "status": pair.status.value,
        "ce_watch": _watch_to_dict(pair.ce_watch),
        "pe_watch": _watch_to_dict(pair.pe_watch),
        "first_fill_ist_sec": pair.first_fill_ist_sec,
        "first_fill_ts_ns": pair.first_fill_ts_ns,
        "matched_ref_paise": pair.matched_ref_paise,
        "entry_spot_paise": pair.entry_spot_paise,
        "rem_budget_paise": pair.rem_budget_paise,
        "locked_qty": pair.locked_qty,
        "abort_reason": pair.abort_reason,
        "ce_handed_off": pair.ce_handed_off,
        "pe_handed_off": pair.pe_handed_off,
    }


def roll_pair_from_dict(raw: Mapping[str, object]) -> RollPairState:
    """Deserialize and strictly validate a persisted RollPairState payload."""
    if raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported roll-pair schema_version: {raw.get('schema_version')!r}")
    trade_date_str = str(raw.get("trade_date", ""))
    date.fromisoformat(trade_date_str)
    ce_w = _watch_from_dict(raw["ce_watch"])
    pe_w = _watch_from_dict(raw["pe_watch"])
    if (
        ce_w.contract.option_type is not OptionType.CE
        or pe_w.contract.option_type is not OptionType.PE
        or ce_w.contract.token == pe_w.contract.token
    ):
        raise ValueError("Roll pair requires distinct CE and PE contracts")
    if ce_w.active_order_id is not None and ce_w.active_order_id == pe_w.active_order_id:
        raise ValueError("Roll pair CE and PE cannot share active_order_id")
    ce_h = _req_bool(raw, "ce_handed_off")
    pe_h = _req_bool(raw, "pe_handed_off")
    if (ce_h and ce_w.status is not RollWatchStatus.FILLED) or (
        pe_h and pe_w.status is not RollWatchStatus.FILLED
    ):
        raise ValueError("handed_off requires FILLED watch status")
    status = RollPairStatus(str(raw["status"]))
    if status is RollPairStatus.BOTH_FILLED and not (
        ce_w.status is RollWatchStatus.FILLED and pe_w.status is RollWatchStatus.FILLED
    ):
        raise ValueError("BOTH_FILLED requires both watches FILLED")
    if status is RollPairStatus.ABORTED and not (
        ce_w.status in _CANCELLED_WATCH and pe_w.status in _CANCELLED_WATCH
    ):
        raise ValueError("ABORTED requires both watches CANCELLED or EXPIRED")
    return RollPairState(
        trade_date=trade_date_str,
        status=status,
        ce_watch=ce_w,
        pe_watch=pe_w,
        first_fill_ist_sec=_req_int(raw, "first_fill_ist_sec", min_val=-1),
        first_fill_ts_ns=_req_int(raw, "first_fill_ts_ns", min_val=-1),
        matched_ref_paise=_req_int(raw, "matched_ref_paise"),
        entry_spot_paise=_req_int(raw, "entry_spot_paise", default=0),
        rem_budget_paise=_req_int(raw, "rem_budget_paise", default=0),
        locked_qty=_req_int(raw, "locked_qty", default=0),
        abort_reason=str(raw.get("abort_reason", "")),
        ce_handed_off=ce_h,
        pe_handed_off=pe_h,
        schema_version=1,
    )
