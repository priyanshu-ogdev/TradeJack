from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from enum import StrEnum

from algotrader.dynamic_entry import (
    DynamicBuyWatchEngine,
    DynamicEntryConfig,
    LegEntryWatch,
    WatchStatus,
    watch_from_dict,
    watch_to_dict,
)
from algotrader.models import OptionContract, OptionType, OrderIntent, OrderUpdate, Tick


class PairStatus(StrEnum):
    WATCHING = "WATCHING"
    ONE_FILLED_WAITING = "ONE_FILLED_WAITING"
    UNWINDING_ORPHAN = "UNWINDING_ORPHAN"
    BOTH_FILLED = "BOTH_FILLED"
    ABORTED = "ABORTED"


_ACTIVE_WATCH = (WatchStatus.WATCHING, WatchStatus.ORDER_RESTING)
_CANCELLED_WATCH = (WatchStatus.CANCELLED, WatchStatus.EXPIRED)
_TERMINAL_PAIR = (PairStatus.BOTH_FILLED, PairStatus.ABORTED)


@dataclass(frozen=True, slots=True)
class DynamicPairConfig:
    """Parameters coordinating a paired CE/PE dynamic dip-trailing entry."""

    entry: DynamicEntryConfig = field(default_factory=DynamicEntryConfig)
    pair_fill_timeout_sec: int = 120
    cancel_confirm_timeout_sec: int = 5
    max_bid_ask_spread_bps: int = 500
    require_bid_ask_quotes: bool = False

    def __post_init__(self) -> None:
        if (
            self.pair_fill_timeout_sec < 0
            or self.cancel_confirm_timeout_sec < 1
            or self.max_bid_ask_spread_bps < 0
        ):
            raise ValueError("Invalid DynamicPairConfig bounds")


@dataclass(frozen=True, slots=True)
class DynamicPairState:
    """Immutable state coordinating paired CE and PE dynamic entry watches."""

    status: PairStatus
    ce_watch: LegEntryWatch
    pe_watch: LegEntryWatch
    first_fill_ist_sec: int = -1
    first_fill_ts_ns: int = -1
    abort_reason: str = ""
    ce_handed_off: bool = False
    pe_handed_off: bool = False
    trade_date: str = ""
    schema_version: int = 1


def _check_pair_contracts(ce: OptionContract, pe: OptionContract) -> None:
    bad = ce.option_type is not OptionType.CE or pe.option_type is not OptionType.PE
    if bad or ce.token == pe.token:
        raise ValueError("Pair requires distinct CE (OptionType.CE) and PE contracts")


def _watch_for(pair: DynamicPairState, leg_side: OptionType) -> LegEntryWatch:
    return pair.ce_watch if leg_side is OptionType.CE else pair.pe_watch


def _with_watch(pair: DynamicPairState, s: OptionType, w: LegEntryWatch) -> DynamicPairState:
    return replace(pair, ce_watch=w) if s is OptionType.CE else replace(pair, pe_watch=w)


def _spread_too_wide(
    tick: Tick, max_spread_bps: int, *, require_bid_ask_quotes: bool = False
) -> bool:
    if require_bid_ask_quotes and (tick.bid_paise <= 0 or tick.ask_paise < tick.bid_paise):
        return True
    if max_spread_bps <= 0 or tick.bid_paise <= 0 or tick.ask_paise <= 0:
        return False
    return tick.ask_paise < tick.bid_paise or (
        tick.ask_paise - tick.bid_paise
    ) * 20_000 > max_spread_bps * (tick.bid_paise + tick.ask_paise)


def _derive_status(
    prev: PairStatus,
    ce_s: WatchStatus,
    pe_s: WatchStatus,
    reason: str,
    *,
    orphan_on_pending: bool = False,
    ce_filled_qty: int = 0,
    pe_filled_qty: int = 0,
    ce_target_qty: int = 0,
    pe_target_qty: int = 0,
) -> tuple[PairStatus, str]:
    if ce_s is WatchStatus.FILLED and pe_s is WatchStatus.FILLED:
        partial_mismatch = ce_filled_qty != pe_filled_qty and (
            (ce_target_qty == pe_target_qty and ce_target_qty > 0)
            or (ce_target_qty > 0 and ce_filled_qty < ce_target_qty)
            or (pe_target_qty > 0 and pe_filled_qty < pe_target_qty)
        )
        if partial_mismatch:
            if prev is PairStatus.UNWINDING_ORPHAN:
                return PairStatus.UNWINDING_ORPHAN, reason or "IMBALANCED_FILL_QTY"
            return PairStatus.BOTH_FILLED, reason or "IMBALANCED_FILL_QTY"
        return PairStatus.BOTH_FILLED, ""
    if ce_s in _CANCELLED_WATCH and pe_s in _CANCELLED_WATCH:
        return PairStatus.ABORTED, reason or "BOTH_CANCELLED"
    has_fill = (
        ce_s is WatchStatus.FILLED
        or pe_s is WatchStatus.FILLED
        or ce_filled_qty > 0
        or pe_filled_qty > 0
    )
    if has_fill:
        other = pe_s if (ce_s is WatchStatus.FILLED or ce_filled_qty > 0) else ce_s
        if other in _CANCELLED_WATCH:
            return PairStatus.UNWINDING_ORPHAN, reason or "ORPHAN_SIBLING_CANCELLED"
        if (orphan_on_pending and other is WatchStatus.CANCEL_PENDING) or (
            prev is PairStatus.UNWINDING_ORPHAN
        ):
            return PairStatus.UNWINDING_ORPHAN, reason
        return PairStatus.ONE_FILLED_WAITING, reason
    return PairStatus.WATCHING, reason


class DynamicPairCoordinator:
    """Pure state machine coordinating paired CE/PE dynamic BUY stop entries."""

    def __init__(self, config: DynamicPairConfig) -> None:
        self._cfg = config
        self._entry = DynamicBuyWatchEngine(config.entry)

    def start_pair(
        self,
        ce_contract: OptionContract,
        pe_contract: OptionContract,
        ce_qty: int,
        pe_qty: int,
        *,
        ce_ltp_paise: int = 0,
        pe_ltp_paise: int = 0,
        trade_date: str = "",
    ) -> DynamicPairState:
        _check_pair_contracts(ce_contract, pe_contract)
        return DynamicPairState(
            status=PairStatus.WATCHING,
            ce_watch=self._entry.start_watch(ce_contract, ce_qty, ce_ltp_paise),
            pe_watch=self._entry.start_watch(pe_contract, pe_qty, pe_ltp_paise),
            trade_date=trade_date,
        )

    def _cancel_active(
        self, watch: LegEntryWatch, reason: str, *, expired: bool
    ) -> tuple[LegEntryWatch, tuple[OrderIntent, ...]]:
        if watch.status not in _ACTIVE_WATCH:
            return watch, ()
        return self._entry.force_cancel(watch, reason, expired=expired, confirm_immediately=False)

    def _cancel_both(
        self, pair: DynamicPairState, reason: str, *, expired: bool, orphan_on_pending: bool = False
    ) -> tuple[DynamicPairState, tuple[OrderIntent, ...]]:
        ce_w, ce_i = self._cancel_active(pair.ce_watch, reason, expired=expired)
        pe_w, pe_i = self._cancel_active(pair.pe_watch, reason, expired=expired)
        st, r = _derive_status(
            pair.status,
            ce_w.status,
            pe_w.status,
            pair.abort_reason or reason,
            orphan_on_pending=orphan_on_pending,
            ce_filled_qty=ce_w.filled_qty,
            pe_filled_qty=pe_w.filled_qty,
            ce_target_qty=ce_w.qty,
            pe_target_qty=pe_w.qty,
        )
        return replace(pair, status=st, ce_watch=ce_w, pe_watch=pe_w, abort_reason=r), ce_i + pe_i

    def _timed_out(self, pair: DynamicPairState, now_ist: int, now_ns: int) -> bool:
        t_sec = self._cfg.pair_fill_timeout_sec
        return (
            pair.first_fill_ist_sec >= 0
            and now_ist >= pair.first_fill_ist_sec
            and now_ist - pair.first_fill_ist_sec >= t_sec
        ) or (
            pair.first_fill_ts_ns >= 0
            and now_ns >= pair.first_fill_ts_ns
            and now_ns - pair.first_fill_ts_ns >= t_sec * 1_000_000_000
        )

    def on_option_tick(
        self, pair: DynamicPairState, tick: Tick
    ) -> tuple[DynamicPairState, tuple[OrderIntent, ...]]:
        if pair.status in (*_TERMINAL_PAIR, PairStatus.UNWINDING_ORPHAN) or tick.is_rest_fallback:
            return pair, ()
        matched = self._match_side(pair, tick.token)
        if matched is None:
            return pair, ()
        side, other_side = matched

        watch = _watch_for(pair, side)
        # Always evaluate window expiry and floor-breach cancels even during wide-spread crashes.
        if (
            0 < tick.ltp_paise < self._cfg.entry.min_entry_price_paise
            and self._cfg.entry.cancel_on_floor_breach
            and watch.status in _ACTIVE_WATCH
        ):
            return self._cancel_both(pair, "BELOW_MIN_PREMIUM_FLOOR", expired=False)
        if _spread_too_wide(
            tick,
            self._cfg.max_bid_ask_spread_bps,
            require_bid_ask_quotes=self._cfg.require_bid_ask_quotes,
        ):
            if tick.ist_sec_of_day >= self._cfg.entry.entry_end_sec:
                return self._cancel_both(pair, "ENTRY_WINDOW_EXPIRED", expired=True)
            return pair, ()
        next_w, leg_ints = self._entry.on_tick(
            watch, tick.ltp_paise, tick.ts_ns, tick.ist_sec_of_day, confirm_immediately=False
        )
        other_w, sib_ints, reason = _watch_for(pair, other_side), (), pair.abort_reason
        if watch.status in _ACTIVE_WATCH and next_w.status in (
            WatchStatus.CANCEL_PENDING,
            *_CANCELLED_WATCH,
        ):
            c_reason = next_w.pending_cancel_reason or (
                "ENTRY_WINDOW_EXPIRED" if next_w.cancel_is_expiry else "BELOW_MIN_PREMIUM_FLOOR"
            )
            reason = reason or c_reason
            other_w, sib_ints = self._cancel_active(
                other_w, c_reason, expired=next_w.cancel_is_expiry
            )
        updated = _with_watch(_with_watch(pair, side, next_w), other_side, other_w)
        st, r = _derive_status(
            pair.status,
            updated.ce_watch.status,
            updated.pe_watch.status,
            reason,
            ce_filled_qty=updated.ce_watch.filled_qty,
            pe_filled_qty=updated.pe_watch.filled_qty,
            ce_target_qty=updated.ce_watch.qty,
            pe_target_qty=updated.pe_watch.qty,
        )
        return replace(updated, status=st, abort_reason=r), leg_ints + sib_ints

    def check_timeouts(
        self, pair: DynamicPairState, now_ist_sec: int, now_ns: int
    ) -> tuple[DynamicPairState, tuple[OrderIntent, ...]]:
        if pair.status in _TERMINAL_PAIR:
            return pair, ()
        if now_ist_sec >= self._cfg.entry.entry_end_sec:
            return self._cancel_both(pair, "ENTRY_WINDOW_EXPIRED", expired=True)
        if pair.status is PairStatus.ONE_FILLED_WAITING and self._timed_out(
            pair, now_ist_sec, now_ns
        ):
            return self._cancel_both(pair, "PAIR_FILL_TIMEOUT", expired=True)
        return pair, ()

    def force_cancel_pair(
        self, pair: DynamicPairState, reason: str = "KILL_SWITCH"
    ) -> tuple[DynamicPairState, tuple[OrderIntent, ...]]:
        if pair.status in _TERMINAL_PAIR:
            return pair, ()
        return self._cancel_both(pair, reason, expired=False, orphan_on_pending=True)

    def skip_orphan_sides(self, pair: DynamicPairState) -> frozenset[OptionType]:
        """Protect unplaced WATCHING/ORDER_RESTING or ambiguous-place legs from false halt."""
        out: set[OptionType] = set()
        for side, w in ((OptionType.CE, pair.ce_watch), (OptionType.PE, pair.pe_watch)):
            if (
                w.status in (WatchStatus.WATCHING, WatchStatus.ORDER_RESTING) and w.order_id is None
            ) or w.ambiguous_place:
                out.add(side)
        return frozenset(out)

    def owns_order_id(self, pair: DynamicPairState, order_id: str) -> bool:
        if not order_id:
            return False
        for w in (pair.ce_watch, pair.pe_watch):
            if order_id == w.order_id or order_id in w.retired_order_ids:
                return True
        return False

    def prepare_place(
        self, pair: DynamicPairState, leg_side: OptionType, pending_tag: str
    ) -> DynamicPairState:
        w = _watch_for(pair, leg_side)
        return _with_watch(
            pair, leg_side, replace(w, pending_place_tag=pending_tag, ambiguous_place=False)
        )

    def mark_place_ambiguous(
        self, pair: DynamicPairState, leg_side: OptionType, ts_ns: int
    ) -> DynamicPairState:
        w = _watch_for(pair, leg_side)
        return _with_watch(
            pair,
            leg_side,
            replace(w, ambiguous_place=True, last_modify_ts_ns=max(w.last_modify_ts_ns, ts_ns)),
        )

    def abort_pair_side(
        self, pair: DynamicPairState, leg_side: OptionType, reason: str, *, failed_ts_ns: int = -1
    ) -> tuple[DynamicPairState, tuple[OrderIntent, ...]]:
        w = _watch_for(pair, leg_side)
        if w.status not in (WatchStatus.FILLED,) and w.filled_qty <= 0:
            upd_w = replace(
                w,
                status=WatchStatus.CANCELLED,
                order_id=None,
                pending_place_tag="",
                ambiguous_place=False,
                pending_cancel_reason=reason,
                last_modify_ts_ns=max(w.last_modify_ts_ns, failed_ts_ns),
            )
            pair = _with_watch(pair, leg_side, upd_w)
        return self._cancel_both(pair, reason, expired=False, orphan_on_pending=True)

    def on_order_update(
        self, pair: DynamicPairState, update: OrderUpdate, now_ist_sec: int, now_ns: int
    ) -> tuple[DynamicPairState, tuple[OrderIntent, ...], tuple[OptionType, ...]]:
        for w in (pair.ce_watch, pair.pe_watch):
            if update.order_id in w.retired_order_ids:
                return pair, (), ()
        if pair.ce_watch.order_id is not None and pair.ce_watch.order_id == update.order_id:
            side, other_side = OptionType.CE, OptionType.PE
        elif pair.pe_watch.order_id is not None and pair.pe_watch.order_id == update.order_id:
            side, other_side = OptionType.PE, OptionType.CE
        else:
            return pair, (), ()

        prev_w = _watch_for(pair, side)
        next_w = self._entry.on_order_update(prev_w, update)
        if next_w == prev_w:
            return pair, (), ()

        handed_off = pair.ce_handed_off if side is OptionType.CE else pair.pe_handed_off
        newly = (
            (side,)
            if prev_w.status is not WatchStatus.FILLED
            and next_w.status is WatchStatus.FILLED
            and not handed_off
            else ()
        )
        got_fill = next_w.filled_qty > 0
        first_ist = (
            now_ist_sec
            if got_fill and pair.first_fill_ist_sec < 0 and now_ist_sec >= 0
            else pair.first_fill_ist_sec
        )
        first_ns = (
            now_ns
            if got_fill and pair.first_fill_ts_ns < 0 and now_ns >= 0
            else pair.first_fill_ts_ns
        )
        other_w, intents, reason = _watch_for(pair, other_side), (), pair.abort_reason
        if next_w.status in _CANCELLED_WATCH:
            if other_w.status in _ACTIVE_WATCH:
                reason = reason or "SIBLING_CANCELLED"
                other_w, intents = self._cancel_active(
                    other_w, "SIBLING_CANCELLED", expired=next_w.cancel_is_expiry
                )
            elif other_w.status is WatchStatus.FILLED:
                reason = reason or "ORPHAN_SIBLING_CANCELLED"
        updated = _with_watch(_with_watch(pair, side, next_w), other_side, other_w)
        st, r = _derive_status(
            pair.status,
            updated.ce_watch.status,
            updated.pe_watch.status,
            reason,
            ce_filled_qty=updated.ce_watch.filled_qty,
            pe_filled_qty=updated.pe_watch.filled_qty,
            ce_target_qty=updated.ce_watch.qty,
            pe_target_qty=updated.pe_watch.qty,
        )
        out = replace(
            updated,
            status=st,
            first_fill_ist_sec=first_ist,
            first_fill_ts_ns=first_ns,
            abort_reason=r,
        )
        return out, intents, newly

    def _match_side(
        self, pair: DynamicPairState, token: str
    ) -> tuple[OptionType, OptionType] | None:
        if token == pair.ce_watch.contract.token:
            return OptionType.CE, OptionType.PE
        if token == pair.pe_watch.contract.token:
            return OptionType.PE, OptionType.CE
        return None

    def attach_order_id(
        self, pair: DynamicPairState, leg_side: OptionType, order_id: str
    ) -> DynamicPairState:
        w = self._entry.attach_order_id(_watch_for(pair, leg_side), order_id)
        return _with_watch(pair, leg_side, w)

    def rollback_place(
        self, pair: DynamicPairState, leg_side: OptionType, *, failed_ts_ns: int = -1
    ) -> DynamicPairState:
        w = self._entry.rollback_place(_watch_for(pair, leg_side), failed_ts_ns=failed_ts_ns)
        return _with_watch(pair, leg_side, w)

    def rollback_modify(
        self,
        pair: DynamicPairState,
        leg_side: OptionType,
        prev_watch: LegEntryWatch,
        lowest_ltp_paise: int,
        *,
        failed_ts_ns: int = -1,
    ) -> DynamicPairState:
        cur = _watch_for(pair, leg_side)
        if cur.status is not WatchStatus.ORDER_RESTING:
            return pair
        r = self._entry.rollback_modify(prev_watch, lowest_ltp_paise, failed_ts_ns=failed_ts_ns)
        cl, rl = cur.lowest_ltp_paise, r.lowest_ltp_paise
        lo = min(cl, rl) if cl > 0 and rl > 0 else (rl or cl)
        ts = max(cur.last_modify_ts_ns, r.last_modify_ts_ns)
        # Preserve live order_triggered/fill fields on cur when rolling back trigger/limit.
        return _with_watch(
            pair,
            leg_side,
            replace(
                cur,
                trigger_paise=prev_watch.trigger_paise,
                limit_paise=prev_watch.limit_paise,
                lowest_ltp_paise=lo,
                last_modify_ts_ns=ts,
            ),
        )

    def mark_handed_off(self, pair: DynamicPairState, leg_side: OptionType) -> DynamicPairState:
        if leg_side is OptionType.CE:
            return pair if pair.ce_handed_off else replace(pair, ce_handed_off=True)
        return pair if pair.pe_handed_off else replace(pair, pe_handed_off=True)

    def reset_monotonic_timers(self, pair: DynamicPairState) -> DynamicPairState:
        return replace(
            pair,
            ce_watch=self._entry.reset_monotonic_timers(pair.ce_watch),
            pe_watch=self._entry.reset_monotonic_timers(pair.pe_watch),
            first_fill_ts_ns=-1,
        )


def pair_to_dict(pair: DynamicPairState) -> dict[str, object]:
    """Serialize a DynamicPairState into a JSON-compatible dictionary."""
    return {
        "schema_version": pair.schema_version,
        "trade_date": pair.trade_date,
        "status": pair.status.value,
        "ce_watch": watch_to_dict(pair.ce_watch),
        "pe_watch": watch_to_dict(pair.pe_watch),
        "first_fill_ist_sec": pair.first_fill_ist_sec,
        "first_fill_ts_ns": pair.first_fill_ts_ns,
        "abort_reason": pair.abort_reason,
        "ce_handed_off": pair.ce_handed_off,
        "pe_handed_off": pair.pe_handed_off,
    }


def _req_ts(raw: Mapping[str, object], key: str) -> int:
    val = raw.get(key, -1)
    if isinstance(val, bool) or val in (None, ""):
        raise ValueError(f"Invalid timestamp field {key}")
    parsed = int(str(val))
    if parsed < -1:
        raise ValueError(f"Persisted {key} must be >= -1")
    return parsed


def pair_from_dict(raw: Mapping[str, object]) -> DynamicPairState:
    """Deserialize and validate a persisted DynamicPairState payload."""
    schema_ver = raw.get("schema_version", 1)
    if isinstance(schema_ver, bool) or schema_ver != 1:
        raise ValueError(f"Unsupported dynamic pair schema_version: {schema_ver!r}")
    trade_date_raw = raw.get("trade_date", "")
    if not isinstance(trade_date_raw, str):
        raise ValueError("Invalid dynamic pair trade_date field")
    if trade_date_raw:
        date.fromisoformat(trade_date_raw)
    ce_raw, pe_raw = raw["ce_watch"], raw["pe_watch"]
    if not isinstance(ce_raw, Mapping) or not isinstance(pe_raw, Mapping):
        raise ValueError("Persisted pair watches must be mappings")
    ce_w, pe_w = watch_from_dict(ce_raw), watch_from_dict(pe_raw)
    _check_pair_contracts(ce_w.contract, pe_w.contract)
    r, ch, ph = (
        raw.get("abort_reason", ""),
        raw.get("ce_handed_off", False),
        raw.get("pe_handed_off", False),
    )
    if not isinstance(r, str) or not isinstance(ch, bool) or not isinstance(ph, bool):
        raise ValueError("Invalid abort_reason or handed_off field")
    status = PairStatus(str(raw["status"]))
    if ce_w.order_id is not None and ce_w.order_id == pe_w.order_id:
        raise ValueError("Persisted pair watches cannot share the same order_id")
    if (ch and ce_w.status is not WatchStatus.FILLED) or (
        ph and pe_w.status is not WatchStatus.FILLED
    ):
        raise ValueError("Persisted handed_off flag requires WatchStatus.FILLED")
    if status is PairStatus.BOTH_FILLED and not (
        ce_w.status is WatchStatus.FILLED and pe_w.status is WatchStatus.FILLED
    ):
        raise ValueError("Persisted BOTH_FILLED requires both watches FILLED")
    if status is PairStatus.ABORTED and not (
        ce_w.status in _CANCELLED_WATCH and pe_w.status in _CANCELLED_WATCH
    ):
        raise ValueError("Persisted ABORTED requires both watches cancelled/expired")
    return DynamicPairState(
        status=status,
        ce_watch=ce_w,
        pe_watch=pe_w,
        first_fill_ist_sec=_req_ts(raw, "first_fill_ist_sec"),
        first_fill_ts_ns=_req_ts(raw, "first_fill_ts_ns"),
        abort_reason=r,
        ce_handed_off=ch,
        pe_handed_off=ph,
        trade_date=trade_date_raw,
        schema_version=1,
    )
