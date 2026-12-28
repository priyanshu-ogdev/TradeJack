from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum

from algotrader.dynamic_entry import _contract_from_dict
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
    Tick,
)
from algotrader.premium_roll import (
    TargetPremiumRollConfig,
    _eligible_roll_ref_px,
    compute_match_buy_limit_paise,
    compute_passive_buy_limit_paise,
    compute_roll_trigger_paise,
    is_confirmed_spike_tick,
    select_closest_match_contract,
    select_next_roll_contract,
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
    CHASE_MARKETABLE = "CHASE_MARKETABLE"
    PARTIAL_STOP_REMAINDER = "PARTIAL_STOP_REMAINDER"
    ABORT_CANCEL = "ABORT_CANCEL"


class RollTargetPhase(StrEnum):
    PASSIVE_LIMIT = "PASSIVE_LIMIT"
    CHASE_MARKETABLE = "CHASE_MARKETABLE"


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
    RollCancelIntent.CHASE_MARKETABLE,
)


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
    retired_order_ids: tuple[str, ...] = ()
    roll_attempts: int = 0
    cancel_intent: RollCancelIntent = RollCancelIntent.NONE
    cancel_reason: str = ""
    cancel_is_expiry: bool = False
    cancel_sent_ns: int = -1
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
        other_s = pe_s if ce_w.filled_qty > 0 else ce_s
        if other_s in _CANCELLED_WATCH:
            return RollPairStatus.UNWINDING_ORPHAN, reason or "ORPHAN_SIBLING_CANCELLED"
        if prev is RollPairStatus.UNWINDING_ORPHAN or (
            orphan_on_pending and other_s is RollWatchStatus.CANCEL_PENDING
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


class PremiumRollPairCoordinator:
    """Pure immutable state machine for paired target-premium BUY LIMIT + spike-roll entry."""

    def __init__(self, config: TargetPremiumRollConfig) -> None:
        self._cfg = config

    @property
    def config(self) -> TargetPremiumRollConfig:
        return self._cfg

    def start_pair(
        self,
        trade_date: str,
        ce_contract: OptionContract,
        pe_contract: OptionContract,
        ce_qty: int,
        pe_qty: int,
        ce_ref_paise: int,
        pe_ref_paise: int,
        ce_limit_paise: int,
        pe_limit_paise: int,
        *,
        now_ist_sec: int,
        now_ns: int,
    ) -> RollPairState:
        bad = (
            ce_contract.option_type is not OptionType.CE
            or pe_contract.option_type is not OptionType.PE
            or ce_contract.token == pe_contract.token
        )
        if bad or ce_qty <= 0 or pe_qty <= 0:
            raise ValueError("Roll pair requires distinct CE/PE contracts and positive qtys")
        ce_w = RollLegWatch(
            contract=ce_contract,
            qty=ce_qty,
            status=RollWatchStatus.WATCHING,
            initial_ref_paise=ce_ref_paise,
            passive_limit_paise=ce_limit_paise,
            roll_trigger_paise=compute_roll_trigger_paise(ce_ref_paise, self._cfg),
            phase_entered_ist_sec=now_ist_sec,
            phase_entered_ts_ns=now_ns,
        )
        pe_w = RollLegWatch(
            contract=pe_contract,
            qty=pe_qty,
            status=RollWatchStatus.WATCHING,
            initial_ref_paise=pe_ref_paise,
            passive_limit_paise=pe_limit_paise,
            roll_trigger_paise=compute_roll_trigger_paise(pe_ref_paise, self._cfg),
            phase_entered_ist_sec=now_ist_sec,
            phase_entered_ts_ns=now_ns,
        )
        return RollPairState(
            trade_date=trade_date,
            status=RollPairStatus.WATCHING,
            ce_watch=ce_w,
            pe_watch=pe_w,
        )

    def _begin_cancel(
        self,
        watch: RollLegWatch,
        intent_kind: RollCancelIntent,
        reason: str,
        *,
        expired: bool,
        now_ns: int,
    ) -> tuple[RollLegWatch, tuple[OrderIntent, ...]]:
        if watch.status in _CANCELLED_WATCH or watch.status is RollWatchStatus.FILLED:
            return watch, ()
        if watch.status is RollWatchStatus.CANCEL_PENDING:
            if intent_kind is RollCancelIntent.ABORT_CANCEL:
                return (
                    replace(
                        watch,
                        cancel_intent=RollCancelIntent.ABORT_CANCEL,
                        cancel_reason=watch.cancel_reason or reason,
                        cancel_is_expiry=(watch.cancel_is_expiry or expired),
                    ),
                    (),
                )
            return watch, ()
        if watch.active_order_id is not None:
            upd = replace(
                watch,
                status=RollWatchStatus.CANCEL_PENDING,
                roll_pending_oid=watch.active_order_id,
                cancel_intent=intent_kind,
                cancel_reason=reason,
                cancel_is_expiry=expired,
                cancel_sent_ns=now_ns,
                last_action_ts_ns=now_ns,
            )
            return upd, (_make_cancel_intent(watch, reason),)
        if watch.ambiguous_place or watch.pending_place_tag:
            return (
                replace(
                    watch,
                    status=RollWatchStatus.CANCEL_PENDING,
                    cancel_intent=RollCancelIntent.ABORT_CANCEL,
                    cancel_reason=reason,
                    cancel_is_expiry=expired,
                    cancel_sent_ns=now_ns,
                ),
                (),
            )
        if watch.filled_qty > 0:
            return watch, ()
        terminal = RollWatchStatus.EXPIRED if expired else RollWatchStatus.CANCELLED
        return (
            replace(
                watch,
                status=terminal,
                cancel_intent=RollCancelIntent.NONE,
                cancel_reason=reason,
                cancel_is_expiry=expired,
            ),
            (),
        )

    def _cancel_both(
        self,
        pair: RollPairState,
        reason: str,
        *,
        expired: bool,
        now_ns: int,
        orphan_on_pending: bool = False,
    ) -> tuple[RollPairState, tuple[OrderIntent, ...]]:
        ce_k = (
            RollCancelIntent.PARTIAL_STOP_REMAINDER
            if pair.ce_watch.status is RollWatchStatus.PARTIAL_FILL
            else RollCancelIntent.ABORT_CANCEL
        )
        pe_k = (
            RollCancelIntent.PARTIAL_STOP_REMAINDER
            if pair.pe_watch.status is RollWatchStatus.PARTIAL_FILL
            else RollCancelIntent.ABORT_CANCEL
        )
        ce_w, ce_i = self._begin_cancel(pair.ce_watch, ce_k, reason, expired=expired, now_ns=now_ns)
        pe_w, pe_i = self._begin_cancel(pair.pe_watch, pe_k, reason, expired=expired, now_ns=now_ns)
        nxt = _update_pair_status(
            replace(pair, ce_watch=ce_w, pe_watch=pe_w),
            pair.abort_reason or reason,
            orphan_on_pending=orphan_on_pending,
        )
        return nxt, ce_i + pe_i

    def _pick_roll_or_match(
        self,
        pair: RollPairState,
        side: OptionType,
        ctx: RollMarketCtx,
    ) -> tuple[OptionContract, Tick] | None:
        watch = _watch_for(pair, side)
        other_w = _watch_for(pair, OptionType.PE if side is OptionType.CE else OptionType.CE)
        if watch.cancel_intent is RollCancelIntent.REPRICE_MATCH and pair.matched_ref_paise > 0:
            return select_closest_match_contract(
                ctx.master,
                ctx.expiry,
                side,
                pair.matched_ref_paise,
                other_w.contract.strike_paise,
                ctx.spot_paise,
                ctx.quotes_by_token,
                now_ns=ctx.now_ns,
                max_age_ns=ctx.max_age_ns,
                min_option_premium_paise=ctx.min_option_premium_paise,
                max_spread_bps=ctx.max_spread_bps,
                cfg=self._cfg,
                require_bid_ask_quotes=ctx.require_bid_ask_quotes,
                roll_trigger_paise=watch.roll_trigger_paise,
            )
        if watch.cancel_intent is RollCancelIntent.CHASE_MARKETABLE:
            q = ctx.quotes_by_token.get(watch.contract.token)
            if q is not None:
                ref = _eligible_roll_ref_px(
                    q,
                    ctx.now_ns,
                    ctx.max_age_ns,
                    ctx.min_option_premium_paise,
                    ctx.max_spread_bps,
                    watch.roll_trigger_paise,
                    require_bid_ask_quotes=ctx.require_bid_ask_quotes,
                )
                if ref > 0:
                    return watch.contract, q
            return None
        return select_next_roll_contract(
            ctx.master,
            ctx.expiry,
            watch.contract,
            ctx.spot_paise,
            ctx.quotes_by_token,
            now_ns=ctx.now_ns,
            max_age_ns=ctx.max_age_ns,
            min_option_premium_paise=ctx.min_option_premium_paise,
            max_spread_bps=ctx.max_spread_bps,
            cfg=self._cfg,
            require_bid_ask_quotes=ctx.require_bid_ask_quotes,
            roll_trigger_paise=watch.roll_trigger_paise,
        )

    def _handle_spike_watch(
        self,
        pair: RollPairState,
        side: OptionType,
        watch: RollLegWatch,
        ctx: RollMarketCtx,
    ) -> tuple[RollPairState, tuple[OrderIntent, ...]]:
        if watch.status is RollWatchStatus.PARTIAL_FILL:
            upd, ints = self._begin_cancel(
                watch,
                RollCancelIntent.PARTIAL_STOP_REMAINDER,
                "PARTIAL_FILL_SPIKE_STOP",
                expired=False,
                now_ns=ctx.now_ns,
            )
            return _update_pair_status(_with_watch(pair, side, upd), pair.abort_reason), ints
        if watch.roll_attempts >= self._cfg.max_rolls_per_leg:
            return self._cancel_both(
                pair,
                "MAX_ROLLS_EXHAUSTED",
                expired=False,
                now_ns=ctx.now_ns,
                orphan_on_pending=True,
            )
        if not _cooled(watch, ctx.now_ns, self._cfg.modify_cooldown_ns):
            return pair, ()
        cand = select_next_roll_contract(
            ctx.master,
            ctx.expiry,
            watch.contract,
            ctx.spot_paise,
            ctx.quotes_by_token,
            now_ns=ctx.now_ns,
            max_age_ns=ctx.max_age_ns,
            min_option_premium_paise=ctx.min_option_premium_paise,
            max_spread_bps=ctx.max_spread_bps,
            cfg=self._cfg,
            require_bid_ask_quotes=ctx.require_bid_ask_quotes,
            roll_trigger_paise=watch.roll_trigger_paise,
        )
        if cand is None:
            return self._cancel_both(
                pair,
                "PREMIUM_ROLL_NO_CANDIDATE",
                expired=False,
                now_ns=ctx.now_ns,
                orphan_on_pending=True,
            )
        upd, ints = self._begin_cancel(
            watch,
            RollCancelIntent.ROLL_NEXT,
            "PREMIUM_ROLL_SPIKE",
            expired=False,
            now_ns=ctx.now_ns,
        )
        return _update_pair_status(_with_watch(pair, side, upd), pair.abort_reason), ints

    def on_option_tick(
        self,
        pair: RollPairState,
        tick: Tick,
        ctx: RollMarketCtx,
    ) -> tuple[RollPairState, tuple[OrderIntent, ...]]:
        if pair.status in (*_TERMINAL_PAIR, RollPairStatus.UNWINDING_ORPHAN):
            return pair, ()
        if ctx.now_ist_sec >= ctx.entry_end_sec:
            return self._cancel_both(pair, "ENTRY_WINDOW_EXPIRED", expired=True, now_ns=ctx.now_ns)
        if tick.is_rest_fallback or tick.ltp_paise <= 0:
            return pair, ()
        side = _token_side(pair, tick.token)
        if side is None:
            return pair, ()
        watch = _watch_for(pair, side)
        if watch.status not in (RollWatchStatus.ORDER_RESTING, RollWatchStatus.PARTIAL_FILL):
            return pair, ()
        if not is_confirmed_spike_tick(
            tick, watch.roll_trigger_paise, max_spread_bps=ctx.max_spread_bps
        ):
            return pair, ()
        return self._handle_spike_watch(pair, side, watch, ctx)

    def _compute_roll_place_limit(
        self,
        pair: RollPairState,
        watch: RollLegWatch,
        contract: OptionContract,
        ref_px: int,
        *,
        is_rolled: bool,
        min_option_premium_paise: int,
    ) -> int | None:
        is_chase = watch.target_phase is RollTargetPhase.CHASE_MARKETABLE
        if (
            watch.cancel_intent is RollCancelIntent.REPRICE_MATCH
            and not is_chase
            and pair.matched_ref_paise > 0
        ):
            return compute_match_buy_limit_paise(
                pair.matched_ref_paise,
                contract.tick_size_paise,
                self._cfg,
                is_rolled=is_rolled,
                min_option_premium_paise=min_option_premium_paise,
            )
        return compute_passive_buy_limit_paise(
            ref_px,
            contract.tick_size_paise,
            self._cfg,
            is_rolled=is_rolled,
            chase_marketable=is_chase,
            min_option_premium_paise=min_option_premium_paise,
        )

    def plan_rolling_places(
        self,
        pair: RollPairState,
        ctx: RollMarketCtx,
    ) -> tuple[RollPairState, tuple[OrderIntent, ...]]:
        """Emit PLACE_ENTRY for confirmed terminal-cancelled ROLLING legs (zero double-fill)."""
        if pair.status in (*_TERMINAL_PAIR, RollPairStatus.UNWINDING_ORPHAN):
            return pair, ()
        if ctx.now_ist_sec >= ctx.entry_end_sec:
            return self._cancel_both(pair, "ENTRY_WINDOW_EXPIRED", expired=True, now_ns=ctx.now_ns)
        cur = pair
        intents: list[OrderIntent] = []
        for side in (OptionType.CE, OptionType.PE):
            w = _watch_for(cur, side)
            is_retry_watch = w.status is RollWatchStatus.WATCHING and w.last_action_ts_ns >= 0
            if w.status is not RollWatchStatus.ROLLING and not is_retry_watch:
                continue
            if (
                w.active_order_id is not None
                or w.roll_pending_oid is not None
                or w.pending_place_tag
                or w.ambiguous_place
                or w.filled_qty > 0
            ):
                continue
            if not _cooled(w, ctx.now_ns, self._cfg.modify_cooldown_ns):
                continue
            if is_retry_watch:
                retry_q = ctx.quotes_by_token.get(w.contract.token)
                cand = (w.contract, retry_q) if retry_q is not None else None
                is_rolled = False
            else:
                cand = self._pick_roll_or_match(cur, side, ctx)
                is_rolled = True
            if cand is None:
                continue
            next_c, next_q = cand
            ref_px = next_q.ask_paise if next_q.ask_paise > 0 else next_q.ltp_paise
            limit_px = self._compute_roll_place_limit(
                cur,
                w,
                next_c,
                ref_px,
                is_rolled=is_rolled,
                min_option_premium_paise=ctx.min_option_premium_paise,
            )
            if limit_px is None:
                continue
            is_chase = w.target_phase is RollTargetPhase.CHASE_MARKETABLE
            updated_w = replace(
                w,
                contract=next_c,
                initial_ref_paise=ref_px,
                passive_limit_paise=limit_px,
                roll_trigger_paise=compute_roll_trigger_paise(ref_px, self._cfg),
                last_action_ts_ns=ctx.now_ns,
            )
            cur = _with_watch(cur, side, updated_w)
            reason = (
                "STRANGLE_ENTRY"
                if is_retry_watch
                else (
                    "PREMIUM_ROLL_CHASE"
                    if is_chase
                    else (
                        "PREMIUM_ROLL_MATCH"
                        if w.cancel_intent is RollCancelIntent.REPRICE_MATCH
                        else "PREMIUM_ROLL_ENTRY"
                    )
                )
            )
            intents.append(_make_place_intent(updated_w, limit_px, reason))
        return cur, tuple(intents)

    def _timed_out(self, pair: RollPairState, now_ist_sec: int, now_ns: int) -> bool:
        t_sec = self._cfg.pair_fill_timeout_sec
        if t_sec <= 0 or pair.status is not RollPairStatus.ONE_FILLED_WAITING:
            return False
        ist_hit = (
            pair.first_fill_ist_sec >= 0
            and now_ist_sec >= pair.first_fill_ist_sec
            and (now_ist_sec - pair.first_fill_ist_sec) >= t_sec
        )
        ns_hit = (
            pair.first_fill_ts_ns >= 0
            and now_ns >= pair.first_fill_ts_ns
            and (now_ns - pair.first_fill_ts_ns) >= t_sec * 1_000_000_000
        )
        return ist_hit or ns_hit

    def _chase_due(self, watch: RollLegWatch, now_ist_sec: int, now_ns: int) -> bool:
        c_sec = self._cfg.chase_after_sec
        if (
            c_sec <= 0
            or watch.status is not RollWatchStatus.ORDER_RESTING
            or watch.target_phase is not RollTargetPhase.PASSIVE_LIMIT
            or watch.filled_qty > 0
        ):
            return False
        ist_hit = (
            watch.phase_entered_ist_sec >= 0
            and now_ist_sec >= watch.phase_entered_ist_sec
            and (now_ist_sec - watch.phase_entered_ist_sec) >= c_sec
        )
        ns_hit = (
            watch.phase_entered_ts_ns >= 0
            and now_ns >= watch.phase_entered_ts_ns
            and (now_ns - watch.phase_entered_ts_ns) >= c_sec * 1_000_000_000
        )
        return ist_hit or ns_hit

    def check_timeouts(
        self,
        pair: RollPairState,
        now_ist_sec: int,
        now_ns: int,
        entry_end_sec: int,
    ) -> tuple[RollPairState, tuple[OrderIntent, ...]]:
        if pair.status in _TERMINAL_PAIR:
            return pair, ()
        if now_ist_sec >= entry_end_sec:
            return self._cancel_both(pair, "ENTRY_WINDOW_EXPIRED", expired=True, now_ns=now_ns)
        if self._timed_out(pair, now_ist_sec, now_ns):
            return self._cancel_both(
                pair, "PAIR_FILL_TIMEOUT", expired=True, now_ns=now_ns, orphan_on_pending=True
            )
        if pair.status is RollPairStatus.ONE_FILLED_WAITING and self._cfg.chase_after_sec > 0:
            for side in (OptionType.CE, OptionType.PE):
                w = _watch_for(pair, side)
                if self._chase_due(w, now_ist_sec, now_ns) and _cooled(
                    w, now_ns, self._cfg.modify_cooldown_ns
                ):
                    upd, ints = self._begin_cancel(
                        w,
                        RollCancelIntent.CHASE_MARKETABLE,
                        "CHASE_AFTER_PASSIVE_TIMEOUT",
                        expired=False,
                        now_ns=now_ns,
                    )
                    return (
                        _update_pair_status(_with_watch(pair, side, upd), pair.abort_reason),
                        ints,
                    )
        return pair, ()

    def force_cancel_pair(
        self,
        pair: RollPairState,
        reason: str = "KILL_SWITCH",
        *,
        now_ns: int = 0,
    ) -> tuple[RollPairState, tuple[OrderIntent, ...]]:
        if pair.status in _TERMINAL_PAIR:
            return pair, ()
        return self._cancel_both(pair, reason, expired=False, now_ns=now_ns, orphan_on_pending=True)

    def owns_order_id(self, pair: RollPairState, order_id: str) -> bool:
        if not order_id:
            return False
        for w in (pair.ce_watch, pair.pe_watch):
            if (
                order_id == w.active_order_id
                or order_id == w.roll_pending_oid
                or order_id in w.retired_order_ids
            ):
                return True
        return False

    def rolling_sides(self, pair: RollPairState) -> frozenset[OptionType]:
        out: set[OptionType] = set()
        for side, w in ((OptionType.CE, pair.ce_watch), (OptionType.PE, pair.pe_watch)):
            if (
                w.status is RollWatchStatus.ROLLING
                or w.ambiguous_place
                or (
                    w.status is RollWatchStatus.CANCEL_PENDING
                    and w.cancel_intent in _NON_ABORT_INTENTS
                )
            ):
                out.add(side)
        return frozenset(out)

    def prepare_place(
        self,
        pair: RollPairState,
        side: OptionType,
        pending_tag: str,
        contract: OptionContract,
        limit_paise: int,
        ts_ns: int,
    ) -> RollPairState:
        w = _watch_for(pair, side)
        upd = replace(
            w,
            contract=contract,
            passive_limit_paise=limit_px_safe(limit_paise, w.passive_limit_paise),
            pending_place_tag=pending_tag,
            ambiguous_place=False,
            last_action_ts_ns=ts_ns,
        )
        return _with_watch(pair, side, upd)

    def attach_order_id(
        self,
        pair: RollPairState,
        side: OptionType,
        order_id: str,
        *,
        now_ist_sec: int = -1,
        now_ns: int = -1,
    ) -> RollPairState:
        w = _watch_for(pair, side)
        if w.status in _CANCELLED_WATCH or w.status is RollWatchStatus.FILLED:
            return pair
        if not order_id or order_id in w.retired_order_ids:
            return pair
        if w.status is RollWatchStatus.CANCEL_PENDING:
            upd = (
                replace(
                    w,
                    active_order_id=order_id,
                    roll_pending_oid=order_id,
                    pending_place_tag="",
                    ambiguous_place=False,
                )
                if w.active_order_id is None
                else w
            )
            return _with_watch(pair, side, upd)
        upd = replace(
            w,
            status=RollWatchStatus.ORDER_RESTING,
            active_order_id=order_id,
            roll_pending_oid=None,
            pending_place_tag="",
            ambiguous_place=False,
            phase_entered_ist_sec=now_ist_sec if now_ist_sec >= 0 else w.phase_entered_ist_sec,
            phase_entered_ts_ns=now_ns if now_ns >= 0 else w.phase_entered_ts_ns,
            cancel_intent=RollCancelIntent.NONE,
            cancel_reason="",
            cancel_is_expiry=False,
            cancel_sent_ns=-1,
        )
        return _update_pair_status(_with_watch(pair, side, upd), pair.abort_reason)

    def mark_place_ambiguous(
        self, pair: RollPairState, side: OptionType, ts_ns: int
    ) -> RollPairState:
        w = _watch_for(pair, side)
        return _with_watch(pair, side, replace(w, ambiguous_place=True, last_action_ts_ns=ts_ns))

    def rollback_place(
        self,
        pair: RollPairState,
        side: OptionType,
        *,
        failed_ts_ns: int = -1,
        abort: bool = False,
        reason: str = "PLACE_ENTRY_FAILED",
        restore_watch: RollLegWatch | None = None,
    ) -> RollPairState:
        w = _watch_for(pair, side)
        if w.status is RollWatchStatus.FILLED or w.filled_qty > 0:
            return pair
        base = restore_watch if restore_watch is not None else w
        nxt_status = (
            RollWatchStatus.CANCELLED
            if abort
            else (RollWatchStatus.ROLLING if w.retired_order_ids else RollWatchStatus.WATCHING)
        )
        upd = replace(
            base,
            status=nxt_status,
            active_order_id=None,
            pending_place_tag="",
            ambiguous_place=False,
            cancel_reason=reason if abort else base.cancel_reason,
            last_action_ts_ns=failed_ts_ns if failed_ts_ns >= 0 else w.last_action_ts_ns,
        )
        return _update_pair_status(
            _with_watch(pair, side, upd), pair.abort_reason or (reason if abort else "")
        )

    def mark_handed_off(self, pair: RollPairState, side: OptionType) -> RollPairState:
        w = _watch_for(pair, side)
        if w.status is not RollWatchStatus.FILLED:
            return pair
        return (
            replace(pair, ce_handed_off=True)
            if side is OptionType.CE
            else replace(pair, pe_handed_off=True)
        )

    def reset_monotonic_timers(self, pair: RollPairState) -> RollPairState:
        def _rst(w: RollLegWatch) -> RollLegWatch:
            return replace(w, phase_entered_ts_ns=-1, cancel_sent_ns=-1, last_action_ts_ns=-1)

        return replace(
            pair,
            first_fill_ts_ns=-1,
            ce_watch=_rst(pair.ce_watch),
            pe_watch=_rst(pair.pe_watch),
        )

    def _handle_open_update(
        self,
        watch: RollLegWatch,
        update: OrderUpdate,
    ) -> RollLegWatch:
        if update.filled_qty <= 0:
            return watch
        new_qty = max(watch.filled_qty, update.filled_qty)
        accept_avg = update.avg_price_paise > 0 and (
            update.filled_qty >= watch.filled_qty or watch.avg_fill_paise <= 0
        )
        eff_avg = update.avg_price_paise if accept_avg else watch.avg_fill_paise
        new_val = (new_qty * eff_avg) if (accept_avg and new_qty > 0) else watch.filled_value_paise
        return replace(
            watch,
            status=RollWatchStatus.PARTIAL_FILL,
            filled_qty=new_qty,
            avg_fill_paise=eff_avg,
            filled_value_paise=new_val,
        )

    def _handle_terminal_fill(
        self,
        watch: RollLegWatch,
        update: OrderUpdate,
    ) -> RollLegWatch | None:
        eff_qty = max(watch.filled_qty, update.filled_qty)
        if update.filled_qty > watch.filled_qty and update.avg_price_paise <= 0:
            return None
        accept_avg = update.avg_price_paise > 0 and (
            update.filled_qty >= watch.filled_qty or watch.avg_fill_paise <= 0
        )
        eff_avg = update.avg_price_paise if accept_avg else watch.avg_fill_paise
        if (eff_qty > 0 or update.status is OrderStatus.COMPLETE) and eff_avg <= 0:
            return None
        qty = eff_qty if eff_qty > 0 else watch.qty
        return replace(
            watch,
            status=RollWatchStatus.FILLED,
            filled_qty=qty,
            avg_fill_paise=eff_avg,
            filled_value_paise=qty * eff_avg,
            roll_pending_oid=None,
            cancel_intent=RollCancelIntent.NONE,
            cancel_reason="",
            cancel_sent_ns=-1,
        )

    def _handle_zero_fill_cancel(
        self,
        watch: RollLegWatch,
        update: OrderUpdate,
        now_ns: int,
    ) -> RollLegWatch:
        retired = _retire_oid(watch.retired_order_ids, update.order_id)
        can_roll = (
            watch.status is RollWatchStatus.CANCEL_PENDING
            and watch.cancel_intent in _NON_ABORT_INTENTS
            and watch.roll_attempts < self._cfg.max_rolls_per_leg
        )
        if can_roll:
            next_phase = (
                RollTargetPhase.CHASE_MARKETABLE
                if watch.cancel_intent is RollCancelIntent.CHASE_MARKETABLE
                else watch.target_phase
            )
            return replace(
                watch,
                status=RollWatchStatus.ROLLING,
                active_order_id=None,
                roll_pending_oid=None,
                retired_order_ids=retired,
                roll_attempts=watch.roll_attempts + 1,
                target_phase=next_phase,
                cancel_sent_ns=-1,
                last_action_ts_ns=now_ns,
            )
        terminal = RollWatchStatus.EXPIRED if watch.cancel_is_expiry else RollWatchStatus.CANCELLED
        return replace(
            watch,
            status=terminal,
            active_order_id=None,
            roll_pending_oid=None,
            retired_order_ids=retired,
            cancel_intent=RollCancelIntent.NONE,
            cancel_sent_ns=-1,
        )

    def _apply_watch_order_update(
        self,
        prev_w: RollLegWatch,
        update: OrderUpdate,
        now_ns: int,
    ) -> RollLegWatch | None:
        if update.token and update.token != prev_w.contract.token:
            return None
        if prev_w.status is RollWatchStatus.FILLED:
            return None
        if update.status is OrderStatus.OPEN:
            next_w = self._handle_open_update(prev_w, update)
        elif update.status is OrderStatus.COMPLETE or (
            update.status in (OrderStatus.CANCELLED, OrderStatus.REJECTED) and update.filled_qty > 0
        ):
            next_w = self._handle_terminal_fill(prev_w, update)
            if next_w is None:
                return None
        elif update.status in (OrderStatus.CANCELLED, OrderStatus.REJECTED):
            if prev_w.filled_qty > 0:
                return None
            next_w = self._handle_zero_fill_cancel(prev_w, update, now_ns)
        else:
            return None
        return None if next_w == prev_w else next_w

    def _react_sibling_after_update(
        self,
        pair: RollPairState,
        next_w: RollLegWatch,
        other_w: RollLegWatch,
        matched_ref: int,
        now_ns: int,
        *,
        min_option_premium_paise: int = 500,
        now_ist_sec: int = -1,
        entry_end_sec: int = 0,
    ) -> tuple[RollLegWatch, tuple[OrderIntent, ...], str]:
        reason = pair.abort_reason
        if next_w.status in _CANCELLED_WATCH:
            if other_w.status in _ACTIVE_WATCH:
                reason = reason or next_w.cancel_reason or "SIBLING_CANCELLED"
                kind = (
                    RollCancelIntent.PARTIAL_STOP_REMAINDER
                    if other_w.status is RollWatchStatus.PARTIAL_FILL
                    else RollCancelIntent.ABORT_CANCEL
                )
                upd, ints = self._begin_cancel(
                    other_w, kind, reason, expired=next_w.cancel_is_expiry, now_ns=now_ns
                )
                return upd, ints, reason
            return other_w, (), reason
        window_open = entry_end_sec <= 0 or now_ist_sec < 0 or now_ist_sec < entry_end_sec
        can_match = (
            window_open
            and next_w.status is RollWatchStatus.FILLED
            and other_w.status is RollWatchStatus.ORDER_RESTING
            and other_w.filled_qty == 0
            and other_w.roll_attempts < self._cfg.max_rolls_per_leg
            and self._cfg.max_match_skew_paise > 0
            and matched_ref > 0
        )
        if not can_match:
            return other_w, (), reason
        want_px = (
            compute_passive_buy_limit_paise(
                matched_ref,
                other_w.contract.tick_size_paise,
                self._cfg,
                is_rolled=(other_w.roll_attempts > 0),
                chase_marketable=True,
                min_option_premium_paise=min_option_premium_paise,
            )
            if other_w.target_phase is RollTargetPhase.CHASE_MARKETABLE
            else compute_match_buy_limit_paise(
                matched_ref,
                other_w.contract.tick_size_paise,
                self._cfg,
                is_rolled=(other_w.roll_attempts > 0),
                min_option_premium_paise=min_option_premium_paise,
            )
        )
        if (
            want_px is not None
            and abs(other_w.passive_limit_paise - want_px) > self._cfg.max_match_skew_paise
        ):
            upd, ints = self._begin_cancel(
                other_w,
                RollCancelIntent.REPRICE_MATCH,
                "REPRICE_MATCH_SIBLING",
                expired=False,
                now_ns=now_ns,
            )
            return upd, ints, reason
        return other_w, (), reason

    def on_order_update(
        self,
        pair: RollPairState,
        update: OrderUpdate,
        now_ist_sec: int,
        now_ns: int,
        *,
        min_option_premium_paise: int = 500,
        entry_end_sec: int = 0,
    ) -> tuple[RollPairState, tuple[OrderIntent, ...], tuple[OptionType, ...], str]:
        """Apply OrderUpdate with retired-OID & token firewalls."""
        for w in (pair.ce_watch, pair.pe_watch):
            if update.order_id in w.retired_order_ids:
                halt = "STALE_RETIRED_ORDER_FILL" if update.filled_qty > 0 else ""
                return pair, (), (), halt
        side = _order_side(pair, update.order_id)
        if side is None:
            return pair, (), (), ""
        other_side = OptionType.PE if side is OptionType.CE else OptionType.CE
        prev_w = _watch_for(pair, side)
        next_w = self._apply_watch_order_update(prev_w, update, now_ns)
        if next_w is None:
            return pair, (), (), ""
        handed_off = pair.ce_handed_off if side is OptionType.CE else pair.pe_handed_off
        newly = (
            (side,)
            if prev_w.status is not RollWatchStatus.FILLED
            and next_w.status is RollWatchStatus.FILLED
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
        matched_ref = (
            next_w.avg_fill_paise
            if next_w.status is RollWatchStatus.FILLED
            and pair.matched_ref_paise <= 0
            and next_w.avg_fill_paise > 0
            else pair.matched_ref_paise
        )
        other_w, intents, reason = self._react_sibling_after_update(
            pair,
            next_w,
            _watch_for(pair, other_side),
            matched_ref,
            now_ns,
            min_option_premium_paise=min_option_premium_paise,
            now_ist_sec=now_ist_sec,
            entry_end_sec=entry_end_sec,
        )
        out = _update_pair_status(
            replace(
                _with_watch(_with_watch(pair, side, next_w), other_side, other_w),
                first_fill_ist_sec=first_ist,
                first_fill_ts_ns=first_ns,
                matched_ref_paise=matched_ref,
            ),
            reason,
        )
        return out, intents, newly, ""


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
        "retired_order_ids": list(w.retired_order_ids),
        "roll_attempts": w.roll_attempts,
        "cancel_intent": w.cancel_intent.value,
        "cancel_reason": w.cancel_reason,
        "cancel_is_expiry": w.cancel_is_expiry,
        "cancel_sent_ns": w.cancel_sent_ns,
        "last_action_ts_ns": w.last_action_ts_ns,
        "filled_qty": w.filled_qty,
        "avg_fill_paise": w.avg_fill_paise,
        "filled_value_paise": w.filled_value_paise,
    }


def _req_int(raw: Mapping[str, object], key: str, *, min_val: int = 0) -> int:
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
        retired_order_ids=tuple(retired_raw),
        roll_attempts=_req_int(raw, "roll_attempts"),
        cancel_intent=RollCancelIntent(_req_str(raw, "cancel_intent")),
        cancel_reason=_req_str(raw, "cancel_reason"),
        cancel_is_expiry=_req_bool(raw, "cancel_is_expiry"),
        cancel_sent_ns=_req_int(raw, "cancel_sent_ns", min_val=-1),
        last_action_ts_ns=_req_int(raw, "last_action_ts_ns", min_val=-1),
        filled_qty=_req_int(raw, "filled_qty"),
        avg_fill_paise=_req_int(raw, "avg_fill_paise"),
        filled_value_paise=_req_int(raw, "filled_value_paise"),
    )
    _validate_watch_invariants(w)
    return w


def roll_pair_to_dict(pair: RollPairState) -> dict[str, object]:
    return {
        "schema_version": pair.schema_version,
        "trade_date": pair.trade_date,
        "status": pair.status.value,
        "ce_watch": _watch_to_dict(pair.ce_watch),
        "pe_watch": _watch_to_dict(pair.pe_watch),
        "first_fill_ist_sec": pair.first_fill_ist_sec,
        "first_fill_ts_ns": pair.first_fill_ts_ns,
        "matched_ref_paise": pair.matched_ref_paise,
        "abort_reason": pair.abort_reason,
        "ce_handed_off": pair.ce_handed_off,
        "pe_handed_off": pair.pe_handed_off,
    }


def roll_pair_from_dict(raw: Mapping[str, object]) -> RollPairState:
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
        abort_reason=str(raw.get("abort_reason", "")),
        ce_handed_off=ce_h,
        pe_handed_off=pe_h,
        schema_version=1,
    )
