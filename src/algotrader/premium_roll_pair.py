from __future__ import annotations

from dataclasses import replace

from algotrader.models import (
    OptionContract,
    OptionType,
    OrderIntent,
    OrderStatus,
    OrderUpdate,
    Tick,
)
from algotrader.premium_roll import (
    TargetPremiumRollConfig,
    _eligible_roll_ref_px,
    compute_match_buy_limit_paise,
    compute_passive_buy_limit_paise,
    compute_roll_trigger_paise,
    is_confirmed_spike_tick,
    select_next_roll_contract,
)
from algotrader.roll_pair_models import (
    _ACTIVE_WATCH,
    _CANCELLED_WATCH,
    _NON_ABORT_INTENTS,
    _TERMINAL_PAIR,
    BuyLinkEvent,
    BuyLinkEventKind,
    RollCancelIntent,
    RollLegWatch,
    RollMarketCtx,
    RollPairState,
    RollPairStatus,
    RollTargetPhase,
    RollWatchStatus,
    _contract_to_dict,
    _cooled,
    _derive_pair_status,
    _make_cancel_intent,
    _make_place_intent,
    _order_side,
    _retire_oid,
    _token_side,
    _update_pair_status,
    _watch_for,
    _with_watch,
    limit_px_safe,
    roll_pair_from_dict,
    roll_pair_to_dict,
)
from algotrader.roll_pair_policy import (
    compute_roll_order_limit,
    effective_leg2_budget_cap_paise,
    is_spot_drift_exceeded,
    pick_roll_or_match_contract,
    should_reanchor_down,
    should_reprice_match,
)

__all__ = [
    "BuyLinkEvent",
    "BuyLinkEventKind",
    "PremiumRollPairCoordinator",
    "RollCancelIntent",
    "RollLegWatch",
    "RollMarketCtx",
    "RollPairState",
    "RollPairStatus",
    "RollTargetPhase",
    "RollWatchStatus",
    "_contract_to_dict",
    "_derive_pair_status",
    "limit_px_safe",
    "roll_pair_from_dict",
    "roll_pair_to_dict",
]

_ONE_SEC_NS = 1_000_000_000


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
        entry_spot_paise: int = 0,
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
            entry_spot_paise=max(0, entry_spot_paise),
        )

    def _begin_cancel(
        self,
        watch: RollLegWatch,
        intent_kind: RollCancelIntent,
        reason: str,
        *,
        expired: bool,
        now_ns: int,
        now_ist_sec: int = -1,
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
                cancel_sent_ist_sec=now_ist_sec,
                cancel_sent_ns=now_ns,
                last_action_ts_ns=now_ns,
                spike_confirm_count=0,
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
                    cancel_sent_ist_sec=now_ist_sec,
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
                needs_retry=False,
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
        now_ist_sec: int = -1,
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
        ce_w, ce_i = self._begin_cancel(
            pair.ce_watch, ce_k, reason, expired=expired, now_ns=now_ns, now_ist_sec=now_ist_sec
        )
        pe_w, pe_i = self._begin_cancel(
            pair.pe_watch, pe_k, reason, expired=expired, now_ns=now_ns, now_ist_sec=now_ist_sec
        )
        nxt = _update_pair_status(
            replace(pair, ce_watch=ce_w, pe_watch=pe_w),
            pair.abort_reason or reason,
            orphan_on_pending=orphan_on_pending,
        )
        return nxt, ce_i + pe_i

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
                now_ist_sec=ctx.now_ist_sec,
            )
            return _update_pair_status(_with_watch(pair, side, upd), pair.abort_reason), ints
        if watch.roll_attempts >= self._cfg.max_rolls_per_leg:
            return self._cancel_both(
                pair,
                "MAX_ROLLS_EXHAUSTED",
                expired=False,
                now_ns=ctx.now_ns,
                now_ist_sec=ctx.now_ist_sec,
                orphan_on_pending=True,
            )
        if not _cooled(watch, ctx.now_ns, self._cfg.modify_cooldown_ns):
            return pair, ()
        other_w = _watch_for(pair, OptionType.PE if side is OptionType.CE else OptionType.CE)
        rem_budget = effective_leg2_budget_cap_paise(pair, self._cfg, ctx.rem_budget_paise)
        if rem_budget is not None and rem_budget <= 0:
            return self._cancel_both(
                pair,
                "BUDGET_EXHAUSTED",
                expired=False,
                now_ns=ctx.now_ns,
                now_ist_sec=ctx.now_ist_sec,
                orphan_on_pending=True,
            )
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
            sibling_strike_paise=other_w.contract.strike_paise,
            target_premium_paise=pair.matched_ref_paise or self._cfg.target_premium_paise,
            max_ask_paise=(rem_budget or 0),
        )
        if cand is None:
            return self._cancel_both(
                pair,
                "PREMIUM_ROLL_NO_CANDIDATE",
                expired=False,
                now_ns=ctx.now_ns,
                now_ist_sec=ctx.now_ist_sec,
                orphan_on_pending=True,
            )
        upd, ints = self._begin_cancel(
            watch,
            RollCancelIntent.ROLL_NEXT,
            "PREMIUM_ROLL_SPIKE",
            expired=False,
            now_ns=ctx.now_ns,
            now_ist_sec=ctx.now_ist_sec,
        )
        return _update_pair_status(_with_watch(pair, side, upd), pair.abort_reason), ints

    def _maybe_reanchor_on_tick(
        self,
        pair: RollPairState,
        side: OptionType,
        watch: RollLegWatch,
        tick: Tick,
        ctx: RollMarketCtx,
    ) -> tuple[RollPairState, tuple[OrderIntent, ...]]:
        if (
            pair.status is not RollPairStatus.WATCHING
            or watch.status is not RollWatchStatus.ORDER_RESTING
            or watch.filled_qty > 0
            or watch.reanchor_attempts >= self._cfg.max_reanchor_attempts
            or not _cooled(watch, ctx.now_ns, self._cfg.modify_cooldown_ns)
        ):
            return pair, ()
        ref_px = _eligible_roll_ref_px(
            tick,
            ctx.now_ns,
            ctx.max_age_ns,
            ctx.min_option_premium_paise,
            ctx.max_spread_bps,
            watch.roll_trigger_paise,
            require_bid_ask_quotes=ctx.require_bid_ask_quotes,
        )
        if (
            ref_px <= 0
            or should_reanchor_down(
                watch, ref_px, self._cfg, min_option_premium_paise=ctx.min_option_premium_paise
            )
            is None
        ):
            return pair, ()
        upd, ints = self._begin_cancel(
            watch,
            RollCancelIntent.REANCHOR_DOWN,
            "REANCHOR_LOWER_ASK",
            expired=False,
            now_ns=ctx.now_ns,
            now_ist_sec=ctx.now_ist_sec,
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
            return self._cancel_both(
                pair,
                "ENTRY_WINDOW_EXPIRED",
                expired=True,
                now_ns=ctx.now_ns,
                now_ist_sec=ctx.now_ist_sec,
                orphan_on_pending=True,
            )
        if tick.is_rest_fallback or tick.ltp_paise <= 0:
            return pair, ()
        side = _token_side(pair, tick.token)
        if side is None:
            return pair, ()
        watch = _watch_for(pair, side)
        other_w = _watch_for(pair, OptionType.PE if side is OptionType.CE else OptionType.CE)
        if (
            other_w.status in _CANCELLED_WATCH
            or other_w.cancel_intent is RollCancelIntent.ABORT_CANCEL
        ):
            return pair, ()
        if watch.status not in (RollWatchStatus.ORDER_RESTING, RollWatchStatus.PARTIAL_FILL):
            return pair, ()
        if (
            watch.status is RollWatchStatus.ORDER_RESTING
            and watch.filled_qty == 0
            and tick.ltp_paise < ctx.min_option_premium_paise
        ):
            return self._cancel_both(
                pair,
                "BELOW_MIN_PREMIUM_FLOOR",
                expired=False,
                now_ns=ctx.now_ns,
                now_ist_sec=ctx.now_ist_sec,
                orphan_on_pending=True,
            )
        if not is_confirmed_spike_tick(
            tick, watch.roll_trigger_paise, max_spread_bps=ctx.max_spread_bps
        ):
            cleared = (
                _with_watch(pair, side, replace(watch, spike_confirm_count=0))
                if watch.spike_confirm_count > 0
                else pair
            )
            return self._maybe_reanchor_on_tick(cleared, side, _watch_for(cleared, side), tick, ctx)
        confirms = watch.spike_confirm_count + 1
        if confirms < self._cfg.spike_confirm_ticks:
            return _with_watch(pair, side, replace(watch, spike_confirm_count=confirms)), ()
        return self._handle_spike_watch(pair, side, replace(watch, spike_confirm_count=0), ctx)

    def _rolling_wait_exceeded(self, watch: RollLegWatch, now_ist_sec: int, now_ns: int) -> bool:
        limit = self._cfg.max_rolling_wait_sec
        if limit <= 0 or watch.status is not RollWatchStatus.ROLLING:
            return False
        ist_hit = (
            watch.rolling_since_ist_sec >= 0
            and now_ist_sec >= watch.rolling_since_ist_sec
            and (now_ist_sec - watch.rolling_since_ist_sec) >= limit
        )
        ns_hit = (
            watch.rolling_since_ts_ns >= 0
            and now_ns >= watch.rolling_since_ts_ns
            and (now_ns - watch.rolling_since_ts_ns) >= limit * _ONE_SEC_NS
        )
        return ist_hit or ns_hit

    def _pick_retry_candidate(
        self,
        pair: RollPairState,
        side: OptionType,
        watch: RollLegWatch,
        ctx: RollMarketCtx,
    ) -> tuple[OptionContract, Tick] | None:
        if pair.matched_ref_paise > 0:
            return pick_roll_or_match_contract(
                _with_watch(
                    pair, side, replace(watch, cancel_intent=RollCancelIntent.REPRICE_MATCH)
                ),
                side,
                ctx,
                self._cfg,
            )
        q = ctx.quotes_by_token.get(watch.contract.token)
        if q is None:
            return None
        ref = _eligible_roll_ref_px(
            q,
            ctx.now_ns,
            ctx.max_age_ns,
            ctx.min_option_premium_paise,
            ctx.max_spread_bps,
            watch.roll_trigger_paise,
            require_bid_ask_quotes=ctx.require_bid_ask_quotes,
        )
        if ref <= 0:
            return None
        return watch.contract, q

    def _plan_single_side(
        self,
        pair: RollPairState,
        side: OptionType,
        ctx: RollMarketCtx,
    ) -> tuple[RollPairState, OrderIntent | None, str]:
        w = _watch_for(pair, side)
        is_retry = w.status is RollWatchStatus.WATCHING and w.needs_retry
        if w.status is not RollWatchStatus.ROLLING and not is_retry:
            return pair, None, ""
        if (
            w.active_order_id is not None
            or w.roll_pending_oid is not None
            or w.pending_place_tag
            or w.ambiguous_place
            or w.filled_qty > 0
        ):
            return pair, None, ""
        if w.transient_retry_count > self._cfg.max_transient_retries:
            return pair, None, "TRANSIENT_RETRIES_EXHAUSTED"
        if is_spot_drift_exceeded(pair, ctx.spot_paise, self._cfg):
            return pair, None, "SPOT_DRIFT_ABORT"
        if not _cooled(w, ctx.now_ns, self._cfg.modify_cooldown_ns):
            return pair, None, ""
        cand = (
            self._pick_retry_candidate(pair, side, w, ctx)
            if is_retry
            else pick_roll_or_match_contract(pair, side, ctx, self._cfg)
        )
        if cand is None:
            return (
                pair,
                None,
                (
                    "ROLLING_NO_CANDIDATE_TIMEOUT"
                    if self._rolling_wait_exceeded(w, ctx.now_ist_sec, ctx.now_ns)
                    else ""
                ),
            )
        next_c, next_q = cand
        ref_px = next_q.ask_paise if next_q.ask_paise > 0 else next_q.ltp_paise
        keep_entry_cap = is_retry or w.cancel_intent in (
            RollCancelIntent.REANCHOR_DOWN,
            RollCancelIntent.REPRICE_MATCH,
        )
        is_rolled = (w.roll_attempts > 0) if keep_entry_cap else True
        limit_px = compute_roll_order_limit(
            pair, w, next_c, ref_px, ctx, self._cfg, is_rolled=is_rolled
        )
        preserve_reanchor_ref = (
            w.cancel_intent is RollCancelIntent.REANCHOR_DOWN
            and pair.matched_ref_paise <= 0
            and next_c.token == w.contract.token
            and w.passive_limit_paise > 0
            and limit_px is not None
            and limit_px >= w.passive_limit_paise
        )
        if preserve_reanchor_ref:
            limit_px = w.passive_limit_paise
        if limit_px is None:
            return (
                pair,
                None,
                (
                    "ROLLING_NO_CANDIDATE_TIMEOUT"
                    if self._rolling_wait_exceeded(w, ctx.now_ist_sec, ctx.now_ns)
                    else ""
                ),
            )
        is_chase = w.target_phase is RollTargetPhase.CHASE_MARKETABLE
        eff_qty = (
            pair.locked_qty
            if (
                pair.locked_qty > 0
                and pair.locked_qty < w.qty
                and pair.locked_qty % next_c.lot_size == 0
            )
            else w.qty
        )
        updated_w = replace(
            w,
            contract=next_c,
            qty=eff_qty,
            initial_ref_paise=w.initial_ref_paise if preserve_reanchor_ref else ref_px,
            passive_limit_paise=limit_px,
            roll_trigger_paise=(
                w.roll_trigger_paise
                if preserve_reanchor_ref
                else compute_roll_trigger_paise(ref_px, self._cfg)
            ),
            needs_retry=False,
            rolling_since_ist_sec=-1,
            rolling_since_ts_ns=-1,
            last_action_ts_ns=ctx.now_ns,
        )
        reason = (
            "STRANGLE_ENTRY"
            if is_retry
            else (
                "PREMIUM_ROLL_CHASE"
                if is_chase
                else (
                    "PREMIUM_ROLL_MATCH"
                    if (
                        w.cancel_intent is RollCancelIntent.REPRICE_MATCH
                        or pair.matched_ref_paise > 0
                    )
                    else (
                        "PREMIUM_ROLL_REANCHOR"
                        if w.cancel_intent is RollCancelIntent.REANCHOR_DOWN
                        else "PREMIUM_ROLL_ENTRY"
                    )
                )
            )
        )
        return (
            _with_watch(pair, side, updated_w),
            _make_place_intent(updated_w, limit_px, reason),
            "",
        )

    def plan_rolling_places(
        self,
        pair: RollPairState,
        ctx: RollMarketCtx,
    ) -> tuple[RollPairState, tuple[OrderIntent, ...]]:
        """Emit PLACE_ENTRY for confirmed terminal-cancelled ROLLING or retry-queued legs."""
        if pair.status in (*_TERMINAL_PAIR, RollPairStatus.UNWINDING_ORPHAN):
            return pair, ()
        if ctx.now_ist_sec >= ctx.entry_end_sec:
            return self._cancel_both(
                pair,
                "ENTRY_WINDOW_EXPIRED",
                expired=True,
                now_ns=ctx.now_ns,
                now_ist_sec=ctx.now_ist_sec,
                orphan_on_pending=True,
            )
        cur = pair
        intents: list[OrderIntent] = []
        for side in (OptionType.CE, OptionType.PE):
            cur, maybe_int, abort_reason = self._plan_single_side(cur, side, ctx)
            if abort_reason:
                return self._cancel_both(
                    cur,
                    abort_reason,
                    expired=False,
                    now_ns=ctx.now_ns,
                    now_ist_sec=ctx.now_ist_sec,
                    orphan_on_pending=True,
                )
            if maybe_int is not None:
                intents.append(maybe_int)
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
            and (now_ns - pair.first_fill_ts_ns) >= t_sec * _ONE_SEC_NS
        )
        return ist_hit or ns_hit

    def _chase_due(
        self, pair: RollPairState, watch: RollLegWatch, now_ist_sec: int, now_ns: int
    ) -> bool:
        c_sec = self._cfg.chase_after_sec
        if (
            c_sec <= 0
            or watch.status not in (RollWatchStatus.ORDER_RESTING, RollWatchStatus.PARTIAL_FILL)
            or watch.filled_qty >= watch.qty
        ):
            return False
        if watch.target_phase is RollTargetPhase.PASSIVE_LIMIT:
            base_ist = (
                pair.first_fill_ist_sec
                if pair.first_fill_ist_sec >= 0
                else watch.phase_entered_ist_sec
            )
            base_ns = (
                pair.first_fill_ts_ns if pair.first_fill_ts_ns >= 0 else watch.phase_entered_ts_ns
            )
            wait_sec = c_sec
        else:
            if watch.chase_steps >= self._cfg.max_chase_steps:
                return False
            base_ist = watch.phase_entered_ist_sec
            base_ns = watch.phase_entered_ts_ns
            rem_window = (
                max(0, self._cfg.pair_fill_timeout_sec - c_sec)
                if self._cfg.pair_fill_timeout_sec > c_sec
                else 90
            )
            wait_sec = max(30, rem_window // self._cfg.max_chase_steps)
        ist_hit = base_ist >= 0 and now_ist_sec >= base_ist and (now_ist_sec - base_ist) >= wait_sec
        ns_hit = base_ns >= 0 and now_ns >= base_ns and (now_ns - base_ns) >= wait_sec * _ONE_SEC_NS
        return ist_hit or ns_hit

    def _cancel_retry_due(self, watch: RollLegWatch, now_ist_sec: int, now_ns: int) -> bool:
        if watch.status is not RollWatchStatus.CANCEL_PENDING or watch.active_order_id is None:
            return False
        timeout_sec = self._cfg.cancel_confirm_timeout_sec
        min_cd = max(self._cfg.modify_cooldown_ns, timeout_sec * _ONE_SEC_NS)
        if not _cooled(watch, now_ns, min_cd):
            return False
        ist_hit = (
            watch.cancel_sent_ist_sec >= 0
            and now_ist_sec >= watch.cancel_sent_ist_sec
            and (now_ist_sec - watch.cancel_sent_ist_sec) >= timeout_sec
        )
        ns_hit = (
            watch.cancel_sent_ns >= 0
            and now_ns >= watch.cancel_sent_ns
            and (now_ns - watch.cancel_sent_ns) >= timeout_sec * _ONE_SEC_NS
        )
        return ist_hit or ns_hit

    def _check_watch_stalls(
        self,
        pair: RollPairState,
        now_ist_sec: int,
        now_ns: int,
    ) -> tuple[RollPairState, tuple[OrderIntent, ...]] | None:
        for side in (OptionType.CE, OptionType.PE):
            w = _watch_for(pair, side)
            if self._cancel_retry_due(w, now_ist_sec, now_ns):
                upd = replace(
                    w,
                    cancel_sent_ist_sec=now_ist_sec,
                    cancel_sent_ns=now_ns,
                    last_action_ts_ns=now_ns,
                )
                return _with_watch(pair, side, upd), (
                    _make_cancel_intent(w, w.cancel_reason or "CANCEL_TIMEOUT_RETRY"),
                )
        for side in (OptionType.CE, OptionType.PE):
            w = _watch_for(pair, side)
            if w.status is RollWatchStatus.ROLLING and self._rolling_wait_exceeded(
                w, now_ist_sec, now_ns
            ):
                return self._cancel_both(
                    pair,
                    "ROLLING_NO_CANDIDATE_TIMEOUT",
                    expired=False,
                    now_ns=now_ns,
                    now_ist_sec=now_ist_sec,
                    orphan_on_pending=True,
                )
        return None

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
            return self._cancel_both(
                pair,
                "ENTRY_WINDOW_EXPIRED",
                expired=True,
                now_ns=now_ns,
                now_ist_sec=now_ist_sec,
                orphan_on_pending=True,
            )
        if self._timed_out(pair, now_ist_sec, now_ns):
            return self._cancel_both(
                pair,
                "PAIR_FILL_TIMEOUT",
                expired=True,
                now_ns=now_ns,
                now_ist_sec=now_ist_sec,
                orphan_on_pending=True,
            )
        stalled = self._check_watch_stalls(pair, now_ist_sec, now_ns)
        if stalled is not None:
            return stalled
        if pair.status is RollPairStatus.ONE_FILLED_WAITING and self._cfg.chase_after_sec > 0:
            for side in (OptionType.CE, OptionType.PE):
                w = _watch_for(pair, side)
                if self._chase_due(pair, w, now_ist_sec, now_ns) and _cooled(
                    w, now_ns, self._cfg.modify_cooldown_ns
                ):
                    kind = (
                        RollCancelIntent.PARTIAL_STOP_REMAINDER
                        if w.status is RollWatchStatus.PARTIAL_FILL
                        else RollCancelIntent.CHASE_MARKETABLE
                    )
                    upd, ints = self._begin_cancel(
                        w,
                        kind,
                        "CHASE_AFTER_PASSIVE_TIMEOUT",
                        expired=False,
                        now_ns=now_ns,
                        now_ist_sec=now_ist_sec,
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
        now_ist_sec: int = -1,
    ) -> tuple[RollPairState, tuple[OrderIntent, ...]]:
        if pair.status in _TERMINAL_PAIR:
            return pair, ()
        return self._cancel_both(
            pair,
            reason,
            expired=False,
            now_ns=now_ns,
            now_ist_sec=now_ist_sec,
            orphan_on_pending=True,
        )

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
                or (w.status is RollWatchStatus.WATCHING and w.active_order_id is None)
                or bool(w.pending_place_tag)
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
            needs_retry=False,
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
                    cancel_sent_ist_sec=now_ist_sec if now_ist_sec >= 0 else w.cancel_sent_ist_sec,
                    cancel_sent_ns=now_ns if now_ns >= 0 else w.cancel_sent_ns,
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
            needs_retry=False,
            phase_entered_ist_sec=now_ist_sec if now_ist_sec >= 0 else w.phase_entered_ist_sec,
            phase_entered_ts_ns=now_ns if now_ns >= 0 else w.phase_entered_ts_ns,
            cancel_intent=RollCancelIntent.NONE,
            cancel_reason="",
            cancel_is_expiry=False,
            cancel_sent_ist_sec=-1,
            cancel_sent_ns=-1,
            rolling_since_ist_sec=-1,
            rolling_since_ts_ns=-1,
        )
        return _update_pair_status(_with_watch(pair, side, upd), pair.abort_reason)

    def mark_place_ambiguous(
        self, pair: RollPairState, side: OptionType, ts_ns: int
    ) -> RollPairState:
        w = _watch_for(pair, side)
        return _with_watch(
            pair, side, replace(w, ambiguous_place=True, needs_retry=False, last_action_ts_ns=ts_ns)
        )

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
            needs_retry=(not abort and nxt_status is RollWatchStatus.WATCHING),
            transient_retry_count=(base.transient_retry_count + (0 if abort else 1)),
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
            return replace(
                w,
                phase_entered_ts_ns=-1,
                cancel_sent_ns=-1,
                rolling_since_ts_ns=-1,
                last_action_ts_ns=-1,
            )

        return replace(
            pair,
            first_fill_ts_ns=-1,
            ce_watch=_rst(pair.ce_watch),
            pe_watch=_rst(pair.pe_watch),
        )

    def _handle_open_update(self, watch: RollLegWatch, update: OrderUpdate) -> RollLegWatch:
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
        self, watch: RollLegWatch, update: OrderUpdate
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
            cancel_sent_ist_sec=-1,
            cancel_sent_ns=-1,
            rolling_since_ist_sec=-1,
            rolling_since_ts_ns=-1,
        )

    def _handle_zero_fill_cancel(
        self,
        watch: RollLegWatch,
        update: OrderUpdate,
        now_ist_sec: int,
        now_ns: int,
    ) -> RollLegWatch:
        retired = _retire_oid(watch.retired_order_ids, update.order_id)
        intent = watch.cancel_intent
        can_reprice = watch.status is RollWatchStatus.CANCEL_PENDING and (
            (
                intent is RollCancelIntent.ROLL_NEXT
                and watch.roll_attempts < self._cfg.max_rolls_per_leg
            )
            or (
                intent is RollCancelIntent.REPRICE_MATCH
                and (
                    watch.cancel_reason == "QTY_LOCK_RESIZE_SIBLING"
                    or watch.match_attempts < self._cfg.max_match_attempts
                )
            )
            or (
                intent is RollCancelIntent.REANCHOR_DOWN
                and watch.reanchor_attempts < self._cfg.max_reanchor_attempts
            )
            or (
                intent is RollCancelIntent.CHASE_MARKETABLE
                and watch.chase_steps < self._cfg.max_chase_steps
            )
        )
        if can_reprice:
            is_chase = intent is RollCancelIntent.CHASE_MARKETABLE
            return replace(
                watch,
                status=RollWatchStatus.ROLLING,
                active_order_id=None,
                roll_pending_oid=None,
                retired_order_ids=retired,
                roll_attempts=watch.roll_attempts
                + (1 if intent is RollCancelIntent.ROLL_NEXT else 0),
                match_attempts=watch.match_attempts
                + (1 if intent is RollCancelIntent.REPRICE_MATCH else 0),
                reanchor_attempts=watch.reanchor_attempts
                + (1 if intent is RollCancelIntent.REANCHOR_DOWN else 0),
                chase_steps=watch.chase_steps + (1 if is_chase else 0),
                target_phase=RollTargetPhase.CHASE_MARKETABLE if is_chase else watch.target_phase,
                cancel_sent_ist_sec=-1,
                cancel_sent_ns=-1,
                rolling_since_ist_sec=now_ist_sec,
                rolling_since_ts_ns=now_ns,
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
            cancel_sent_ist_sec=-1,
            cancel_sent_ns=-1,
        )

    def _apply_watch_order_update(
        self,
        prev_w: RollLegWatch,
        update: OrderUpdate,
        now_ist_sec: int,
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
            next_w = self._handle_zero_fill_cancel(prev_w, update, now_ist_sec, now_ns)
        else:
            return None
        return None if next_w == prev_w else next_w

    def _react_sibling_after_update(
        self,
        pair: RollPairState,
        next_w: RollLegWatch,
        other_w: RollLegWatch,
        matched_ref: int,
        rem_budget: int,
        now_ist_sec: int,
        now_ns: int,
        *,
        min_option_premium_paise: int = 500,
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
                    other_w,
                    kind,
                    reason,
                    expired=next_w.cancel_is_expiry,
                    now_ns=now_ns,
                    now_ist_sec=now_ist_sec,
                )
                return upd, ints, reason
            return other_w, (), reason
        window_open = entry_end_sec <= 0 or now_ist_sec < 0 or now_ist_sec < entry_end_sec
        has_budget_cap = self._cfg.max_combined_per_share_paise > 0 and matched_ref > 0
        eff_budget: int | None = rem_budget if has_budget_cap else None
        if eff_budget is not None and eff_budget <= 0 and other_w.status in _ACTIVE_WATCH:
            reason = reason or "BUDGET_EXHAUSTED"
            upd, ints = self._begin_cancel(
                other_w,
                RollCancelIntent.ABORT_CANCEL,
                reason,
                expired=False,
                now_ns=now_ns,
                now_ist_sec=now_ist_sec,
            )
            return upd, ints, reason
        locked_qty = (
            next_w.filled_qty
            if (next_w.status is RollWatchStatus.FILLED and pair.locked_qty <= 0)
            else pair.locked_qty
        )
        need_qty_shrink = (
            locked_qty > 0
            and next_w.status is RollWatchStatus.FILLED
            and other_w.status is RollWatchStatus.ORDER_RESTING
            and other_w.filled_qty == 0
            and other_w.qty > locked_qty
            and locked_qty % other_w.contract.lot_size == 0
        )
        if need_qty_shrink:
            upd, ints = self._begin_cancel(
                other_w,
                RollCancelIntent.REPRICE_MATCH,
                "QTY_LOCK_RESIZE_SIBLING",
                expired=False,
                now_ns=now_ns,
                now_ist_sec=now_ist_sec,
            )
            return upd, ints, reason
        can_match = (
            window_open
            and next_w.status is RollWatchStatus.FILLED
            and other_w.status is RollWatchStatus.ORDER_RESTING
            and other_w.filled_qty == 0
            and other_w.match_attempts < self._cfg.max_match_attempts
            and (self._cfg.max_match_skew_paise > 0 or eff_budget is not None)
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
                strict_budget_cap_paise=(eff_budget or 0),
            )
        )
        if want_px is not None and should_reprice_match(
            other_w, want_px, self._cfg, rem_budget_paise=eff_budget
        ):
            upd, ints = self._begin_cancel(
                other_w,
                RollCancelIntent.REPRICE_MATCH,
                "REPRICE_MATCH_SIBLING",
                expired=False,
                now_ns=now_ns,
                now_ist_sec=now_ist_sec,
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
        next_w = self._apply_watch_order_update(prev_w, update, now_ist_sec, now_ns)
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
        rem_budget = (
            max(0, self._cfg.max_combined_per_share_paise - matched_ref)
            if self._cfg.max_combined_per_share_paise > 0 and matched_ref > 0
            else pair.rem_budget_paise
        )
        locked_qty = (
            next_w.filled_qty
            if next_w.status is RollWatchStatus.FILLED and pair.locked_qty <= 0
            else pair.locked_qty
        )
        other_w, intents, reason = self._react_sibling_after_update(
            pair,
            next_w,
            _watch_for(pair, other_side),
            matched_ref,
            rem_budget,
            now_ist_sec,
            now_ns,
            min_option_premium_paise=min_option_premium_paise,
            entry_end_sec=entry_end_sec,
        )
        out = _update_pair_status(
            replace(
                _with_watch(_with_watch(pair, side, next_w), other_side, other_w),
                first_fill_ist_sec=first_ist,
                first_fill_ts_ns=first_ns,
                matched_ref_paise=matched_ref,
                rem_budget_paise=rem_budget,
                locked_qty=locked_qty,
            ),
            reason,
            orphan_on_pending=(reason == "BUDGET_EXHAUSTED"),
        )
        return out, intents, newly, ""
