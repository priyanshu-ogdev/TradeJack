from __future__ import annotations

import time
from dataclasses import replace

from algotrader.config import CostConfig, StrategyConfig
from algotrader.costs import (
    compute_net_breakeven_exit_paise,
    compute_order_charges_paise,
    compute_sl_limit_paise,
    round_to_tick,
)
from algotrader.limit_ladder import (
    is_urgent_exit_reason,
    next_escalation_step,
    resolve_reference_price_paise,
    select_ladder_price_paise,
    should_escalate_resting_limit,
)
from algotrader.models import (
    EntryQuotes,
    ExitReason,
    IntentType,
    LegPosition,
    LegStatus,
    OptionContract,
    OptionType,
    OrderIntent,
    OrderSlot,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.premium_roll import compute_passive_buy_limit_paise

_BLOCKING_EXIT_REASONS = (
    ExitReason.ORPHAN_UNWIND,
    ExitReason.SL_REJECTED_EXIT,
    ExitReason.KILL_SWITCH,
)


def _compute_phase(
    current_phase: StranglePhase,
    ce_leg: LegPosition | None,
    pe_leg: LegPosition | None,
) -> StranglePhase:
    if current_phase is StranglePhase.HALTED:
        return StranglePhase.HALTED
    if ce_leg is None or pe_leg is None:
        return StranglePhase.IDLE

    statuses = (ce_leg.status, pe_leg.status)
    if LegStatus.ENTRY_PENDING in statuses:
        if LegStatus.EXIT_PENDING in statuses:
            return StranglePhase.EXITING
        return StranglePhase.ENTERING
    if LegStatus.EXIT_PENDING in statuses:
        return StranglePhase.EXITING
    if ce_leg.status is LegStatus.OPEN and pe_leg.status is LegStatus.OPEN:
        return StranglePhase.ACTIVE_BOTH
    if ce_leg.status is LegStatus.CLOSED and pe_leg.status is LegStatus.OPEN:
        return StranglePhase.CE_STOPPED_PE_ACTIVE
    if ce_leg.status is LegStatus.OPEN and pe_leg.status is LegStatus.CLOSED:
        return StranglePhase.PE_STOPPED_CE_ACTIVE
    return StranglePhase.CLOSED


def _validate_entry_quote(tick: Tick, cfg: StrategyConfig) -> None:
    if tick.ltp_paise < cfg.min_option_premium_paise:
        raise ValueError(
            f"Option LTP {tick.ltp_paise} paise below min_option_premium_paise "
            f"{cfg.min_option_premium_paise}"
        )
    if tick.bid_paise > 0 and tick.ask_paise > 0 and tick.ask_paise < tick.bid_paise:
        raise ValueError(f"Crossed option book ({tick.bid_paise}, {tick.ask_paise})")
    if cfg.require_bid_ask_quotes and (tick.bid_paise <= 0 or tick.ask_paise < tick.bid_paise):
        raise ValueError(f"Invalid live bid/ask quote ({tick.bid_paise}, {tick.ask_paise})")
    if (
        tick.bid_paise > 0
        and tick.ask_paise >= tick.bid_paise
        and (tick.ask_paise - tick.bid_paise) * 20_000
        > cfg.max_bid_ask_spread_bps * (tick.bid_paise + tick.ask_paise)
    ):
        mid = (tick.bid_paise + tick.ask_paise) >> 1
        spread_bps = ((tick.ask_paise - tick.bid_paise) * 10_000) // mid if mid > 0 else 0
        raise ValueError(
            f"Option spread {spread_bps} bps exceeds max {cfg.max_bid_ask_spread_bps} bps"
        )


class StrangleEngine:
    """Microsecond-lean pure state machine for Sensex Long Strangles."""

    __slots__ = (
        "_cfg",
        "_costs",
        "_expiry_squareoff_sec",
        "_last_bid_by_token",
        "_last_bid_ts_by_token",
        "_last_ltp_by_token",
        "_last_ltp_ts_by_token",
        "_last_trail_mod_ns_by_token",
        "_net_be_cache",
        "_sl_bps",
        "_sl_grace_ns",
        "_squareoff_sec",
        "_stagnation_ns",
        "_tp_bps",
        "_trail_activate_bps",
        "_trail_distance_bps",
        "_trail_mod_cooldown_ns",
    )

    def __init__(self, strategy_config: StrategyConfig, cost_config: CostConfig) -> None:
        self._cfg = strategy_config
        self._costs = cost_config
        self._last_ltp_by_token: dict[str, int] = {}
        self._last_bid_by_token: dict[str, int] = {}
        self._last_bid_ts_by_token: dict[str, int] = {}
        self._last_ltp_ts_by_token: dict[str, int] = {}
        self._last_trail_mod_ns_by_token: dict[str, int] = {}
        self._net_be_cache: dict[tuple[int, ...], int] = {}
        self._squareoff_sec = strategy_config.squareoff_sec
        self._expiry_squareoff_sec = strategy_config.expiry_day_squareoff_sec
        self._stagnation_ns = (
            strategy_config.stagnation_check_sec * 1_000_000_000
            if strategy_config.stagnation_check_sec is not None
            else 0
        )
        self._sl_bps = strategy_config.sl_bps
        self._tp_bps = strategy_config.tp_bps
        self._trail_activate_bps = strategy_config.trail_activate_bps
        self._trail_distance_bps = strategy_config.trail_distance_bps
        self._trail_mod_cooldown_ns = strategy_config.trail_modify_cooldown_ns
        self._sl_grace_ns = strategy_config.sl_fill_grace_ns

    def initial_state(self, trade_date: str, *, is_expiry_day: bool = False) -> StrangleState:
        return StrangleState(
            phase=StranglePhase.IDLE, trade_date=trade_date, is_expiry_day=is_expiry_day
        )

    def set_lots(self, lots: int) -> None:
        """Update target lot count without clearing live LTP/trailing-SL cooldown caches."""
        if lots <= 0:
            raise ValueError(f"lots must be positive, got {lots}")
        self._cfg = replace(self._cfg, lots=lots)

    def mark_entry_rejected(
        self,
        state: StrangleState,
        leg_side: OptionType,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        """Close an entry leg rejected before receiving an order ID and unwind any open sibling."""
        leg = state.ce_leg if leg_side is OptionType.CE else state.pe_leg
        sibling = state.pe_leg if leg_side is OptionType.CE else state.ce_leg
        if leg is None or leg.status is not LegStatus.ENTRY_PENDING:
            return state, ()
        return self._on_entry_failed(state, leg_side, leg, sibling)

    def request_entry(
        self,
        state: StrangleState,
        quotes: EntryQuotes,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        if state.phase not in (StranglePhase.IDLE, StranglePhase.CLOSED):
            raise ValueError(f"Cannot enter strangle from phase {state.phase}")
        ist_sec = max(quotes.ce_tick.ist_sec_of_day, quotes.pe_tick.ist_sec_of_day)
        if not (self._cfg.entry_start_sec <= ist_sec <= self._cfg.entry_end_sec):
            raise ValueError("Current IST time is outside configured entry window")
        if state.trades_today > 0:
            if not self._cfg.allow_reentry:
                raise ValueError("Re-entry disabled after first trade of the day")
            if state.last_exit_reason in _BLOCKING_EXIT_REASONS:
                raise ValueError(f"Re-entry blocked after {state.last_exit_reason}")
            if (
                state.last_closed_ist_sec >= 0
                and (ist_sec - state.last_closed_ist_sec) < self._cfg.reentry_cooldown_sec
            ):
                raise ValueError("Re-entry cooldown window still active")

        ce, pe = quotes.ce_contract, quotes.pe_contract
        if ce.option_type is not OptionType.CE or pe.option_type is not OptionType.PE:
            raise ValueError("EntryQuotes must provide CE and PE contracts respectively")
        if ce.token == pe.token or ce.lot_size <= 0 or pe.lot_size <= 0 or quotes.spot_paise <= 0:
            raise ValueError("Invalid strangle contract tokens, lot sizes, or spot price")

        _validate_entry_quote(quotes.ce_tick, self._cfg)
        _validate_entry_quote(quotes.pe_tick, self._cfg)

        ce_qty = self._cfg.lots * ce.lot_size
        pe_qty = self._cfg.lots * pe.lot_size
        max_ce = min(self._cfg.max_order_qty, ce.freeze_qty)
        max_pe = min(self._cfg.max_order_qty, pe.freeze_qty)
        if ce_qty > max_ce or pe_qty > max_pe:
            raise ValueError(
                f"Order qty ({ce_qty}, {pe_qty}) exceeds single-order ceiling ({max_ce}, {max_pe})"
            )
        self._seed_entry_quote_cache(ce.token, quotes.ce_tick)
        self._seed_entry_quote_cache(pe.token, quotes.pe_tick)

        ce_ref = quotes.ce_tick.ask_paise or quotes.ce_tick.ltp_paise
        pe_ref = quotes.pe_tick.ask_paise or quotes.pe_tick.ltp_paise
        ce_intent = self._build_entry_intent(ce, ce_qty, ce_ref)
        pe_intent = self._build_entry_intent(pe, pe_qty, pe_ref)

        next_state = replace(
            state,
            phase=StranglePhase.ENTERING,
            ce_leg=LegPosition(
                contract=ce,
                qty=ce_qty,
                status=LegStatus.ENTRY_PENDING,
                entry_tag=ce_intent.order_tag,
            ),
            pe_leg=LegPosition(
                contract=pe,
                qty=pe_qty,
                status=LegStatus.ENTRY_PENDING,
                entry_tag=pe_intent.order_tag,
            ),
            spot_at_entry_paise=quotes.spot_paise,
            entry_ts_ns=quotes.ce_tick.ts_ns,
            entry_epoch_ms=time.time_ns() // 1_000_000,
            trades_today=state.trades_today + 1,
            max_spot_move_bps=0,
            last_exit_reason=None,
        )
        return next_state, (ce_intent, pe_intent)

    def _seed_entry_quote_cache(self, token: str, tick: Tick) -> None:
        self._last_ltp_by_token[token] = tick.ltp_paise
        self._last_bid_by_token[token] = tick.bid_paise
        self._last_ltp_ts_by_token[token] = tick.ts_ns
        if tick.bid_paise > 0 and tick.ts_ns > 0:
            self._last_bid_ts_by_token[token] = tick.ts_ns

    def _build_entry_intent(
        self,
        contract: OptionContract,
        qty: int,
        ref_ask_paise: int,
    ) -> OrderIntent:
        if self._cfg.entry_mode == "target_premium_roll" and self._cfg.premium_roll is not None:
            computed = compute_passive_buy_limit_paise(
                ref_ask_paise,
                contract.tick_size_paise,
                self._cfg.premium_roll,
                is_rolled=False,
                min_option_premium_paise=self._cfg.min_option_premium_paise,
            )
            if computed is None:
                raise ValueError("Target-premium buy limit fell below min_option_premium_paise")
            price = computed
            order_type = OrderType.LIMIT
        elif not self._cfg.allow_raw_market_orders:
            order_type, price = select_ladder_price_paise(
                Side.BUY,
                ref_ask_paise,
                0,
                contract.tick_size_paise,
                self._cfg.limit_ladder,
                is_entry=True,
            )
        elif self._cfg.entry_order_type == "LIMIT":
            slip = (ref_ask_paise * self._cfg.entry_limit_slippage_bps) // 10_000
            price = round_to_tick(ref_ask_paise + slip, contract.tick_size_paise, mode="up")
            order_type = OrderType.LIMIT
        elif self._cfg.entry_order_type == "MARKET":
            price = 0
            order_type = OrderType.MARKET
        else:
            raise ValueError(f"Unsupported entry_order_type: {self._cfg.entry_order_type}")
        return OrderIntent(
            intent_type=IntentType.PLACE_ENTRY,
            leg_side=contract.option_type,
            contract=contract,
            transaction_type=Side.BUY,
            variety=OrderVariety.NORMAL,
            order_type=order_type,
            qty=qty,
            price_paise=price,
            reason="STRANGLE_ENTRY",
        )

    def hand_off_filled_entry(
        self,
        state: StrangleState,
        leg_side: OptionType,
        filled_qty: int,
        avg_fill_paise: int,
        entry_order_id: str | None = None,
        *,
        ts_ns: int = 0,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        """Promote a filled dynamic-pair leg into StrangleEngine & emit protective SELL SL."""
        if filled_qty <= 0 or avg_fill_paise <= 0:
            return state, ()
        leg = state.ce_leg if leg_side is OptionType.CE else state.pe_leg
        if leg is None or leg.status is not LegStatus.ENTRY_PENDING:
            return state, ()
        oid = entry_order_id or leg.entry_order_id or ""
        upd = OrderUpdate(
            order_id=oid,
            token=leg.contract.token,
            status=OrderStatus.COMPLETE,
            filled_qty=filled_qty,
            avg_price_paise=avg_fill_paise,
            ts_ns=ts_ns,
            variety=OrderVariety.NORMAL,
        )
        return self._on_entry_complete(state, leg_side, leg, upd)

    def attach_order_id(
        self,
        state: StrangleState,
        leg_side: OptionType,
        order_id: str,
        slot: OrderSlot = OrderSlot.ENTRY,
        *,
        sent_ts_ns: int = -1,
    ) -> StrangleState:
        leg = state.ce_leg if leg_side is OptionType.CE else state.pe_leg
        if leg is None:
            raise ValueError(f"No leg present for {leg_side}")
        if slot is OrderSlot.SL:
            updated = replace(leg, sl_order_id=order_id)
        elif slot is OrderSlot.EXIT:
            updated = replace(
                leg,
                exit_order_id=order_id,
                pending_cancel_order_id=None,
                exit_order_sent_ns=sent_ts_ns if sent_ts_ns >= 0 else leg.exit_order_sent_ns,
            )
        elif slot is OrderSlot.ENTRY:
            updated = replace(
                leg,
                entry_order_id=order_id,
                entry_order_sent_ns=sent_ts_ns if sent_ts_ns >= 0 else leg.entry_order_sent_ns,
            )
        else:
            raise ValueError(f"Invalid OrderSlot: {slot}")
        return self._with_leg(state, leg_side, updated)

    def rollback_modify_sl(
        self,
        state: StrangleState,
        leg_side: OptionType,
        prev_leg: LegPosition,
    ) -> StrangleState:
        """Restore ONLY target leg SL fields after a failed MODIFY_SL (preserves sibling P&L)."""
        cur = state.ce_leg if leg_side is OptionType.CE else state.pe_leg
        if cur is None or cur.status is not LegStatus.OPEN:
            return state
        reverted = replace(
            cur,
            sl_trigger_paise=prev_leg.sl_trigger_paise,
            sl_limit_paise=prev_leg.sl_limit_paise,
            trail_active=prev_leg.trail_active,
            sl_breached_ts_ns=prev_leg.sl_breached_ts_ns,
            loser_tighten_active=prev_leg.loser_tighten_active,
            loser_ref_paise=prev_leg.loser_ref_paise,
        )
        return self._with_leg(state, leg_side, reverted)

    def check_gap_escalation_timeouts(
        self,
        state: StrangleState,
        now_ns: int,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        """Escalate armed SL-gap breaches even when ticks stall after a crash print."""
        if state.phase in (StranglePhase.IDLE, StranglePhase.CLOSED, StranglePhase.HALTED):
            return state, ()
        cur = state
        intents: list[OrderIntent] = []
        for leg_side in (OptionType.CE, OptionType.PE):
            leg = cur.ce_leg if leg_side is OptionType.CE else cur.pe_leg
            if (
                leg is None
                or leg.status is not LegStatus.OPEN
                or leg.sl_breached_ts_ns < 0
                or now_ns < leg.sl_breached_ts_ns
            ):
                continue
            if (now_ns - leg.sl_breached_ts_ns) >= self._sl_grace_ns:
                unwound, leg_intents = self._close_leg_market(
                    leg, ExitReason.GAP_ESCALATION, force_market=True, now_ns=now_ns
                )
                cur = self._with_leg(cur, leg_side, unwound)
                intents.extend(leg_intents)
        if not intents:
            return state, ()
        return replace(cur, phase=_compute_phase(cur.phase, cur.ce_leg, cur.pe_leg)), tuple(intents)

    def force_squareoff(
        self,
        state: StrangleState,
        reason: ExitReason = ExitReason.KILL_SWITCH,
        *,
        now_ns: int = 0,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        """Cancel pending entries/stops and square off all open legs."""
        if state.phase in (StranglePhase.IDLE, StranglePhase.CLOSED):
            if reason is ExitReason.KILL_SWITCH:
                return replace(state, phase=StranglePhase.HALTED, halt_reason=reason), ()
            return state, ()

        intents: list[OrderIntent] = []
        ce_leg, ce_intents = self._squareoff_leg(state.ce_leg, reason, now_ns=now_ns)
        pe_leg, pe_intents = self._squareoff_leg(state.pe_leg, reason, now_ns=now_ns)
        intents.extend(ce_intents)
        intents.extend(pe_intents)

        next_phase = (
            StranglePhase.HALTED
            if reason is ExitReason.KILL_SWITCH
            else _compute_phase(state.phase, ce_leg, pe_leg)
        )
        halt_reason = reason if reason is ExitReason.KILL_SWITCH else state.halt_reason
        if (
            not intents
            and next_phase is state.phase
            and halt_reason == state.halt_reason
            and ce_leg is state.ce_leg
            and pe_leg is state.pe_leg
        ):
            return state, ()

        return replace(
            state,
            phase=next_phase,
            ce_leg=ce_leg,
            pe_leg=pe_leg,
            halt_reason=halt_reason,
        ), tuple(intents)

    def _squareoff_leg(
        self,
        leg: LegPosition | None,
        reason: ExitReason,
        *,
        now_ns: int = 0,
    ) -> tuple[LegPosition | None, tuple[OrderIntent, ...]]:
        if leg is None or leg.status is LegStatus.CLOSED:
            return leg, ()
        urgent = reason in (
            ExitReason.KILL_SWITCH,
            ExitReason.TIME_SQUAREOFF,
            ExitReason.COMBINED_SL,
            ExitReason.MAX_HOLD_EXIT,
            ExitReason.STAGNATION_EXIT,
            ExitReason.GAP_ESCALATION,
            ExitReason.TARGET_PROFIT,
        )
        if leg.status is LegStatus.EXIT_PENDING:
            if leg.exit_order_id is not None:
                # Escalate a resting LIMIT exit once when an urgent exit fires.
                # Keep exit_order_id populated until the cancel update confirms terminal state.
                if (
                    urgent
                    and leg.exit_order_is_limit
                    and leg.exit_reason is not reason
                    and leg.pending_cancel_order_id != leg.exit_order_id
                ):
                    cancel_exit = OrderIntent(
                        intent_type=IntentType.CANCEL_ORDER,
                        leg_side=leg.contract.option_type,
                        contract=leg.contract,
                        transaction_type=Side.SELL,
                        variety=OrderVariety.NORMAL,
                        order_type=OrderType.LIMIT,
                        qty=leg.qty,
                        order_id=leg.exit_order_id,
                        reason=reason,
                    )
                    updated = replace(
                        leg,
                        exit_reason=reason,
                        pending_cancel_order_id=leg.exit_order_id,
                        pending_cancel_reason=reason,
                    )
                    return updated, (cancel_exit,)
                return leg, ()
            if leg.pending_cancel_order_id is not None:
                return leg, ()
            return self._close_leg_market(
                leg,
                reason,
                force_market=reason
                in (ExitReason.KILL_SWITCH, ExitReason.TIME_SQUAREOFF, ExitReason.COMBINED_SL),
                emergency=reason is ExitReason.KILL_SWITCH,
                now_ns=now_ns,
            )
        if leg.status is LegStatus.ENTRY_PENDING:
            if leg.entry_order_id is not None:
                if leg.exit_reason is reason:
                    return leg, ()
                is_dyn = self._cfg.entry_mode == "dynamic_buy_stop"
                cancel_intent = OrderIntent(
                    intent_type=IntentType.CANCEL_ORDER,
                    leg_side=leg.contract.option_type,
                    contract=leg.contract,
                    transaction_type=Side.BUY,
                    variety=OrderVariety.STOPLOSS if is_dyn else OrderVariety.NORMAL,
                    order_type=OrderType.STOPLOSS_LIMIT if is_dyn else OrderType.LIMIT,
                    qty=leg.qty,
                    order_id=leg.entry_order_id,
                    reason=reason,
                )
                return replace(leg, exit_reason=reason), (cancel_intent,)
            # Keep ambiguous ENTRY_PENDING open so reconcile unwinds late fills.
            return replace(leg, exit_reason=reason), ()
        return self._close_leg_market(
            leg,
            reason,
            force_market=reason
            in (ExitReason.KILL_SWITCH, ExitReason.TIME_SQUAREOFF, ExitReason.COMBINED_SL),
            emergency=reason is ExitReason.KILL_SWITCH,
            now_ns=now_ns,
        )

    def _is_cached_quote_fresh(self, token: str, now_ns: int) -> bool:
        if now_ns < 0:
            return False
        if now_ns == 0 or self._cfg.ltp_max_age_ns <= 0:
            return True
        ts = self._last_ltp_ts_by_token.get(token, 0)
        return ts > 0 and now_ns >= ts and (now_ns - ts) <= self._cfg.ltp_max_age_ns

    def _fresh_ltp(self, token: str, now_ns: int) -> int:
        if not self._is_cached_quote_fresh(token, now_ns):
            return 0
        return self._last_ltp_by_token.get(token, 0)

    def _fresh_bid(self, token: str, now_ns: int) -> int:
        if now_ns < 0:
            return 0
        if now_ns > 0 and self._cfg.ltp_max_age_ns > 0:
            ts = self._last_bid_ts_by_token.get(token, 0)
            if not (ts > 0 and now_ns >= ts and (now_ns - ts) <= self._cfg.ltp_max_age_ns):
                return 0
        return self._last_bid_by_token.get(token, 0)

    def _cache_tick_quotes(
        self,
        token: str,
        ltp_paise: int,
        bid_paise: int,
        ts_ns: int,
        is_rest_fallback: bool,
    ) -> None:
        self._last_ltp_by_token[token] = ltp_paise
        if is_rest_fallback or bid_paise <= 0:
            self._last_bid_by_token.pop(token, None)
            self._last_bid_ts_by_token.pop(token, None)
        else:
            self._last_bid_by_token[token] = bid_paise
            if ts_ns > 0:
                self._last_bid_ts_by_token[token] = ts_ns
        if ts_ns > 0:
            self._last_ltp_ts_by_token[token] = ts_ns

    def record_tick_ltp(
        self,
        token: str,
        ltp_paise: int,
        *,
        bid_paise: int = 0,
        ts_ns: int = 0,
        is_rest_fallback: bool = False,
    ) -> None:
        """Cache latest valid option LTP/bid so order-update callbacks avoid stale prices."""
        if ltp_paise > 0:
            self._cache_tick_quotes(token, ltp_paise, bid_paise, ts_ns, is_rest_fallback)

    def on_option_tick(
        self,
        state: StrangleState,
        tick: Tick,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        """Hot-path tick evaluation: zero allocations when no threshold is crossed."""
        if tick.ltp_paise <= 0:
            return state, ()

        phase = state.phase
        if phase in (StranglePhase.IDLE, StranglePhase.CLOSED, StranglePhase.HALTED):
            return state, ()

        self._cache_tick_quotes(
            tick.token, tick.ltp_paise, tick.bid_paise, tick.ts_ns, tick.is_rest_fallback
        )

        sq_sec = self._expiry_squareoff_sec if state.is_expiry_day else self._squareoff_sec
        if tick.ist_sec_of_day >= sq_sec:
            return self.force_squareoff(state, ExitReason.TIME_SQUAREOFF, now_ns=tick.ts_ns)

        ce_leg = state.ce_leg
        if ce_leg is not None and ce_leg.contract.token == tick.token:
            mh_state, mh_ints = self._maybe_max_hold_exit(state, tick.ts_ns)
            if mh_ints:
                return mh_state, mh_ints
            next_state, leg_ints = self._apply_leg_tick(
                state, OptionType.CE, ce_leg, state.pe_leg, tick
            )
            if leg_ints:
                return next_state, leg_ints
            return self._maybe_combined_sl(next_state, tick.ts_ns)

        pe_leg = state.pe_leg
        if pe_leg is not None and pe_leg.contract.token == tick.token:
            mh_state, mh_ints = self._maybe_max_hold_exit(state, tick.ts_ns)
            if mh_ints:
                return mh_state, mh_ints
            next_state, leg_ints = self._apply_leg_tick(state, OptionType.PE, pe_leg, ce_leg, tick)
            if leg_ints:
                return next_state, leg_ints
            return self._maybe_combined_sl(next_state, tick.ts_ns)

        return state, ()

    def _elapsed_since_entry_ns(self, state: StrangleState, now_ns: int) -> int:
        if state.entry_ts_ns > 0 and now_ns >= state.entry_ts_ns:
            return now_ns - state.entry_ts_ns
        if state.entry_ts_ns == 0 and state.entry_epoch_ms > 0:
            return max(0, (time.time_ns() // 1_000_000 - state.entry_epoch_ms)) * 1_000_000
        return 0

    def _maybe_max_hold_exit(
        self,
        state: StrangleState,
        now_ns: int,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        if state.phase is not StranglePhase.ACTIVE_BOTH:
            return state, ()
        max_hold_sec = self._cfg.max_hold_sec
        if max_hold_sec is None:
            return state, ()
        if self._elapsed_since_entry_ns(state, now_ns) >= max_hold_sec * 1_000_000_000:
            return self.force_squareoff(state, ExitReason.MAX_HOLD_EXIT, now_ns=now_ns)
        return state, ()

    def _maybe_combined_sl(
        self,
        state: StrangleState,
        now_ns: int,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        """Enforce combined-strangle MTM stop using strictly fresh bids/LTPs."""
        if state.phase is not StranglePhase.ACTIVE_BOTH or self._cfg.combined_sl_pct is None:
            return state, ()
        ce_leg, pe_leg = state.ce_leg, state.pe_leg
        if ce_leg is None or pe_leg is None:
            return state, ()
        if ce_leg.status is not LegStatus.OPEN or pe_leg.status is not LegStatus.OPEN:
            return state, ()
        entry_cost = ce_leg.entry_price_paise * ce_leg.qty + pe_leg.entry_price_paise * pe_leg.qty
        if entry_cost <= 0:
            return state, ()
        ce_bid = self._fresh_bid(ce_leg.contract.token, now_ns)
        pe_bid = self._fresh_bid(pe_leg.contract.token, now_ns)
        ce_px = ce_bid if ce_bid > 0 else self._fresh_ltp(ce_leg.contract.token, now_ns)
        pe_px = pe_bid if pe_bid > 0 else self._fresh_ltp(pe_leg.contract.token, now_ns)
        if ce_px <= 0 or pe_px <= 0:
            return state, ()
        cur_val = ce_px * ce_leg.qty + pe_px * pe_leg.qty
        sl_bps = round(self._cfg.combined_sl_pct * 10_000)
        if cur_val * 10_000 <= entry_cost * (10_000 - sl_bps):
            return self.force_squareoff(state, ExitReason.COMBINED_SL, now_ns=now_ns)
        return state, ()

    def on_spot_tick(
        self,
        state: StrangleState,
        tick: Tick,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        """Evaluate time-of-day squareoff and early stable-market stagnation exits."""
        if tick.ltp_paise <= 0:
            return state, ()
        phase = state.phase
        if phase in (StranglePhase.IDLE, StranglePhase.CLOSED, StranglePhase.HALTED):
            return state, ()

        sq_sec = self._expiry_squareoff_sec if state.is_expiry_day else self._squareoff_sec
        if tick.ist_sec_of_day >= sq_sec:
            return self.force_squareoff(state, ExitReason.TIME_SQUAREOFF, now_ns=tick.ts_ns)

        cur_state = state
        if state.spot_at_entry_paise > 0:
            move_bps = (abs(tick.ltp_paise - state.spot_at_entry_paise) * 10_000) // (
                state.spot_at_entry_paise
            )
            if move_bps > state.max_spot_move_bps:
                cur_state = replace(state, max_spot_move_bps=move_bps)

        mh_state, mh_ints = self._maybe_max_hold_exit(cur_state, tick.ts_ns)
        if mh_ints:
            return mh_state, mh_ints
        if (
            self._stagnation_ns > 0
            and phase is StranglePhase.ACTIVE_BOTH
            and cur_state.max_spot_move_bps < self._cfg.stagnation_min_spot_move_bps
        ):
            elapsed_ns = self._elapsed_since_entry_ns(cur_state, tick.ts_ns)
            if elapsed_ns >= self._stagnation_ns:
                return self._maybe_stagnation_exit(cur_state, now_ns=tick.ts_ns)
        return cur_state, ()

    def _maybe_stagnation_exit(
        self,
        state: StrangleState,
        *,
        now_ns: int = 0,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        ce_leg, pe_leg = state.ce_leg, state.pe_leg
        if ce_leg is None or pe_leg is None:
            return state, ()
        entry_cost = ce_leg.entry_price_paise * ce_leg.qty + pe_leg.entry_price_paise * pe_leg.qty
        if entry_cost <= 0:
            return state, ()
        ce_ltp = self._fresh_ltp(ce_leg.contract.token, now_ns)
        pe_ltp = self._fresh_ltp(pe_leg.contract.token, now_ns)
        if ce_ltp <= 0 or pe_ltp <= 0:
            return state, ()
        cur_val = ce_ltp * ce_leg.qty + pe_ltp * pe_leg.qty
        pnl_bps = ((cur_val - entry_cost) * 10_000) // entry_cost
        if -self._cfg.stagnation_max_loss_bps <= pnl_bps <= self._cfg.stagnation_max_profit_bps:
            return self.force_squareoff(state, ExitReason.STAGNATION_EXIT, now_ns=now_ns)
        return state, ()

    def _apply_leg_tick(
        self,
        state: StrangleState,
        side: OptionType,
        leg: LegPosition,
        sibling: LegPosition | None,
        tick: Tick,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        if leg.status is not LegStatus.OPEN:
            return state, ()
        new_leg, intents = self._evaluate_open_leg(
            leg,
            sibling,
            tick.ltp_paise,
            tick.bid_paise,
            tick.ts_ns,
            is_rest_fallback=tick.is_rest_fallback,
        )
        if new_leg is leg and not intents:
            return state, ()
        new_sib = sibling
        if (
            self._cfg.close_loser_on_winner_tp
            and new_leg.exit_reason is ExitReason.TARGET_PROFIT
            and leg.exit_reason is not ExitReason.TARGET_PROFIT
            and sibling is not None
            and sibling.status is LegStatus.OPEN
        ):
            new_sib, sib_intents = self._close_leg_market(
                sibling, ExitReason.TARGET_PROFIT, now_ns=tick.ts_ns
            )
            intents = intents + sib_intents
        elif (
            self._cfg.exit_profile != "comb50_no_r1"
            and self._cfg.loser_tighten_on_winner_rung
            and new_leg.trail_active
            and not leg.trail_active
            and sibling is not None
            and sibling.status is LegStatus.OPEN
            and not sibling.loser_tighten_active
        ):
            new_sib, sib_intents = self._activate_loser_tighten(sibling, tick.ts_ns)
            intents = intents + sib_intents
        ce_leg = new_leg if side is OptionType.CE else new_sib
        pe_leg = new_sib if side is OptionType.CE else new_leg
        return replace(
            state,
            phase=_compute_phase(state.phase, ce_leg, pe_leg),
            ce_leg=ce_leg,
            pe_leg=pe_leg,
        ), intents

    def _leg_net_breakeven_paise(self, leg: LegPosition, sibling: LegPosition | None) -> int:
        if leg.qty <= 0 or leg.entry_price_paise <= 0:
            return 0
        if sibling is None:
            l_qty = l_entry = l_exit_val = l_buy_ord = l_sell_ord = 0
        elif sibling.status is LegStatus.CLOSED:
            l_qty = sibling.entry_filled_qty or sibling.qty
            l_entry = sibling.entry_price_paise
            l_exit_val = (
                sibling.closed_exit_value_paise
                if sibling.closed_exit_value_paise > 0
                else sibling.exit_price_paise * sibling.qty
            )
            l_buy_ord = max(1, sibling.buy_order_count) if l_qty > 0 else 0
            l_sell_ord = max(1, sibling.sell_order_count) if l_exit_val > 0 else 0
        else:
            l_qty = sibling.entry_filled_qty or (
                sibling.qty if sibling.status is not LegStatus.ENTRY_PENDING else 0
            )
            l_entry = sibling.entry_price_paise if l_qty > 0 else 0
            l_exit_val = (
                sibling.sl_limit_paise * l_qty if (l_qty > 0 and sibling.sl_limit_paise > 0) else 0
            )
            l_buy_ord = max(1, sibling.buy_order_count) if l_qty > 0 else 0
            l_sell_ord = 1 if l_exit_val > 0 else 0
        w_buy_ord = max(1, leg.buy_order_count)
        cache_key = (
            leg.qty,
            leg.entry_price_paise,
            l_qty,
            l_entry,
            l_exit_val,
            w_buy_ord,
            l_buy_ord,
            l_sell_ord,
            leg.contract.tick_size_paise,
            self._cfg.min_net_profit_paise,
        )
        cached = self._net_be_cache.get(cache_key)
        if cached is not None:
            return cached
        val = compute_net_breakeven_exit_paise(
            leg.qty,
            leg.entry_price_paise,
            l_qty,
            l_entry,
            l_exit_val,
            self._costs,
            tick_size_paise=leg.contract.tick_size_paise,
            min_net_profit_paise=self._cfg.min_net_profit_paise,
            winner_buy_orders=w_buy_ord,
            loser_buy_orders=l_buy_ord,
            winner_sell_orders=1,
            loser_sell_orders=l_sell_ord,
        )
        if len(self._net_be_cache) > 64:
            self._net_be_cache.clear()
        self._net_be_cache[cache_key] = val
        return val

    def _sl_modify_ref_top(self, ltp_paise: int, bid_paise: int, *, is_rest_fallback: bool) -> int:
        if self._cfg.sl_trigger_basis == "bid":
            if is_rest_fallback or bid_paise <= 0:
                return 0
            return min(ltp_paise, bid_paise)
        return ltp_paise

    def _is_trail_cooled(self, token: str, ts_ns: int) -> bool:
        last_mod = self._last_trail_mod_ns_by_token.get(token, -1)
        return (
            last_mod < 0
            or self._trail_mod_cooldown_ns == 0
            or (ts_ns >= last_mod and (ts_ns - last_mod) >= self._trail_mod_cooldown_ns)
        )

    def _emit_modify_sl(
        self,
        leg: LegPosition,
        new_trigger: int,
        hwm: int,
        ts_ns: int,
        *,
        trail_active: bool,
        reason: str,
        can_clear_breach: bool,
    ) -> tuple[LegPosition, tuple[OrderIntent, ...]]:
        tick = leg.contract.tick_size_paise
        self._last_trail_mod_ns_by_token[leg.contract.token] = ts_ns
        new_limit = compute_sl_limit_paise(
            new_trigger,
            self._cfg.sl_limit_buffer_bps,
            self._cfg.sl_limit_min_ticks,
            tick,
        )
        intent = OrderIntent(
            intent_type=IntentType.MODIFY_SL,
            leg_side=leg.contract.option_type,
            contract=leg.contract,
            transaction_type=Side.SELL,
            variety=OrderVariety.STOPLOSS,
            order_type=OrderType.STOPLOSS_LIMIT,
            qty=leg.qty,
            price_paise=new_limit,
            trigger_paise=new_trigger,
            order_id=leg.sl_order_id,
            reason=reason,
        )
        updated = replace(
            leg,
            highest_ltp_paise=hwm,
            sl_trigger_paise=new_trigger,
            sl_limit_paise=new_limit,
            trail_active=trail_active,
            sl_breached_ts_ns=-1 if can_clear_breach else leg.sl_breached_ts_ns,
        )
        return updated, (intent,)

    def _check_sl_breach(
        self,
        leg: LegPosition,
        ltp_paise: int,
        bid_paise: int,
        ts_ns: int,
    ) -> tuple[LegPosition, tuple[OrderIntent, ...]] | None:
        breached = leg.sl_limit_paise > 0 and (
            ltp_paise <= leg.sl_limit_paise or (0 < bid_paise <= leg.sl_limit_paise)
        )
        if not breached:
            return None
        if leg.sl_breached_ts_ns < 0:
            if self._sl_grace_ns == 0:
                return self._close_leg_market(
                    replace(leg, sl_breached_ts_ns=ts_ns),
                    ExitReason.GAP_ESCALATION,
                    force_market=True,
                    now_ns=ts_ns,
                )
            return replace(leg, sl_breached_ts_ns=ts_ns), ()
        if ts_ns < leg.sl_breached_ts_ns:
            return leg, ()
        if ts_ns - leg.sl_breached_ts_ns >= self._sl_grace_ns:
            return self._close_leg_market(
                leg, ExitReason.GAP_ESCALATION, force_market=True, now_ns=ts_ns
            )
        return leg, ()

    def _hard_sl_trigger_paise(self, leg: LegPosition) -> int:
        return round_to_tick(
            (leg.entry_price_paise * (10_000 - self._sl_bps)) // 10_000,
            leg.contract.tick_size_paise,
            "down",
        )

    def _activate_loser_tighten(
        self,
        sibling: LegPosition,
        now_ns: int,
    ) -> tuple[LegPosition, tuple[OrderIntent, ...]]:
        sib_ltp = self._fresh_ltp(sibling.contract.token, now_ns)
        sib_bid = self._fresh_bid(sibling.contract.token, now_ns)
        ref_top = self._sl_modify_ref_top(sib_ltp, sib_bid, is_rest_fallback=False)
        armed_sib = replace(
            sibling,
            loser_tighten_active=True,
            loser_ref_paise=max(sibling.loser_ref_paise, ref_top),
        )
        return self._maybe_tighten_loser(armed_sib, ref_top, now_ns, can_clear_breach=False)

    def _maybe_tighten_loser(
        self,
        leg: LegPosition,
        ref_top: int,
        ts_ns: int,
        *,
        can_clear_breach: bool,
    ) -> tuple[LegPosition, tuple[OrderIntent, ...]]:
        if ref_top <= 0:
            return leg, ()
        new_ref = max(leg.loser_ref_paise, ref_top)
        tick = leg.contract.tick_size_paise
        raw_tight = (new_ref * (10_000 - self._cfg.loser_tighten_drop_bps)) // 10_000
        tight_trig = max(self._hard_sl_trigger_paise(leg), round_to_tick(raw_tight, tick, "down"))
        if (
            leg.sl_order_id is not None
            and not leg.sl_triggered
            and tight_trig > leg.sl_trigger_paise
            and tight_trig < ref_top
            and self._is_trail_cooled(leg.contract.token, ts_ns)
        ):
            upd_leg = replace(leg, loser_ref_paise=new_ref)
            return self._emit_modify_sl(
                upd_leg,
                tight_trig,
                leg.highest_ltp_paise,
                ts_ns,
                trail_active=leg.trail_active,
                reason="LOSER_TIGHTEN",
                can_clear_breach=can_clear_breach,
            )
        return replace(leg, loser_ref_paise=new_ref) if new_ref != leg.loser_ref_paise else leg, ()

    def _tp_target_paise(self, leg: LegPosition) -> int:
        if self._tp_bps <= 0 or leg.entry_price_paise <= 0:
            return 0
        if self._cfg.tp_anchor == "post_entry_low":
            raw_low = leg.lowest_ltp_paise if leg.lowest_ltp_paise > 0 else leg.entry_price_paise
            base = max(self._hard_sl_trigger_paise(leg), raw_low)
        else:
            base = leg.entry_price_paise
        full_tp = (base * self._tp_bps) // 10_000
        target = (full_tp * (10_000 - self._cfg.tp_near_bps)) // 10_000
        if (
            self._cfg.exit_profile == "comb50_no_r1"
            and self._cfg.close_loser_on_winner_tp
            and target <= leg.entry_price_paise
        ):
            return leg.entry_price_paise + leg.contract.tick_size_paise
        return target

    def _update_post_entry_low(
        self,
        leg: LegPosition,
        ltp_paise: int,
        *,
        is_rest_fallback: bool,
    ) -> LegPosition:
        if is_rest_fallback or ltp_paise <= 0:
            return leg
        cur_low = leg.lowest_ltp_paise if leg.lowest_ltp_paise > 0 else leg.entry_price_paise
        if ltp_paise < cur_low:
            return replace(leg, lowest_ltp_paise=ltp_paise)
        return leg

    def _compute_step_ladder_target(
        self,
        leg: LegPosition,
        hwm: int,
        net_be_trigger: int,
        ref_top: int,
    ) -> tuple[bool, int, bool]:
        if leg.entry_price_paise <= 0:
            return False, 0, False
        tick = leg.contract.tick_size_paise
        matched_lock_bps = -1
        for trig_bps, lock_bps in self._cfg.profit_ladder_rungs:
            if hwm >= (leg.entry_price_paise * (10_000 + trig_bps)) // 10_000:
                matched_lock_bps = lock_bps
            else:
                break
        if matched_lock_bps < 0:
            return False, 0, False
        rung_trig = round_to_tick(
            (leg.entry_price_paise * (10_000 + matched_lock_bps)) // 10_000,
            tick,
            mode="down",
        )
        lift_to_be = (
            self._cfg.move_to_cost_mode == "net_breakeven"
            and net_be_trigger > rung_trig
            and ref_top > net_be_trigger
        )
        if lift_to_be:
            return True, net_be_trigger, True
        return True, rung_trig, False

    def _evaluate_open_leg(
        self,
        leg: LegPosition,
        sibling: LegPosition | None,
        ltp_paise: int,
        bid_paise: int,
        ts_ns: int,
        *,
        is_rest_fallback: bool = False,
    ) -> tuple[LegPosition, tuple[OrderIntent, ...]]:
        tracked = (
            self._update_post_entry_low(leg, ltp_paise, is_rest_fallback=is_rest_fallback)
            if self._cfg.tp_anchor == "post_entry_low"
            else leg
        )
        tp_target = self._tp_target_paise(tracked)
        tp_check_px = bid_paise if self._cfg.tp_confirm_on_bid else ltp_paise
        if tp_target > 0 and tp_check_px >= tp_target:
            return self._close_leg_market(tracked, ExitReason.TARGET_PROFIT, now_ns=ts_ns)

        breach_out = self._check_sl_breach(tracked, ltp_paise, bid_paise, ts_ns)
        if breach_out is not None:
            return breach_out

        # Clear any armed gap-breach timer only on a live positive bid & trigger recovery.
        can_clear_breach = (
            not is_rest_fallback
            and ltp_paise > tracked.sl_trigger_paise
            and bid_paise > tracked.sl_limit_paise
        )
        cleared = (
            replace(tracked, sl_breached_ts_ns=-1)
            if tracked.sl_breached_ts_ns >= 0 and can_clear_breach
            else tracked
        )
        if self._cfg.exit_profile == "comb50_no_r1":
            return cleared, ()
        ref_top = self._sl_modify_ref_top(ltp_paise, bid_paise, is_rest_fallback=is_rest_fallback)
        if cleared.loser_tighten_active and not cleared.trail_active:
            cleared, tighten_ints = self._maybe_tighten_loser(
                cleared, ref_top, ts_ns, can_clear_breach=can_clear_breach
            )
            if tighten_ints:
                return cleared, tighten_ints
        use_net_be = self._cfg.trail_activation_mode == "net_breakeven" or (
            self._cfg.move_winner_sl_to_cost
            and self._cfg.move_to_cost_mode == "net_breakeven"
            and (
                (sibling is not None and sibling.status is LegStatus.CLOSED)
                or self._cfg.trail_mode == "step_ladder"
            )
        )
        net_be_trigger = self._leg_net_breakeven_paise(cleared, sibling) if use_net_be else 0
        trail_enabled = (
            self._cfg.trail_mode == "step_ladder"
            or self._trail_activate_bps > 0
            or self._cfg.trail_activation_mode == "net_breakeven"
        )
        if trail_enabled:
            trail_px = ref_top if self._cfg.sl_trigger_basis == "bid" else ltp_paise
            if self._cfg.sl_trigger_basis == "bid" and trail_px <= 0:
                return cleared, ()
            return self._maybe_advance_trail(
                cleared,
                trail_px,
                ref_top,
                ts_ns,
                net_be_trigger=net_be_trigger,
                can_clear_breach=can_clear_breach,
            )
        if (
            use_net_be
            and sibling is not None
            and sibling.status is LegStatus.CLOSED
            and cleared.sl_order_id is not None
            and not cleared.sl_triggered
            and net_be_trigger > cleared.sl_trigger_paise
            and ref_top > net_be_trigger
            and self._is_trail_cooled(cleared.contract.token, ts_ns)
        ):
            return self._emit_modify_sl(
                cleared,
                net_be_trigger,
                max(cleared.highest_ltp_paise, ltp_paise),
                ts_ns,
                trail_active=cleared.trail_active,
                reason="MOVE_TO_NET_BE",
                can_clear_breach=can_clear_breach,
            )
        return cleared, ()

    def _compute_trail_target(
        self,
        leg: LegPosition,
        hwm: int,
        net_be_trigger: int,
        ref_top: int = 0,
    ) -> tuple[bool, int, bool]:
        if self._cfg.trail_mode == "step_ladder":
            return self._compute_step_ladder_target(leg, hwm, net_be_trigger, ref_top)
        tick = leg.contract.tick_size_paise
        if self._cfg.trail_activation_mode == "net_breakeven":
            armed = net_be_trigger > 0 and (leg.trail_active or hwm >= net_be_trigger)
            if not armed:
                return False, 0, False
            raw_trail = round_to_tick(
                (hwm * (10_000 - self._trail_distance_bps)) // 10_000, tick, mode="down"
            )
            return True, max(net_be_trigger, raw_trail), raw_trail < net_be_trigger
        activate_paise = (leg.entry_price_paise * (10_000 + self._trail_activate_bps)) // 10_000
        if not (leg.trail_active or hwm >= activate_paise):
            return False, 0, False
        raw_trail = round_to_tick(
            (hwm * (10_000 - self._trail_distance_bps)) // 10_000, tick, mode="down"
        )
        return True, raw_trail, False

    def _maybe_advance_trail(
        self,
        leg: LegPosition,
        ltp_paise: int,
        ref_top: int,
        ts_ns: int,
        *,
        net_be_trigger: int = 0,
        can_clear_breach: bool = False,
    ) -> tuple[LegPosition, tuple[OrderIntent, ...]]:
        tick = leg.contract.tick_size_paise
        hwm = max(leg.highest_ltp_paise, ltp_paise)
        armed, new_trigger, is_be_floor = self._compute_trail_target(
            leg, hwm, net_be_trigger, ref_top
        )
        if not armed:
            return replace(leg, highest_ltp_paise=hwm) if hwm != leg.highest_ltp_paise else leg, ()
        step_paise = self._cfg.trail_step_ticks * tick
        min_next = (
            (leg.sl_trigger_paise + 1)
            if (is_be_floor or self._cfg.trail_mode == "step_ladder")
            else (leg.sl_trigger_paise + step_paise)
        )
        if (
            leg.sl_order_id is not None
            and not leg.sl_triggered
            and ref_top > 0
            and new_trigger < ref_top
            and new_trigger >= min_next
            and self._is_trail_cooled(leg.contract.token, ts_ns)
        ):
            reason = "MOVE_TO_NET_BE" if is_be_floor else ExitReason.TRAILING_SL
            return self._emit_modify_sl(
                leg,
                new_trigger,
                hwm,
                ts_ns,
                trail_active=True,
                reason=reason,
                can_clear_breach=can_clear_breach,
            )
        return replace(leg, highest_ltp_paise=hwm) if hwm != leg.highest_ltp_paise else leg, ()

    def _close_leg_market(
        self,
        leg: LegPosition,
        reason: ExitReason,
        *,
        force_market: bool = False,
        emergency: bool = False,
        now_ns: int = 0,
    ) -> tuple[LegPosition, tuple[OrderIntent, ...]]:
        intents: list[OrderIntent] = []
        if leg.sl_order_id is not None:
            intents.append(
                OrderIntent(
                    intent_type=IntentType.CANCEL_ORDER,
                    leg_side=leg.contract.option_type,
                    contract=leg.contract,
                    transaction_type=Side.SELL,
                    variety=OrderVariety.STOPLOSS,
                    order_type=OrderType.STOPLOSS_LIMIT,
                    qty=leg.qty,
                    order_id=leg.sl_order_id,
                    reason=reason,
                )
            )
        exit_type = (
            IntentType.EMERGENCY_UNWIND
            if (emergency or reason is ExitReason.ORPHAN_UNWIND)
            else IntentType.EXIT_MARKET
        )
        order_type, limit_px = self._build_exit_order_pricing(
            leg, force_market=force_market, now_ns=now_ns, reason=reason
        )
        intents.append(
            OrderIntent(
                intent_type=exit_type,
                leg_side=leg.contract.option_type,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=OrderVariety.NORMAL,
                order_type=order_type,
                qty=leg.qty,
                price_paise=limit_px,
                reason=reason,
            )
        )
        updated = replace(
            leg,
            status=LegStatus.EXIT_PENDING,
            exit_reason=reason,
            exit_order_is_limit=order_type is OrderType.LIMIT,
        )
        return updated, tuple(intents)

    def check_limit_order_escalations(
        self,
        state: StrangleState,
        now_ns: int,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        """Cancel-and-replace stale resting LIMIT exits via the BFO-14 escalation ladder.

        Runs on HALTED as well so KILL_SWITCH marketable LIMIT exits still escalate cleanly.
        """
        if state.phase in (StranglePhase.IDLE, StranglePhase.CLOSED):
            return state, ()
        if self._cfg.allow_raw_market_orders and self._cfg.exit_order_type != "LIMIT":
            return state, ()
        cur = state
        intents: list[OrderIntent] = []
        for leg_side in (OptionType.CE, OptionType.PE):
            leg = cur.ce_leg if leg_side is OptionType.CE else cur.pe_leg
            if (
                leg is None
                or leg.status is not LegStatus.EXIT_PENDING
                or leg.exit_order_id is None
                or not leg.exit_order_is_limit
                or leg.pending_cancel_order_id is not None
            ):
                continue
            urgent = is_urgent_exit_reason(leg.exit_reason)
            if not should_escalate_resting_limit(
                sent_ts_ns=leg.exit_order_sent_ns,
                now_ns=now_ns,
                step_index=leg.exit_ladder_step,
                cfg=self._cfg.limit_ladder,
                urgent=urgent,
                is_entry=False,
            ):
                continue
            reason = leg.exit_reason or ExitReason.MANUAL
            cancel_int = OrderIntent(
                intent_type=IntentType.CANCEL_ORDER,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=OrderVariety.NORMAL,
                order_type=OrderType.LIMIT,
                qty=leg.qty,
                order_id=leg.exit_order_id,
                reason=reason,
            )
            updated = replace(
                leg,
                pending_cancel_order_id=leg.exit_order_id,
                pending_cancel_sent_ns=now_ns,
                pending_cancel_reason=reason,
            )
            cur = self._with_leg(cur, leg_side, updated)
            intents.append(cancel_int)
        if not intents:
            return state, ()
        return cur, tuple(intents)

    def _build_exit_order_pricing(
        self,
        leg: LegPosition,
        *,
        force_market: bool,
        now_ns: int = 0,
        reason: ExitReason | None = None,
    ) -> tuple[OrderType, int]:
        if self._cfg.allow_raw_market_orders and (
            force_market or self._cfg.exit_order_type == "MARKET"
        ):
            return OrderType.MARKET, 0
        tok = leg.contract.token
        ref_px = resolve_reference_price_paise(
            Side.SELL,
            bid_paise=self._fresh_bid(tok, now_ns),
            ltp_paise=self._fresh_ltp(tok, now_ns),
        )
        if ref_px <= 0:
            eff_reason = reason if reason is not None else leg.exit_reason
            sl_reason = eff_reason in (
                ExitReason.STOP_LOSS,
                ExitReason.GAP_ESCALATION,
                ExitReason.SL_REJECTED_EXIT,
            )
            if sl_reason and leg.sl_limit_paise > 0:
                ref_px = leg.sl_limit_paise
            else:
                stale_ltp = self._last_ltp_by_token.get(tok, 0)
                if stale_ltp > 0 and leg.entry_price_paise > 0:
                    ref_px = min(leg.entry_price_paise, stale_ltp)
                else:
                    ref_px = stale_ltp or leg.sl_limit_paise or leg.entry_price_paise
        if not self._cfg.allow_raw_market_orders:
            return select_ladder_price_paise(
                Side.SELL,
                ref_px,
                leg.exit_ladder_step,
                leg.contract.tick_size_paise,
                self._cfg.limit_ladder,
                is_entry=False,
            )
        tick = leg.contract.tick_size_paise
        raw_slip = (ref_px * self._cfg.exit_limit_slippage_bps) // 10_000
        slip = max(raw_slip, tick if self._cfg.exit_limit_slippage_bps > 0 else 0)
        limit_px = round_to_tick(max(tick, ref_px - slip), tick, mode="down")
        return OrderType.LIMIT, limit_px

    def on_order_update(
        self,
        state: StrangleState,
        update: OrderUpdate,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        ce_leg, pe_leg = state.ce_leg, state.pe_leg
        if ce_leg is not None and update.order_id in (
            ce_leg.entry_order_id,
            ce_leg.sl_order_id,
            ce_leg.exit_order_id,
        ):
            return self._route_leg_order(state, OptionType.CE, ce_leg, pe_leg, update)
        if pe_leg is not None and update.order_id in (
            pe_leg.entry_order_id,
            pe_leg.sl_order_id,
            pe_leg.exit_order_id,
        ):
            return self._route_leg_order(state, OptionType.PE, pe_leg, ce_leg, update)
        return state, ()

    def _route_leg_order(
        self,
        state: StrangleState,
        leg_side: OptionType,
        leg: LegPosition,
        sibling: LegPosition | None,
        update: OrderUpdate,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        if update.order_id == leg.entry_order_id:
            return self._handle_entry_update(state, leg_side, leg, sibling, update)
        if update.order_id in (leg.sl_order_id, leg.exit_order_id):
            return self._handle_exit_update(state, leg_side, leg, sibling, update)
        return state, ()

    def _handle_entry_update(
        self,
        state: StrangleState,
        leg_side: OptionType,
        leg: LegPosition,
        sibling: LegPosition | None,
        update: OrderUpdate,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        if leg.status is not LegStatus.ENTRY_PENDING:
            return state, ()
        if (
            update.status is OrderStatus.OPEN
            and update.filled_qty > leg.entry_filled_qty
            and update.avg_price_paise > 0
        ):
            # Record cumulative partial fill on entry while keeping ENTRY_PENDING active.
            new_val = update.filled_qty * update.avg_price_paise
            val_delta = max(0, new_val - leg.entry_filled_value_paise)
            avg_px = new_val // update.filled_qty
            buy_chg = compute_order_charges_paise(
                Side.BUY,
                val_delta,
                self._costs,
                include_flat_brokerage=(leg.entry_filled_qty == 0),
            )
            updated_leg = replace(
                leg,
                entry_filled_qty=update.filled_qty,
                entry_filled_value_paise=new_val,
                entry_price_paise=avg_px,
                highest_ltp_paise=max(leg.highest_ltp_paise, avg_px),
                buy_order_count=max(1, leg.buy_order_count),
            )
            return replace(
                self._with_leg(state, leg_side, updated_leg),
                charges_paise=state.charges_paise + buy_chg,
            ), ()
        if update.status is OrderStatus.COMPLETE:
            return self._on_entry_complete(state, leg_side, leg, update)
        if update.status in (OrderStatus.REJECTED, OrderStatus.CANCELLED):
            if update.filled_qty > 0 or leg.entry_filled_qty > 0:
                effective_upd = (
                    update
                    if update.filled_qty > 0 and update.avg_price_paise > 0
                    else replace(
                        update,
                        filled_qty=max(update.filled_qty, leg.entry_filled_qty),
                        avg_price_paise=(
                            update.avg_price_paise
                            if update.avg_price_paise > 0
                            else (
                                leg.entry_filled_value_paise // leg.entry_filled_qty
                                if leg.entry_filled_qty > 0
                                else 0
                            )
                        ),
                    )
                )
                return self._on_entry_complete(state, leg_side, leg, effective_upd)
            return self._on_entry_failed(state, leg_side, leg, sibling, now_ns=update.ts_ns)
        return state, ()

    def _on_entry_complete(
        self,
        state: StrangleState,
        leg_side: OptionType,
        leg: LegPosition,
        update: OrderUpdate,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        fill_qty = update.filled_qty if update.filled_qty > 0 else leg.qty
        entry_px = update.avg_price_paise
        if entry_px <= 0:
            # Never construct a Rs 0.05 SL or book fake profit before broker reports fill price.
            return state, ()
        new_qty_delta = max(0, fill_qty - leg.entry_filled_qty)
        new_val = fill_qty * entry_px
        val_delta = (
            max(0, new_val - leg.entry_filled_value_paise) if leg.entry_filled_qty > 0 else new_val
        )
        buy_charges = (
            compute_order_charges_paise(
                Side.BUY,
                val_delta,
                self._costs,
                include_flat_brokerage=(leg.entry_filled_qty == 0),
            )
            if new_qty_delta > 0
            else 0
        )
        base_state = replace(state, charges_paise=state.charges_paise + buy_charges)

        if (
            state.phase in (StranglePhase.EXITING, StranglePhase.HALTED)
            or leg.exit_reason is not None
        ):
            reason = (
                ExitReason.KILL_SWITCH
                if state.phase is StranglePhase.HALTED
                else (leg.exit_reason or ExitReason.ORPHAN_UNWIND)
            )
            filled_leg = replace(
                leg,
                qty=fill_qty,
                entry_price_paise=entry_px,
                highest_ltp_paise=entry_px,
                status=LegStatus.OPEN,
                entry_filled_qty=fill_qty,
                entry_filled_value_paise=fill_qty * entry_px,
                pending_cancel_order_id=None,
                pending_cancel_sent_ns=-1,
                pending_cancel_reason=None,
                buy_order_count=max(1, leg.buy_order_count),
            )
            unwound, intents = self._close_leg_market(
                filled_leg,
                reason,
                force_market=True,
                emergency=(reason is ExitReason.KILL_SWITCH),
                now_ns=update.ts_ns,
            )
            next_state = self._with_leg(base_state, leg_side, unwound)
            return replace(
                next_state,
                phase=_compute_phase(state.phase, next_state.ce_leg, next_state.pe_leg),
            ), intents

        tick = leg.contract.tick_size_paise
        sl_trigger = round_to_tick((entry_px * (10_000 - self._sl_bps)) // 10_000, tick, "down")
        sl_limit = compute_sl_limit_paise(
            sl_trigger, self._cfg.sl_limit_buffer_bps, self._cfg.sl_limit_min_ticks, tick
        )
        open_leg = replace(
            leg,
            qty=fill_qty,
            entry_price_paise=entry_px,
            highest_ltp_paise=entry_px,
            lowest_ltp_paise=entry_px,
            status=LegStatus.OPEN,
            sl_trigger_paise=sl_trigger,
            sl_limit_paise=sl_limit,
            entry_filled_qty=fill_qty,
            entry_filled_value_paise=fill_qty * entry_px,
            pending_cancel_order_id=None,
            pending_cancel_sent_ns=-1,
            pending_cancel_reason=None,
            buy_order_count=max(1, leg.buy_order_count),
        )
        live_ltp = self._fresh_ltp(leg.contract.token, update.ts_ns)
        if 0 < live_ltp <= sl_trigger:
            unwound, intents = self._close_leg_market(
                open_leg, ExitReason.SL_REJECTED_EXIT, force_market=True, now_ns=update.ts_ns
            )
            next_state = self._with_leg(base_state, leg_side, unwound)
            return replace(
                next_state,
                phase=_compute_phase(state.phase, next_state.ce_leg, next_state.pe_leg),
            ), intents
        sl_intent = OrderIntent(
            intent_type=IntentType.PLACE_SL,
            leg_side=leg_side,
            contract=leg.contract,
            transaction_type=Side.SELL,
            variety=OrderVariety.STOPLOSS,
            order_type=OrderType.STOPLOSS_LIMIT,
            qty=fill_qty,
            price_paise=sl_limit,
            trigger_paise=sl_trigger,
            reason="INITIAL_SL",
        )
        next_state = self._with_leg(base_state, leg_side, open_leg)
        return replace(
            next_state,
            phase=_compute_phase(state.phase, next_state.ce_leg, next_state.pe_leg),
        ), (sl_intent,)

    def _on_entry_failed(
        self,
        state: StrangleState,
        leg_side: OptionType,
        leg: LegPosition,
        sibling: LegPosition | None,
        *,
        now_ns: int = 0,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        closed_leg = replace(
            leg,
            qty=0,
            status=LegStatus.CLOSED,
            exit_reason=ExitReason.ORPHAN_UNWIND,
            pending_cancel_order_id=None,
            pending_cancel_sent_ns=-1,
            pending_cancel_reason=None,
        )
        intents: list[OrderIntent] = []
        updated_sibling = sibling
        if sibling is not None and sibling.status is LegStatus.OPEN:
            updated_sibling, sib_intents = self._close_leg_market(
                sibling, ExitReason.ORPHAN_UNWIND, force_market=True, now_ns=now_ns
            )
            intents.extend(sib_intents)
        elif sibling is not None and sibling.status is LegStatus.ENTRY_PENDING:
            updated_sibling = replace(sibling, exit_reason=ExitReason.ORPHAN_UNWIND)
            if sibling.entry_order_id is not None:
                sib_variety = (
                    OrderVariety.STOPLOSS
                    if self._cfg.entry_mode == "dynamic_buy_stop"
                    else OrderVariety.NORMAL
                )
                sib_order_type = (
                    OrderType.STOPLOSS_LIMIT
                    if self._cfg.entry_mode == "dynamic_buy_stop"
                    else OrderType.LIMIT
                )
                intents.append(
                    OrderIntent(
                        intent_type=IntentType.CANCEL_ORDER,
                        leg_side=sibling.contract.option_type,
                        contract=sibling.contract,
                        transaction_type=Side.BUY,
                        variety=sib_variety,
                        order_type=sib_order_type,
                        qty=sibling.qty,
                        order_id=sibling.entry_order_id,
                        reason=ExitReason.ORPHAN_UNWIND,
                    )
                )

        next_state = self._with_leg(state, leg_side, closed_leg)
        if updated_sibling is not None:
            sib_side = OptionType.PE if leg_side is OptionType.CE else OptionType.CE
            next_state = self._with_leg(next_state, sib_side, updated_sibling)

        sib_pending = (
            updated_sibling is not None and updated_sibling.status is LegStatus.ENTRY_PENDING
        )
        new_phase = (
            StranglePhase.HALTED
            if state.phase is StranglePhase.HALTED
            else (
                StranglePhase.EXITING
                if (intents or sib_pending)
                else _compute_phase(state.phase, next_state.ce_leg, next_state.pe_leg)
            )
        )
        return replace(
            next_state,
            phase=new_phase,
            last_exit_reason=ExitReason.ORPHAN_UNWIND,
        ), tuple(intents)

    def _handle_exit_update(
        self,
        state: StrangleState,
        leg_side: OptionType,
        leg: LegPosition,
        sibling: LegPosition | None,
        update: OrderUpdate,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        if leg.status is LegStatus.CLOSED:
            return state, ()

        if update.status is OrderStatus.OPEN:
            if update.filled_qty > 0:
                next_state, updated_leg = self._apply_partial_exit_fill(
                    state, leg_side, leg, update, increment_order_count=True
                )
                if update.order_id == leg.sl_order_id and not updated_leg.sl_triggered:
                    breach_ts = (
                        updated_leg.sl_breached_ts_ns
                        if updated_leg.sl_breached_ts_ns >= 0
                        else (update.ts_ns if update.ts_ns > 0 else -1)
                    )
                    updated_leg = replace(
                        updated_leg, sl_triggered=True, sl_breached_ts_ns=breach_ts
                    )
                return self._with_leg(next_state, leg_side, updated_leg), ()
            if update.order_id == leg.sl_order_id and not leg.sl_triggered:
                breach_ts = (
                    leg.sl_breached_ts_ns
                    if leg.sl_breached_ts_ns >= 0
                    else (update.ts_ns if update.ts_ns > 0 else -1)
                )
                updated_leg = replace(leg, sl_triggered=True, sl_breached_ts_ns=breach_ts)
                return self._with_leg(state, leg_side, updated_leg), ()
            return state, ()

        if update.status in (OrderStatus.REJECTED, OrderStatus.CANCELLED):
            return self._on_exit_order_failed(state, leg_side, leg, update)

        if update.status is not OrderStatus.COMPLETE:
            return state, ()

        return self._on_exit_complete(state, leg_side, leg, sibling, update)

    def _apply_partial_exit_fill(
        self,
        state: StrangleState,
        leg_side: OptionType,
        leg: LegPosition,
        update: OrderUpdate,
        *,
        increment_order_count: bool = True,
    ) -> tuple[StrangleState, LegPosition]:
        is_sl = update.order_id == leg.sl_order_id
        already = leg.sl_filled_qty if is_sl else leg.exit_filled_qty
        prev_val = leg.sl_filled_value_paise if is_sl else leg.exit_filled_value_paise
        cum_fill = update.filled_qty
        exit_px = update.avg_price_paise
        delta_qty = max(0, cum_fill - already)
        partial_qty = min(delta_qty, leg.qty)
        if partial_qty <= 0 or exit_px <= 0:
            return state, leg
        new_ord_qty = already + partial_qty
        new_ord_val = (
            cum_fill * exit_px if cum_fill == new_ord_qty else prev_val + partial_qty * exit_px
        )
        val_delta = new_ord_val - prev_val
        sell_charges = compute_order_charges_paise(
            Side.SELL,
            max(0, val_delta),
            self._costs,
            include_flat_brokerage=(already == 0),
        )
        gross_pnl = val_delta - partial_qty * leg.entry_price_paise
        next_state = replace(
            state,
            realized_pnl_paise=state.realized_pnl_paise + gross_pnl,
            charges_paise=state.charges_paise + sell_charges,
        )
        remaining = leg.qty - partial_qty
        cum_qty = leg.closed_exit_qty + partial_qty
        cum_val = leg.closed_exit_value_paise + val_delta
        new_sl_filled = new_ord_qty if is_sl else leg.sl_filled_qty
        new_sl_val = new_ord_val if is_sl else leg.sl_filled_value_paise
        new_ex_filled = new_ord_qty if not is_sl else leg.exit_filled_qty
        new_ex_val = new_ord_val if not is_sl else leg.exit_filled_value_paise
        new_sell_cnt = leg.sell_order_count + (1 if (increment_order_count and already == 0) else 0)
        if remaining <= 0:
            reason = leg.exit_reason or (
                ExitReason.TRAILING_SL if leg.trail_active else ExitReason.STOP_LOSS
            )
            avg_exit_px = cum_val // cum_qty if cum_qty > 0 else exit_px
            closed_leg = replace(
                leg,
                qty=cum_qty,
                status=LegStatus.CLOSED,
                exit_order_id=update.order_id,
                exit_price_paise=avg_exit_px,
                exit_reason=reason,
                sl_order_id=None,
                closed_exit_qty=cum_qty,
                closed_exit_value_paise=cum_val,
                exit_order_is_limit=False,
                sl_filled_qty=new_sl_filled,
                sl_filled_value_paise=new_sl_val,
                exit_filled_qty=new_ex_filled,
                exit_filled_value_paise=new_ex_val,
                pending_cancel_order_id=None,
                sell_order_count=new_sell_cnt,
            )
            next_state = self._with_leg(next_state, leg_side, closed_leg)
            sticky_reason = (
                next_state.last_exit_reason
                if next_state.last_exit_reason in _BLOCKING_EXIT_REASONS
                else reason
            )
            return replace(
                next_state,
                phase=_compute_phase(next_state.phase, next_state.ce_leg, next_state.pe_leg),
                last_exit_reason=sticky_reason,
            ), closed_leg
        return next_state, replace(
            leg,
            qty=remaining,
            exit_price_paise=cum_val // cum_qty if cum_qty > 0 else exit_px,
            closed_exit_qty=cum_qty,
            closed_exit_value_paise=cum_val,
            sl_filled_qty=new_sl_filled,
            sl_filled_value_paise=new_sl_val,
            exit_filled_qty=new_ex_filled,
            exit_filled_value_paise=new_ex_val,
            sell_order_count=new_sell_cnt,
        )

    def _on_exit_order_failed(
        self,
        state: StrangleState,
        leg_side: OptionType,
        leg: LegPosition,
        update: OrderUpdate,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        is_sl = update.order_id == leg.sl_order_id
        already = leg.sl_filled_qty if is_sl else leg.exit_filled_qty
        # Never clear order ID or re-sell full qty when broker omits fill price on partial fills.
        if update.filled_qty > already and update.avg_price_paise <= 0:
            return state, ()
        if update.filled_qty > 0:
            state, leg = self._apply_partial_exit_fill(state, leg_side, leg, update)
            if leg.status is LegStatus.CLOSED:
                return state, ()

        pending_clr = (
            None if leg.pending_cancel_order_id == update.order_id else leg.pending_cancel_order_id
        )
        if is_sl:
            cleared = replace(
                leg,
                sl_order_id=None,
                sl_tag="",
                sl_filled_qty=0,
                sl_filled_value_paise=0,
                pending_cancel_order_id=pending_clr,
            )
            need_exit = leg.status is LegStatus.OPEN or (
                leg.status is LegStatus.EXIT_PENDING and leg.exit_order_id is None
            )
            if need_exit:
                exit_reason = (
                    leg.exit_reason
                    if leg.status is LegStatus.EXIT_PENDING and leg.exit_reason is not None
                    else ExitReason.SL_REJECTED_EXIT
                )
                unwound, intents = self._close_leg_market(
                    cleared,
                    exit_reason,
                    force_market=True,
                    emergency=(exit_reason is ExitReason.KILL_SWITCH),
                    now_ns=update.ts_ns,
                )
                next_state = self._with_leg(state, leg_side, unwound)
                return replace(
                    next_state,
                    phase=_compute_phase(state.phase, next_state.ce_leg, next_state.pe_leg),
                ), intents
            return self._with_leg(state, leg_side, cleared), ()

        if update.order_id == leg.exit_order_id and leg.status is LegStatus.EXIT_PENDING:
            planned_ladder = (
                leg.pending_cancel_order_id == update.order_id
                and leg.exit_order_is_limit
                and not self._cfg.allow_raw_market_orders
            )
            urgent_escalation = planned_ladder or (
                leg.pending_cancel_order_id == update.order_id
                and (
                    leg.pending_cancel_reason in (ExitReason.KILL_SWITCH, ExitReason.TIME_SQUAREOFF)
                    or leg.exit_reason in (ExitReason.KILL_SWITCH, ExitReason.TIME_SQUAREOFF)
                )
            )
            if urgent_escalation or leg.exit_retries < self._cfg.max_exit_retries:
                reason = leg.exit_reason or ExitReason.MANUAL
                next_retries = leg.exit_retries if urgent_escalation else leg.exit_retries + 1
                next_step = (
                    next_escalation_step(
                        leg.exit_ladder_step, self._cfg.limit_ladder, is_entry=False
                    )
                    if not self._cfg.allow_raw_market_orders
                    else leg.exit_ladder_step
                )
                retried = replace(
                    leg,
                    exit_order_id=None,
                    exit_tag="",
                    exit_filled_qty=0,
                    exit_filled_value_paise=0,
                    pending_cancel_order_id=pending_clr,
                    exit_retries=next_retries,
                    exit_ladder_step=next_step,
                    exit_order_sent_ns=-1,
                )
                retried, intents = self._close_leg_market(
                    retried,
                    reason,
                    force_market=True,
                    emergency=(reason is ExitReason.KILL_SWITCH),
                    now_ns=update.ts_ns,
                )
                next_state = self._with_leg(state, leg_side, retried)
                return replace(
                    next_state,
                    phase=_compute_phase(state.phase, next_state.ce_leg, next_state.pe_leg),
                ), intents
            halted = replace(
                leg,
                exit_order_id=None,
                exit_tag="",
                exit_filled_qty=0,
                exit_filled_value_paise=0,
                pending_cancel_order_id=pending_clr,
            )
            next_state = self._with_leg(state, leg_side, halted)
            return replace(
                next_state,
                phase=StranglePhase.HALTED,
                halt_reason="EXIT_ORDER_RETRIES_EXHAUSTED",
            ), ()

        return state, ()

    def _on_exit_complete(
        self,
        state: StrangleState,
        leg_side: OptionType,
        leg: LegPosition,
        sibling: LegPosition | None,
        update: OrderUpdate,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        is_sl = update.order_id == leg.sl_order_id
        already = leg.sl_filled_qty if is_sl else leg.exit_filled_qty
        prev_val = leg.sl_filled_value_paise if is_sl else leg.exit_filled_value_paise
        exit_px = update.avg_price_paise
        if exit_px <= 0:
            # Never book a fake -100% loss on a transient zero averageprice snapshot.
            return state, ()
        raw_delta = max(0, update.filled_qty - already) if update.filled_qty > 0 else leg.qty
        fill_qty = min(raw_delta, leg.qty)
        if fill_qty <= 0 and leg.qty > 0 and update.filled_qty < leg.qty:
            # Terminal COMPLETE with fewer shares than opened: clear order ID and re-protect/exit!
            cleared = replace(
                leg,
                sl_order_id=None if is_sl else leg.sl_order_id,
                sl_tag="" if is_sl else leg.sl_tag,
                exit_order_id=None if not is_sl else leg.exit_order_id,
                exit_tag="" if not is_sl else leg.exit_tag,
                sl_filled_qty=0 if is_sl else leg.sl_filled_qty,
                sl_filled_value_paise=0 if is_sl else leg.sl_filled_value_paise,
                exit_filled_qty=0 if not is_sl else leg.exit_filled_qty,
                exit_filled_value_paise=0 if not is_sl else leg.exit_filled_value_paise,
                pending_cancel_order_id=(
                    None
                    if leg.pending_cancel_order_id == update.order_id
                    else leg.pending_cancel_order_id
                ),
            )
            return self._recover_unfilled_remainder(state, leg_side, cleared, now_ns=update.ts_ns)
        new_ord_qty = already + fill_qty
        new_ord_val = (
            update.filled_qty * exit_px
            if (update.filled_qty > 0 and update.filled_qty == new_ord_qty)
            else prev_val + fill_qty * exit_px
        )
        val_delta = (new_ord_val - prev_val) if fill_qty > 0 else 0
        sell_charges = (
            compute_order_charges_paise(
                Side.SELL, max(0, val_delta), self._costs, include_flat_brokerage=(already == 0)
            )
            if fill_qty > 0
            else 0
        )
        gross_pnl = val_delta - fill_qty * leg.entry_price_paise
        new_sell_cnt = leg.sell_order_count + (1 if (fill_qty > 0 and already == 0) else 0)
        reason = leg.exit_reason or (
            ExitReason.TRAILING_SL if leg.trail_active else ExitReason.STOP_LOSS
        )
        cum_qty = leg.closed_exit_qty + fill_qty
        cum_val = leg.closed_exit_value_paise + val_delta
        avg_exit_px = cum_val // cum_qty if cum_qty > 0 else exit_px
        remaining = leg.qty - fill_qty
        if remaining > 0 and update.filled_qty > 0:
            partial_leg = replace(
                leg,
                qty=remaining,
                exit_price_paise=avg_exit_px,
                closed_exit_qty=cum_qty,
                closed_exit_value_paise=cum_val,
                sl_order_id=None if is_sl else leg.sl_order_id,
                sl_tag="" if is_sl else leg.sl_tag,
                exit_order_id=None if not is_sl else leg.exit_order_id,
                exit_tag="" if not is_sl else leg.exit_tag,
                # Reset per-order cumulative trackers when retiring a finished partial order ID.
                sl_filled_qty=0 if is_sl else leg.sl_filled_qty,
                sl_filled_value_paise=0 if is_sl else leg.sl_filled_value_paise,
                exit_filled_qty=0 if not is_sl else leg.exit_filled_qty,
                exit_filled_value_paise=0 if not is_sl else leg.exit_filled_value_paise,
                pending_cancel_order_id=(
                    None
                    if leg.pending_cancel_order_id == update.order_id
                    else leg.pending_cancel_order_id
                ),
                sell_order_count=new_sell_cnt,
            )
            next_partial = self._with_leg(
                replace(
                    state,
                    realized_pnl_paise=state.realized_pnl_paise + gross_pnl,
                    charges_paise=state.charges_paise + sell_charges,
                ),
                leg_side,
                partial_leg,
            )
            return self._recover_unfilled_remainder(
                next_partial, leg_side, partial_leg, now_ns=update.ts_ns
            )

        closed_leg = replace(
            leg,
            qty=cum_qty,
            status=LegStatus.CLOSED,
            exit_order_id=update.order_id,
            exit_price_paise=avg_exit_px,
            exit_reason=reason,
            sl_order_id=None,
            closed_exit_qty=cum_qty,
            closed_exit_value_paise=cum_val,
            exit_order_is_limit=False,
            sl_filled_qty=new_ord_qty if is_sl else leg.sl_filled_qty,
            sl_filled_value_paise=new_ord_val if is_sl else leg.sl_filled_value_paise,
            exit_filled_qty=new_ord_qty if not is_sl else leg.exit_filled_qty,
            exit_filled_value_paise=new_ord_val if not is_sl else leg.exit_filled_value_paise,
            pending_cancel_order_id=None,
            sell_order_count=new_sell_cnt,
        )
        sticky_reason = (
            state.last_exit_reason if state.last_exit_reason in _BLOCKING_EXIT_REASONS else reason
        )
        next_state = self._with_leg(
            replace(
                state,
                realized_pnl_paise=state.realized_pnl_paise + gross_pnl,
                charges_paise=state.charges_paise + sell_charges,
                last_exit_reason=sticky_reason,
            ),
            leg_side,
            closed_leg,
        )

        intents: tuple[OrderIntent, ...] = ()
        sib_side = OptionType.PE if leg_side is OptionType.CE else OptionType.CE
        if (
            self._cfg.entry_mode == "immediate"
            and sibling is not None
            and sibling.status is LegStatus.ENTRY_PENDING
            and sibling.exit_reason is None
        ):
            upd_sib = replace(sibling, exit_reason=ExitReason.ORPHAN_UNWIND)
            next_state = self._with_leg(next_state, sib_side, upd_sib)
            if sibling.entry_order_id is not None:
                intents = (
                    OrderIntent(
                        intent_type=IntentType.CANCEL_ORDER,
                        leg_side=sib_side,
                        contract=sibling.contract,
                        transaction_type=Side.BUY,
                        variety=OrderVariety.NORMAL,
                        order_type=OrderType.LIMIT
                        if (
                            not self._cfg.allow_raw_market_orders
                            or self._cfg.entry_order_type == "LIMIT"
                        )
                        else OrderType.MARKET,
                        qty=sibling.qty,
                        order_id=sibling.entry_order_id,
                        reason=ExitReason.ORPHAN_UNWIND,
                    ),
                )
        elif (
            self._cfg.move_winner_sl_to_cost
            and reason in (ExitReason.STOP_LOSS, ExitReason.GAP_ESCALATION)
            and sibling is not None
            and sibling.status is LegStatus.OPEN
            and sibling.sl_order_id is not None
        ):
            updated_sib, intents = self._maybe_move_sibling_sl_to_cost(
                sibling, sib_side, closed_leg=closed_leg, now_ns=update.ts_ns
            )
            next_state = self._with_leg(next_state, sib_side, updated_sib)

        return replace(
            next_state,
            phase=_compute_phase(state.phase, next_state.ce_leg, next_state.pe_leg),
        ), intents

    def _recover_unfilled_remainder(
        self,
        state: StrangleState,
        leg_side: OptionType,
        leg: LegPosition,
        *,
        now_ns: int = 0,
    ) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
        """Immediately exit or re-protect remaining qty after a partial COMPLETE exit/SL."""
        if leg.qty <= 0 or leg.status is LegStatus.CLOSED:
            return state, ()
        live_ltp = self._fresh_ltp(leg.contract.token, now_ns)
        must_exit = (
            leg.status is LegStatus.EXIT_PENDING
            or state.phase in (StranglePhase.EXITING, StranglePhase.HALTED)
            or (0 < live_ltp <= leg.sl_trigger_paise)
        )
        if must_exit:
            if leg.exit_order_id is not None or leg.sl_order_id is not None:
                return self._with_leg(state, leg_side, leg), ()
            reason = leg.exit_reason or ExitReason.SL_REJECTED_EXIT
            unwound, intents = self._close_leg_market(
                leg,
                reason,
                force_market=True,
                emergency=(reason is ExitReason.KILL_SWITCH),
                now_ns=now_ns,
            )
            next_state = self._with_leg(state, leg_side, unwound)
            return replace(
                next_state,
                phase=_compute_phase(state.phase, next_state.ce_leg, next_state.pe_leg),
            ), intents
        if leg.sl_order_id is None and leg.sl_trigger_paise > 0:
            sl_intent = OrderIntent(
                intent_type=IntentType.PLACE_SL,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=OrderVariety.STOPLOSS,
                order_type=OrderType.STOPLOSS_LIMIT,
                qty=leg.qty,
                price_paise=leg.sl_limit_paise,
                trigger_paise=leg.sl_trigger_paise,
                reason="RECOVER_PARTIAL_SL",
            )
            return self._with_leg(state, leg_side, leg), (sl_intent,)
        return self._with_leg(state, leg_side, leg), ()

    def _maybe_move_sibling_sl_to_cost(
        self,
        sibling: LegPosition,
        sib_side: OptionType,
        *,
        closed_leg: LegPosition | None = None,
        now_ns: int = 0,
    ) -> tuple[LegPosition, tuple[OrderIntent, ...]]:
        if sibling.sl_triggered or sibling.sl_breached_ts_ns >= 0:
            return sibling, ()
        tick = sibling.contract.tick_size_paise
        use_net_be = self._cfg.move_to_cost_mode == "net_breakeven" and closed_leg is not None
        cost_trigger = (
            self._leg_net_breakeven_paise(sibling, closed_leg)
            if use_net_be
            else round_to_tick(sibling.entry_price_paise, tick, mode="up")
        )
        last_ltp = self._fresh_ltp(sibling.contract.token, now_ns)
        last_bid = self._fresh_bid(sibling.contract.token, now_ns)
        ref_top = self._sl_modify_ref_top(last_ltp, last_bid, is_rest_fallback=False)
        if ref_top <= 0 or cost_trigger <= sibling.sl_trigger_paise or ref_top <= cost_trigger:
            return sibling, ()

        new_limit = compute_sl_limit_paise(
            cost_trigger,
            self._cfg.sl_limit_buffer_bps,
            self._cfg.sl_limit_min_ticks,
            tick,
        )
        intent = OrderIntent(
            intent_type=IntentType.MODIFY_SL,
            leg_side=sib_side,
            contract=sibling.contract,
            transaction_type=Side.SELL,
            variety=OrderVariety.STOPLOSS,
            order_type=OrderType.STOPLOSS_LIMIT,
            qty=sibling.qty,
            price_paise=new_limit,
            trigger_paise=cost_trigger,
            order_id=sibling.sl_order_id,
            reason="MOVE_TO_NET_BE" if use_net_be else "MOVE_TO_COST",
        )
        updated = replace(
            sibling,
            sl_trigger_paise=cost_trigger,
            sl_limit_paise=new_limit,
            sl_breached_ts_ns=-1,
        )
        return updated, (intent,)

    @staticmethod
    def _with_leg(
        state: StrangleState,
        leg_side: OptionType,
        leg: LegPosition,
    ) -> StrangleState:
        return (
            replace(state, ce_leg=leg) if leg_side is OptionType.CE else replace(state, pe_leg=leg)
        )
