from __future__ import annotations

from algotrader.costs import round_to_tick
from algotrader.limit_ladder import select_ladder_price_paise
from algotrader.models import OptionContract, OptionType, Side, Tick
from algotrader.premium_roll import (
    TargetPremiumRollConfig,
    _eligible_roll_ref_px,
    compute_match_buy_limit_paise,
    compute_passive_buy_limit_paise,
    select_closest_match_contract,
    select_next_roll_contract,
)
from algotrader.roll_pair_models import (
    RollCancelIntent,
    RollLegWatch,
    RollMarketCtx,
    RollPairState,
    RollTargetPhase,
    _watch_for,
)


def effective_leg2_budget_cap_paise(
    pair: RollPairState,
    cfg: TargetPremiumRollConfig,
    ctx_rem_budget_paise: int = 0,
) -> int | None:
    """Return remaining per-share budget for Leg 2 (`None` = uncapped, `0` = exhausted)."""
    caps: list[int] = []
    if cfg.max_combined_per_share_paise > 0 and pair.matched_ref_paise > 0:
        caps.append(max(0, cfg.max_combined_per_share_paise - pair.matched_ref_paise))
    if pair.rem_budget_paise > 0:
        caps.append(pair.rem_budget_paise)
    if ctx_rem_budget_paise > 0:
        caps.append(ctx_rem_budget_paise)
    return min(caps) if caps else None


def is_spot_drift_exceeded(
    pair: RollPairState,
    spot_paise: int,
    cfg: TargetPremiumRollConfig,
) -> bool:
    """Return True if spot moved past max_spot_drift_bps from entry_spot_paise."""
    if cfg.max_spot_drift_bps <= 0 or pair.entry_spot_paise <= 0 or spot_paise <= 0:
        return False
    return abs(spot_paise - pair.entry_spot_paise) * 10_000 > (
        cfg.max_spot_drift_bps * pair.entry_spot_paise
    )


def is_leg_ratio_exceeded(
    px_a_paise: int,
    px_b_paise: int,
    cfg: TargetPremiumRollConfig,
) -> bool:
    """Return True if max(a, b) / min(a, b) exceeds max_leg_price_ratio_bps."""
    if cfg.max_leg_price_ratio_bps <= 0 or px_a_paise <= 0 or px_b_paise <= 0:
        return False
    lo = min(px_a_paise, px_b_paise)
    hi = max(px_a_paise, px_b_paise)
    return (hi * 10_000) > (lo * cfg.max_leg_price_ratio_bps)


def should_reprice_match(
    other_w: RollLegWatch,
    want_px: int,
    cfg: TargetPremiumRollConfig,
    *,
    rem_budget_paise: int | None = None,
) -> bool:
    """Decide whether resting Leg 2 should cancel-reprice to match Leg 1.

    Under ``cheaper_or_equal`` (default), a strictly cheaper resting sibling is NEVER
    cancelled to reprice UP; an overpriced sibling IS repriced down when
    ``other_limit - want_px > max_match_skew_paise`` or exceeds ``rem_budget_paise``.
    """
    if rem_budget_paise is not None and other_w.passive_limit_paise > rem_budget_paise:
        return True
    if cfg.match_direction == "symmetric_legacy":
        return abs(other_w.passive_limit_paise - want_px) > cfg.max_match_skew_paise
    return (other_w.passive_limit_paise - want_px) > cfg.max_match_skew_paise


def should_reanchor_down(
    watch: RollLegWatch,
    ref_px: int,
    cfg: TargetPremiumRollConfig,
    *,
    min_option_premium_paise: int,
) -> int | None:
    """Return a strictly lower passive BUY LIMIT when ask fell while remaining above resting bid."""
    if (
        cfg.reanchor_down_bps <= 0
        or cfg.limit_mode in ("capped", "fixed_passive")
        or watch.target_phase is RollTargetPhase.CHASE_MARKETABLE
        or watch.initial_ref_paise <= 0
        or ref_px <= 0
        or ref_px <= watch.passive_limit_paise
    ):
        return None
    drop_floor = (watch.initial_ref_paise * (10_000 - cfg.reanchor_down_bps)) // 10_000
    if ref_px > drop_floor:
        return None
    new_lim = compute_passive_buy_limit_paise(
        ref_px,
        watch.contract.tick_size_paise,
        cfg,
        is_rolled=(watch.roll_attempts > 0),
        min_option_premium_paise=min_option_premium_paise,
    )
    if new_lim is None or new_lim >= watch.passive_limit_paise:
        return None
    return new_lim


def _budget_ask_ceiling(
    pair: RollPairState,
    cfg: TargetPremiumRollConfig,
    ctx: RollMarketCtx,
) -> int | None:
    rem_budget = effective_leg2_budget_cap_paise(pair, cfg, ctx.rem_budget_paise)
    if rem_budget is not None:
        return rem_budget
    if pair.matched_ref_paise > 0 and cfg.max_chase_over_fill_paise > 0:
        return pair.matched_ref_paise + cfg.max_chase_over_fill_paise
    return None


def _pick_chase_candidate(
    pair: RollPairState,
    watch: RollLegWatch,
    other_w: RollLegWatch,
    ctx: RollMarketCtx,
    cfg: TargetPremiumRollConfig,
    ask_cap: int,
) -> tuple[OptionContract, Tick] | None:
    eff_cap = ask_cap
    if cfg.max_leg_price_ratio_bps > 0 and pair.matched_ref_paise > 0:
        ratio_hi = (pair.matched_ref_paise * cfg.max_leg_price_ratio_bps) // 10_000
        eff_cap = min(eff_cap, ratio_hi) if eff_cap > 0 else ratio_hi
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
        if (
            ref > 0
            and (eff_cap <= 0 or ref <= eff_cap)
            and not is_leg_ratio_exceeded(pair.matched_ref_paise, ref, cfg)
        ):
            return watch.contract, q
    if watch.roll_attempts >= cfg.max_rolls_per_leg:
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
        cfg=cfg,
        require_bid_ask_quotes=ctx.require_bid_ask_quotes,
        roll_trigger_paise=watch.roll_trigger_paise,
        sibling_strike_paise=other_w.contract.strike_paise,
        target_premium_paise=pair.matched_ref_paise or cfg.target_premium_paise,
        max_ask_paise=eff_cap,
    )


def _pick_reanchor_candidate(
    pair: RollPairState,
    side: OptionType,
    watch: RollLegWatch,
    other_w: RollLegWatch,
    ctx: RollMarketCtx,
    cfg: TargetPremiumRollConfig,
    ask_cap_int: int,
) -> tuple[OptionContract, Tick] | None:
    if pair.matched_ref_paise > 0:
        eff_trig = max(watch.roll_trigger_paise, pair.matched_ref_paise + cfg.max_match_skew_paise)
        eff_trig = min(eff_trig, ask_cap_int + 1) if ask_cap_int > 0 else eff_trig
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
            cfg=cfg,
            require_bid_ask_quotes=ctx.require_bid_ask_quotes,
            roll_trigger_paise=eff_trig,
            match_on_order_limit=False,
            max_ask_paise=ask_cap_int,
        )
    q = ctx.quotes_by_token.get(watch.contract.token)
    ref = (
        _eligible_roll_ref_px(
            q,
            ctx.now_ns,
            ctx.max_age_ns,
            ctx.min_option_premium_paise,
            ctx.max_spread_bps,
            watch.roll_trigger_paise,
            require_bid_ask_quotes=ctx.require_bid_ask_quotes,
        )
        if q is not None
        else 0
    )
    if q is not None and ref > 0 and (ask_cap_int <= 0 or ref <= ask_cap_int):
        return watch.contract, q
    if watch.roll_attempts >= cfg.max_rolls_per_leg:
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
        cfg=cfg,
        require_bid_ask_quotes=ctx.require_bid_ask_quotes,
        roll_trigger_paise=watch.roll_trigger_paise,
        sibling_strike_paise=other_w.contract.strike_paise,
        target_premium_paise=cfg.target_premium_paise,
        max_ask_paise=ask_cap_int,
        min_ref_paise=(cfg.fixed_buy_limit_paise + 1 if cfg.limit_mode == "fixed_passive" else 0),
    )


def pick_roll_or_match_contract(
    pair: RollPairState,
    side: OptionType,
    ctx: RollMarketCtx,
    cfg: TargetPremiumRollConfig,
) -> tuple[OptionContract, Tick] | None:
    """Select replacement contract for ROLL_NEXT, REPRICE_MATCH, REANCHOR_DOWN, or CHASE."""
    if is_spot_drift_exceeded(pair, ctx.spot_paise, cfg):
        return None
    watch = _watch_for(pair, side)
    other_w = _watch_for(pair, OptionType.PE if side is OptionType.CE else OptionType.CE)
    ask_cap = _budget_ask_ceiling(pair, cfg, ctx)
    if ask_cap is not None and ask_cap <= 0:
        return None
    ask_cap_int = ask_cap if ask_cap is not None else 0
    if watch.cancel_intent is RollCancelIntent.REANCHOR_DOWN:
        return _pick_reanchor_candidate(pair, side, watch, other_w, ctx, cfg, ask_cap_int)
    if watch.cancel_intent is RollCancelIntent.CHASE_MARKETABLE:
        return _pick_chase_candidate(pair, watch, other_w, ctx, cfg, ask_cap_int)
    wants_match = pair.matched_ref_paise > 0 and watch.cancel_intent in (
        RollCancelIntent.REPRICE_MATCH,
        RollCancelIntent.ROLL_NEXT,
    )
    if wants_match:
        eff_trig = max(watch.roll_trigger_paise, pair.matched_ref_paise + cfg.max_match_skew_paise)
        eff_trig = min(eff_trig, ask_cap_int + 1) if ask_cap_int > 0 else eff_trig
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
            cfg=cfg,
            require_bid_ask_quotes=ctx.require_bid_ask_quotes,
            roll_trigger_paise=eff_trig,
            match_on_order_limit=False,
            max_ask_paise=ask_cap_int,
        )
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
        cfg=cfg,
        require_bid_ask_quotes=ctx.require_bid_ask_quotes,
        roll_trigger_paise=watch.roll_trigger_paise,
        sibling_strike_paise=other_w.contract.strike_paise,
        target_premium_paise=cfg.target_premium_paise,
        max_ask_paise=ask_cap_int,
        min_ref_paise=(cfg.fixed_buy_limit_paise + 1 if cfg.limit_mode == "fixed_passive" else 0),
    )


def _clamp_buy_limit(
    px: int,
    tick_size_paise: int,
    max_cap_paise: int,
    min_option_premium_paise: int,
) -> int | None:
    if px <= 0:
        return None
    clamped = min(px, round_to_tick(max_cap_paise, tick_size_paise, mode="down"))
    return clamped if clamped >= min_option_premium_paise else None


def _compute_chase_limit(
    pair: RollPairState,
    watch: RollLegWatch,
    tick: int,
    ref_px: int,
    rem_budget: int | None,
    ctx: RollMarketCtx,
    cfg: TargetPremiumRollConfig,
) -> int | None:
    if ctx.limit_ladder is not None:
        step_idx = max(0, watch.chase_steps - 1)
        _, base_px = select_ladder_price_paise(
            Side.BUY, ref_px, step_idx, tick, ctx.limit_ladder, is_entry=True
        )
        raw_px: int | None = base_px
    else:
        raw_px = compute_passive_buy_limit_paise(
            ref_px,
            tick,
            cfg,
            is_rolled=True,
            chase_marketable=True,
            min_option_premium_paise=ctx.min_option_premium_paise,
        )
    if raw_px is None:
        return None
    cap_paise = cfg.roll_max_buy_limit_paise
    if watch.roll_trigger_paise > 1:
        cap_paise = min(cap_paise, round_to_tick(watch.roll_trigger_paise - 1, tick, mode="down"))
    if rem_budget is not None:
        if rem_budget <= 0:
            return None
        cap_paise = min(cap_paise, rem_budget)
    if pair.matched_ref_paise > 0 and cfg.max_chase_over_fill_paise > 0:
        cap_paise = min(cap_paise, pair.matched_ref_paise + cfg.max_chase_over_fill_paise)
    px = _clamp_buy_limit(raw_px, tick, cap_paise, ctx.min_option_premium_paise)
    return None if (px is None or is_leg_ratio_exceeded(pair.matched_ref_paise, px, cfg)) else px


def compute_roll_order_limit(
    pair: RollPairState,
    watch: RollLegWatch,
    contract: OptionContract,
    ref_px: int,
    ctx: RollMarketCtx,
    cfg: TargetPremiumRollConfig,
    *,
    is_rolled: bool,
) -> int | None:
    """Compute final tick-aligned BUY LIMIT enforcing matched ref, budget cap, and ladder."""
    tick = contract.tick_size_paise
    rem_budget = effective_leg2_budget_cap_paise(pair, cfg, ctx.rem_budget_paise)
    if rem_budget is not None and rem_budget <= 0:
        return None
    if watch.target_phase is RollTargetPhase.CHASE_MARKETABLE:
        return _compute_chase_limit(pair, watch, tick, ref_px, rem_budget, ctx, cfg)
    if pair.matched_ref_paise > 0:
        px = compute_match_buy_limit_paise(
            pair.matched_ref_paise,
            tick,
            cfg,
            is_rolled=is_rolled,
            min_option_premium_paise=ctx.min_option_premium_paise,
            ref_px_paise=ref_px,
            strict_budget_cap_paise=(rem_budget or 0),
        )
        return (
            None if (px is None or is_leg_ratio_exceeded(pair.matched_ref_paise, px, cfg)) else px
        )
    px = compute_passive_buy_limit_paise(
        ref_px,
        tick,
        cfg,
        is_rolled=is_rolled,
        chase_marketable=False,
        min_option_premium_paise=ctx.min_option_premium_paise,
    )
    if px is None:
        return None
    return (
        _clamp_buy_limit(px, tick, rem_budget, ctx.min_option_premium_paise)
        if rem_budget is not None
        else px
    )
