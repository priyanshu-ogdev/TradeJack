from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

from algotrader.costs import round_to_tick
from algotrader.models import LegPosition, LegStatus, OptionContract, OptionType, Tick
from algotrader.scrip_master import SensexScripMaster


@dataclass(frozen=True, slots=True)
class TargetPremiumRollConfig:
    """Parameters for paired target-premium BUY LIMIT entry with spike-roll & orphan guard.

    Defaults use Policy C (simultaneous capped marketable ``BUY LIMIT`` at ``entry_limit_cap_paise``
    with explicit ``roll_trigger_paise`` > cap and ``pair_fill_timeout_sec=120`` orphan protection)
    to avoid passive-bid adverse selection. Optional ``step_down`` and ``pct_discount`` modes
    support passive price improvement with optional ``chase_after_sec`` escalation before timeout.
    """

    target_premium_paise: int = 4_000  # Rs 40.00
    target_min_paise: int = 3_500  # Rs 35.00
    entry_limit_cap_paise: int = 5_000  # Rs 50.00
    roll_trigger_paise: int = 6_000  # Rs 60.00
    roll_max_buy_limit_paise: int = 5_800  # Rs 58.00 (strictly < roll_trigger_paise)
    roll_buffer_bps: int = 200  # +2.0% above live ask when chasing next strike on roll/chase
    max_rolls_per_leg: int = 3
    max_distance_skew_paise: int = 30_000  # 300 index pts max CE/PE distance skew
    limit_mode: Literal["capped", "step_down", "pct_discount"] = "capped"
    passive_step_paise: int = 500  # Rs 5 step-down (e.g. 41/43->40, 38->35)
    passive_discount_bps: int = 1_000  # -10% when limit_mode="pct_discount"
    roll_trigger_mode: Literal["abs", "pct", "either"] = "abs"
    roll_spike_pct_bps: int = 2_000  # +20% anchored to max(entry_limit_cap, initial_ref)
    max_match_skew_paise: int = 500  # Rs 5 sibling mismatch threshold while watching
    pair_fill_timeout_sec: int = 120  # Hard orphan timer from first fill
    chase_after_sec: int = 0  # 0 disables passive->marketable chase phase
    cancel_confirm_timeout_sec: int = 5
    modify_cooldown_ns: int = 500_000_000  # Protects <10 OPS cap & avoids ping-pong

    def __post_init__(self) -> None:
        if self.target_min_paise <= 0 or self.target_premium_paise < self.target_min_paise:
            raise ValueError("Require 0 < target_min_paise <= target_premium_paise")
        if self.entry_limit_cap_paise < self.target_premium_paise:
            raise ValueError("Require entry_limit_cap_paise >= target_premium_paise")
        if self.roll_trigger_paise <= self.entry_limit_cap_paise:
            raise ValueError("Require roll_trigger_paise > entry_limit_cap_paise")
        if not (
            self.entry_limit_cap_paise <= self.roll_max_buy_limit_paise < self.roll_trigger_paise
        ):
            raise ValueError(
                "Require entry_limit_cap_paise <= roll_max_buy_limit_paise < roll_trigger_paise"
            )
        if not (0 <= self.roll_buffer_bps < 10_000):
            raise ValueError("roll_buffer_bps must be in [0, 10000)")
        if self.max_rolls_per_leg < 0 or self.max_distance_skew_paise < 0:
            raise ValueError("max_rolls_per_leg and max_distance_skew_paise must be >= 0")
        self._validate_extended_fields()

    def _validate_extended_fields(self) -> None:
        if self.limit_mode not in ("capped", "step_down", "pct_discount"):
            raise ValueError(f"Invalid limit_mode: {self.limit_mode!r}")
        if self.passive_step_paise < 0 or (
            self.limit_mode == "step_down" and self.passive_step_paise == 0
        ):
            raise ValueError("passive_step_paise must be > 0 for step_down mode (>= 0 otherwise)")
        if not (0 <= self.passive_discount_bps < 10_000):
            raise ValueError("passive_discount_bps must be in [0, 10000)")
        if self.roll_trigger_mode not in ("abs", "pct", "either"):
            raise ValueError(f"Invalid roll_trigger_mode: {self.roll_trigger_mode!r}")
        if not (0 <= self.roll_spike_pct_bps < 50_000) or (
            self.roll_trigger_mode != "abs" and self.roll_spike_pct_bps == 0
        ):
            raise ValueError("Invalid roll_spike_pct_bps for roll_trigger_mode")
        if (
            self.max_match_skew_paise < 0
            or self.pair_fill_timeout_sec < 0
            or self.cancel_confirm_timeout_sec < 1
            or self.modify_cooldown_ns < 0
        ):
            raise ValueError("Roll timeout, skew, and cooldown bounds must be valid/non-negative")
        if self.chase_after_sec < 0:
            raise ValueError("chase_after_sec must be >= 0")
        if (
            self.chase_after_sec > 0
            and self.pair_fill_timeout_sec > 0
            and self.chase_after_sec >= self.pair_fill_timeout_sec
        ):
            raise ValueError("chase_after_sec must be < pair_fill_timeout_sec when both > 0")


def compute_roll_trigger_paise(initial_ref_paise: int, cfg: TargetPremiumRollConfig) -> int:
    """Return effective spike trigger strictly above entry_limit_cap_paise & initial_ref."""
    anchor = max(cfg.entry_limit_cap_paise, max(0, initial_ref_paise))
    if cfg.roll_trigger_mode == "abs":
        return cfg.roll_trigger_paise
    pct_trig = (anchor * (10_000 + cfg.roll_spike_pct_bps)) // 10_000
    if cfg.roll_trigger_mode == "pct":
        return max(cfg.entry_limit_cap_paise + 1, pct_trig)
    return max(cfg.entry_limit_cap_paise + 1, min(cfg.roll_trigger_paise, pct_trig))


def compute_capped_buy_limit_paise(
    ref_px_paise: int,
    tick_size_paise: int,
    cfg: TargetPremiumRollConfig,
    *,
    is_rolled: bool = False,
) -> int:
    """Compute a tick-aligned capped BUY LIMIT price for initial or rolled target-premium entry."""
    if ref_px_paise <= 0 or tick_size_paise <= 0:
        raise ValueError("ref_px_paise and tick_size_paise must be positive")
    cap_down = round_to_tick(cfg.entry_limit_cap_paise, tick_size_paise, mode="down")
    if not is_rolled:
        return max(tick_size_paise, cap_down)
    roll_cap = round_to_tick(cfg.roll_max_buy_limit_paise, tick_size_paise, mode="down")
    if ref_px_paise <= cfg.entry_limit_cap_paise:
        return max(tick_size_paise, cap_down)
    raw_slip = (ref_px_paise * cfg.roll_buffer_bps) // 10_000
    buffered = round_to_tick(
        ref_px_paise + max(raw_slip, tick_size_paise if cfg.roll_buffer_bps > 0 else 0),
        tick_size_paise,
        mode="up",
    )
    return max(tick_size_paise, min(buffered, roll_cap))


def compute_passive_buy_limit_paise(
    ref_px_paise: int,
    tick_size_paise: int,
    cfg: TargetPremiumRollConfig,
    *,
    is_rolled: bool = False,
    chase_marketable: bool = False,
    min_option_premium_paise: int = 500,
) -> int | None:
    """Compute tick-aligned BUY LIMIT under capped/step_down/pct_discount or chase mode.

    Returns ``None`` when the resulting limit falls below ``min_option_premium_paise``.
    """
    if ref_px_paise <= 0 or tick_size_paise <= 0:
        raise ValueError("ref_px_paise and tick_size_paise must be positive")
    if chase_marketable or cfg.limit_mode == "capped":
        px = compute_capped_buy_limit_paise(
            ref_px_paise, tick_size_paise, cfg, is_rolled=(is_rolled or chase_marketable)
        )
        return px if px >= min_option_premium_paise else None

    cap_paise = cfg.roll_max_buy_limit_paise if is_rolled else cfg.entry_limit_cap_paise
    cap_down = round_to_tick(cap_paise, tick_size_paise, mode="down")
    if cfg.limit_mode == "step_down":
        step = cfg.passive_step_paise
        # Snap strictly below exact multiples? e.g. 41/43->40, 38->35, 40->40.
        raw = (ref_px_paise // step) * step
    else:
        raw = (ref_px_paise * (10_000 - cfg.passive_discount_bps)) // 10_000
    if raw < tick_size_paise:
        return None
    px = min(cap_down, round_to_tick(raw, tick_size_paise, mode="down"))
    return px if px >= min_option_premium_paise else None


def compute_match_buy_limit_paise(
    filled_ref_paise: int,
    tick_size_paise: int,
    cfg: TargetPremiumRollConfig,
    *,
    is_rolled: bool = False,
    min_option_premium_paise: int = 500,
) -> int | None:
    """Match an already-filled sibling price (keeps cap in capped mode; no double-discount)."""
    if filled_ref_paise <= 0 or tick_size_paise <= 0:
        raise ValueError("filled_ref_paise and tick_size_paise must be positive")
    if cfg.limit_mode == "capped":
        px = compute_capped_buy_limit_paise(
            filled_ref_paise, tick_size_paise, cfg, is_rolled=is_rolled
        )
        return px if px >= min_option_premium_paise else None
    cap_paise = cfg.roll_max_buy_limit_paise if is_rolled else cfg.entry_limit_cap_paise
    cap_down = round_to_tick(cap_paise, tick_size_paise, mode="down")
    px = min(cap_down, round_to_tick(filled_ref_paise, tick_size_paise, mode="down"))
    return px if px >= min_option_premium_paise else None


def is_confirmed_spike_tick(
    tick: Tick,
    trigger_paise: int,
    *,
    max_spread_bps: int = 1000,
) -> bool:
    """Return True on a real non-REST spike >= trigger_paise (filters wide spoofed ask ticks)."""
    if tick.is_rest_fallback or trigger_paise <= 0:
        return False
    if tick.ltp_paise >= trigger_paise:
        return True
    if tick.bid_paise > 0 and tick.ask_paise >= trigger_paise and tick.ask_paise >= tick.bid_paise:
        if max_spread_bps <= 0:
            return True
        return (tick.ask_paise - tick.bid_paise) * 20_000 <= max_spread_bps * (
            tick.bid_paise + tick.ask_paise
        )
    return False


def should_roll_entry_order(
    leg: LegPosition | None,
    tick: Tick,
    cfg: TargetPremiumRollConfig,
    *,
    roll_attempts: int,
    ist_sec: int,
    entry_end_sec: int,
    roll_pending: bool,
    trigger_paise: int | None = None,
    max_spread_bps: int = 1000,
) -> bool:
    """Return True iff an unfilled ENTRY_PENDING leg spiked to trigger and may roll."""
    if leg is None or leg.status is not LegStatus.ENTRY_PENDING:
        return False
    if (
        leg.entry_order_id is None
        or leg.entry_filled_qty > 0
        or leg.pending_cancel_order_id is not None
        or roll_pending
        or leg.exit_reason is not None
    ):
        return False
    if roll_attempts >= cfg.max_rolls_per_leg or ist_sec > entry_end_sec:
        return False
    if tick.token != leg.contract.token:
        return False
    eff_trig = trigger_paise if trigger_paise is not None else cfg.roll_trigger_paise
    return is_confirmed_spike_tick(tick, eff_trig, max_spread_bps=max_spread_bps)


def _is_fresh_quote(tick: Tick, now_ns: int, max_age_ns: int) -> bool:
    if max_age_ns <= 0 or now_ns <= 0:
        return True
    return tick.ts_ns > 0 and now_ns >= tick.ts_ns and (now_ns - tick.ts_ns) <= max_age_ns


def _eligible_roll_ref_px(
    q: Tick,
    now_ns: int,
    max_age_ns: int,
    min_option_premium_paise: int,
    max_spread_bps: int,
    roll_trigger_paise: int,
    *,
    require_bid_ask_quotes: bool = False,
) -> int:
    if q.is_rest_fallback or not _is_fresh_quote(q, now_ns, max_age_ns):
        return 0
    if q.ltp_paise < min_option_premium_paise:
        return 0
    if require_bid_ask_quotes and (q.bid_paise <= 0 or q.ask_paise < q.bid_paise):
        return 0
    ref_px = q.ask_paise if q.ask_paise > 0 else q.ltp_paise
    if ref_px <= 0 or ref_px < min_option_premium_paise or ref_px >= roll_trigger_paise:
        return 0
    if q.bid_paise > 0 and q.ask_paise > 0:
        if q.ask_paise < q.bid_paise:
            return 0
        if max_spread_bps > 0 and (q.ask_paise - q.bid_paise) * 20_000 > max_spread_bps * (
            q.bid_paise + q.ask_paise
        ):
            return 0
    return ref_px


def select_next_roll_contract(
    master: SensexScripMaster,
    expiry: date,
    current_contract: OptionContract,
    spot_paise: int,
    quotes_by_token: Mapping[str, Tick],
    *,
    now_ns: int,
    max_age_ns: int,
    min_option_premium_paise: int,
    max_spread_bps: int,
    cfg: TargetPremiumRollConfig,
    require_bid_ask_quotes: bool = False,
    roll_trigger_paise: int | None = None,
) -> tuple[OptionContract, Tick] | None:
    """Pick the next further-OTM strike below trigger (prefers <= entry_limit_cap)."""
    if expiry not in master._contracts_by_expiry or spot_paise <= 0:
        return None
    eff_trig = roll_trigger_paise if roll_trigger_paise is not None else cfg.roll_trigger_paise
    chain = master._contracts_by_expiry[expiry]
    opt_type = current_contract.option_type
    if opt_type is OptionType.CE:
        strikes = [
            k
            for k in master._ce_strikes_by_expiry.get(expiry, [])
            if k > current_contract.strike_paise and k > spot_paise
        ]
    else:
        strikes = [
            k
            for k in reversed(master._pe_strikes_by_expiry.get(expiry, []))
            if k < current_contract.strike_paise and k < spot_paise
        ]

    fallback: tuple[OptionContract, Tick] | None = None
    for strike in strikes:
        contract = chain.get((strike, opt_type))
        q = quotes_by_token.get(contract.token) if contract is not None else None
        if contract is None or q is None:
            continue
        ref_px = _eligible_roll_ref_px(
            q,
            now_ns,
            max_age_ns,
            min_option_premium_paise,
            max_spread_bps,
            eff_trig,
            require_bid_ask_quotes=require_bid_ask_quotes,
        )
        if ref_px <= 0:
            continue
        if ref_px <= cfg.entry_limit_cap_paise:
            return contract, q
        if fallback is None and ref_px <= cfg.roll_max_buy_limit_paise:
            fallback = (contract, q)
    return fallback


def select_closest_match_contract(
    master: SensexScripMaster,
    expiry: date,
    side: OptionType,
    target_premium_paise: int,
    anchor_strike_paise: int,
    spot_paise: int,
    quotes_by_token: Mapping[str, Tick],
    *,
    now_ns: int,
    max_age_ns: int,
    min_option_premium_paise: int,
    max_spread_bps: int,
    cfg: TargetPremiumRollConfig,
    require_bid_ask_quotes: bool = False,
    roll_trigger_paise: int | None = None,
) -> tuple[OptionContract, Tick] | None:
    """Pick closest fresh OTM contract on ``side`` matching Leg 1's actual fill price."""
    if expiry not in master._contracts_by_expiry or spot_paise <= 0 or target_premium_paise <= 0:
        return None
    eff_trig = roll_trigger_paise if roll_trigger_paise is not None else cfg.roll_trigger_paise
    chain = master._contracts_by_expiry[expiry]
    strikes = (
        master._ce_strikes_by_expiry.get(expiry, [])
        if side is OptionType.CE
        else master._pe_strikes_by_expiry.get(expiry, [])
    )
    anchor_dist = abs(anchor_strike_paise - spot_paise)
    best: tuple[tuple[int, int, int], OptionContract, Tick] | None = None
    for strike in strikes:
        if side is OptionType.CE and strike <= spot_paise:
            continue
        if side is OptionType.PE and strike >= spot_paise:
            continue
        dist_skew = abs(abs(strike - spot_paise) - anchor_dist)
        if cfg.max_distance_skew_paise > 0 and dist_skew > cfg.max_distance_skew_paise:
            continue
        contract = chain.get((strike, side))
        q = quotes_by_token.get(contract.token) if contract is not None else None
        if contract is None or q is None:
            continue
        ref_px = _eligible_roll_ref_px(
            q,
            now_ns,
            max_age_ns,
            min_option_premium_paise,
            max_spread_bps,
            eff_trig,
            require_bid_ask_quotes=require_bid_ask_quotes,
        )
        if ref_px <= 0:
            continue
        cap_penalty = 0 if ref_px <= cfg.entry_limit_cap_paise else 1
        score = (cap_penalty, abs(ref_px - target_premium_paise), dist_skew)
        if best is None or score < best[0]:
            best = (score, contract, q)
    return (best[1], best[2]) if best is not None else None
