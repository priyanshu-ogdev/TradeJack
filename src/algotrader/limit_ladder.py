"""BFO-14 marketable LIMIT escalation ladder (pure integer-paise pricing helpers)."""

from __future__ import annotations

from dataclasses import dataclass

from algotrader.costs import round_to_tick
from algotrader.models import ExitReason, OrderType, Side

_BPS_DENOM = 10_000

_URGENT_EXIT_REASONS: frozenset[ExitReason] = frozenset(
    {
        ExitReason.KILL_SWITCH,
        ExitReason.GAP_ESCALATION,
        ExitReason.TIME_SQUAREOFF,
        ExitReason.COMBINED_SL,
        ExitReason.MAX_HOLD_EXIT,
        ExitReason.ORPHAN_UNWIND,
        ExitReason.SL_REJECTED_EXIT,
    }
)


def _validate_buffer_steps(name: str, steps: tuple[int, ...]) -> None:
    if not isinstance(steps, tuple) or not steps:
        raise ValueError(f"{name} must be a non-empty tuple")
    prev = -1
    for step in steps:
        if isinstance(step, bool) or not isinstance(step, int) or not (0 <= step < _BPS_DENOM):
            raise ValueError(f"{name} entries must be ints in [0, {_BPS_DENOM}), got {step!r}")
        if step < prev:
            raise ValueError(f"{name} must be non-decreasing, got {steps!r}")
        prev = step


@dataclass(frozen=True, slots=True)
class LimitLadderConfig:
    """Configuration for marketable LIMIT cancel-replace escalation ladders."""

    buffer_steps_bps: tuple[int, ...] = (100, 300, 600, 1200)
    min_ticks: int = 2
    step_timeout_ns: int = 1_500_000_000
    urgent_step_timeout_ns: int = 750_000_000
    entry_buffer_steps_bps: tuple[int, ...] = (50, 150, 300)
    entry_step_timeout_ns: int = 2_000_000_000
    allow_raw_market_fallback: bool = False

    def __post_init__(self) -> None:
        _validate_buffer_steps("buffer_steps_bps", self.buffer_steps_bps)
        _validate_buffer_steps("entry_buffer_steps_bps", self.entry_buffer_steps_bps)
        if self.min_ticks < 1:
            raise ValueError(f"min_ticks must be >= 1, got {self.min_ticks}")
        if (
            self.step_timeout_ns < 0
            or self.urgent_step_timeout_ns < 0
            or self.entry_step_timeout_ns < 0
        ):
            raise ValueError("ladder step timeouts must be >= 0")


def _steps_for(cfg: LimitLadderConfig, *, is_entry: bool) -> tuple[int, ...]:
    return cfg.entry_buffer_steps_bps if is_entry else cfg.buffer_steps_bps


def _max_step_index(cfg: LimitLadderConfig, *, is_entry: bool) -> int:
    steps = _steps_for(cfg, is_entry=is_entry)
    if not is_entry and cfg.allow_raw_market_fallback:
        return len(steps)
    return len(steps) - 1


def _validate_pricing_inputs(
    ref_price_paise: int,
    buffer_bps: int,
    min_ticks: int,
    tick_size_paise: int,
    lower_circuit_paise: int,
    upper_circuit_paise: int,
) -> None:
    if ref_price_paise <= 0:
        raise ValueError(f"ref_price_paise must be > 0, got {ref_price_paise}")
    if tick_size_paise <= 0:
        raise ValueError(f"tick_size_paise must be > 0, got {tick_size_paise}")
    if min_ticks < 1:
        raise ValueError(f"min_ticks must be >= 1, got {min_ticks}")
    if not (0 <= buffer_bps < _BPS_DENOM):
        raise ValueError(f"buffer_bps must be in [0, {_BPS_DENOM}), got {buffer_bps}")
    if lower_circuit_paise < 0 or upper_circuit_paise < 0:
        raise ValueError("circuit limits must be >= 0")
    if (
        lower_circuit_paise > 0
        and upper_circuit_paise > 0
        and lower_circuit_paise > upper_circuit_paise
    ):
        raise ValueError(
            f"lower_circuit_paise ({lower_circuit_paise}) must be <= "
            f"upper_circuit_paise ({upper_circuit_paise})"
        )


def compute_marketable_limit_paise(
    side: Side,
    ref_price_paise: int,
    buffer_bps: int,
    min_ticks: int,
    tick_size_paise: int,
    *,
    lower_circuit_paise: int = 0,
    upper_circuit_paise: int = 0,
) -> int:
    """Compute a tick-aligned, circuit-clamped marketable LIMIT price in integer paise."""
    _validate_pricing_inputs(
        ref_price_paise,
        buffer_bps,
        min_ticks,
        tick_size_paise,
        lower_circuit_paise,
        upper_circuit_paise,
    )
    bps_buf = (ref_price_paise * buffer_bps) // _BPS_DENOM
    min_buf = min_ticks * tick_size_paise
    raw_buf = bps_buf if bps_buf >= min_buf else min_buf

    if side is Side.BUY:
        px = round_to_tick(ref_price_paise + raw_buf, tick_size_paise, mode="up")
        if upper_circuit_paise > 0:
            cap = round_to_tick(upper_circuit_paise, tick_size_paise, mode="down")
            px = min(px, cap)
        return px

    if side is Side.SELL:
        raw_target = max(tick_size_paise, ref_price_paise - raw_buf)
        px = round_to_tick(raw_target, tick_size_paise, mode="down")
        if lower_circuit_paise > 0:
            floor = max(
                tick_size_paise,
                round_to_tick(lower_circuit_paise, tick_size_paise, mode="up"),
            )
            px = max(px, floor)
        return px

    raise ValueError(f"Unsupported side: {side!r}")


def select_ladder_price_paise(
    side: Side,
    ref_price_paise: int,
    step_index: int,
    tick_size_paise: int,
    cfg: LimitLadderConfig,
    *,
    is_entry: bool = False,
    lower_circuit_paise: int = 0,
    upper_circuit_paise: int = 0,
) -> tuple[OrderType, int]:
    """Select the `(OrderType, limit_paise)` for a ladder step index.

    Raw `OrderType.MARKET` fallback is only returned for exits (`is_entry=False`)
    when `cfg.allow_raw_market_fallback` is True and `step_index >= len(steps)`.
    Entries always remain BFO-compliant `OrderType.LIMIT` orders.
    """
    steps = _steps_for(cfg, is_entry=is_entry)
    if not is_entry and cfg.allow_raw_market_fallback and step_index >= len(steps):
        return (OrderType.MARKET, 0)

    clamped = 0 if step_index < 0 else min(step_index, len(steps) - 1)
    px = compute_marketable_limit_paise(
        side,
        ref_price_paise,
        steps[clamped],
        cfg.min_ticks,
        tick_size_paise,
        lower_circuit_paise=lower_circuit_paise,
        upper_circuit_paise=upper_circuit_paise,
    )
    return (OrderType.LIMIT, px)


def resolve_reference_price_paise(
    side: Side,
    *,
    bid_paise: int = 0,
    ask_paise: int = 0,
    ltp_paise: int = 0,
) -> int:
    """Resolve the live quote reference price for marketable LIMIT sizing.

    Returns 0 when no valid side quote or LTP is available (never invents prices).
    """
    if bid_paise > 0 and ask_paise > 0 and bid_paise > ask_paise:
        return ltp_paise if ltp_paise > 0 else 0

    if side is Side.SELL:
        if bid_paise > 0:
            return bid_paise
        return ltp_paise if ltp_paise > 0 else 0

    if side is Side.BUY:
        if ask_paise > 0:
            return ask_paise
        return ltp_paise if ltp_paise > 0 else 0

    raise ValueError(f"Unsupported side: {side!r}")


def should_escalate_resting_limit(
    *,
    sent_ts_ns: int,
    now_ns: int,
    step_index: int,
    cfg: LimitLadderConfig,
    urgent: bool = False,
    is_entry: bool = False,
) -> bool:
    """Return True when a resting marketable LIMIT should cancel-replace to the next step."""
    if sent_ts_ns < 0 or now_ns < sent_ts_ns or step_index < 0:
        return False
    if step_index >= _max_step_index(cfg, is_entry=is_entry):
        return False

    if is_entry:
        timeout_ns = cfg.entry_step_timeout_ns
    elif urgent:
        timeout_ns = cfg.urgent_step_timeout_ns
    else:
        timeout_ns = cfg.step_timeout_ns
    return (now_ns - sent_ts_ns) >= timeout_ns


def is_urgent_exit_reason(reason: ExitReason | None) -> bool:
    """Return True if an exit reason requires the faster urgent escalation timeout."""
    return reason in _URGENT_EXIT_REASONS


def next_escalation_step(
    step_index: int,
    cfg: LimitLadderConfig,
    *,
    is_entry: bool = False,
) -> int:
    """Return the next bounded ladder step index for an unfilled order."""
    max_step = _max_step_index(cfg, is_entry=is_entry)
    candidate = step_index + 1
    if candidate < 0:
        return 0
    return candidate if candidate <= max_step else max_step
