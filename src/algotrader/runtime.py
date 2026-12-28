from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import signal
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import IntEnum
from typing import Any

from algotrader.models import IntentType, OptionType, OrderIntent, OrderSlot, Tick

logger = logging.getLogger(__name__)

_IST = timezone(timedelta(hours=5, minutes=30))
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_MARKET_OPEN_SEC = 9 * 3600 + 15 * 60
_MARKET_CLOSE_SEC = 15 * 3600 + 30 * 60
_ONE_SEC_NS = 1_000_000_000


def is_market_hours_ist(ist_sec_of_day: int) -> bool:
    """Return True strictly during continuous BSE F&O market hours (09:15-15:30 IST)."""
    return _MARKET_OPEN_SEC <= ist_sec_of_day <= _MARKET_CLOSE_SEC


def now_ist_datetime() -> datetime:
    """Return current wall-clock time in IST."""
    return datetime.now(_IST)


def now_ist_sec() -> int:
    """Return current IST seconds since midnight."""
    now = now_ist_datetime()
    return now.hour * 3600 + now.minute * 60 + now.second


def now_epoch_ms() -> int:
    """Return UTC epoch milliseconds for reboot-safe elapsed timing."""
    return time.time_ns() // 1_000_000


def build_order_tag(
    trade_date_iso: str,
    leg_side: OptionType,
    slot: OrderSlot,
    attempt: int = 1,
    boot_nonce: str = "",
) -> str:
    """Build deterministic <= 15-char Angel One ordertag (leaves slice suffix room <= 19)."""
    day_part = trade_date_iso.replace("-", "")[-2:] if len(trade_date_iso) >= 2 else "00"
    leg_part = "C" if leg_side is OptionType.CE else "P"
    slot_part = "E" if slot is OrderSlot.ENTRY else ("S" if slot is OrderSlot.SL else "X")
    seq = max(1, attempt)
    nonce = "".join(ch for ch in boot_nonce if ch.isalnum())[:4]
    return f"TJ{day_part}{nonce}{leg_part}{slot_part}{seq}"[:15]


@contextlib.contextmanager
def prevent_windows_sleep() -> Generator[None, None, None]:
    """Inhibit idle system sleep on Windows during 09:00-15:30 IST (no-op elsewhere)."""
    if os.name != "nt":
        yield
        return
    applied = False
    try:
        kernel32 = getattr(ctypes, "windll", None)
        if kernel32 is not None:
            res = kernel32.kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
            applied = bool(res)
            if applied:
                logger.info("Windows idle sleep inhibited for trading session")
    except (AttributeError, OSError) as exc:
        logger.warning("Could not set Windows execution state: %s", exc)
    try:
        yield
    finally:
        if applied:
            with contextlib.suppress(AttributeError, OSError):
                ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)


def install_signal_handlers(stop_event: threading.Event) -> Callable[[], None]:
    """Install graceful stop handlers for SIGINT, SIGTERM, and Windows SIGBREAK."""
    previous: dict[int, Any] = {}

    def _handle(signum: int, _frame: object) -> None:
        del signum
        # Signal handlers must remain async-signal-safe (never call logger/IO locks).
        stop_event.set()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            previous[int(sig)] = signal.getsignal(sig)
            signal.signal(sig, _handle)
        except (OSError, ValueError, RuntimeError):
            continue

    def _restore() -> None:
        for sig_num, handler in previous.items():
            with contextlib.suppress(OSError, ValueError, RuntimeError):
                signal.signal(sig_num, handler)

    return _restore


class OrderPriority(IntEnum):
    """Strict order scheduling priority (lower value executes first)."""

    EMERGENCY_EXIT = 0
    CANCEL_PROTECT = 1
    PROTECT_SL = 2
    MODIFY_SL = 3
    ENTRY_CANCEL = 4
    ENTRY_PLACE_OR_MOD = 5


def intent_priority(intent: OrderIntent, *, is_entry_roll_cancel: bool = False) -> OrderPriority:
    """Map an OrderIntent to its OPS-scheduling priority rank."""
    it = intent.intent_type
    if it in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
        return OrderPriority.EMERGENCY_EXIT
    if it is IntentType.CANCEL_ORDER:
        return OrderPriority.ENTRY_CANCEL if is_entry_roll_cancel else OrderPriority.CANCEL_PROTECT
    if it is IntentType.PLACE_SL:
        return OrderPriority.PROTECT_SL
    if it is IntentType.MODIFY_SL:
        return OrderPriority.MODIFY_SL
    return OrderPriority.ENTRY_PLACE_OR_MOD


class RollingRateCounter:
    """Exact sliding-window event counter for live ticks/sec & OPS/sec telemetry."""

    __slots__ = ("_events", "_window_ns")

    def __init__(self, window_ns: int = _ONE_SEC_NS) -> None:
        if window_ns <= 0:
            raise ValueError("window_ns must be > 0")
        self._window_ns = window_ns
        self._events: deque[int] = deque()

    def _evict(self, now_ns: int) -> None:
        cutoff = now_ns - self._window_ns
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

    def record(self, now_ns: int, count: int = 1) -> None:
        if count <= 0:
            return
        self._evict(now_ns)
        self._events.extend([now_ns] * count)

    def count(self, now_ns: int) -> int:
        self._evict(now_ns)
        return len(self._events)

    def rate_per_sec(self, now_ns: int) -> float:
        return self.count(now_ns) * (_ONE_SEC_NS / self._window_ns)


@dataclass(frozen=True, slots=True)
class TelemetrySnapshot:
    """Point-in-time snapshot of live market-data rates, quote ages, OPS, and cooldowns."""

    ws_tps_1s: float
    ws_tps_10s: float
    rest_tps_10s: float
    spot_age_ms: float
    max_leg_quote_age_ms: float
    order_writes_1s: int
    order_reads_1s: int
    limiter_used_1s: int
    limiter_max_ops: int
    limiter_waits: int
    limiter_rejects: int
    ce_cooldown_rem_ms: int
    pe_cooldown_rem_ms: int
    pending_queue_len: int
    queue_depth: int


class LiveTelemetry:
    """Rolling 1s/10s rate counters for WS ticks, REST polls, order writes, and reads."""

    __slots__ = ("_reads_1s", "_rest_10s", "_writes_1s", "_ws_10s", "_ws_1s")

    def __init__(self) -> None:
        self._ws_1s = RollingRateCounter(_ONE_SEC_NS)
        self._ws_10s = RollingRateCounter(10 * _ONE_SEC_NS)
        self._rest_10s = RollingRateCounter(10 * _ONE_SEC_NS)
        self._writes_1s = RollingRateCounter(_ONE_SEC_NS)
        self._reads_1s = RollingRateCounter(_ONE_SEC_NS)

    def record_tick(self, *, is_rest: bool, now_ns: int) -> None:
        if is_rest:
            self._rest_10s.record(now_ns)
        else:
            self._ws_1s.record(now_ns)
            self._ws_10s.record(now_ns)

    def record_write(self, now_ns: int) -> None:
        self._writes_1s.record(now_ns)

    def record_read(self, now_ns: int) -> None:
        self._reads_1s.record(now_ns)

    def snapshot(
        self,
        now_ns: int,
        quotes: Mapping[str, Tick],
        spot_token: str,
        leg_tokens: Sequence[str],
        limiter_snap: tuple[int, int, int, int],
        cooldown_rem_ms: tuple[int, int],
        pending_len: int,
        queue_depth: int = 0,
    ) -> TelemetrySnapshot:
        spot_q = quotes.get(spot_token)
        spot_age = (
            max(0.0, (now_ns - spot_q.ts_ns) / 1_000_000.0)
            if (spot_q is not None and spot_q.ts_ns > 0)
            else -1.0
        )
        max_leg_age = -1.0
        for tok in leg_tokens:
            q = quotes.get(tok)
            if q is not None and q.ts_ns > 0:
                age = max(0.0, (now_ns - q.ts_ns) / 1_000_000.0)
                if age > max_leg_age:
                    max_leg_age = age
        used_1s, max_ops, waits, rejects = limiter_snap
        return TelemetrySnapshot(
            ws_tps_1s=self._ws_1s.rate_per_sec(now_ns),
            ws_tps_10s=self._ws_10s.rate_per_sec(now_ns),
            rest_tps_10s=self._rest_10s.rate_per_sec(now_ns),
            spot_age_ms=spot_age,
            max_leg_quote_age_ms=max_leg_age,
            order_writes_1s=self._writes_1s.count(now_ns),
            order_reads_1s=self._reads_1s.count(now_ns),
            limiter_used_1s=used_1s,
            limiter_max_ops=max_ops,
            limiter_waits=waits,
            limiter_rejects=rejects,
            ce_cooldown_rem_ms=cooldown_rem_ms[0],
            pe_cooldown_rem_ms=cooldown_rem_ms[1],
            pending_queue_len=pending_len,
            queue_depth=queue_depth,
        )


class LegCooldownGate:
    """Per-leg cooldown for non-emergency writes (never gates exits/cancels/PLACE_SL)."""

    __slots__ = ("_last_ns",)

    def __init__(self) -> None:
        self._last_ns: dict[OptionType, int] = {}

    def remaining_ns(self, side: OptionType, now_ns: int, cooldown_ns: int) -> int:
        if cooldown_ns <= 0:
            return 0
        last = self._last_ns.get(side, -1)
        if last < 0 or now_ns < last:
            return 0
        return max(0, cooldown_ns - (now_ns - last))

    def can_act(
        self,
        side: OptionType,
        priority: OrderPriority,
        now_ns: int,
        cooldown_ns: int,
    ) -> bool:
        if priority <= OrderPriority.PROTECT_SL:
            return True
        return self.remaining_ns(side, now_ns, cooldown_ns) == 0

    def mark_acted(self, side: OptionType, now_ns: int) -> None:
        self._last_ns[side] = now_ns

    def reset(self) -> None:
        self._last_ns.clear()


@dataclass(slots=True)
class SessionHealthStats:
    """Live session observability counters across the full 09:00-15:30 IST run."""

    ticks_processed: int = 0
    ticks_dropped_off_hours: int = 0
    ws_ticks: int = 0
    rest_ticks: int = 0
    spot_ticks: int = 0
    option_ticks: int = 0
    stale_ticks_dropped: int = 0
    queue_high_watermark: int = 0
    max_tick_lag_ms: float = 0.0
    peak_ops_1s: int = 0
    rate_limit_waits: int = 0
    rate_limit_rejects: int = 0
    last_heartbeat_ns: int = 0
    ws_reconnects: int = 0
    rest_fallback_polls: int = 0
    reconciles: int = 0
    pending_retries_enqueued: int = 0
    pending_retries_succeeded: int = 0
    broker_errors: int = 0
    auth_refreshes: int = 0
    ambiguous_orders: int = 0
    gap_escalations: int = 0
    alerts: list[str] = field(default_factory=list)

    def record_alert(self, msg: str) -> None:
        logger.warning("ALERT %s", msg)
        if len(self.alerts) < 100:
            self.alerts.append(msg)


@dataclass(slots=True)
class PendingIntent:
    """Queued retryable intent with priority rank, FIFO seq, and bounded exponential backoff."""

    intent: OrderIntent
    next_retry_ns: int
    attempt: int = 1
    is_emergency: bool = False
    priority: OrderPriority = OrderPriority.ENTRY_PLACE_OR_MOD
    seq: int = 0


class PendingIntentQueue:
    """Priority-ordered deduplicating retry queue protecting exits/SL from entry bursts."""

    def __init__(self, *, max_attempts: int = 20) -> None:
        self._max_attempts = max(1, max_attempts)
        self._items: dict[tuple[object, ...], PendingIntent] = {}
        self._seq = 0

    @staticmethod
    def _intent_key(intent: OrderIntent) -> tuple[object, ...]:
        if intent.intent_type is IntentType.CANCEL_ORDER:
            return (intent.leg_side, IntentType.CANCEL_ORDER, intent.order_id or "")
        if intent.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
            return (intent.leg_side, "EXIT")
        return (intent.leg_side, intent.intent_type)

    def __len__(self) -> int:
        return len(self._items)

    def enqueue(
        self,
        intent: OrderIntent,
        now_ns: int,
        *,
        attempt: int = 1,
        is_entry_roll_cancel: bool = False,
    ) -> bool:
        prio = intent_priority(intent, is_entry_roll_cancel=is_entry_roll_cancel)
        is_emergency = prio <= OrderPriority.PROTECT_SL
        if attempt > self._max_attempts and not is_emergency:
            logger.error(
                "Dropping non-emergency intent %s %s after %d attempts",
                intent.leg_side,
                intent.intent_type,
                attempt - 1,
            )
            return False
        key = self._intent_key(intent)
        existing = self._items.get(key)
        effective_attempt = max(attempt, existing.attempt) if existing is not None else attempt
        upgraded = (
            existing is not None
            and existing.intent.intent_type is IntentType.EXIT_MARKET
            and intent.intent_type is IntentType.EMERGENCY_UNWIND
        )
        stored_intent = intent
        if (
            existing is not None
            and existing.intent.intent_type is IntentType.EMERGENCY_UNWIND
            and intent.intent_type is IntentType.EXIT_MARKET
        ):
            stored_intent = existing.intent
        stored_prio = intent_priority(stored_intent, is_entry_roll_cancel=is_entry_roll_cancel)
        if existing is not None and existing.priority < stored_prio:
            stored_prio = existing.priority
        cap_sec = 2.0 if is_emergency else 15.0
        delay_sec = 0.0 if upgraded else min(cap_sec, 0.5 * (2 ** min(effective_attempt - 1, 6)))
        self._seq += 1
        self._items[key] = PendingIntent(
            intent=stored_intent,
            next_retry_ns=now_ns + round(delay_sec * _ONE_SEC_NS),
            attempt=effective_attempt,
            is_emergency=is_emergency or (existing.is_emergency if existing is not None else False),
            priority=stored_prio,
            seq=self._seq,
        )
        return True

    def pop_due(self, now_ns: int, *, emergency_only: bool = False) -> list[PendingIntent]:
        due_items = [
            item
            for item in self._items.values()
            if now_ns >= item.next_retry_ns and (not emergency_only or item.is_emergency)
        ]
        due_items.sort(key=lambda item: (item.priority, item.next_retry_ns, item.seq))
        for item in due_items:
            self._items.pop(self._intent_key(item.intent), None)
        return due_items

    def requeue_immediately(self, items: Sequence[PendingIntent]) -> None:
        """Return already-due items without penalizing attempt count or backoff timer."""
        for item in items:
            key = self._intent_key(item.intent)
            existing = self._items.get(key)
            if existing is None or item.priority < existing.priority:
                self._items[key] = item

    def drop_for_leg(self, leg_side: OptionType) -> None:
        for key in [k for k in self._items if k[0] is leg_side]:
            self._items.pop(key, None)

    def has_key(
        self,
        leg_side: OptionType,
        intent_type: IntentType,
        order_id: str | None = None,
    ) -> bool:
        if intent_type is IntentType.CANCEL_ORDER:
            if order_id is not None:
                return (leg_side, IntentType.CANCEL_ORDER, order_id) in self._items
            return any(k[0] is leg_side and k[1] is IntentType.CANCEL_ORDER for k in self._items)
        if intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
            return (leg_side, "EXIT") in self._items
        return (leg_side, intent_type) in self._items

    def clear(self) -> None:
        self._items.clear()
