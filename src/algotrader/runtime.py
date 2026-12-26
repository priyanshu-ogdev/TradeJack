from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import signal
import threading
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from algotrader.models import IntentType, OptionType, OrderIntent, OrderSlot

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


@dataclass(slots=True)
class SessionHealthStats:
    """Live session observability counters across the full 09:00-15:30 IST run."""

    ticks_processed: int = 0
    ticks_dropped_off_hours: int = 0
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
    """Queued retryable intent with bounded exponential backoff."""

    intent: OrderIntent
    next_retry_ns: int
    attempt: int = 1
    is_emergency: bool = False


class PendingIntentQueue:
    """Deduplicating retry queue ensuring transient outages never drop or stack orders."""

    def __init__(self, *, max_attempts: int = 20) -> None:
        self._max_attempts = max(1, max_attempts)
        self._items: dict[tuple[object, ...], PendingIntent] = {}

    @staticmethod
    def _intent_key(intent: OrderIntent) -> tuple[object, ...]:
        if intent.intent_type is IntentType.CANCEL_ORDER:
            return (intent.leg_side, IntentType.CANCEL_ORDER, intent.order_id or "")
        if intent.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
            return (intent.leg_side, "EXIT")
        return (intent.leg_side, intent.intent_type)

    def __len__(self) -> int:
        return len(self._items)

    def enqueue(self, intent: OrderIntent, now_ns: int, *, attempt: int = 1) -> bool:
        is_emergency = intent.intent_type in (
            IntentType.CANCEL_ORDER,
            IntentType.EXIT_MARKET,
            IntentType.EMERGENCY_UNWIND,
            IntentType.PLACE_SL,
        )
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
        # Preserve the more urgent intent when coalescing EXIT_MARKET and EMERGENCY_UNWIND.
        stored_intent = intent
        if (
            existing is not None
            and existing.intent.intent_type is IntentType.EMERGENCY_UNWIND
            and intent.intent_type is IntentType.EXIT_MARKET
        ):
            stored_intent = existing.intent
        cap_sec = 2.0 if is_emergency else 15.0
        delay_sec = min(cap_sec, 0.5 * (2 ** min(effective_attempt - 1, 6)))
        self._items[key] = PendingIntent(
            intent=stored_intent,
            next_retry_ns=now_ns + round(delay_sec * _ONE_SEC_NS),
            attempt=effective_attempt,
            is_emergency=is_emergency,
        )
        return True

    def pop_due(self, now_ns: int) -> list[PendingIntent]:
        due_keys = [k for k, item in self._items.items() if now_ns >= item.next_retry_ns]
        return [self._items.pop(k) for k in due_keys]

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
