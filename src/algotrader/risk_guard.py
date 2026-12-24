from __future__ import annotations

import ipaddress
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from algotrader.config import RiskConfig

_ONE_SEC_NS = 1_000_000_000
_KILL_STAT_INTERVAL_NS = 10_000_000
_IP_ECHO_URLS = ("https://api.ipify.org", "https://checkip.amazonaws.com")


class RateLimitExceeded(RuntimeError):
    """Raised when an operation exceeds the configured Orders-Per-Second ceiling."""


class TokenBucketRateLimiter:
    """Thread-safe nanosecond token bucket enforcing OPS < 10 exchange cap."""

    __slots__ = ("_capacity_ns", "_clock_ns", "_last_ns", "_lock", "_max_ops", "_tokens_ns")

    def __init__(
        self,
        max_ops: int = 8,
        clock_ns: Callable[[], int] | None = None,
    ) -> None:
        if not (1 <= max_ops <= 9):
            raise ValueError(f"max_ops must be in [1, 9] (< 10 OPS cap), got {max_ops}")
        self._max_ops = max_ops
        self._capacity_ns = max_ops * _ONE_SEC_NS
        self._tokens_ns = self._capacity_ns
        self._clock_ns = clock_ns or time.monotonic_ns
        self._last_ns = self._clock_ns()
        self._lock = threading.Lock()

    def _refill_locked(self) -> None:
        now_ns = self._clock_ns()
        elapsed_ns = now_ns - self._last_ns
        if elapsed_ns > 0:
            new_tokens = self._tokens_ns + (elapsed_ns * self._max_ops)
            self._tokens_ns = min(self._capacity_ns, new_tokens)
            self._last_ns = now_ns

    def try_acquire(self, tokens: int = 1) -> bool:
        if tokens <= 0:
            raise ValueError("tokens must be >= 1")
        cost_ns = tokens * _ONE_SEC_NS
        with self._lock:
            self._refill_locked()
            if self._tokens_ns < cost_ns:
                return False
            self._tokens_ns -= cost_ns
            return True

    def acquire_or_raise(self, tokens: int = 1, max_wait_sec: float = 0.0) -> None:
        deadline = time.monotonic() + max_wait_sec
        while not self.try_acquire(tokens):
            if max_wait_sec <= 0.0 or time.monotonic() >= deadline:
                raise RateLimitExceeded(
                    f"Order rate limit exceeded (max_ops={self._max_ops}/sec)"
                )
            time.sleep(0.025)


def verify_static_ip(
    expected_ipv4: str | None,
    actual_ipv4: str,
    *,
    require_for_live: bool = True,
) -> None:
    """Ensure live SmartAPI orders originate only from the whitelisted Static IPv4."""
    try:
        actual_addr = ipaddress.IPv4Address(actual_ipv4.strip())
    except ipaddress.AddressValueError as exc:
        raise PermissionError(f"Invalid actual IPv4 address: {actual_ipv4!r}") from exc

    if not require_for_live:
        return
    if not expected_ipv4 or not expected_ipv4.strip():
        raise PermissionError(
            "expected_static_ipv4 must be configured for live SmartAPI trading"
        )
    try:
        expected_addr = ipaddress.IPv4Address(expected_ipv4.strip())
    except ipaddress.AddressValueError as exc:
        raise PermissionError(f"Invalid expected IPv4 address: {expected_ipv4!r}") from exc

    if actual_addr != expected_addr:
        raise PermissionError(
            f"Static IP mismatch: current egress {actual_addr} != registered {expected_addr}"
        )


def fetch_public_ipv4(timeout_sec: float = 3.0) -> str:
    """Query direct (proxy-bypassed) IPv4 echo endpoints with bounded read."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_err: Exception | None = None
    for url in _IP_ECHO_URLS:
        try:
            with opener.open(url, timeout=timeout_sec) as resp:
                if getattr(resp, "status", 200) != 200:
                    continue
                ip_text = resp.read(64).decode("ascii", errors="strict").strip()
                ipaddress.IPv4Address(ip_text)
                return ip_text
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last_err = exc
    raise PermissionError(f"Failed to verify public IPv4 address: {last_err}")


def fetch_public_ipv6(timeout_sec: float = 3.0) -> str | None:
    """Query direct IPv6 echo endpoint; returns None if IPv6 egress is unavailable."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open("https://api6.ipify.org", timeout=timeout_sec) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            ip_text = resp.read(64).decode("ascii", errors="strict").strip()
            return str(ipaddress.IPv6Address(ip_text))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def verify_static_ipv6(
    expected_ipv6: str | None,
    actual_ipv6: str | None,
    *,
    require_for_live: bool = True,
) -> None:
    """Ensure live IPv6 SmartAPI v2 orders originate from the whitelisted IPv6 address."""
    if not require_for_live:
        return
    if not expected_ipv6 or not expected_ipv6.strip():
        raise PermissionError("expected_static_ipv6 must be configured for IPv6 live trading")
    if not actual_ipv6 or not actual_ipv6.strip():
        raise PermissionError("No public IPv6 egress detected for IPv6 live trading")
    try:
        expected_addr = ipaddress.IPv6Address(expected_ipv6.strip())
        actual_addr = ipaddress.IPv6Address(actual_ipv6.strip())
    except ipaddress.AddressValueError as exc:
        raise PermissionError(f"Invalid IPv6 address: {exc}") from exc
    if actual_addr != expected_addr:
        raise PermissionError(
            f"Static IPv6 mismatch: current egress {actual_addr} != registered {expected_addr}"
        )


class DailyRiskGuard:
    """Pre-trade risk checks, daily loss circuit breaker, and instant kill switch."""

    __slots__ = (
        "_clock_ns",
        "_config",
        "_kill_path",
        "_last_stat_ns",
        "_last_stat_val",
        "_manual_halt",
    )

    def __init__(
        self,
        config: RiskConfig,
        clock_ns: Callable[[], int] | None = None,
    ) -> None:
        self._config = config
        self._clock_ns = clock_ns or time.monotonic_ns
        self._kill_path = Path(config.kill_switch_file).resolve()
        self._manual_halt = False
        self._last_stat_ns = -_KILL_STAT_INTERVAL_NS
        self._last_stat_val = False

    def trigger_kill_switch(self) -> None:
        self._manual_halt = True
        self._last_stat_val = True
        self._kill_path.parent.mkdir(parents=True, exist_ok=True)
        self._kill_path.write_text("STOP\n", encoding="utf-8")

    def is_kill_switch_active(self, *, force: bool = False) -> bool:
        if self._manual_halt or self._last_stat_val:
            return True
        ts = self._clock_ns()
        if force or (ts - self._last_stat_ns >= _KILL_STAT_INTERVAL_NS):
            self._last_stat_ns = ts
            self._last_stat_val = os.path.exists(self._kill_path)
        return self._last_stat_val

    def is_daily_loss_breached(
        self,
        net_realized_pnl_paise: int,
        unrealized_pnl_paise: int = 0,
    ) -> bool:
        return (net_realized_pnl_paise + unrealized_pnl_paise) <= -self._config.max_daily_loss_paise

    def can_open_trade(
        self,
        net_realized_pnl_paise: int,
        trades_today: int,
        combined_premium_paise: int,
    ) -> bool:
        if self.is_kill_switch_active():
            return False
        if self.is_daily_loss_breached(net_realized_pnl_paise):
            return False
        if trades_today >= self._config.max_trades_per_day:
            return False
        return combined_premium_paise <= self._config.max_combined_premium_paise
