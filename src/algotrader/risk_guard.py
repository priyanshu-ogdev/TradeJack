from __future__ import annotations

import contextlib
import ipaddress
import os
import ssl
import stat
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable
from email.message import Message
from pathlib import Path

from algotrader.config import RiskConfig


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects so HTTPS IP-echo calls cannot downgrade or hijack."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> None:
        del req, fp, headers
        raise urllib.error.HTTPError(newurl, code, f"Redirect blocked: {msg}", Message(), None)


def _make_direct_https_opener() -> urllib.request.OpenerDirector:
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=ssl_ctx),
        _NoRedirectHandler(),
    )


_ONE_SEC_NS = 1_000_000_000
_KILL_STAT_INTERVAL_NS = 10_000_000
_IP_ECHO_URLS = ("https://api.ipify.org", "https://checkip.amazonaws.com")
_IPV6_ECHO_URLS = ("https://api6.ipify.org", "https://ipv6.icanhazip.com")


class RateLimitExceeded(RuntimeError):
    """Raised when an operation exceeds the configured Orders-Per-Second ceiling."""


class TokenBucketRateLimiter:
    """Thread-safe strict 1-second sliding-window limiter enforcing OPS < 10 cap."""

    __slots__ = (
        "_clock_ns",
        "_lock",
        "_max_ops",
        "_rejected_total",
        "_timestamps",
        "_waited_total",
    )

    def __init__(
        self,
        max_ops: int = 8,
        clock_ns: Callable[[], int] | None = None,
    ) -> None:
        if not (1 <= max_ops <= 9):
            raise ValueError(f"max_ops must be in [1, 9] (< 10 OPS cap), got {max_ops}")
        self._max_ops = max_ops
        self._clock_ns = clock_ns or time.monotonic_ns
        self._timestamps: deque[int] = deque()
        self._lock = threading.Lock()
        self._waited_total = 0
        self._rejected_total = 0

    @property
    def max_ops(self) -> int:
        return self._max_ops

    def _evict_expired_locked(self, now_ns: int) -> None:
        cutoff = now_ns - _ONE_SEC_NS
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def free_slots(self, now_ns: int | None = None, *, reserve_headroom: int = 0) -> int:
        """Return currently available OPS tokens after reserving emergency headroom."""
        cap = max(0, self._max_ops - max(0, reserve_headroom))
        with self._lock:
            ts = self._clock_ns() if now_ns is None else now_ns
            self._evict_expired_locked(ts)
            return max(0, cap - len(self._timestamps))

    def snapshot(self, now_ns: int | None = None) -> tuple[int, int, int, int]:
        """Return (used_1s, max_ops, waited_total, rejected_total) for telemetry."""
        with self._lock:
            ts = self._clock_ns() if now_ns is None else now_ns
            self._evict_expired_locked(ts)
            return (len(self._timestamps), self._max_ops, self._waited_total, self._rejected_total)

    def try_acquire(self, tokens: int = 1, *, reserve_headroom: int = 0) -> bool:
        if tokens <= 0:
            raise ValueError("tokens must be >= 1")
        if reserve_headroom < 0:
            raise ValueError("reserve_headroom must be >= 0")
        cap = max(0, self._max_ops - reserve_headroom)
        if tokens > cap:
            return False
        with self._lock:
            now_ns = self._clock_ns()
            self._evict_expired_locked(now_ns)
            if len(self._timestamps) + tokens > cap:
                return False
            self._timestamps.extend([now_ns] * tokens)
            return True

    def acquire_or_raise(
        self,
        tokens: int = 1,
        max_wait_sec: float = 0.0,
        *,
        reserve_headroom: int = 0,
    ) -> None:
        deadline_ns = self._clock_ns() + round(max_wait_sec * _ONE_SEC_NS)
        waited = False
        while not self.try_acquire(tokens, reserve_headroom=reserve_headroom):
            if max_wait_sec <= 0.0 or self._clock_ns() >= deadline_ns:
                with self._lock:
                    self._rejected_total += 1
                raise RateLimitExceeded(f"Order rate limit exceeded (max_ops={self._max_ops}/sec)")
            if not waited:
                waited = True
                with self._lock:
                    self._waited_total += 1
            time.sleep(0.025)

    def acquire_with_priority(
        self,
        priority: int,
        *,
        max_wait_sec: float | None = None,
    ) -> None:
        """Reserve emergency OPS headroom so entry bursts never starve exits/cancels/SL."""
        if priority <= 2:
            headroom = 0
            default_wait = 1.1
        elif priority <= 4:
            headroom = min(1, max(0, self._max_ops - 2))
            default_wait = 0.25
        else:
            headroom = min(3, max(0, self._max_ops - 2))
            default_wait = 0.0
        eff_wait = default_wait if max_wait_sec is None else max_wait_sec
        self.acquire_or_raise(max_wait_sec=eff_wait, reserve_headroom=headroom)


_NON_PUBLIC_V4 = tuple(
    ipaddress.IPv4Network(cidr)
    for cidr in (
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "224.0.0.0/4",
        "240.0.0.0/4",
    )
)


def verify_static_ip(
    expected_ipv4: str | None,
    actual_ipv4: str,
    *,
    require_for_live: bool = True,
) -> None:
    """Ensure live SmartAPI orders originate only from the whitelisted Static IPv4."""
    if not require_for_live:
        return
    try:
        actual_addr = ipaddress.IPv4Address(actual_ipv4.strip())
    except ipaddress.AddressValueError as exc:
        raise PermissionError(f"Invalid actual IPv4 address: {actual_ipv4!r}") from exc

    if not expected_ipv4 or not expected_ipv4.strip():
        raise PermissionError("expected_static_ipv4 must be configured for live SmartAPI trading")
    try:
        expected_addr = ipaddress.IPv4Address(expected_ipv4.strip())
    except ipaddress.AddressValueError as exc:
        raise PermissionError(f"Invalid expected IPv4 address: {expected_ipv4!r}") from exc

    if actual_addr != expected_addr:
        raise PermissionError(
            f"Static IP mismatch: current egress {actual_addr} != registered {expected_addr}"
        )
    if any(actual_addr in net for net in _NON_PUBLIC_V4):
        raise PermissionError(f"Actual IPv4 address is not globally routable: {actual_addr}")


def fetch_public_ipv4(timeout_sec: float = 3.0) -> str:
    """Query direct (proxy-bypassed, no-redirect, TLSv1.2+) IPv4 echo endpoints."""
    opener = _make_direct_https_opener()
    last_err: Exception | None = None
    for url in _IP_ECHO_URLS:
        try:
            with opener.open(url, timeout=timeout_sec) as resp:
                if getattr(resp, "status", 200) != 200:
                    continue
                raw = resp.read(65)
                if len(raw) > 64:
                    continue
                ip_text = raw.decode("ascii", errors="strict").strip()
                ipaddress.IPv4Address(ip_text)
                return ip_text
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last_err = exc
    raise ConnectionError(f"Failed to reach public IPv4 echo endpoints: {last_err}")


def fetch_public_ipv6(timeout_sec: float = 3.0) -> str | None:
    """Query direct TLSv1.2+ no-redirect IPv6 echo endpoints; returns None if unavailable."""
    opener = _make_direct_https_opener()
    for url in _IPV6_ECHO_URLS:
        try:
            with opener.open(url, timeout=timeout_sec) as resp:
                if getattr(resp, "status", 200) != 200:
                    continue
                raw = resp.read(65)
                if len(raw) > 64:
                    continue
                ip_text = raw.decode("ascii", errors="strict").strip()
                return str(ipaddress.IPv6Address(ip_text))
        except (urllib.error.URLError, OSError, ValueError):
            continue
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
    if actual_addr.ipv4_mapped is not None or not actual_addr.is_global:
        raise PermissionError(f"Actual IPv6 address is not globally routable: {actual_addr}")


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
        raw_path = Path(config.kill_switch_file)
        # Preserve symlink path itself so lstat() catches symlink attacks.
        self._kill_path = raw_path if raw_path.is_absolute() else (Path.cwd() / raw_path)
        self._manual_halt = False
        self._last_stat_ns = -_KILL_STAT_INTERVAL_NS
        self._last_stat_val = False

    @staticmethod
    def _is_reparse_or_link(st: os.stat_result) -> bool:
        return stat.S_ISLNK(st.st_mode) or bool(
            getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        )

    def _assert_safe_kill_path(self) -> None:
        if ".." in self._kill_path.parts:
            raise PermissionError(
                f"Refusing path traversal in KILL_SWITCH target: {self._kill_path}"
            )
        # Check every ancestor directory and target for symlinks/Windows junctions.
        current = Path(self._kill_path.anchor) if self._kill_path.anchor else Path(".")
        for part in self._kill_path.parts[1:]:
            current = current / part
            try:
                st = os.lstat(current)
            except FileNotFoundError:
                break
            if self._is_reparse_or_link(st):
                raise PermissionError(f"Refusing to traverse symlink/reparse path: {current}")
            if current == self._kill_path and not stat.S_ISREG(st.st_mode):
                raise PermissionError(f"Refusing non-regular KILL_SWITCH target: {current}")

    def trigger_kill_switch(self) -> None:
        self._manual_halt = True
        self._last_stat_val = True
        self._assert_safe_kill_path()
        self._kill_path.parent.mkdir(parents=True, exist_ok=True)
        self._assert_safe_kill_path()
        fd, tmp_name = tempfile.mkstemp(
            dir=self._kill_path.parent,
            prefix=f".{self._kill_path.name}.{os.getpid()}.{threading.get_ident()}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write("STOP\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._assert_safe_kill_path()
            for attempt in range(5):
                try:
                    os.replace(tmp_path, self._kill_path)
                    break
                except PermissionError:
                    if attempt >= 4:
                        raise
                    time.sleep(0.02 * (2**attempt))
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise

    def _stat_kill_switch_fail_closed(self) -> bool:
        try:
            os.lstat(self._kill_path)
            return True
        except FileNotFoundError:
            return False
        except OSError:
            # Fail closed if filesystem state cannot be verified cleanly.
            return True

    def is_kill_switch_active(self, *, force: bool = False) -> bool:
        if self._manual_halt or self._last_stat_val:
            return True
        ts = self._clock_ns()
        if force or (ts - self._last_stat_ns >= _KILL_STAT_INTERVAL_NS):
            self._last_stat_ns = ts
            self._last_stat_val = self._stat_kill_switch_fail_closed()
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
        if trades_today < 0 or combined_premium_paise <= 0:
            return False
        if self.is_kill_switch_active():
            return False
        if self.is_daily_loss_breached(net_realized_pnl_paise):
            return False
        if trades_today >= self._config.max_trades_per_day:
            return False
        return combined_premium_paise <= self._config.max_combined_premium_paise
