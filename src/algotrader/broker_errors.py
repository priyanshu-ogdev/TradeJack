from __future__ import annotations

import json
import re
import ssl
import urllib.error
from collections.abc import Mapping

_AUTH_CODES = frozenset({"AG8001", "AG8002", "AB1010", "AG8003"})
_RATE_CODES = frozenset({"AB1004", "AB1003"})
_AUTH_KEYWORDS = (
    "invalid token",
    "token expired",
    "session expired",
    "unauthorized",
    "jwt",
    "login required",
)
_RATE_KEYWORDS = ("exceeding access rate", "rate limit", "too many requests")
_HTTP_429_PATTERN = re.compile(r"\b(?:http(?:/\d(?:\.\d)?)?\s+|status(?:_code)?[:=\s]+)429\b")
_HTTP_TRANSIENT_PATTERN = re.compile(
    r"\b(?:http(?:/\d(?:\.\d)?)?\s+|status(?:_code)?[:=\s]+)(?:408|500|502|503|504|520|522|524)\b"
)
_AMBIGUOUS_WRITE_CODES = frozenset({"AB1000", "AB2001"})
_ERR_AUTH_SCHEME_RE = re.compile(r"(?i)((?:Bearer|Basic)\s+)([^'\",;&\r\n}\s]+)")
_ERR_BARE_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{6,}\b")
_ERR_SECRET_KV_RE = re.compile(
    r"(?i)(X-PrivateKey|x-api-key|x-feed-token|x-client-code|X-ClientPublicIP|"
    r"X-ClientLocalIP|X-MACAddress|api_?key|client_?code|"
    r"totp_?secret|Authorization|password|passphrase|signature|secret|"
    r"access_?token|auth_?token|id_?token|session_?token|jwtToken|refresh_?Token|"
    r"feedToken|set-cookie|cookie|totp|pin|token)"
    r"((?:\\?['\"])?\s*[:=]\s*)"
    r"(?:\\?'[^']*\\?'|\\?\"[^\"]*\\?\"|[^'\",;&\r\n}\s]+)"
)


def redact_secret_text(text: str) -> str:
    """Scrub SmartAPI secrets, headers, bare JWTs, client IPs/MACs, and escaped JSON values."""
    scrubbed = _ERR_AUTH_SCHEME_RE.sub(r"\1[REDACTED]", text)
    scrubbed = _ERR_SECRET_KV_RE.sub(r"\1\2[REDACTED]", scrubbed)
    return _ERR_BARE_JWT_RE.sub("[REDACTED_JWT]", scrubbed)


def _redact_err_text(text: str) -> str:
    return redact_secret_text(text)


_TRANSIENT_KEYWORDS = (
    "timed out",
    "timeout",
    "temporarily unavailable",
    "connection reset",
    "connection aborted",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "internal error",
    "something went wrong",
    "network is unreachable",
    "name or service not known",
    "getaddrinfo failed",
)


def _is_transient_msg(lower: str) -> bool:
    return any(k in lower for k in _TRANSIENT_KEYWORDS) or bool(
        _HTTP_TRANSIENT_PATTERN.search(lower)
    )


def _is_rate_limit_msg(lower: str) -> bool:
    return any(k in lower for k in _RATE_KEYWORDS) or bool(_HTTP_429_PATTERN.search(lower))


class BrokerError(RuntimeError):
    """Base error for normalized SmartAPI / network failures."""


class BrokerTransientError(BrokerError):
    """Retryable transport, DNS, TLS, 5xx, or JSON decode failure."""


class BrokerRateLimitError(BrokerError):
    """Retryable rate-limit / OPS ceiling failure."""


class BrokerAuthError(BrokerError):
    """Expired, invalid, or revoked JWT/feed session requiring re-login."""


class BrokerAmbiguousOrderError(BrokerError):
    """Write call failed ambiguously after dispatch; reconcile before any retry."""


class BrokerRejectedError(BrokerError):
    """Terminal broker rejection (RMS margin, trigger vs LTP, freeze qty, etc.)."""


class BrokerStaticIpError(BrokerError, PermissionError):
    """Egress IP failed static IPv4/IPv6 verification."""


def classify_smartapi_response(
    resp: object,
    context: str,
    *,
    is_write: bool = False,
) -> BrokerError:
    """Classify a non-success SmartAPI mapping payload into a typed BrokerError."""
    if not isinstance(resp, Mapping):
        if is_write:
            return BrokerAmbiguousOrderError(
                f"{context}: ambiguous invalid non-mapping write response"
            )
        return BrokerTransientError(f"{context}: invalid non-mapping response")
    code = _redact_err_text(
        str(resp.get("errorcode") or resp.get("errorCode") or "").strip().upper()
    )
    msg = _redact_err_text(str(resp.get("message") or resp.get("text") or "unknown").strip())
    lower = msg.lower()
    if code in _AUTH_CODES or any(k in lower for k in _AUTH_KEYWORDS):
        return BrokerAuthError(f"{context} auth error ({code or 'AUTH'}): {msg}")
    if code in _RATE_CODES or _is_rate_limit_msg(lower):
        return BrokerRateLimitError(f"{context} rate limited ({code or 'RATE'}): {msg}")
    if code in _AMBIGUOUS_WRITE_CODES or _is_transient_msg(lower):
        if is_write:
            return BrokerAmbiguousOrderError(
                f"{context} ambiguous transient write error ({code or 'NET'}): {msg}"
            )
        return BrokerTransientError(f"{context} transient error ({code or 'NET'}): {msg}")
    return BrokerRejectedError(f"{context} rejected ({code or 'REJECT'}): {msg}")


def classify_broker_exception(
    exc: Exception,
    context: str,
    *,
    is_write: bool = False,
) -> BrokerError:
    """Normalize arbitrary SDK, requests, urllib, TLS, or limiter exceptions."""
    if isinstance(exc, BrokerError):
        return exc
    msg = _redact_err_text(str(exc))
    lower = msg.lower()
    # For write calls, transport/parse/unstructured errors are ambiguous: never blind-retry!
    if is_write:
        return BrokerAmbiguousOrderError(
            f"{context} ambiguous after write error ({type(exc).__name__}): {msg}"
        )
    if isinstance(exc, PermissionError):
        return BrokerStaticIpError(f"{context}: {msg}")
    if _is_rate_limit_msg(lower):
        return BrokerRateLimitError(f"{context}: {msg}")
    if any(k in lower for k in _AUTH_KEYWORDS):
        return BrokerAuthError(f"{context}: {msg}")
    # Check JSONDecodeError BEFORE ValueError because JSONDecodeError subclasses ValueError.
    is_net = isinstance(
        exc,
        (
            OSError,
            TimeoutError,
            ConnectionError,
            urllib.error.URLError,
            ssl.SSLError,
            json.JSONDecodeError,
        ),
    ) or _is_transient_msg(lower)
    if is_net:
        return BrokerTransientError(f"{context} transport error: {msg}")
    if isinstance(exc, ValueError):
        return BrokerRejectedError(f"{context}: {msg}")
    return BrokerTransientError(f"{context} unexpected error ({type(exc).__name__}): {msg}")
