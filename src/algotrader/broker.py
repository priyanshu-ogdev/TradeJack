from __future__ import annotations

import contextlib
import importlib
import inspect
import ipaddress
import json
import logging
import math
import os
import queue
import random
import re
import secrets
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from email.message import Message
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from algotrader.broker_errors import (
    BrokerAmbiguousOrderError,
    BrokerAuthError,
    BrokerRateLimitError,
    BrokerRejectedError,
    BrokerStaticIpError,
    BrokerTransientError,
    classify_broker_exception,
    classify_smartapi_response,
    redact_secret_text,
)
from algotrader.config import BrokerConfig, CostConfig, RiskConfig
from algotrader.costs import apply_slippage_paise, round_to_tick
from algotrader.models import (
    DepthLevel,
    ExitReason,
    IntentType,
    LegStatus,
    OptionType,
    OrderIntent,
    OrderSlot,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    StrangleState,
    Tick,
)
from algotrader.paper_sim import (
    PaperExecutionStats,
    PaperSimConfig,
    apply_size_impact_paise,
    walk_order_book,
)
from algotrader.risk_guard import (
    TokenBucketRateLimiter,
    fetch_public_ipv4,
    fetch_public_ipv6,
    verify_static_ip,
    verify_static_ipv6,
)
from algotrader.runtime import intent_priority, is_market_hours_ist
from algotrader.sizing import slice_intent
from algotrader.state_store import OrderBookRow

if TYPE_CHECKING:
    from algotrader.strategy import StrangleEngine

logger = logging.getLogger(__name__)


class SmartConnectClient(Protocol):
    def generateSession(self, client_code: str, pin: str, totp: str, /) -> Mapping[str, object]: ...

    def getfeedToken(self) -> str: ...

    def placeOrder(self, params: dict[str, str], /) -> str | None: ...

    def modifyOrder(self, params: dict[str, str], /) -> Mapping[str, object] | str: ...

    def cancelOrder(self, order_id: str, variety: str, /) -> Mapping[str, object] | str: ...

    def orderBook(self) -> Mapping[str, object]: ...

    def tradeBook(self) -> Mapping[str, object]: ...

    def rmsLimit(self) -> Mapping[str, object]: ...

    def position(self) -> Mapping[str, object]: ...

    def holding(self) -> Mapping[str, object]: ...

    def ltpData(
        self, exchange: str, tradingsymbol: str, symboltoken: str, /
    ) -> Mapping[str, object]: ...

    def terminateSession(self, client_code: str, /) -> Mapping[str, object]: ...


@dataclass(frozen=True, slots=True)
class AccountFunds:
    """Angel One RMS margin and available cash snapshot in integer paise."""

    net_available_paise: int
    available_cash_paise: int
    utilized_margin_paise: int


@dataclass(frozen=True, slots=True)
class SlicedOrderResult:
    """Execution summary for a freeze-qty-sliced multi-child order submission."""

    order_ids: tuple[str, ...]
    updates: tuple[OrderUpdate, ...]
    requested_qty: int
    submitted_qty: int
    failed_qty: int
    error: str | None = None
    ambiguous_qty: int = 0
    error_type: str = ""


class _WsClientProtocol(Protocol):
    on_data: Callable[[object, Mapping[str, object]], None]
    on_open: Callable[[object], None]
    on_error: Callable[..., None]
    on_close: Callable[..., None]
    wsapp: object
    input_request_dict: dict[object, object]

    def subscribe(
        self, correlation_id: str, mode: int, token_list: Sequence[Mapping[str, object]]
    ) -> None: ...

    def connect(self) -> None: ...

    def close_connection(self) -> None: ...


@dataclass(frozen=True, slots=True)
class SmartAPIDeps:
    smart_client: SmartConnectClient | None = None
    totp_provider: Callable[[str], str] | None = None
    ip_fetcher: Callable[[], str] | None = None
    ipv6_fetcher: Callable[[], str | None] | None = None


_SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)
_MAX_SCRIP_DOWNLOAD_BYTES = 250 * 1024 * 1024
_MAX_EPOCH_MS = 4_102_444_800_000  # 2100-01-01 UTC
_ORDER_TAG = "TRADEJACK"
_VALID_ORDER_TAG_RE = re.compile(r"^[A-Za-z0-9_-]*$")
_WS_AUTH_RE = re.compile(
    r"(?i)\b(?:AG8001|AG8002|AG8003|AB1010|unauthorized|invalid token|token expired|"
    r"session expired|HTTP\s*(?:401|403)|status[=: ]+(?:401|403))\b"
)
_PROXY_ENV_KEYS_LOWER = frozenset({"http_proxy", "https_proxy", "all_proxy"})
_CUSTOM_CA_ENV_KEYS_LOWER = frozenset(
    {"requests_ca_bundle", "ssl_cert_file", "ssl_cert_dir", "curl_ca_bundle"}
)
_CANCEL_VERIFY_ATTEMPTS = 1
_CANCEL_VERIFY_SLEEP_SEC = 0.15
_WS_STABLE_OPEN_NS = 15_000_000_000
_MIN_RELOGIN_INTERVAL_NS = 15_000_000_000
_RNG = random.SystemRandom()


def _redact_text(text: str) -> str:
    return redact_secret_text(text)


class _SecretRedactingFilter(logging.Filter):
    """Scrub SmartAPI credentials, headers, cookies & tracebacks from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            redacted = _redact_text(rendered)
            if redacted != rendered:
                record.msg = redacted
                record.args = ()
            if record.exc_info:
                fmt = logging.Formatter()
                record.exc_text = _redact_text(fmt.formatException(record.exc_info))
                record.exc_info = None
            elif record.exc_text:
                record.exc_text = _redact_text(record.exc_text)
            if record.stack_info:
                record.stack_info = _redact_text(record.stack_info)
        except Exception:  # noqa: BLE001 — fail closed so secrets never leak via formatter errors
            record.msg = "[REDACTED_LOG_RECORD]"
            record.args = ()
            record.exc_info = None
            record.exc_text = None
        return True


def _attach_redactor(target_logger: logging.Logger) -> None:
    if not any(isinstance(f, _SecretRedactingFilter) for f in target_logger.filters):
        target_logger.addFilter(_SecretRedactingFilter())
    # Python callHandlers() skips parent logger filters on propagated child logs;
    # attach directly to every handler so child/third-party loggers are always scrubbed.
    for handler in target_logger.handlers:
        if not any(isinstance(f, _SecretRedactingFilter) for f in handler.filters):
            handler.addFilter(_SecretRedactingFilter())


def _harden_logzero() -> None:
    """Disable SmartConnect plaintext file logging and attach credential redaction."""
    for name in ("", "websocket", "urllib3", __name__):
        _attach_redactor(logging.getLogger(name))
    try:
        logzero_mod = importlib.import_module("logzero")
    except ImportError:
        return
    lz_logger = getattr(logzero_mod, "logger", None)
    if lz_logger is not None:
        _attach_redactor(lz_logger)
    if hasattr(logzero_mod, "logfile"):
        logzero_mod.logfile(None)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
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


def _stream_scrip_to_tmp(
    resp: object,
    handle: Any,
    total_deadline: float,
) -> int:
    ctype = str(getattr(resp, "headers", {}).get("Content-Type", "")).lower()
    if ctype and "json" not in ctype and "octet-stream" not in ctype:
        raise ValueError(f"Unexpected ScripMaster Content-Type: {ctype!r}")
    total_bytes = 0
    while True:
        if time.monotonic() > total_deadline:
            raise TimeoutError("ScripMaster download exceeded wall-clock deadline")
        chunk = cast(Any, resp).read(256 * 1024)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > _MAX_SCRIP_DOWNLOAD_BYTES:
            raise ValueError("Downloaded ScripMaster exceeds size limit")
        handle.write(chunk)
    handle.flush()
    os.fsync(handle.fileno())
    return total_bytes


def _validate_scrip_master_file(tmp_path: Path, total_bytes: int) -> None:
    if total_bytes < 1024:
        raise ValueError(f"Downloaded ScripMaster suspiciously small ({total_bytes} bytes)")
    parsed = json.loads(tmp_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, list) or not any(
        isinstance(r, Mapping) and r.get("exch_seg") == "BFO" and r.get("name") == "SENSEX"
        for r in parsed
    ):
        raise ValueError("Downloaded ScripMaster missing valid BFO SENSEX list payload")


def download_scrip_master(dest_path: str | Path, timeout_sec: float = 20.0) -> Path:
    """Download Angel One OpenAPIScripMaster JSON atomically (TLSv1.2+, no redirect/proxy)."""
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=ssl_ctx),
        _NoRedirectHandler(),
    )
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.{os.getpid()}.{threading.get_ident()}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    total_deadline = time.monotonic() + max(timeout_sec * 3.0, 30.0)
    fd_owned = True
    try:
        with opener.open(_SCRIP_MASTER_URL, timeout=timeout_sec) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise RuntimeError(f"ScripMaster download failed with HTTP {status}")
            fd_owned = False
            with os.fdopen(fd, "wb") as handle:
                total_bytes = _stream_scrip_to_tmp(resp, handle, total_deadline)
        _validate_scrip_master_file(tmp_path, total_bytes)
        for attempt in range(5):
            try:
                os.replace(tmp_path, target)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
        return target
    except BaseException:
        if fd_owned:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _paise_to_rupee_str(paise: int) -> str:
    sign = "-" if paise < 0 else ""
    rupees, rem = divmod(abs(paise), 100)
    return f"{sign}{rupees}.{rem:02d}"


def _parse_rupee_str_paise(raw_val: object) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return 0
    text = str(raw_val).strip().replace(",", "")
    if not text:
        return 0
    try:
        dec = Decimal(text)
    except InvalidOperation:
        return 0
    if not dec.is_finite():
        return 0
    try:
        scaled = (dec * Decimal(100)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        return int(scaled)
    except (InvalidOperation, OverflowError, ValueError):
        return 0


def _safe_nonneg_int(raw_val: object) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return 0
    text = str(raw_val).strip().replace(",", "")
    if not text:
        return 0
    try:
        dec = Decimal(text)
    except InvalidOperation:
        return 0
    if not dec.is_finite() or dec < 0 or dec != dec.to_integral_value():
        return 0
    return int(dec)


def _parse_price_paise(raw_val: object) -> int | None:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, int):
        return raw_val if raw_val > 0 else None
    if isinstance(raw_val, float):
        if not math.isfinite(raw_val) or raw_val <= 0.0:
            return None
        rounded = _parse_rupee_str_paise(repr(raw_val))
        return rounded if rounded > 0 else None
    if isinstance(raw_val, str):
        stripped = raw_val.strip().replace(",", "")
        if not stripped:
            return None
        if "." in stripped or "e" in stripped or "E" in stripped:
            rounded = _parse_rupee_str_paise(stripped)
            return rounded if rounded > 0 else None
        try:
            parsed_int = int(stripped)
        except ValueError:
            return None
        return parsed_int if parsed_int > 0 else None
    return None


def parse_ws_tick_paise(message: Mapping[str, object]) -> tuple[str, int] | None:
    """Extract (token, ltp_paise) from Angel One SmartWebSocketV2 tick payload."""
    if not isinstance(message, Mapping):
        return None
    token = message.get("token") or message.get("tk")
    raw_ltp = message.get("last_traded_price")
    if raw_ltp is None:
        raw_ltp = message.get("ltp")
    if token is None:
        return None
    ltp_paise = _parse_price_paise(raw_ltp)
    if ltp_paise is None:
        return None
    return str(token), ltp_paise


def _safe_depth_qty(qty_raw: object) -> int:
    if qty_raw is None or isinstance(qty_raw, bool):
        return 0
    try:
        val = float(str(qty_raw))
    except ValueError:
        return 0
    if not math.isfinite(val) or val <= 0:
        return 0
    return round(val)


def _extract_depth_levels(depth_list: object) -> tuple[DepthLevel, ...]:
    if not isinstance(depth_list, list) or not depth_list:
        return ()
    levels: list[DepthLevel] = []
    for item in depth_list[:5]:
        if not isinstance(item, Mapping):
            continue
        px = _parse_price_paise(item.get("price"))
        qty = _safe_depth_qty(item.get("quantity"))
        if px is None or qty <= 0:
            continue
        levels.append(DepthLevel(price_paise=px, qty=qty))
    return tuple(levels)


def _best_depth_price_paise(
    raw_list: object,
    levels: tuple[DepthLevel, ...],
    *,
    is_bid: bool,
) -> int:
    if levels:
        return (
            max(lv.price_paise for lv in levels) if is_bid else min(lv.price_paise for lv in levels)
        )
    if not isinstance(raw_list, list):
        return 0
    prices: list[int] = []
    for item in raw_list[:5]:
        if not isinstance(item, Mapping):
            continue
        if _safe_depth_qty(item.get("quantity")) <= 0:
            continue
        px = _parse_price_paise(item.get("price"))
        if px is not None:
            prices.append(px)
    if not prices:
        return 0
    return max(prices) if is_bid else min(prices)


def _parse_exchange_ts_ms(message: Mapping[str, object]) -> int:
    raw = message.get("exchange_timestamp")
    if raw is None or isinstance(raw, bool):
        return 0
    try:
        val_f = float(str(raw).strip())
        if not math.isfinite(val_f) or val_f <= 0 or val_f > _MAX_EPOCH_MS:
            return 0
        return int(val_f)
    except ValueError:
        return 0


_IST = timezone(timedelta(hours=5, minutes=30))
_MIN_EPOCH_MS = 1_000_000_000_000


def _exchange_ist_sec(exchange_ts_ms: int, fallback_ist_sec: int) -> int:
    if not (_MIN_EPOCH_MS <= exchange_ts_ms <= _MAX_EPOCH_MS):
        return fallback_ist_sec
    try:
        dt = datetime.fromtimestamp(exchange_ts_ms / 1000.0, tz=_IST)
    except (OverflowError, OSError, ValueError):
        return fallback_ist_sec
    return dt.hour * 3600 + dt.minute * 60 + dt.second


def parse_ws_quote(
    message: Mapping[str, object],
    ts_ns: int,
    ist_sec: int,
) -> Tick | None:
    """Parse SmartWebSocketV2 payload into Tick, embedding 5-level depth and OI/volume/VWAP."""
    parsed = parse_ws_tick_paise(message)
    if parsed is None:
        return None
    token, ltp_paise = parsed
    raw_bids = message.get("best_5_buy_data")
    raw_asks = message.get("best_5_sell_data")
    bids = _extract_depth_levels(raw_bids)
    asks = _extract_depth_levels(raw_asks)
    exchange_ts_ms = _parse_exchange_ts_ms(message)
    return Tick(
        token=token,
        ltp_paise=ltp_paise,
        bid_paise=_best_depth_price_paise(raw_bids, bids, is_bid=True),
        ask_paise=_best_depth_price_paise(raw_asks, asks, is_bid=False),
        ts_ns=ts_ns,
        ist_sec_of_day=_exchange_ist_sec(exchange_ts_ms, ist_sec),
        bids=bids,
        asks=asks,
        exchange_ts_ms=exchange_ts_ms,
        open_interest=_safe_nonneg_int(message.get("open_interest")),
        volume=_safe_nonneg_int(message.get("volume_trade_for_the_day")),
        vwap_paise=_safe_nonneg_int(message.get("average_traded_price")),
        total_buy_qty=_safe_nonneg_int(message.get("total_buy_quantity")),
        total_sell_qty=_safe_nonneg_int(message.get("total_sell_quantity")),
    )


def extract_ws_depth(
    message: Mapping[str, object],
) -> tuple[str, tuple[DepthLevel, ...], tuple[DepthLevel, ...]] | None:
    """Extract (token, bids, asks) full 5-level depth from SmartWebSocketV2 mode=3."""
    token = message.get("token") or message.get("tk")
    if token is None:
        return None
    has_keys = isinstance(message.get("best_5_buy_data"), list) or isinstance(
        message.get("best_5_sell_data"), list
    )
    bids = _extract_depth_levels(message.get("best_5_buy_data"))
    asks = _extract_depth_levels(message.get("best_5_sell_data"))
    if not bids and not asks and not has_keys:
        return None
    return str(token), bids, asks


def _validate_order_pricing(intent: OrderIntent, tick: int) -> None:
    if (
        intent.order_type is OrderType.STOPLOSS_LIMIT
        and intent.variety is not OrderVariety.STOPLOSS
    ):
        raise ValueError("STOPLOSS_LIMIT requires OrderVariety.STOPLOSS")
    if (
        intent.order_type is not OrderType.STOPLOSS_LIMIT
        and intent.variety is OrderVariety.STOPLOSS
    ):
        raise ValueError("OrderVariety.STOPLOSS requires OrderType.STOPLOSS_LIMIT")
    if intent.order_type is OrderType.MARKET and (
        intent.price_paise != 0 or intent.trigger_paise != 0
    ):
        raise ValueError(
            f"MARKET order must carry price=0 and trigger=0, "
            f"got price={intent.price_paise} trigger={intent.trigger_paise}"
        )
    if intent.order_type is OrderType.LIMIT:
        if intent.trigger_paise != 0:
            raise ValueError(f"LIMIT order must carry trigger_paise=0, got {intent.trigger_paise}")
        if intent.price_paise <= 0 or intent.price_paise % tick != 0:
            raise ValueError(f"Invalid LIMIT price {intent.price_paise} (tick={tick})")
    elif intent.order_type is OrderType.STOPLOSS_LIMIT:
        bad_ticks = intent.trigger_paise % tick != 0 or intent.price_paise % tick != 0
        bad_bounds = intent.trigger_paise <= 0 or intent.price_paise <= 0
        bad_order = (
            intent.price_paise > intent.trigger_paise
            if intent.transaction_type is Side.SELL
            else intent.price_paise < intent.trigger_paise
        )
        if bad_bounds or bad_ticks or bad_order:
            raise ValueError(
                f"Invalid STOPLOSS_LIMIT side={intent.transaction_type.value} "
                f"price={intent.price_paise} trigger={intent.trigger_paise} (tick={tick})"
            )


def validate_bfo_order_intent(intent: OrderIntent) -> None:
    """Shared BFO pre-flight order validator enforced identically in live and realistic paper."""
    c = intent.contract
    if c.exchange != "BFO":
        raise ValueError(f"Expected BFO exchange, got {c.exchange!r}")
    if not c.token or not c.symbol or not c.symbol.upper().endswith(("CE", "PE")):
        raise ValueError(f"Invalid BFO option contract symbol={c.symbol!r} token={c.token!r}")
    if not c.symbol.upper().endswith(c.option_type.value):
        raise ValueError(
            f"BFO contract symbol {c.symbol!r} mismatches option_type {c.option_type.value}"
        )
    if c.lot_size <= 0 or c.tick_size_paise <= 0 or c.freeze_qty < c.lot_size:
        raise ValueError(
            f"Invalid BFO contract specs lot={c.lot_size} tick={c.tick_size_paise} "
            f"freeze={c.freeze_qty}"
        )
    if intent.qty <= 0 or intent.qty % c.lot_size != 0:
        raise ValueError(f"Invalid order qty {intent.qty} for lot_size {c.lot_size}")
    if intent.qty > c.freeze_qty:
        raise ValueError(
            f"Order qty {intent.qty} exceeds BFO freeze_qty {c.freeze_qty}; "
            "slice order before submitting"
        )
    if len(intent.order_tag) > 19 or not _VALID_ORDER_TAG_RE.fullmatch(intent.order_tag):
        raise ValueError(
            f"Invalid BFO order_tag {intent.order_tag!r}; must be <= 19 chars [A-Za-z0-9_-]"
        )
    _validate_order_pricing(intent, c.tick_size_paise)


class BrokerAdapter(Protocol):
    @property
    def last_order_id(self) -> str | None: ...

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def submit_intent(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]: ...

    def on_tick(self, tick: Tick) -> list[OrderUpdate]: ...

    def fetch_order_book(self) -> list[OrderBookRow]: ...

    def poll_order_updates(self, order_ids: Sequence[str]) -> list[OrderUpdate]: ...


@dataclass(slots=True)
class _PaperStopOrder:
    order_id: str
    token: str
    qty: int
    remaining_qty: int
    lot_size: int
    tick_size_paise: int
    trigger_paise: int
    limit_paise: int
    submit_ts_ns: int = 0
    activate_ts_ns: int = 0
    gap_active: bool = False
    triggered: bool = False
    pending_mod: tuple[int, int, int] | None = None


@dataclass(slots=True)
class _PaperLimitOrder:
    order_id: str
    intent: OrderIntent
    remaining_qty: int
    submit_ts_ns: int = 0
    activate_ts_ns: int = 0


@dataclass(slots=True)
class _InFlightCancel:
    order_id: str
    token: str
    variety: OrderVariety
    effective_ts_ns: int


@dataclass(slots=True)
class _OrderBookAccum:
    filled_qty: int = 0
    filled_value_paise: int = 0
    status: str = "open"


class PaperBroker:
    """Tick-driven paper simulator supporting latency, 5-level depth, impact & BFO rules."""

    def __init__(
        self,
        cost_config: CostConfig,
        sim_config: PaperSimConfig | None = None,
    ) -> None:
        self._costs = cost_config
        self._sim = sim_config or PaperSimConfig()
        self._sim_clock_ns = 0
        self._limiter = (
            TokenBucketRateLimiter(self._sim.max_ops, clock_ns=lambda: self._sim_clock_ns)
            if self._sim.max_ops is not None
            else None
        )
        self._seq = 0
        self._run_nonce = secrets.token_hex(2)
        self._last_order_id: str | None = None
        self._last_ticks: dict[str, Tick] = {}
        self._depth_bids: dict[str, tuple[DepthLevel, ...]] = {}
        self._depth_asks: dict[str, tuple[DepthLevel, ...]] = {}
        self._depth_consumed_bids: dict[str, dict[int, int]] = {}
        self._depth_consumed_asks: dict[str, dict[int, int]] = {}
        self._open_stops: dict[str, _PaperStopOrder] = {}
        self._open_buy_stops: dict[str, _PaperStopOrder] = {}
        self._open_limits: dict[str, _PaperLimitOrder] = {}
        self._in_flight_cancels: list[_InFlightCancel] = []
        self._order_book: list[OrderBookRow] = []
        self._order_book_index: dict[str, int] = {}
        self._order_book_accum: dict[str, _OrderBookAccum] = {}
        self._orders_submitted = 0
        self._fills = 0
        self._latency_fills = 0
        self._partial_fills = 0
        self._cancel_races_lost = 0
        self._gap_skips = 0
        self._total_latency_ns = 0
        self._total_impact_bps = 0
        self._total_slippage_paise = 0

    @property
    def last_order_id(self) -> str | None:
        return self._last_order_id

    @property
    def stats(self) -> PaperExecutionStats:
        avg_lat_ms = (
            (self._total_latency_ns / self._latency_fills) / 1_000_000.0
            if self._latency_fills > 0
            else 0.0
        )
        avg_imp = self._total_impact_bps / self._fills if self._fills > 0 else 0.0
        return PaperExecutionStats(
            orders_submitted=self._orders_submitted,
            fills=self._fills,
            partial_fills=self._partial_fills,
            cancel_races_lost=self._cancel_races_lost,
            gap_skips=self._gap_skips,
            avg_latency_ms=avg_lat_ms,
            avg_impact_bps=avg_imp,
            total_slippage_paise=self._total_slippage_paise,
        )

    def update_depth(
        self,
        token: str,
        bids: tuple[DepthLevel, ...] | None,
        asks: tuple[DepthLevel, ...] | None,
    ) -> None:
        """Replace cached 5-level bid/ask depth snapshot (empty tuple clears ghost book)."""
        if bids is not None:
            self._depth_bids[token] = bids
            self._depth_consumed_bids.pop(token, None)
        if asks is not None:
            self._depth_asks[token] = asks
            self._depth_consumed_asks.pop(token, None)

    def _effective_depth_levels(self, token: str, side: Side) -> tuple[DepthLevel, ...]:
        raw = (
            self._depth_asks.get(token, ()) if side is Side.BUY else self._depth_bids.get(token, ())
        )
        consumed = (
            self._depth_consumed_asks if side is Side.BUY else self._depth_consumed_bids
        ).get(token)
        if not raw or not consumed:
            return raw
        rem = dict(consumed)
        eff: list[DepthLevel] = []
        for lv in raw:
            if lv.price_paise <= 0 or lv.qty <= 0:
                continue
            used = min(lv.qty, rem.get(lv.price_paise, 0))
            if used > 0:
                rem[lv.price_paise] = rem.get(lv.price_paise, 0) - used
            left = lv.qty - used
            if left > 0:
                eff.append(DepthLevel(lv.price_paise, left))
        return tuple(eff)

    def _consume_depth(self, token: str, side: Side, filled_qty: int, limit_paise: int) -> None:
        if filled_qty <= 0:
            return
        levels = self._effective_depth_levels(token, side)
        if not levels:
            return
        ordered = sorted(levels, key=lambda lv: lv.price_paise, reverse=(side is Side.SELL))
        store = self._depth_consumed_asks if side is Side.BUY else self._depth_consumed_bids
        bucket = store.setdefault(token, {})
        remaining = filled_qty
        for lv in ordered:
            if remaining <= 0:
                break
            if limit_paise > 0 and (
                (side is Side.BUY and lv.price_paise > limit_paise)
                or (side is Side.SELL and lv.price_paise < limit_paise)
            ):
                break
            take = min(remaining, lv.qty)
            bucket[lv.price_paise] = bucket.get(lv.price_paise, 0) + take
            remaining -= take

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def fetch_order_book(self) -> list[OrderBookRow]:
        return list(self._order_book)

    def poll_order_updates(self, order_ids: Sequence[str]) -> list[OrderUpdate]:
        del order_ids
        return []

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        tag = (
            f"{self._sim.id_prefix}{prefix}"
            if self._sim.id_prefix
            else f"{prefix}_{self._run_nonce}"
        )
        oid = f"{tag}_{self._seq}"
        self._last_order_id = oid
        return oid

    def _reference_price(self, tick: Tick | None, intent: OrderIntent) -> int:
        if tick is None:
            if intent.price_paise <= 0:
                raise RuntimeError(f"No market tick cached for token {intent.contract.token}")
            return intent.price_paise
        if intent.transaction_type is Side.BUY:
            if tick.ask_paise > 0:
                return tick.ask_paise
            adj = (tick.ltp_paise * self._sim.half_spread_fallback_bps) // 10_000
            return round_to_tick(tick.ltp_paise + adj, intent.contract.tick_size_paise, mode="up")
        if tick.bid_paise > 0:
            return tick.bid_paise
        adj = (tick.ltp_paise * self._sim.half_spread_fallback_bps) // 10_000
        raw_bid = max(intent.contract.tick_size_paise, tick.ltp_paise - adj)
        return round_to_tick(raw_bid, intent.contract.tick_size_paise, mode="down")

    def _limit_crossed(self, side: Side, ref_px: int, lim_cap: int) -> bool:
        if self._sim.require_trade_through_for_limit:
            return ref_px < lim_cap if side is Side.BUY else ref_px > lim_cap
        return ref_px <= lim_cap if side is Side.BUY else ref_px >= lim_cap

    def _has_depth_snapshot(self, token: str, side: Side) -> bool:
        return bool(
            self._depth_asks.get(token) if side is Side.BUY else self._depth_bids.get(token)
        )

    def _exhausted_depth_sweep(
        self,
        token: str,
        side: Side,
        qty: int,
        tick_size_paise: int,
    ) -> tuple[int, int]:
        raw = (
            self._depth_asks.get(token, ()) if side is Side.BUY else self._depth_bids.get(token, ())
        )
        valid = [lv.price_paise for lv in raw if lv.price_paise > 0]
        if not valid:
            return 0, 0
        worst_px = max(valid) if side is Side.BUY else min(valid)
        adj = (worst_px * self._sim.residual_sweep_bps) // 10_000
        if self._sim.residual_sweep_bps > 0 and adj == 0:
            adj = tick_size_paise
        sweep_px = (
            round_to_tick(worst_px + adj, tick_size_paise, mode="up")
            if side is Side.BUY
            else round_to_tick(max(tick_size_paise, worst_px - adj), tick_size_paise, mode="down")
        )
        return qty, sweep_px

    def _match_from_depth(
        self,
        intent: OrderIntent,
        qty: int,
        ref_px: int,
        lim_cap: int,
    ) -> tuple[int, int, int] | None:
        if not self._sim.depth_book_enabled:
            return None
        token = intent.contract.token
        side = intent.transaction_type
        if not self._has_depth_snapshot(token, side):
            return None
        levels = self._effective_depth_levels(token, side)
        if not levels:
            if lim_cap > 0:
                return 0, 0, 0
            d_qty, d_vwap = self._exhausted_depth_sweep(
                token, side, qty, intent.contract.tick_size_paise
            )
            if d_qty <= 0:
                return 0, 0, 0
        else:
            d_qty, d_vwap = walk_order_book(
                levels,
                qty,
                side,
                limit_paise=lim_cap,
                residual_sweep_bps=self._sim.residual_sweep_bps,
                tick_size_paise=intent.contract.tick_size_paise,
            )
            if d_qty <= 0:
                return 0, 0, 0
            self._consume_depth(token, side, d_qty, lim_cap)
        fill_px = d_vwap
        if lim_cap == 0:
            fill_px = apply_size_impact_paise(
                fill_px,
                d_qty,
                intent.contract.lot_size,
                side,
                self._sim.impact_bps_per_lot,
                intent.contract.tick_size_paise,
            )
        slip = (fill_px - ref_px) * d_qty if side is Side.BUY else (ref_px - fill_px) * d_qty
        return d_qty, fill_px, max(0, slip)

    def _match_qty_and_price(
        self,
        intent: OrderIntent,
        qty: int,
    ) -> tuple[int, int, int, int]:
        """Return (filled_qty, avg_fill_paise, slippage_paise, ref_px)."""
        tick = self._last_ticks.get(intent.contract.token)
        ref_px = self._reference_price(tick, intent)
        is_limit = intent.order_type is OrderType.LIMIT and intent.price_paise > 0
        lim_cap = intent.price_paise if is_limit else 0

        if is_limit and not self._limit_crossed(intent.transaction_type, ref_px, lim_cap):
            return 0, 0, 0, ref_px

        depth_match = self._match_from_depth(intent, qty, ref_px, lim_cap)
        if depth_match is not None:
            return depth_match[0], depth_match[1], depth_match[2], ref_px

        if is_limit:
            return qty, ref_px, 0, ref_px
        base = apply_slippage_paise(
            ref_px,
            intent.transaction_type,
            self._costs.slippage_bps,
            self._costs.slippage_ticks,
            intent.contract.tick_size_paise,
        )
        fill_px = apply_size_impact_paise(
            base,
            qty,
            intent.contract.lot_size,
            intent.transaction_type,
            self._sim.impact_bps_per_lot,
            intent.contract.tick_size_paise,
        )
        slip = (
            (fill_px - ref_px) * qty
            if intent.transaction_type is Side.BUY
            else (ref_px - fill_px) * qty
        )
        return qty, fill_px, max(0, slip), ref_px

    def _record_stats(
        self,
        filled_qty: int,
        requested_qty: int,
        latency_ns: int | None,
        slip_paise: int,
        ref_px: int,
    ) -> None:
        self._fills += 1
        if filled_qty < requested_qty:
            self._partial_fills += 1
        if latency_ns is not None:
            self._latency_fills += 1
            self._total_latency_ns += max(0, latency_ns)
        self._total_slippage_paise += max(0, slip_paise)
        if ref_px > 0 and filled_qty > 0:
            self._total_impact_bps += (slip_paise * 10_000) // (ref_px * filled_qty)

    def _make_stop_order(self, prefix: str, intent: OrderIntent, ts_ns: int) -> _PaperStopOrder:
        oid = self._next_id(prefix)
        return _PaperStopOrder(
            order_id=oid,
            token=intent.contract.token,
            qty=intent.qty,
            remaining_qty=intent.qty,
            lot_size=intent.contract.lot_size,
            tick_size_paise=intent.contract.tick_size_paise,
            trigger_paise=intent.trigger_paise,
            limit_paise=intent.price_paise,
            submit_ts_ns=ts_ns,
            activate_ts_ns=ts_ns + self._sim.order_latency_ns,
        )

    def _validate_stop_vs_ltp(self, intent: OrderIntent) -> None:
        if not self._sim.validate_bfo_rules:
            return
        tick = self._last_ticks.get(intent.contract.token)
        if tick is None or tick.ltp_paise <= 0:
            return
        if intent.transaction_type is Side.SELL and intent.trigger_paise >= tick.ltp_paise:
            raise BrokerRejectedError(
                f"SELL SL-L trigger {intent.trigger_paise} >= LTP {tick.ltp_paise}"
            )
        if intent.transaction_type is Side.BUY and intent.trigger_paise <= tick.ltp_paise:
            raise BrokerRejectedError(
                f"BUY SL-L trigger {intent.trigger_paise} <= LTP {tick.ltp_paise}"
            )

    def _modify_stop_order(
        self,
        store: dict[str, _PaperStopOrder],
        order_id: str,
        intent: OrderIntent,
        ts_ns: int,
    ) -> None:
        existing = store.get(order_id)
        if existing is not None:
            if existing.triggered:
                raise BrokerRejectedError(f"Cannot modify trigger of already-triggered {order_id}")
            self._validate_stop_vs_ltp(intent)
            if self._sim.order_latency_ns > 0:
                existing.pending_mod = (
                    ts_ns + self._sim.order_latency_ns,
                    intent.trigger_paise,
                    intent.price_paise,
                )
            else:
                existing.trigger_paise = intent.trigger_paise
                existing.limit_paise = intent.price_paise
        self._last_order_id = order_id

    def _submit_cancel(self, order_id: str, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
        self._last_order_id = order_id
        if self._sim.cancel_latency_ns > 0:
            if not any(c.order_id == order_id for c in self._in_flight_cancels):
                self._in_flight_cancels.append(
                    _InFlightCancel(
                        order_id=order_id,
                        token=intent.contract.token,
                        variety=intent.variety,
                        effective_ts_ns=ts_ns + self._sim.cancel_latency_ns,
                    )
                )
            return []
        return self._apply_cancel(order_id, intent.variety, ts_ns)

    def submit_intent(
        self,
        intent: OrderIntent,
        ts_ns: int,
        *,
        is_entry_roll_cancel: bool = False,
    ) -> list[OrderUpdate]:
        del is_entry_roll_cancel
        self._last_order_id = None
        if (
            self._sim.reject_market_orders
            and intent.intent_type is not IntentType.CANCEL_ORDER
            and intent.order_type is OrderType.MARKET
        ):
            raise BrokerRejectedError("BFO simulated rejection: Market Order Out Of Range")
        if self._sim.validate_bfo_rules and intent.intent_type is not IntentType.CANCEL_ORDER:
            validate_bfo_order_intent(intent)
        if self._limiter is not None:
            if ts_ns > self._sim_clock_ns:
                self._sim_clock_ns = ts_ns
            self._limiter.acquire_or_raise(max_wait_sec=0.0)
        self._orders_submitted += 1
        return self._route_intent(intent, ts_ns)

    def _route_intent(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
        it = intent.intent_type
        is_buy_sll = (
            it is IntentType.PLACE_ENTRY
            and intent.order_type is OrderType.STOPLOSS_LIMIT
            and intent.transaction_type is Side.BUY
        )
        if is_buy_sll:
            self._validate_stop_vs_ltp(intent)
            stop = self._make_stop_order("PBSL", intent, ts_ns)
            self._open_buy_stops[stop.order_id] = stop
            return []
        if it in (IntentType.PLACE_ENTRY, IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
            return self._submit_immediate(intent, ts_ns)
        if it is IntentType.PLACE_SL:
            self._validate_stop_vs_ltp(intent)
            stop = self._make_stop_order("PSL", intent, ts_ns)
            self._open_stops[stop.order_id] = stop
            return []
        if it is IntentType.MODIFY_ENTRY and intent.order_id:
            if intent.order_id in self._open_buy_stops:
                self._modify_stop_order(self._open_buy_stops, intent.order_id, intent, ts_ns)
            elif intent.order_id in self._open_limits:
                existing_lim = self._open_limits[intent.order_id]
                new_qty = intent.qty if intent.qty > 0 else existing_lim.remaining_qty
                self._open_limits[intent.order_id] = _PaperLimitOrder(
                    order_id=existing_lim.order_id,
                    intent=replace(existing_lim.intent, price_paise=intent.price_paise),
                    remaining_qty=min(existing_lim.remaining_qty, new_qty),
                    submit_ts_ns=ts_ns,
                    activate_ts_ns=ts_ns + self._sim.order_latency_ns,
                )
                self._last_order_id = intent.order_id
            return []
        if it is IntentType.MODIFY_SL and intent.order_id:
            self._modify_stop_order(self._open_stops, intent.order_id, intent, ts_ns)
            return []
        if it is IntentType.CANCEL_ORDER and intent.order_id:
            return self._submit_cancel(intent.order_id, intent, ts_ns)
        return []

    def _apply_cancel(
        self,
        oid: str,
        variety: OrderVariety,
        ts_ns: int,
    ) -> list[OrderUpdate]:
        cancelled_stop = self._open_stops.pop(oid, None)
        cancelled_buy = self._open_buy_stops.pop(oid, None)
        cancelled_lim = self._open_limits.pop(oid, None)
        tok = (
            cancelled_stop.token
            if cancelled_stop is not None
            else (
                cancelled_buy.token
                if cancelled_buy is not None
                else (cancelled_lim.intent.contract.token if cancelled_lim is not None else None)
            )
        )
        if tok is None:
            return []
        acc = self._order_book_accum.get(oid)
        if acc is not None:
            acc.status = "cancelled"
            self._upsert_order_book_row(oid, acc)
        else:
            self._upsert_order_book_row(oid, _OrderBookAccum(status="cancelled"))
        return [
            OrderUpdate(
                order_id=oid,
                token=tok,
                status=OrderStatus.CANCELLED,
                filled_qty=acc.filled_qty if acc is not None else 0,
                avg_price_paise=(
                    acc.filled_value_paise // acc.filled_qty
                    if acc is not None and acc.filled_qty > 0
                    else 0
                ),
                ts_ns=ts_ns,
                variety=variety,
            )
        ]

    def _submit_immediate(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
        oid = self._next_id("PAPER")
        if self._sim.order_latency_ns > 0:
            self._open_limits[oid] = _PaperLimitOrder(
                order_id=oid,
                intent=intent,
                remaining_qty=intent.qty,
                submit_ts_ns=ts_ns,
                activate_ts_ns=ts_ns + self._sim.order_latency_ns,
            )
            return []
        f_qty, fill_px, slip, ref_px = self._match_qty_and_price(intent, intent.qty)
        if f_qty <= 0:
            if intent.order_type is OrderType.LIMIT:
                self._open_limits[oid] = _PaperLimitOrder(
                    order_id=oid, intent=intent, remaining_qty=intent.qty, submit_ts_ns=ts_ns
                )
            return []
        self._record_stats(f_qty, intent.qty, 0, slip, ref_px)
        is_complete = f_qty >= intent.qty
        self._record_fill(oid, f_qty, fill_px, complete=is_complete)
        if not is_complete:
            self._open_limits[oid] = _PaperLimitOrder(
                order_id=oid,
                intent=intent,
                remaining_qty=intent.qty - f_qty,
                submit_ts_ns=ts_ns,
            )
            return [
                OrderUpdate(
                    order_id=oid,
                    token=intent.contract.token,
                    status=OrderStatus.OPEN,
                    filled_qty=f_qty,
                    avg_price_paise=fill_px,
                    ts_ns=ts_ns,
                    variety=intent.variety,
                )
            ]
        return [
            OrderUpdate(
                order_id=oid,
                token=intent.contract.token,
                status=OrderStatus.COMPLETE,
                filled_qty=f_qty,
                avg_price_paise=fill_px,
                ts_ns=ts_ns,
                variety=intent.variety,
            )
        ]

    def on_tick(self, tick: Tick) -> list[OrderUpdate]:
        if tick.ltp_paise <= 0:
            return []
        if tick.bids or tick.asks:
            self.update_depth(tick.token, tick.bids, tick.asks)
        elif tick.is_rest_fallback:
            self.update_depth(tick.token, (), ())
        else:
            cached_bids = self._depth_bids.get(tick.token)
            if cached_bids and tick.bid_paise > 0:
                best_bid = max(lv.price_paise for lv in cached_bids)
                if tick.bid_paise != best_bid:
                    self._depth_bids[tick.token] = ()
                    self._depth_consumed_bids.pop(tick.token, None)
            cached_asks = self._depth_asks.get(tick.token)
            if cached_asks and tick.ask_paise > 0:
                best_ask = min(lv.price_paise for lv in cached_asks)
                if tick.ask_paise != best_ask:
                    self._depth_asks[tick.token] = ()
                    self._depth_consumed_asks.pop(tick.token, None)
        self._last_ticks[tick.token] = tick
        if (
            not self._open_stops
            and not self._open_limits
            and not self._open_buy_stops
            and not self._in_flight_cancels
        ):
            return []
        # Cancels arriving strictly before this tick win; at/after this tick race behind stops.
        updates = self._drain_matured_cancels(tick.ts_ns, strict_before=True)
        updates.extend(self._match_open_buy_stops(tick))
        updates.extend(self._match_open_stops(tick))
        updates.extend(self._drain_matured_cancels(tick.ts_ns))
        updates.extend(self._match_open_limits(tick))
        return updates

    def _drain_matured_cancels(
        self,
        now_ns: int,
        *,
        strict_before: bool = False,
    ) -> list[OrderUpdate]:
        if not self._in_flight_cancels:
            return []
        out: list[OrderUpdate] = []
        still_pending: list[_InFlightCancel] = []
        for req in self._in_flight_cancels:
            matured = (
                req.effective_ts_ns < now_ns if strict_before else req.effective_ts_ns <= now_ns
            )
            if not matured:
                still_pending.append(req)
                continue
            cancelled = self._apply_cancel(req.order_id, req.variety, now_ns)
            if cancelled:
                out.extend(cancelled)
            else:
                self._cancel_races_lost += 1
        self._in_flight_cancels = still_pending
        return out

    def _apply_pending_mod(self, stop: _PaperStopOrder, now_ns: int) -> None:
        if stop.pending_mod is not None and now_ns >= stop.pending_mod[0]:
            if not stop.triggered:
                stop.trigger_paise = stop.pending_mod[1]
                stop.limit_paise = stop.pending_mod[2]
            stop.pending_mod = None

    def _fill_stop_from_book_or_quote(
        self,
        stop: _PaperStopOrder,
        tick: Tick,
        side: Side,
    ) -> tuple[int, int]:
        """Return (filled_qty, fill_px_paise) for a triggered SL-L order."""
        if self._sim.depth_book_enabled and self._has_depth_snapshot(stop.token, side):
            levels = self._effective_depth_levels(stop.token, side)
            if not levels:
                return 0, 0
            d_qty, d_vwap = walk_order_book(
                levels,
                stop.remaining_qty,
                side,
                limit_paise=stop.limit_paise,
                tick_size_paise=stop.tick_size_paise,
            )
            if d_qty > 0:
                self._consume_depth(stop.token, side, d_qty, stop.limit_paise)
            return d_qty, d_vwap

        if side is Side.BUY:
            if tick.ask_paise > 0:
                exec_px = tick.ask_paise
            else:
                adj = (tick.ltp_paise * self._sim.half_spread_fallback_bps) // 10_000
                exec_px = round_to_tick(tick.ltp_paise + adj, stop.tick_size_paise, mode="up")
            slip_px = exec_px + self._sim.post_trigger_slippage_ticks * stop.tick_size_paise
            slip_px = apply_size_impact_paise(
                slip_px,
                stop.remaining_qty,
                stop.lot_size,
                Side.BUY,
                self._sim.impact_bps_per_lot,
                stop.tick_size_paise,
            )
            if slip_px > stop.limit_paise:
                return 0, 0
            return stop.remaining_qty, min(stop.limit_paise, max(slip_px, stop.trigger_paise))

        if tick.bid_paise > 0:
            exec_px = tick.bid_paise
        else:
            adj = (tick.ltp_paise * self._sim.half_spread_fallback_bps) // 10_000
            raw_bid = max(stop.tick_size_paise, tick.ltp_paise - adj)
            exec_px = round_to_tick(raw_bid, stop.tick_size_paise, mode="down")
        slip_px = max(
            stop.tick_size_paise,
            exec_px - self._sim.post_trigger_slippage_ticks * stop.tick_size_paise,
        )
        slip_px = apply_size_impact_paise(
            slip_px,
            stop.remaining_qty,
            stop.lot_size,
            Side.SELL,
            self._sim.impact_bps_per_lot,
            stop.tick_size_paise,
        )
        if slip_px < stop.limit_paise:
            return 0, 0
        return stop.remaining_qty, min(stop.trigger_paise, slip_px)

    def _match_stops_for_side(
        self,
        store: dict[str, _PaperStopOrder],
        tick: Tick,
        side: Side,
    ) -> list[OrderUpdate]:
        triggered: list[OrderUpdate] = []
        to_remove: list[str] = []
        for oid, stop in store.items():
            if stop.token != tick.token or tick.ts_ns < stop.activate_ts_ns:
                continue
            self._apply_pending_mod(stop, tick.ts_ns)
            just_triggered = False
            if not stop.triggered:
                hit = (
                    tick.ltp_paise >= stop.trigger_paise
                    if side is Side.BUY
                    else tick.ltp_paise <= stop.trigger_paise
                )
                if not hit:
                    stop.gap_active = False
                    continue
                stop.triggered = True
                just_triggered = True
            f_qty, fill_px = self._fill_stop_from_book_or_quote(stop, tick, side)
            if f_qty <= 0:
                if not stop.gap_active:
                    self._gap_skips += 1
                    stop.gap_active = True
                if just_triggered:
                    triggered.append(
                        OrderUpdate(
                            order_id=oid,
                            token=stop.token,
                            status=OrderStatus.OPEN,
                            filled_qty=0,
                            avg_price_paise=0,
                            ts_ns=tick.ts_ns,
                            variety=OrderVariety.STOPLOSS,
                        )
                    )
                continue
            stop.gap_active = False
            req_qty = stop.remaining_qty
            is_complete = f_qty >= req_qty
            slip_px = (
                max(0, fill_px - stop.trigger_paise)
                if side is Side.BUY
                else max(0, stop.trigger_paise - fill_px)
            )
            self._record_stats(f_qty, req_qty, None, slip_px * f_qty, stop.trigger_paise)
            self._record_fill(oid, f_qty, fill_px, complete=is_complete)
            acc = self._order_book_accum[oid]
            cum_vwap = acc.filled_value_paise // acc.filled_qty
            if is_complete:
                to_remove.append(oid)
            else:
                stop.remaining_qty -= f_qty
            triggered.append(
                OrderUpdate(
                    order_id=oid,
                    token=stop.token,
                    status=OrderStatus.COMPLETE if is_complete else OrderStatus.OPEN,
                    filled_qty=acc.filled_qty,
                    avg_price_paise=cum_vwap,
                    ts_ns=tick.ts_ns,
                    variety=OrderVariety.STOPLOSS,
                )
            )
        for oid in to_remove:
            store.pop(oid, None)
        return triggered

    def _match_open_buy_stops(self, tick: Tick) -> list[OrderUpdate]:
        return self._match_stops_for_side(self._open_buy_stops, tick, Side.BUY)

    def _match_open_limits(self, tick: Tick) -> list[OrderUpdate]:
        triggered: list[OrderUpdate] = []
        to_remove: list[str] = []
        for oid, lim in self._open_limits.items():
            if lim.intent.contract.token != tick.token or tick.ts_ns < lim.activate_ts_ns:
                continue
            f_qty, fill_px, slip, ref_px = self._match_qty_and_price(lim.intent, lim.remaining_qty)
            if f_qty <= 0:
                continue
            is_complete = f_qty >= lim.remaining_qty
            self._record_stats(
                f_qty, lim.remaining_qty, tick.ts_ns - lim.submit_ts_ns, slip, ref_px
            )
            self._record_fill(oid, f_qty, fill_px, complete=is_complete)
            acc = self._order_book_accum[oid]
            cum_qty = acc.filled_qty
            cum_vwap = acc.filled_value_paise // acc.filled_qty
            if not is_complete:
                lim.remaining_qty -= f_qty
                triggered.append(
                    OrderUpdate(
                        order_id=oid,
                        token=tick.token,
                        status=OrderStatus.OPEN,
                        filled_qty=cum_qty,
                        avg_price_paise=cum_vwap,
                        ts_ns=tick.ts_ns,
                        variety=lim.intent.variety,
                    )
                )
                continue
            to_remove.append(oid)
            triggered.append(
                OrderUpdate(
                    order_id=oid,
                    token=tick.token,
                    status=OrderStatus.COMPLETE,
                    filled_qty=cum_qty,
                    avg_price_paise=cum_vwap,
                    ts_ns=tick.ts_ns,
                    variety=lim.intent.variety,
                )
            )
        for oid in to_remove:
            self._open_limits.pop(oid, None)
        return triggered

    def _match_open_stops(self, tick: Tick) -> list[OrderUpdate]:
        return self._match_stops_for_side(self._open_stops, tick, Side.SELL)

    def _upsert_order_book_row(self, oid: str, acc: _OrderBookAccum) -> None:
        avg_px = acc.filled_value_paise // acc.filled_qty if acc.filled_qty > 0 else 0
        row = OrderBookRow(
            orderid=oid,
            status=acc.status,
            filledshares=str(acc.filled_qty),
            averageprice=_paise_to_rupee_str(avg_px),
        )
        idx = self._order_book_index.get(oid)
        if idx is None:
            self._order_book_index[oid] = len(self._order_book)
            self._order_book.append(row)
        else:
            self._order_book[idx] = row

    def _record_fill(self, oid: str, qty: int, fill_px: int, *, complete: bool) -> None:
        acc = self._order_book_accum.get(oid)
        if acc is None:
            acc = _OrderBookAccum()
            self._order_book_accum[oid] = acc
        acc.filled_qty += qty
        acc.filled_value_paise += qty * fill_px
        acc.status = "complete" if complete else "open"
        self._upsert_order_book_row(oid, acc)


def _map_order_status(raw_status: str) -> OrderStatus:
    norm = raw_status.strip().lower()
    if norm == "complete":
        return OrderStatus.COMPLETE
    if norm == "rejected":
        return OrderStatus.REJECTED
    if norm == "cancelled" or "cancelled after" in norm:
        return OrderStatus.CANCELLED
    if "trigger" in norm:
        return OrderStatus.TRIGGER_PENDING
    if norm == "open" or "partially executed" in norm:
        return OrderStatus.OPEN
    return OrderStatus.PENDING


class SmartAPIBroker:
    """Live Angel One SmartAPI adapter for BSE Sensex (BFO) with Static IP & OPS compliance."""

    def __init__(
        self,
        broker_config: BrokerConfig,
        risk_config: RiskConfig,
        rate_limiter: TokenBucketRateLimiter,
        deps: SmartAPIDeps | None = None,
    ) -> None:
        self._cfg = broker_config
        self._risk = risk_config
        self._limiter = rate_limiter
        self._read_limiter = TokenBucketRateLimiter(min(4, max(1, risk_config.max_ops)))
        resolved = deps or SmartAPIDeps()
        self._client: SmartConnectClient | None = resolved.smart_client
        self._totp_provider = resolved.totp_provider
        self._ip_fetcher = resolved.ip_fetcher or fetch_public_ipv4
        self._ipv6_fetcher = resolved.ipv6_fetcher or fetch_public_ipv6
        self._auth_lock = threading.Lock()
        self._ws_lock = threading.Lock()
        self._jwt_token = ""
        self._refresh_token = ""
        self._feed_token = ""
        self._last_login_ns = 0
        self._last_order_id: str | None = None
        self._last_ip_check_ns = 0
        self._ws_stop = threading.Event()
        self._ws_thread: threading.Thread | None = None
        self._ws_client: _WsClientProtocol | None = None
        self._ws_token_list: list[dict[str, object]] = []
        self._ws_connected = False
        self._ws_last_msg_ns = 0
        self._ws_last_tick_ns = 0
        self._ws_last_spot_tick_ns = 0
        self._ws_last_option_tick_ns = 0
        self._ws_last_option_activity_ns = 0
        self._ws_reconnects = 0
        self._ws_reconnected_event = threading.Event()
        self._ws_auth_error_event = threading.Event()
        self._emitted_order_states: dict[str, tuple[OrderStatus, int, int]] = {}

    @property
    def is_connected(self) -> bool:
        with self._ws_lock:
            return self._client is not None and bool(self._jwt_token)

    @property
    def last_order_id(self) -> str | None:
        return self._last_order_id

    @property
    def ws_last_tick_ns(self) -> int:
        with self._ws_lock:
            return self._ws_last_tick_ns

    @property
    def ws_last_spot_tick_ns(self) -> int:
        with self._ws_lock:
            return self._ws_last_spot_tick_ns

    @property
    def ws_last_option_tick_ns(self) -> int:
        with self._ws_lock:
            return self._ws_last_option_tick_ns

    @property
    def ws_connected(self) -> bool:
        with self._ws_lock:
            return self._ws_connected

    @property
    def ws_reconnect_count(self) -> int:
        with self._ws_lock:
            return self._ws_reconnects

    def consume_reconnected_flag(self) -> bool:
        if self._ws_reconnected_event.is_set():
            self._ws_reconnected_event.clear()
            return True
        return False

    def _ensure_static_ip(self, *, force: bool = False, allow_echo_blip: bool = False) -> None:
        if not self._risk.require_static_ip_for_live:
            return
        now_ns = time.monotonic_ns()
        interval_ns = round(self._cfg.ip_recheck_interval_sec * 1_000_000_000)
        if (
            not force
            and self._last_ip_check_ns > 0
            and (now_ns - self._last_ip_check_ns) < interval_ns
        ):
            return
        try:
            if self._cfg.use_ipv6_endpoint:
                actual_ip = self._ipv6_fetcher()
                verify_static_ipv6(
                    self._risk.expected_static_ipv6,
                    actual_ip,
                    require_for_live=True,
                )
            else:
                actual_ip = self._ip_fetcher()
                verify_static_ip(self._risk.expected_static_ipv4, actual_ip, require_for_live=True)
        except PermissionError as exc:
            raise BrokerStaticIpError(str(exc)) from exc
        except (ConnectionError, OSError) as exc:
            if allow_echo_blip:
                logger.warning("IP echo blip during open-leg auth refresh; continuing: %s", exc)
                return
            raise BrokerTransientError(f"IP echo check unreachable: {exc}") from exc
        self._last_ip_check_ns = now_ns
        if self._client is not None and actual_ip:
            setattr(self._client, "clientPublicIp", actual_ip)  # noqa: B010

    def connect(self) -> None:
        if not (
            self._cfg.api_key and self._cfg.client_code and self._cfg.pin and self._cfg.totp_secret
        ):
            raise ValueError("BrokerConfig api_key, client_code, pin, and totp_secret are required")
        self._ensure_static_ip(force=True)
        self._login_session_locked()

    @staticmethod
    def reject_proxy_or_custom_ca_env() -> None:
        """Fail closed on proxy env vars and warn on custom CA env vars before SmartAPI login."""
        active_proxies = [
            k for k, v in os.environ.items() if k.lower() in _PROXY_ENV_KEYS_LOWER and v
        ]
        if active_proxies:
            raise BrokerStaticIpError(
                f"Refusing live SmartAPI session with proxy env vars set: "
                f"{','.join(sorted(active_proxies))}"
            )
        active_ca = [
            k for k, v in os.environ.items() if k.lower() in _CUSTOM_CA_ENV_KEYS_LOWER and v
        ]
        if active_ca:
            # Note: Conda sets SSL_CERT_FILE automatically; warn and force trust_env=False below.
            logger.warning(
                "Custom CA env vars detected (%s); forcing trust_env=False / default TLS verify",
                ",".join(sorted(active_ca)),
            )

    def _reject_proxy_or_custom_ca_env(self) -> None:
        if not self._risk.require_static_ip_for_live:
            return
        self.reject_proxy_or_custom_ca_env()

    @staticmethod
    def _disable_client_env_proxies(client: object) -> None:
        for attr in ("reqsession", "session"):
            sess = getattr(client, attr, None)
            if sess is not None and hasattr(sess, "trust_env"):
                sess.trust_env = False
            if sess is not None and hasattr(sess, "proxies"):
                sess.proxies = {}
            if sess is not None and hasattr(sess, "verify"):
                sess.verify = True
            if (
                sess is not None
                and callable(getattr(sess, "request", None))
                and not getattr(sess, "_tj_no_redirect", False)
            ):
                orig_req = sess.request

                def _no_redirect(method: str, url: str, _orig: Any = orig_req, **kw: Any) -> Any:
                    kw.setdefault("allow_redirects", False)
                    return _orig(method, url, **kw)

                sess.request = _no_redirect
                sess._tj_no_redirect = True

    def _login_session_locked(self, *, min_interval_ns: int = 0) -> bool:
        self._reject_proxy_or_custom_ca_env()
        with self._auth_lock:
            if self._ws_stop.is_set() and min_interval_ns > 0:
                return False
            now_ns = time.monotonic_ns()
            if (
                min_interval_ns > 0
                and self._last_login_ns > 0
                and now_ns >= self._last_login_ns
                and (now_ns - self._last_login_ns) < min_interval_ns
            ):
                return False
            _harden_logzero()
            client = self._client
            if client is None:
                smart_mod = importlib.import_module("SmartApi")
                root_url = (
                    "https://apiconnect-v2.angelone.in"
                    if self._cfg.use_ipv6_endpoint
                    else "https://apiconnect.angelone.in"
                )
                client = smart_mod.SmartConnect(
                    api_key=self._cfg.api_key,
                    root=root_url,
                    pool={"pool_connections": 2, "pool_maxsize": 4},
                )
                expected_ip = (
                    self._risk.expected_static_ipv6
                    if self._cfg.use_ipv6_endpoint
                    else self._risk.expected_static_ipv4
                )
                if expected_ip:
                    client.clientPublicIp = expected_ip
                self._disable_client_env_proxies(client)
                _harden_logzero()
                self._client = client

            totp = (
                self._totp_provider(self._cfg.totp_secret)
                if self._totp_provider is not None
                else importlib.import_module("pyotp").TOTP(self._cfg.totp_secret).now()
            )
            try:
                resp = client.generateSession(self._cfg.client_code, self._cfg.pin, totp)
            except Exception as exc:
                raise classify_broker_exception(exc, "generateSession") from exc
            if not isinstance(resp, Mapping) or resp.get("status") is not True:
                raise classify_smartapi_response(resp, "SmartAPI login")
            data = resp.get("data")
            if not isinstance(data, Mapping) or "jwtToken" not in data:
                raise BrokerAuthError("SmartAPI login response missing data/jwtToken payload")
            feed_tok = str(client.getfeedToken())
            with self._ws_lock:
                if self._ws_stop.is_set() and min_interval_ns > 0:
                    return False
                self._jwt_token = str(data["jwtToken"])
                self._refresh_token = str(data.get("refreshToken") or "")
                self._feed_token = feed_tok
            self._last_login_ns = time.monotonic_ns()
            return True

    def refresh_session(self, *, force: bool = False, allow_echo_blip: bool = False) -> bool:
        """Re-authenticate with static-IP check & rate limiting (once per 15s unless forced)."""
        if self._ws_stop.is_set() and not force:
            return False
        self._ensure_static_ip(force=True, allow_echo_blip=allow_echo_blip)
        return self._login_session_locked(min_interval_ns=0 if force else _MIN_RELOGIN_INTERVAL_NS)

    def disconnect(self) -> None:
        with self._ws_lock:
            self._ws_stop.set()
            ws = self._ws_client
            self._ws_client = None
            thread = self._ws_thread
            self._ws_thread = None
        try:
            if ws is not None:
                try:
                    ws.close_connection()
                except Exception as exc:  # noqa: BLE001 — close best-effort
                    logger.warning("Error closing SmartWebSocketV2: %s", exc)
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
                if thread.is_alive() and ws is not None:
                    wsapp = getattr(ws, "wsapp", None)
                    sock = getattr(wsapp, "sock", None)
                    if sock is not None and hasattr(sock, "close"):
                        with contextlib.suppress(OSError):
                            sock.close()
            with self._auth_lock:
                if self._client is not None and self._cfg.client_code:
                    try:
                        self._client.terminateSession(self._cfg.client_code)
                    except Exception as exc:  # noqa: BLE001 — SmartAPIException subclasses Exception
                        logger.warning("Error terminating SmartAPI session: %s", exc)
        finally:
            with self._ws_lock:
                self._jwt_token = ""
                self._refresh_token = ""
                self._feed_token = ""
                self._ws_connected = False

    def limiter_snapshot(self) -> tuple[int, int, int, int]:
        """Return (used_1s, max_ops, waited_total, rejected_total) from the order limiter."""
        return self._limiter.snapshot()

    def _acquire_read(self, *, allow_reserved: bool = False) -> None:
        headroom = 0 if allow_reserved else min(3, max(0, self._limiter.max_ops - 2))
        if not allow_reserved:
            self._read_limiter.acquire_or_raise(max_wait_sec=0.5)
        self._limiter.acquire_or_raise(max_wait_sec=0.5, reserve_headroom=headroom)

    def fetch_order_book(self, *, _allow_reserved: bool = False) -> list[OrderBookRow]:
        if self._client is None:
            return []
        try:
            self._acquire_read(allow_reserved=_allow_reserved)
            resp = self._client.orderBook()
        except Exception as exc:
            raise classify_broker_exception(exc, "orderBook") from exc
        if not isinstance(resp, Mapping) or resp.get("status") is not True:
            raise classify_smartapi_response(resp, "SmartAPI orderBook")
        data = resp.get("data")
        if data is None:
            return []
        if not isinstance(data, list):
            raise BrokerTransientError("SmartAPI orderBook returned non-list data")
        return [cast(OrderBookRow, dict(item)) for item in data if isinstance(item, Mapping)]

    def fetch_trade_book(self) -> list[dict[str, object]]:
        return self._fetch_list_endpoint("tradeBook")

    def fetch_positions(self) -> list[dict[str, object]]:
        return self._fetch_list_endpoint("position")

    def fetch_holdings(self) -> list[dict[str, object]]:
        return self._fetch_list_endpoint("holding")

    def _fetch_list_endpoint(self, method_name: str) -> list[dict[str, object]]:
        if self._client is None:
            return []
        try:
            self._acquire_read()
            resp = getattr(self._client, method_name)()
        except Exception as exc:
            raise classify_broker_exception(exc, method_name) from exc
        if not isinstance(resp, Mapping) or resp.get("status") is not True:
            raise classify_smartapi_response(resp, f"SmartAPI {method_name}")
        data = resp.get("data")
        if data is None:
            return []
        if not isinstance(data, list):
            raise BrokerTransientError(f"SmartAPI {method_name} returned non-list data")
        return [dict(item) for item in data if isinstance(item, Mapping)]

    def fetch_funds(self) -> AccountFunds:
        if self._client is None:
            raise BrokerAuthError("SmartAPIBroker is not connected")
        try:
            self._acquire_read()
            resp = self._client.rmsLimit()
        except Exception as exc:
            raise classify_broker_exception(exc, "rmsLimit") from exc
        if not isinstance(resp, Mapping) or resp.get("status") is not True:
            raise classify_smartapi_response(resp, "SmartAPI rmsLimit")
        data = resp.get("data")
        if not isinstance(data, Mapping):
            raise BrokerTransientError("SmartAPI rmsLimit missing data payload")
        return AccountFunds(
            net_available_paise=_parse_rupee_str_paise(data.get("net")),
            available_cash_paise=_parse_rupee_str_paise(data.get("availablecash")),
            utilized_margin_paise=_parse_rupee_str_paise(data.get("utiliseddebits")),
        )

    def check_static_ip_status(self) -> tuple[bool, str]:
        """Return (matches_expected, current_public_ip) for the active v1/v2 endpoint."""
        if self._cfg.use_ipv6_endpoint:
            actual_v6 = self._ipv6_fetcher() or ""
            expected_v6 = (self._risk.expected_static_ipv6 or "").strip()
            if not actual_v6 or not expected_v6:
                return False, actual_v6
            try:
                match = ipaddress.IPv6Address(actual_v6) == ipaddress.IPv6Address(expected_v6)
            except ipaddress.AddressValueError:
                match = False
            return match, actual_v6

        actual_v4 = self._ip_fetcher().strip()
        expected_v4 = (self._risk.expected_static_ipv4 or "").strip()
        if not actual_v4 or not expected_v4:
            return False, actual_v4
        try:
            match = ipaddress.IPv4Address(actual_v4) == ipaddress.IPv4Address(expected_v4)
        except ipaddress.AddressValueError:
            match = False
        return match, actual_v4

    def fetch_ltp_paise(self, exchange: str, symbol: str, token: str) -> int:
        if self._client is None:
            raise BrokerAuthError("SmartAPIBroker is not connected")
        try:
            self._acquire_read()
            resp = self._client.ltpData(exchange, symbol, token)
        except Exception as exc:
            raise classify_broker_exception(exc, f"ltpData({symbol})") from exc
        if not isinstance(resp, Mapping) or resp.get("status") is not True:
            raise classify_smartapi_response(resp, f"SmartAPI ltpData({symbol})")
        data = resp.get("data")
        if not isinstance(data, Mapping):
            raise BrokerTransientError(f"Missing ltpData payload for {symbol}")
        ltp = _parse_rupee_str_paise(data.get("ltp"))
        if ltp <= 0:
            raise BrokerTransientError(f"Invalid LTP returned for {symbol}")
        return ltp

    def poll_order_updates(self, order_ids: Sequence[str]) -> list[OrderUpdate]:
        if not order_ids or self._client is None:
            return []
        wanted = set(order_ids)
        now_ns = time.monotonic_ns()
        updates: list[OrderUpdate] = []
        for row in self.fetch_order_book():
            oid = str(row.get("orderid") or "")
            if oid not in wanted:
                continue
            upd = self._row_to_order_update(row, oid, now_ns)
            if upd is not None:
                updates.append(upd)
        return updates

    def _row_to_order_update(
        self,
        row: Mapping[str, object],
        oid: str,
        ts_ns: int,
        *,
        force_terminal: bool = False,
    ) -> OrderUpdate | None:
        status = _map_order_status(str(row.get("status") or ""))
        filled_qty = _safe_nonneg_int(row.get("filledshares"))
        variety_str = str(row.get("variety") or "NORMAL").upper()
        ordertype_str = str(row.get("ordertype") or "").upper()
        variety = (
            OrderVariety.STOPLOSS
            if (variety_str == "STOPLOSS" or ordertype_str in ("STOPLOSS_LIMIT", "STOPLOSS_MARKET"))
            else OrderVariety.NORMAL
        )
        is_terminal = status in (OrderStatus.COMPLETE, OrderStatus.REJECTED, OrderStatus.CANCELLED)
        is_partial_open = status is OrderStatus.OPEN and filled_qty > 0
        is_triggered_sl_open = status is OrderStatus.OPEN and variety is OrderVariety.STOPLOSS
        if not is_terminal and not is_partial_open and not is_triggered_sl_open:
            return None
        avg_px = max(0, _parse_rupee_str_paise(row.get("averageprice")))
        key = (status, filled_qty, avg_px)
        prev = self._emitted_order_states.get(oid)
        if not force_terminal and prev == key:
            return None
        # Do not cache zero-price fill snapshots permanently so next poll delivers true price.
        if filled_qty == 0 or avg_px > 0:
            self._emitted_order_states[oid] = key
        return OrderUpdate(
            order_id=oid,
            token=str(row.get("symboltoken") or ""),
            status=status,
            filled_qty=filled_qty,
            avg_price_paise=avg_px,
            ts_ns=ts_ns,
            variety=variety,
            rejection_reason=str(row.get("text") or ""),
        )

    def on_tick(self, tick: Tick) -> list[OrderUpdate]:
        del tick
        return []

    def submit_intent(
        self,
        intent: OrderIntent,
        ts_ns: int,
        *,
        is_entry_roll_cancel: bool = False,
    ) -> list[OrderUpdate]:
        del ts_ns
        self._last_order_id = None
        if self._client is None:
            raise RuntimeError("SmartAPIBroker is not connected")

        prio = intent_priority(intent, is_entry_roll_cancel=is_entry_roll_cancel)
        is_emergency = prio <= 3
        if not is_emergency and not is_entry_roll_cancel:
            self._ensure_static_ip()
        try:
            self._limiter.acquire_with_priority(int(prio))
        except Exception as exc:
            raise classify_broker_exception(exc, "submit_intent") from exc

        if intent.intent_type is IntentType.CANCEL_ORDER:
            return self._cancel_and_verify(intent)
        if intent.intent_type in (IntentType.MODIFY_SL, IntentType.MODIFY_ENTRY):
            self._modify_sl(intent)
            return []
        self._place_order(intent)
        return []

    def _execute_child_intent(self, child: OrderIntent) -> tuple[str | None, list[OrderUpdate]]:
        self._last_order_id = None
        if child.intent_type is IntentType.CANCEL_ORDER:
            upds = self._cancel_and_verify(child)
        elif child.intent_type in (IntentType.MODIFY_SL, IntentType.MODIFY_ENTRY):
            self._modify_sl(child)
            upds = []
        else:
            self._place_order(child)
            upds = []
        return self._last_order_id, upds

    def submit_sliced_intent(
        self,
        intent: OrderIntent,
        ts_ns: int,
        *,
        pace_wait_sec: float = 1.5,
    ) -> SlicedOrderResult:
        """Submit freeze-qty-sliced child orders while pacing under the <10 OPS cap."""
        del ts_ns
        children = slice_intent(intent)
        order_ids: list[str] = []
        updates: list[OrderUpdate] = []
        submitted = 0
        is_emergency = intent.intent_type in (
            IntentType.CANCEL_ORDER,
            IntentType.EXIT_MARKET,
            IntentType.EMERGENCY_UNWIND,
            IntentType.PLACE_SL,
            IntentType.MODIFY_SL,
        )
        for child in children:
            try:
                if not is_emergency:
                    self._ensure_static_ip()
                self._limiter.acquire_or_raise(max_wait_sec=pace_wait_sec)
                oid, child_upds = self._execute_child_intent(child)
            except BrokerAmbiguousOrderError as exc:
                return SlicedOrderResult(
                    order_ids=tuple(order_ids),
                    updates=tuple(updates),
                    requested_qty=intent.qty,
                    submitted_qty=submitted,
                    failed_qty=max(0, intent.qty - submitted - child.qty),
                    error=str(exc),
                    ambiguous_qty=child.qty,
                    error_type=type(exc).__name__,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                return SlicedOrderResult(
                    order_ids=tuple(order_ids),
                    updates=tuple(updates),
                    requested_qty=intent.qty,
                    submitted_qty=submitted,
                    failed_qty=intent.qty - submitted,
                    error=str(exc),
                    error_type=type(exc).__name__,
                )
            if oid:
                order_ids.append(oid)
            updates.extend(child_upds)
            submitted += child.qty

        return SlicedOrderResult(
            order_ids=tuple(order_ids),
            updates=tuple(updates),
            requested_qty=intent.qty,
            submitted_qty=submitted,
            failed_qty=0,
            error=None,
        )

    @staticmethod
    def _validate_cancel_response(resp: object, order_id: str) -> None:
        if not isinstance(resp, Mapping):
            raise classify_smartapi_response(resp, f"cancelOrder({order_id})", is_write=True)
        if resp.get("status") is False:
            classified = classify_smartapi_response(resp, f"cancelOrder({order_id})")
            if isinstance(classified, (BrokerAuthError, BrokerRateLimitError)):
                raise classified
            logger.warning(
                "SmartAPI cancelOrder %s returned status=False: %s",
                order_id,
                resp.get("message", "unknown"),
            )

    def _cancel_and_verify(self, intent: OrderIntent) -> list[OrderUpdate]:
        if not intent.order_id or self._client is None:
            return []
        try:
            resp = self._client.cancelOrder(intent.order_id, intent.variety.value)
        except Exception as exc:
            raise classify_broker_exception(
                exc, f"cancelOrder({intent.order_id})", is_write=True
            ) from exc
        self._validate_cancel_response(resp, intent.order_id)
        self._last_order_id = intent.order_id
        # Single orderBook() fetch per attempt; return terminal state immediately if present.
        for attempt in range(_CANCEL_VERIFY_ATTEMPTS):
            try:
                rows = self.fetch_order_book(_allow_reserved=True)
            except BrokerRateLimitError as exc:
                raise BrokerAmbiguousOrderError(
                    f"Cancel verify rate-limited for {intent.order_id}; reconcile before retry"
                ) from exc
            matching = [r for r in rows if str(r.get("orderid") or "") == intent.order_id]
            if matching:
                upd = self._row_to_order_update(
                    matching[0],
                    intent.order_id,
                    time.monotonic_ns(),
                    force_terminal=True,
                )
                if upd is not None and upd.status in (
                    OrderStatus.COMPLETE,
                    OrderStatus.CANCELLED,
                    OrderStatus.REJECTED,
                ):
                    return [upd]
            if attempt + 1 < _CANCEL_VERIFY_ATTEMPTS:
                time.sleep(_CANCEL_VERIFY_SLEEP_SEC)
        raise BrokerTransientError(
            f"Cancel for order {intent.order_id} not confirmed terminal; refusing blind exit"
        )

    @staticmethod
    def _validate_order_intent(intent: OrderIntent) -> None:
        validate_bfo_order_intent(intent)

    def _modify_sl(self, intent: OrderIntent) -> None:
        if not intent.order_id or self._client is None:
            raise ValueError("MODIFY_SL requires a non-empty order_id")
        self._validate_order_intent(intent)
        params = {
            "variety": intent.variety.value,
            "orderid": intent.order_id,
            "ordertype": intent.order_type.value,
            "producttype": self._cfg.product_type,
            "duration": "DAY",
            "price": _paise_to_rupee_str(intent.price_paise) if intent.price_paise > 0 else "0",
            "triggerprice": (
                _paise_to_rupee_str(intent.trigger_paise) if intent.trigger_paise > 0 else "0"
            ),
            "quantity": str(intent.qty),
            "tradingsymbol": intent.contract.symbol,
            "symboltoken": intent.contract.token,
            "exchange": intent.contract.exchange,
        }
        try:
            resp = self._client.modifyOrder(params)
        except Exception as exc:
            raise classify_broker_exception(exc, "modifyOrder", is_write=True) from exc
        if not isinstance(resp, Mapping) or resp.get("status") is not True:
            raise classify_smartapi_response(resp, "SmartAPI modifyOrder", is_write=True)
        self._last_order_id = intent.order_id

    def _place_order(self, intent: OrderIntent) -> None:
        if self._client is None:
            raise BrokerAuthError("SmartAPIBroker is not connected")
        self._validate_order_intent(intent)
        order_tag = (intent.order_tag or _ORDER_TAG)[:19]
        params = {
            "variety": intent.variety.value,
            "tradingsymbol": intent.contract.symbol,
            "symboltoken": intent.contract.token,
            "transactiontype": intent.transaction_type.value,
            "exchange": intent.contract.exchange,
            "ordertype": intent.order_type.value,
            "producttype": self._cfg.product_type,
            "duration": "DAY",
            "quantity": str(intent.qty),
            "price": _paise_to_rupee_str(intent.price_paise) if intent.price_paise > 0 else "0",
            "triggerprice": (
                _paise_to_rupee_str(intent.trigger_paise) if intent.trigger_paise > 0 else "0"
            ),
            "squareoff": "0",
            "stoploss": "0",
            "ordertag": order_tag,
        }
        full_fn = getattr(self._client, "placeOrderFullResponse", None)
        if callable(full_fn):
            try:
                resp = full_fn(params)
            except Exception as exc:
                raise classify_broker_exception(exc, "placeOrder", is_write=True) from exc
            if not isinstance(resp, Mapping):
                raise BrokerAmbiguousOrderError("SmartAPI placeOrder returned non-mapping payload")
            if resp.get("status") is not True:
                raise classify_smartapi_response(resp, "SmartAPI placeOrder", is_write=True)
            data = resp.get("data")
            raw_oid = data.get("orderid") if isinstance(data, Mapping) else None
        else:
            try:
                raw_oid = self._client.placeOrder(params)
            except Exception as exc:
                raise classify_broker_exception(exc, "placeOrder", is_write=True) from exc
        if not isinstance(raw_oid, str) or not raw_oid.strip():
            raise BrokerAmbiguousOrderError(
                f"SmartAPI placeOrder returned invalid order id: {type(raw_oid).__name__}"
            )
        self._last_order_id = raw_oid.strip()

    def start_websocket(
        self,
        bfo_tokens: list[str],
        tick_queue: queue.SimpleQueue[Tick],
        ist_sec_provider: Callable[[], int],
        bse_cm_spot_token: str | None = None,
        depth_callback: (
            Callable[[str, tuple[DepthLevel, ...], tuple[DepthLevel, ...]], None] | None
        ) = None,
        *,
        nse_vix_token: str | None = None,
        vix_callback: Callable[[Tick], None] | None = None,
    ) -> None:
        """Pump SmartWebSocketV2 ticks & embedded 5-level depth into consumer."""
        with self._ws_lock:
            has_tokens = bool(self._jwt_token and self._feed_token)
            already_alive = self._ws_thread is not None and self._ws_thread.is_alive()
        if not has_tokens:
            raise BrokerAuthError("Cannot start WebSocket before connect() establishes tokens")
        if already_alive:
            return

        ws_cls = importlib.import_module("SmartApi.smartWebSocketV2").SmartWebSocketV2
        self._ws_stop.clear()
        self._ws_auth_error_event.clear()
        self._ws_reconnected_event.clear()
        token_list: list[dict[str, object]] = [{"exchangeType": 4, "tokens": list(bfo_tokens)}]
        if bse_cm_spot_token:
            token_list.append({"exchangeType": 3, "tokens": [bse_cm_spot_token]})
        if nse_vix_token:
            token_list.append({"exchangeType": 1, "tokens": [nse_vix_token]})
        with self._ws_lock:
            self._ws_token_list = token_list
            self._ws_last_msg_ns = 0
            self._ws_last_tick_ns = 0
            self._ws_last_spot_tick_ns = 0
            self._ws_last_option_tick_ns = 0
            self._ws_last_option_activity_ns = time.monotonic_ns()
            thread = threading.Thread(
                target=self._run_ws_loop,
                args=(
                    ws_cls,
                    token_list,
                    tick_queue,
                    ist_sec_provider,
                    depth_callback,
                    nse_vix_token,
                    vix_callback,
                ),
                name="smartapi-ws",
                daemon=True,
            )
            self._ws_thread = thread
        thread.start()

    @staticmethod
    def _extract_ws_tokens_by_exchange(
        token_list: Sequence[Mapping[str, object]],
    ) -> tuple[list[str], list[str], list[str]]:
        bfo: list[str] = []
        spot: list[str] = []
        nse: list[str] = []
        for entry in token_list:
            raw = entry.get("tokens")
            if not isinstance(raw, list):
                continue
            exch = entry.get("exchangeType")
            toks = [str(t) for t in raw]
            if exch == 4:
                bfo = toks
            elif exch == 3:
                spot = toks
            elif exch == 1:
                nse = toks
        return bfo, spot, nse

    def set_subscriptions(
        self,
        bfo_tokens: Sequence[str],
        bse_cm_spot_token: str | None = None,
    ) -> None:
        """Merge additional BFO tokens into active WS subscriptions without dropping open legs."""
        with self._ws_lock:
            existing_bfo, existing_spot, existing_nse = self._extract_ws_tokens_by_exchange(
                self._ws_token_list
            )
            added_bfo = [t for t in dict.fromkeys(bfo_tokens) if t and t not in existing_bfo]
            new_list: list[dict[str, object]] = [
                {"exchangeType": 4, "tokens": [*existing_bfo, *added_bfo]}
            ]
            added_spot = (
                [bse_cm_spot_token]
                if (bse_cm_spot_token and bse_cm_spot_token not in existing_spot)
                else []
            )
            spot_toks = [bse_cm_spot_token] if bse_cm_spot_token else existing_spot
            if spot_toks:
                new_list.append({"exchangeType": 3, "tokens": spot_toks})
            if existing_nse:
                new_list.append({"exchangeType": 1, "tokens": existing_nse})
            delta_list: list[dict[str, object]] = []
            if added_bfo:
                delta_list.append({"exchangeType": 4, "tokens": added_bfo})
            if added_spot:
                delta_list.append({"exchangeType": 3, "tokens": added_spot})
            self._ws_token_list = new_list
            ws = self._ws_client if (self._ws_connected and delta_list) else None
        if ws is not None:
            try:
                ws.subscribe(correlation_id="tjstrangle", mode=3, token_list=delta_list)
            except Exception as exc:  # noqa: BLE001 — reconnect loop re-subscribes
                logger.warning("Dynamic WS subscribe failed: %s", exc)

    def check_ws_watchdog(
        self,
        now_ist_sec: int,
        now_ns: int,
        *,
        require_option_ticks: bool = False,
    ) -> bool:
        """Force recycle of a silent half-open WebSocket during market hours."""
        if not is_market_hours_ist(now_ist_sec) or self._ws_stop.is_set():
            return False
        with self._ws_lock:
            last_tick = self._ws_last_tick_ns
            last_msg = self._ws_last_msg_ns
            last_opt = self._ws_last_option_tick_ns
            last_opt_act = self._ws_last_option_activity_ns
            ws = self._ws_client
        # Track tick staleness independently from pong keepalives during market hours.
        last_activity = last_tick if last_tick > 0 else last_msg
        stale_ns = round(self._cfg.ws_stale_timeout_sec * 1_000_000_000)
        general_stale = last_activity > 0 and (
            now_ns >= last_activity and (now_ns - last_activity) >= stale_ns
        )
        opt_ref = last_opt if last_opt > 0 else last_opt_act
        option_stale = (
            require_option_ticks
            and opt_ref > 0
            and now_ns >= opt_ref
            and (now_ns - opt_ref) >= stale_ns
        )
        if not general_stale and not option_stale:
            return False
        if ws is None:
            return False
        silent_ref = opt_ref if (option_stale and not general_stale) else last_activity
        stream_label = "BFO option stream" if (option_stale and not general_stale) else "feed"
        logger.warning(
            "SmartWebSocketV2 %s silent for %.1fs during market hours; forcing reconnect",
            stream_label,
            max(0, now_ns - silent_ref) / 1_000_000_000,
        )
        try:
            ws.close_connection()
        except Exception as exc:  # noqa: BLE001 — watchdog close best-effort
            logger.warning("WS watchdog close error: %s", exc)
        return True

    @staticmethod
    def _validate_ws_endpoint_and_headers(root_uri: str, headers: dict[str, str]) -> None:
        parts = urllib.parse.urlsplit(root_uri)
        if (
            parts.scheme != "wss"
            or parts.hostname != "smartapisocket.angelone.in"
            or parts.port not in (None, 443)
            or parts.username is not None
            or parts.password is not None
        ):
            raise ValueError(f"Refusing untrusted WebSocket endpoint: {root_uri!r}")
        for hk, hv in headers.items():
            if any(ch in hv for ch in ("\r", "\n", "\x00")):
                raise ValueError(f"Refusing WS header {hk!r} containing control characters")

    def _connect_verified_ws(self, sws: _WsClientProtocol) -> None:
        """Connect SmartWebSocketV2 with strict TLSv1.2+, allowlist & header CRLF guards."""
        ws_mod = importlib.import_module("websocket")
        root_uri = str(getattr(sws, "ROOT_URI", "wss://smartapisocket.angelone.in/smart-stream"))
        hb_interval = int(getattr(sws, "HEART_BEAT_INTERVAL", 10))
        with self._ws_lock:
            jwt_tok = self._jwt_token
            feed_tok = self._feed_token
        headers = {
            "Authorization": jwt_tok,
            "x-api-key": self._cfg.api_key,
            "x-client-code": self._cfg.client_code,
            "x-feed-token": feed_tok,
        }
        self._validate_ws_endpoint_and_headers(root_uri, headers)
        ssl_ctx = ssl.create_default_context()
        ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2

        def _note_auth_err(detail: object, close_code: object = None) -> None:
            if close_code in (1008, 4001, 4003):
                self._ws_auth_error_event.set()
                return
            txt = str(detail)
            if _WS_AUTH_RE.search(txt):
                self._ws_auth_error_event.set()

        def _bridge_close(ws: object, code: object = None, msg: object = None) -> None:
            with self._ws_lock:
                self._ws_connected = False
            _note_auth_err(msg or "", close_code=code)
            sws.on_close(ws, code, msg)

        def _bridge_error(ws: object, error: object = None) -> None:
            with self._ws_lock:
                self._ws_connected = False
            _note_auth_err(error)
            sws.on_error(ws, error)
            try:
                sws.close_connection()
            except Exception as exc:  # noqa: BLE001 — close must not mask WS error
                logger.warning("Error closing WS inside error handler: %s", exc)

        def _bridge_pong(_ws: object, _msg: object = None) -> None:
            with self._ws_lock:
                self._ws_last_msg_ns = time.monotonic_ns()
            cb = getattr(sws, "_on_pong", None)
            if callable(cb):
                cb(_ws, _msg)

        wsapp = ws_mod.WebSocketApp(
            root_uri,
            header=headers,
            on_open=getattr(sws, "_on_open", None),
            on_error=_bridge_error,
            on_close=_bridge_close,
            on_data=getattr(sws, "_on_data", None),
            on_ping=getattr(sws, "_on_ping", None),
            on_pong=_bridge_pong,
        )
        sws.wsapp = wsapp
        ping_timeout = min(self._cfg.ws_ping_timeout_sec, max(1.0, hb_interval - 1.0))
        wsapp.run_forever(
            sslopt={"cert_reqs": ssl.CERT_REQUIRED, "context": ssl_ctx},
            ping_interval=hb_interval,
            ping_timeout=ping_timeout,
            http_proxy_host=None,
            http_no_proxy=["*"],
            proxy_type=None,
        )

    def _handle_ws_message(
        self,
        msg: Mapping[str, object],
        tick_queue: queue.SimpleQueue[Tick],
        ist_sec_provider: Callable[[], int],
        depth_callback: (
            Callable[[str, tuple[DepthLevel, ...], tuple[DepthLevel, ...]], None] | None
        ),
        nse_vix_token: str | None = None,
        vix_callback: Callable[[Tick], None] | None = None,
    ) -> None:
        try:
            if not isinstance(msg, Mapping) or self._ws_stop.is_set():
                return
            now_ns = time.monotonic_ns()
            exch_str = str(msg.get("exchange_type") or "")
            raw_tok = str(msg.get("token") or "").strip().strip('"')
            is_vix = nse_vix_token is not None and raw_tok == nse_vix_token
            if is_vix:
                vix_tick = parse_ws_quote(msg, now_ns, ist_sec_provider())
                if vix_tick is not None and vix_callback is not None and not self._ws_stop.is_set():
                    try:
                        vix_callback(vix_tick)
                    except Exception as cb_exc:  # noqa: BLE001 — isolate VIX callback from BFO WS
                        logger.warning("VIX callback failed (isolated from BFO WS): %s", cb_exc)
                return
            with self._ws_lock:
                self._ws_last_msg_ns = now_ns
            if depth_callback is not None:
                depth = extract_ws_depth(msg)
                if depth is not None:
                    depth_callback(depth[0], depth[1], depth[2])
            tick = parse_ws_quote(msg, now_ns, ist_sec_provider())
            if tick is not None and not self._ws_stop.is_set():
                with self._ws_lock:
                    self._ws_last_tick_ns = now_ns
                    if exch_str == "3" or tick.token == "99919000":  # noqa: S105
                        self._ws_last_spot_tick_ns = now_ns
                    else:
                        self._ws_last_option_tick_ns = now_ns
                        self._ws_last_option_activity_ns = now_ns
                tick_queue.put(tick)
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            logger.warning("Malformed WS tick dropped: %s", exc)

    def _build_ws_client(
        self,
        ws_cls: Callable[..., _WsClientProtocol],
        default_tokens: list[dict[str, object]],
        on_data: Callable[[object, Mapping[str, object]], None],
    ) -> tuple[_WsClientProtocol, list[dict[str, object]]]:
        _harden_logzero()
        with self._ws_lock:
            jwt_tok = self._jwt_token
            feed_tok = self._feed_token
            active_tokens = list(self._ws_token_list or default_tokens)
        sws = ws_cls(
            jwt_tok, self._cfg.api_key, self._cfg.client_code, feed_tok, max_retry_attempt=0
        )
        # SmartWebSocketV2.__init__ re-attaches logzero INFO logfile; disable again.
        _harden_logzero()
        # Prevent class-level dict bleed across reconnects in smartapi-python 1.5.5.
        sws.input_request_dict = {}
        with self._ws_lock:
            self._ws_client = sws
        sws.on_data = on_data
        sws.on_error = lambda _ws, error=None: logger.warning("SmartWebSocketV2 error: %s", error)
        sws.on_close = lambda _ws, code=None, reason=None: logger.info(
            "SmartWebSocketV2 closed (code=%s, reason=%s)", code, reason
        )
        return sws, active_tokens

    def _maybe_refresh_ws_session(self) -> None:
        if not self._ws_auth_error_event.is_set():
            return
        self._ws_auth_error_event.clear()
        try:
            if self.refresh_session():
                logger.warning("SmartWebSocketV2 refreshed JWT/feed tokens before retry")
        except Exception as exc:  # noqa: BLE001 — keep WS loop alive for next retry
            logger.warning("WS session refresh failed: %s", exc)

    def _connect_ws_attempt(
        self,
        sws: _WsClientProtocol,
        token_list: list[dict[str, object]],
        ever_opened: bool,
    ) -> tuple[bool, int]:
        opened_ns = 0

        def _on_open(_ws: object, c: _WsClientProtocol = sws) -> None:
            nonlocal ever_opened, opened_ns
            opened_ns = time.monotonic_ns()
            with self._ws_lock:
                self._ws_last_msg_ns = opened_ns
                self._ws_connected = True
                if ever_opened:
                    self._ws_reconnects += 1
                    self._ws_reconnected_event.set()
                toks = list(self._ws_token_list or token_list)
            ever_opened = True
            try:
                c.subscribe(correlation_id="tjstrangle", mode=3, token_list=toks)
            except Exception as exc:  # noqa: BLE001 — subscribe failure triggers reconnect
                logger.warning("SmartWebSocketV2 subscribe error: %s", exc)
                c.close_connection()

        sws.on_open = _on_open
        self._connect_verified_ws(sws)
        return ever_opened, opened_ns

    def _run_ws_loop(
        self,
        ws_cls: Callable[..., _WsClientProtocol],
        token_list: list[dict[str, object]],
        tick_queue: queue.SimpleQueue[Tick],
        ist_sec_provider: Callable[[], int],
        depth_callback: (
            Callable[[str, tuple[DepthLevel, ...], tuple[DepthLevel, ...]], None] | None
        ) = None,
        nse_vix_token: str | None = None,
        vix_callback: Callable[[Tick], None] | None = None,
    ) -> None:
        backoff = self._cfg.ws_reconnect_base_sec
        ever_opened = False

        def _on_data(_ws: object, msg: Mapping[str, object]) -> None:
            self._handle_ws_message(
                msg,
                tick_queue,
                ist_sec_provider,
                depth_callback,
                nse_vix_token=nse_vix_token,
                vix_callback=vix_callback,
            )

        while not self._ws_stop.is_set():
            self._maybe_refresh_ws_session()
            sws, _ = self._build_ws_client(ws_cls, token_list, _on_data)
            with self._ws_lock:
                if self._ws_stop.is_set():
                    self._ws_client = None
                    break
            opened_ns = 0
            try:
                ever_opened, opened_ns = self._connect_ws_attempt(sws, token_list, ever_opened)
            except Exception:
                logger.exception("SmartWebSocketV2 disconnected; retrying in %.1fs", backoff)
            finally:
                with self._ws_lock:
                    self._ws_connected = False
            if opened_ns > 0 and (time.monotonic_ns() - opened_ns) >= _WS_STABLE_OPEN_NS:
                backoff = self._cfg.ws_reconnect_base_sec
            if self._ws_stop.wait(backoff * (0.8 + 0.4 * _RNG.random())):
                break
            backoff = min(backoff * 2.0, self._cfg.ws_reconnect_max_sec)


def _attach_submitted_id(
    engine: StrangleEngine,
    state: StrangleState,
    intent: OrderIntent,
    oid: str | None,
    ts_ns: int = -1,
) -> StrangleState:
    if oid is None:
        return state
    if intent.intent_type is IntentType.PLACE_ENTRY:
        return engine.attach_order_id(
            state, intent.leg_side, oid, OrderSlot.ENTRY, sent_ts_ns=ts_ns
        )
    if intent.intent_type is IntentType.PLACE_SL:
        return engine.attach_order_id(state, intent.leg_side, oid, OrderSlot.SL, sent_ts_ns=ts_ns)
    if intent.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
        return engine.attach_order_id(state, intent.leg_side, oid, OrderSlot.EXIT, sent_ts_ns=ts_ns)
    return state


def _is_leg_already_closed(state: StrangleState, leg_side: OptionType) -> bool:
    leg = state.ce_leg if leg_side is OptionType.CE else state.pe_leg
    return leg is not None and leg.status is LegStatus.CLOSED


def _prepare_followup_intents(
    state: StrangleState,
    followups: tuple[OrderIntent, ...],
    outer_exit_legs: frozenset[OptionType],
    tag_intent: Callable[[StrangleState, OrderIntent], tuple[StrangleState, OrderIntent]] | None,
) -> tuple[StrangleState, list[OrderIntent]]:
    kept: list[OrderIntent] = []
    cur = state
    for raw_followup in followups:
        # Defer nested exit followups when the outer batch already carries an exit for this leg.
        if (
            raw_followup.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND)
            and raw_followup.leg_side in outer_exit_legs
        ):
            continue
        tagged = raw_followup
        if tag_intent is not None:
            cur, tagged = tag_intent(cur, raw_followup)
        kept.append(tagged)
    return cur, kept


def _apply_immediate_update(
    engine: StrangleEngine,
    broker: BrokerAdapter,
    state: StrangleState,
    upd: OrderUpdate,
    ts_ns: int,
    on_state_step: Callable[[StrangleState], object] | None,
    failures: list[tuple[OrderIntent, Exception]],
    *,
    tag_intent: Callable[[StrangleState, OrderIntent], tuple[StrangleState, OrderIntent]]
    | None = None,
    outer_exit_legs: frozenset[OptionType] = frozenset(),
    blocked_exit_legs: set[OptionType] | None = None,
) -> StrangleState:
    state, followups = engine.on_order_update(state, upd)
    if on_state_step is not None:
        on_state_step(state)
    if not followups:
        return state
    state, kept_followups = _prepare_followup_intents(state, followups, outer_exit_legs, tag_intent)
    if not kept_followups:
        return state
    if tag_intent is not None and on_state_step is not None:
        on_state_step(state)
    state, nested = dispatch_intents_safe(
        engine,
        broker,
        state,
        tuple(kept_followups),
        ts_ns,
        on_state_step,
        tag_intent=tag_intent,
    )
    if blocked_exit_legs is not None:
        for failed_int, _ in nested:
            if failed_int.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
                blocked_exit_legs.add(failed_int.leg_side)
    failures.extend(nested)
    return state


def _live_leg_for_exit(state: StrangleState, intent: OrderIntent) -> OrderIntent | None:
    leg = state.ce_leg if intent.leg_side is OptionType.CE else state.pe_leg
    if leg is None or leg.status is LegStatus.CLOSED or leg.qty <= 0:
        return None
    if leg.exit_order_id is not None:
        return None
    if leg.qty < intent.qty:
        return OrderIntent(
            intent_type=intent.intent_type,
            leg_side=intent.leg_side,
            contract=intent.contract,
            transaction_type=intent.transaction_type,
            variety=intent.variety,
            order_type=intent.order_type,
            qty=leg.qty,
            price_paise=intent.price_paise,
            trigger_paise=intent.trigger_paise,
            order_id=intent.order_id,
            reason=intent.reason,
            order_tag=intent.order_tag,
        )
    return intent


def _mark_pending_cancel(
    state: StrangleState,
    leg_side: OptionType,
    order_id: str | None,
    ts_ns: int,
    reason: str,
) -> StrangleState:
    if not order_id:
        return state
    leg = state.ce_leg if leg_side is OptionType.CE else state.pe_leg
    if leg is None:
        return state
    parsed_reason = (
        ExitReason(reason) if reason in ExitReason._value2member_map_ else leg.pending_cancel_reason
    )
    updated = replace(
        leg,
        pending_cancel_order_id=order_id,
        pending_cancel_sent_ns=(
            leg.pending_cancel_sent_ns
            if (leg.pending_cancel_order_id == order_id and leg.pending_cancel_sent_ns >= 0)
            else ts_ns
        ),
        pending_cancel_reason=parsed_reason,
    )
    return (
        replace(state, ce_leg=updated)
        if leg_side is OptionType.CE
        else replace(state, pe_leg=updated)
    )


def _handle_cancel_updates(
    engine: StrangleEngine,
    broker: BrokerAdapter,
    state: StrangleState,
    exec_intent: OrderIntent,
    upds: list[OrderUpdate],
    ts_ns: int,
    on_state_step: Callable[[StrangleState], object] | None,
    unconfirmed_cancel_legs: set[OptionType],
    failures: list[tuple[OrderIntent, Exception]],
    *,
    tag_intent: Callable[[StrangleState, OrderIntent], tuple[StrangleState, OrderIntent]]
    | None = None,
    outer_exit_legs: frozenset[OptionType] = frozenset(),
    on_cancel_update: Callable[[OrderUpdate], bool] | None = None,
) -> StrangleState:
    # A terminal/partial fill lacking avg_price_paise cannot shrink leg.qty safely:
    # treat as unconfirmed so outer EXIT_MARKET never sells already-filled shares.
    zero_price_fill = any(u.filled_qty > 0 and u.avg_price_paise <= 0 for u in upds)
    terminal_seen = (not zero_price_fill) and any(
        u.status in (OrderStatus.CANCELLED, OrderStatus.COMPLETE, OrderStatus.REJECTED)
        for u in upds
    )
    if not terminal_seen:
        unconfirmed_cancel_legs.add(exec_intent.leg_side)
        state = _mark_pending_cancel(
            state, exec_intent.leg_side, exec_intent.order_id, ts_ns, exec_intent.reason
        )
        if on_state_step is not None:
            on_state_step(state)
    for upd in upds:
        if on_cancel_update is not None and on_cancel_update(upd):
            continue
        # Apply CANCELLED (even 0-filled) immediately before any EXIT_MARKET runs.
        state = _apply_immediate_update(
            engine,
            broker,
            state,
            upd,
            ts_ns,
            on_state_step,
            failures,
            tag_intent=tag_intent,
            outer_exit_legs=outer_exit_legs,
            blocked_exit_legs=unconfirmed_cancel_legs,
        )
    return state


def _prepare_dispatch_intent(
    state: StrangleState,
    raw_intent: OrderIntent,
    unconfirmed_cancel_legs: set[OptionType],
) -> OrderIntent | None:
    if raw_intent.intent_type not in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
        return raw_intent
    if raw_intent.leg_side in unconfirmed_cancel_legs:
        return None
    return _live_leg_for_exit(state, raw_intent)


def _record_dispatch_exception(
    state: StrangleState,
    exec_intent: OrderIntent,
    exc: Exception,
    ts_ns: int,
    on_state_step: Callable[[StrangleState], object] | None,
    unconfirmed_cancel_legs: set[OptionType],
    failures: list[tuple[OrderIntent, Exception]],
) -> tuple[StrangleState, bool]:
    abort_entries = False
    if exec_intent.intent_type is IntentType.CANCEL_ORDER:
        unconfirmed_cancel_legs.add(exec_intent.leg_side)
        state = _mark_pending_cancel(
            state, exec_intent.leg_side, exec_intent.order_id, ts_ns, exec_intent.reason
        )
        if on_state_step is not None:
            on_state_step(state)
    elif exec_intent.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
        unconfirmed_cancel_legs.add(exec_intent.leg_side)
    elif exec_intent.intent_type is IntentType.PLACE_ENTRY and isinstance(
        exc, (BrokerAmbiguousOrderError, BrokerStaticIpError)
    ):
        abort_entries = True
    failures.append((exec_intent, exc))
    return state, abort_entries


def _submit_intent_with_roll_flag(
    broker: BrokerAdapter,
    intent: OrderIntent,
    ts_ns: int,
    *,
    is_entry_roll_cancel: bool,
) -> list[OrderUpdate]:
    if is_entry_roll_cancel and intent.intent_type is IntentType.CANCEL_ORDER:
        submit_fn: Any = broker.submit_intent
        if "is_entry_roll_cancel" in inspect.signature(submit_fn).parameters:
            return cast(
                list[OrderUpdate],
                submit_fn(intent, ts_ns, is_entry_roll_cancel=True),
            )
    return broker.submit_intent(intent, ts_ns)


def dispatch_intents_safe(
    engine: StrangleEngine,
    broker: BrokerAdapter,
    state: StrangleState,
    intents: tuple[OrderIntent, ...],
    ts_ns: int = 0,
    on_state_step: Callable[[StrangleState], object] | None = None,
    *,
    tag_intent: Callable[[StrangleState, OrderIntent], tuple[StrangleState, OrderIntent]]
    | None = None,
    on_cancel_update: Callable[[OrderUpdate], bool] | None = None,
    is_entry_roll_cancel: bool = False,
) -> tuple[StrangleState, list[tuple[OrderIntent, Exception]]]:
    """Execute intents safely: isolate per-leg failures & never blind-exit unconfirmed cancels."""
    failures: list[tuple[OrderIntent, Exception]] = []
    unconfirmed_cancel_legs: set[OptionType] = set()
    deferred: list[OrderUpdate] = []
    outer_exit_legs = frozenset(
        i.leg_side
        for i in intents
        if i.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND)
    )

    abort_remaining_entries = False
    for raw_intent in intents:
        if abort_remaining_entries and raw_intent.intent_type is IntentType.PLACE_ENTRY:
            continue
        exec_intent = _prepare_dispatch_intent(state, raw_intent, unconfirmed_cancel_legs)
        if exec_intent is None:
            continue
        try:
            upds = _submit_intent_with_roll_flag(
                broker,
                exec_intent,
                ts_ns,
                is_entry_roll_cancel=is_entry_roll_cancel,
            )
        except Exception as exc:  # noqa: BLE001 — isolate per-leg failure (no sibling abort)
            state, stop_entries = _record_dispatch_exception(
                state, exec_intent, exc, ts_ns, on_state_step, unconfirmed_cancel_legs, failures
            )
            abort_remaining_entries = abort_remaining_entries or stop_entries
            continue

        state = _attach_submitted_id(engine, state, exec_intent, broker.last_order_id, ts_ns)
        if on_state_step is not None:
            on_state_step(state)
        if exec_intent.intent_type is IntentType.CANCEL_ORDER:
            state = _handle_cancel_updates(
                engine,
                broker,
                state,
                exec_intent,
                upds,
                ts_ns,
                on_state_step,
                unconfirmed_cancel_legs,
                failures,
                tag_intent=tag_intent,
                outer_exit_legs=outer_exit_legs,
                on_cancel_update=on_cancel_update,
            )
            continue
        deferred.extend(upds)

    for upd in deferred:
        state = _apply_immediate_update(
            engine,
            broker,
            state,
            upd,
            ts_ns,
            on_state_step,
            failures,
            tag_intent=tag_intent,
            blocked_exit_legs=unconfirmed_cancel_legs,
        )
    return state, failures


def dispatch_intents(
    engine: StrangleEngine,
    broker: BrokerAdapter,
    state: StrangleState,
    intents: tuple[OrderIntent, ...],
    ts_ns: int = 0,
    on_state_step: Callable[[StrangleState], object] | None = None,
) -> StrangleState:
    """Execute intents via broker, preventing naked double-exits and stale partial qtys."""
    state, failures = dispatch_intents_safe(
        engine, broker, state, intents, ts_ns=ts_ns, on_state_step=on_state_step
    )
    if failures:
        raise failures[0][1]
    return state
