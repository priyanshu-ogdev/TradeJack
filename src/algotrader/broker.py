from __future__ import annotations

import importlib
import logging
import math
import queue
import threading
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from algotrader.config import BrokerConfig, CostConfig, RiskConfig
from algotrader.costs import apply_slippage_paise
from algotrader.models import (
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
from algotrader.risk_guard import (
    TokenBucketRateLimiter,
    fetch_public_ipv4,
    fetch_public_ipv6,
    verify_static_ip,
    verify_static_ipv6,
)
from algotrader.state_store import OrderBookRow

if TYPE_CHECKING:
    from algotrader.strategy import StrangleEngine

logger = logging.getLogger(__name__)


class SmartConnectClient(Protocol):
    def generateSession(
        self, client_code: str, pin: str, totp: str, /
    ) -> Mapping[str, object]: ...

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


class _WsClientProtocol(Protocol):
    on_data: Callable[[object, Mapping[str, object]], None]
    on_open: Callable[[object], None]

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


_SCRIP_MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
_MAX_SCRIP_DOWNLOAD_BYTES = 250 * 1024 * 1024


def download_scrip_master(dest_path: str | Path, timeout_sec: float = 20.0) -> Path:
    """Download Angel One OpenAPIScripMaster JSON safely to local disk."""
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(_SCRIP_MASTER_URL, timeout=timeout_sec) as resp:
        raw = resp.read(_MAX_SCRIP_DOWNLOAD_BYTES + 1)
    if len(raw) > _MAX_SCRIP_DOWNLOAD_BYTES:
        raise ValueError("Downloaded ScripMaster exceeds size limit")
    target.write_bytes(raw)
    return target


def _paise_to_rupee_str(paise: int) -> str:
    return f"{paise / 100.0:.2f}"


def _parse_rupee_str_paise(raw_val: object) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return 0
    text = str(raw_val).strip()
    if not text:
        return 0
    val = float(text)
    return round(val * 100.0) if math.isfinite(val) else 0


def _parse_price_paise(raw_val: object) -> int | None:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, int):
        return raw_val if raw_val > 0 else None
    if isinstance(raw_val, float):
        if not math.isfinite(raw_val) or raw_val <= 0.0:
            return None
        return round(raw_val * 100.0)
    if isinstance(raw_val, str):
        stripped = raw_val.strip()
        if not stripped:
            return None
        if "." in stripped:
            parsed = float(stripped)
            return round(parsed * 100.0) if math.isfinite(parsed) and parsed > 0 else None
        parsed_int = int(stripped)
        return parsed_int if parsed_int > 0 else None
    return None


def parse_ws_tick_paise(message: Mapping[str, object]) -> tuple[str, int] | None:
    """Extract (token, ltp_paise) from Angel One SmartWebSocketV2 tick payload."""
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


def _best_depth_price_paise(depth_list: object) -> int:
    if not isinstance(depth_list, list) or not depth_list:
        return 0
    top = depth_list[0]
    if not isinstance(top, Mapping):
        return 0
    return _parse_price_paise(top.get("price")) or 0


def parse_ws_quote(
    message: Mapping[str, object],
    ts_ns: int,
    ist_sec: int,
) -> Tick | None:
    """Parse SmartWebSocketV2 payload into Tick, preserving best bid/ask if present."""
    parsed = parse_ws_tick_paise(message)
    if parsed is None:
        return None
    token, ltp_paise = parsed
    bid_paise = _best_depth_price_paise(message.get("best_5_buy_data"))
    ask_paise = _best_depth_price_paise(message.get("best_5_sell_data"))
    return Tick(
        token=token,
        ltp_paise=ltp_paise,
        bid_paise=bid_paise,
        ask_paise=ask_paise,
        ts_ns=ts_ns,
        ist_sec_of_day=ist_sec,
    )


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
    trigger_paise: int
    limit_paise: int


class PaperBroker:
    """Realistic tick-driven paper simulator with slippage and SL-L gap-skip behavior."""

    def __init__(self, cost_config: CostConfig) -> None:
        self._costs = cost_config
        self._seq = 0
        self._last_order_id: str | None = None
        self._last_ticks: dict[str, Tick] = {}
        self._open_stops: dict[str, _PaperStopOrder] = {}
        self._order_book: list[OrderBookRow] = []

    @property
    def last_order_id(self) -> str | None:
        return self._last_order_id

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
        oid = f"{prefix}_{self._seq}"
        self._last_order_id = oid
        return oid

    def _fill_price(self, intent: OrderIntent) -> int | None:
        tick = self._last_ticks.get(intent.contract.token)
        if tick is None:
            if intent.price_paise <= 0:
                raise RuntimeError(f"No market tick cached for token {intent.contract.token}")
            base = intent.price_paise
        elif intent.transaction_type is Side.BUY:
            base = tick.ask_paise if tick.ask_paise > 0 else tick.ltp_paise
        else:
            base = tick.bid_paise if tick.bid_paise > 0 else tick.ltp_paise

        if intent.order_type is OrderType.LIMIT and intent.price_paise > 0:
            if intent.transaction_type is Side.BUY and base > intent.price_paise:
                return None
            if intent.transaction_type is Side.SELL and base < intent.price_paise:
                return None
            return base

        return apply_slippage_paise(
            base,
            intent.transaction_type,
            self._costs.slippage_bps,
            self._costs.slippage_ticks,
            intent.contract.tick_size_paise,
        )

    def submit_intent(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
        self._last_order_id = None
        if intent.intent_type in (
            IntentType.PLACE_ENTRY,
            IntentType.EXIT_MARKET,
            IntentType.EMERGENCY_UNWIND,
        ):
            return self._submit_immediate(intent, ts_ns)
        if intent.intent_type is IntentType.PLACE_SL:
            oid = self._next_id("PSL")
            self._open_stops[oid] = _PaperStopOrder(
                order_id=oid,
                token=intent.contract.token,
                qty=intent.qty,
                trigger_paise=intent.trigger_paise,
                limit_paise=intent.price_paise,
            )
            return []
        if intent.intent_type is IntentType.MODIFY_SL and intent.order_id:
            existing = self._open_stops.get(intent.order_id)
            if existing is not None:
                existing.trigger_paise = intent.trigger_paise
                existing.limit_paise = intent.price_paise
            self._last_order_id = intent.order_id
            return []
        if intent.intent_type is IntentType.CANCEL_ORDER and intent.order_id:
            self._open_stops.pop(intent.order_id, None)
            self._last_order_id = intent.order_id
        return []

    def _submit_immediate(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
        oid = self._next_id("PAPER")
        fill_px = self._fill_price(intent)
        if fill_px is None:
            return []
        self._order_book.append(
            OrderBookRow(
                orderid=oid,
                status="complete",
                filledshares=str(intent.qty),
                averageprice=_paise_to_rupee_str(fill_px),
            )
        )
        return [
            OrderUpdate(
                order_id=oid,
                token=intent.contract.token,
                status=OrderStatus.COMPLETE,
                filled_qty=intent.qty,
                avg_price_paise=fill_px,
                ts_ns=ts_ns,
                variety=intent.variety,
            )
        ]

    def on_tick(self, tick: Tick) -> list[OrderUpdate]:
        self._last_ticks[tick.token] = tick
        if not self._open_stops:
            return []

        triggered_updates: list[OrderUpdate] = []
        to_remove: list[str] = []
        for oid, stop in self._open_stops.items():
            if stop.token != tick.token:
                continue
            exec_px = tick.bid_paise if tick.bid_paise > 0 else tick.ltp_paise
            if tick.ltp_paise <= stop.trigger_paise and exec_px >= stop.limit_paise:
                fill_px = min(exec_px, stop.trigger_paise)
                to_remove.append(oid)
                self._order_book.append(
                    OrderBookRow(
                        orderid=oid,
                        status="complete",
                        filledshares=str(stop.qty),
                        averageprice=_paise_to_rupee_str(fill_px),
                    )
                )
                triggered_updates.append(
                    OrderUpdate(
                        order_id=oid,
                        token=stop.token,
                        status=OrderStatus.COMPLETE,
                        filled_qty=stop.qty,
                        avg_price_paise=fill_px,
                        ts_ns=tick.ts_ns,
                        variety=OrderVariety.STOPLOSS,
                    )
                )

        for oid in to_remove:
            self._open_stops.pop(oid, None)
        return triggered_updates


def _map_order_status(raw_status: str) -> OrderStatus:
    norm = raw_status.strip().lower()
    if norm == "complete":
        return OrderStatus.COMPLETE
    if norm == "rejected":
        return OrderStatus.REJECTED
    if norm == "cancelled":
        return OrderStatus.CANCELLED
    if "trigger" in norm:
        return OrderStatus.TRIGGER_PENDING
    if norm == "open":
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
        resolved = deps or SmartAPIDeps()
        self._client: SmartConnectClient | None = resolved.smart_client
        self._totp_provider = resolved.totp_provider
        self._ip_fetcher = resolved.ip_fetcher or fetch_public_ipv4
        self._jwt_token = ""
        self._feed_token = ""
        self._last_order_id: str | None = None
        self._last_ip_check_ns = 0
        self._ws_stop = threading.Event()
        self._ws_thread: threading.Thread | None = None
        self._ws_client: _WsClientProtocol | None = None
        self._emitted_order_states: dict[str, tuple[OrderStatus, int]] = {}

    @property
    def last_order_id(self) -> str | None:
        return self._last_order_id

    def _ensure_static_ip(self, *, force: bool = False) -> None:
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
        if self._cfg.use_ipv6_endpoint:
            verify_static_ipv6(
                self._risk.expected_static_ipv6,
                fetch_public_ipv6(),
                require_for_live=True,
            )
        else:
            actual_ip = self._ip_fetcher()
            verify_static_ip(self._risk.expected_static_ipv4, actual_ip, require_for_live=True)
        self._last_ip_check_ns = now_ns

    def connect(self) -> None:
        if not (
            self._cfg.api_key
            and self._cfg.client_code
            and self._cfg.pin
            and self._cfg.totp_secret
        ):
            raise ValueError(
                "BrokerConfig api_key, client_code, pin, and totp_secret are required"
            )
        self._ensure_static_ip(force=True)
        client = self._client
        if client is None:
            smart_mod = importlib.import_module("SmartApi")
            root_url = (
                "https://apiconnect-v2.angelone.in"
                if self._cfg.use_ipv6_endpoint
                else "https://apiconnect.angelone.in"
            )
            client = smart_mod.SmartConnect(api_key=self._cfg.api_key, root=root_url)
            self._client = client

        totp = (
            self._totp_provider(self._cfg.totp_secret)
            if self._totp_provider is not None
            else importlib.import_module("pyotp").TOTP(self._cfg.totp_secret).now()
        )
        resp = client.generateSession(self._cfg.client_code, self._cfg.pin, totp)
        if not resp or not resp.get("status"):
            msg = (
                str(resp.get("message", "Authentication rejected"))
                if isinstance(resp, Mapping)
                else "Auth failed"
            )
            raise RuntimeError(f"SmartAPI login failed: {msg}")
        data = resp.get("data")
        if not isinstance(data, Mapping):
            raise RuntimeError("SmartAPI login response missing data payload")
        self._jwt_token = str(data["jwtToken"])
        self._feed_token = str(client.getfeedToken())

    def disconnect(self) -> None:
        self._ws_stop.set()
        if self._ws_client is not None:
            try:
                self._ws_client.close_connection()
            except OSError as exc:
                logger.warning("Error closing SmartWebSocketV2: %s", exc)
            self._ws_client = None
        if self._ws_thread is not None and self._ws_thread.is_alive():
            self._ws_thread.join(timeout=2.0)
            self._ws_thread = None
        if self._client is not None and self._cfg.client_code:
            try:
                self._client.terminateSession(self._cfg.client_code)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("Error terminating SmartAPI session: %s", exc)
        self._jwt_token = ""
        self._feed_token = ""

    def fetch_order_book(self) -> list[OrderBookRow]:
        if self._client is None:
            return []
        self._limiter.acquire_or_raise(max_wait_sec=0.5)
        resp = self._client.orderBook()
        if isinstance(resp, Mapping):
            data = resp.get("data")
            if isinstance(data, list):
                return list(data)
        return []

    def fetch_trade_book(self) -> list[dict[str, object]]:
        return self._fetch_list_endpoint("tradeBook")

    def fetch_positions(self) -> list[dict[str, object]]:
        return self._fetch_list_endpoint("position")

    def fetch_holdings(self) -> list[dict[str, object]]:
        return self._fetch_list_endpoint("holding")

    def _fetch_list_endpoint(self, method_name: str) -> list[dict[str, object]]:
        if self._client is None:
            return []
        self._limiter.acquire_or_raise(max_wait_sec=0.5)
        resp = getattr(self._client, method_name)()
        if isinstance(resp, Mapping):
            data = resp.get("data")
            if isinstance(data, list):
                return [dict(item) for item in data if isinstance(item, Mapping)]
        return []

    def fetch_funds(self) -> AccountFunds:
        if self._client is None:
            raise RuntimeError("SmartAPIBroker is not connected")
        self._limiter.acquire_or_raise(max_wait_sec=0.5)
        resp = self._client.rmsLimit()
        if not isinstance(resp, Mapping) or not resp.get("status"):
            raise RuntimeError("SmartAPI rmsLimit failed")
        data = resp.get("data")
        if not isinstance(data, Mapping):
            raise RuntimeError("SmartAPI rmsLimit missing data payload")
        return AccountFunds(
            net_available_paise=_parse_rupee_str_paise(data.get("net")),
            available_cash_paise=_parse_rupee_str_paise(data.get("availablecash")),
            utilized_margin_paise=_parse_rupee_str_paise(data.get("utiliseddebits")),
        )

    def check_static_ip_status(self) -> tuple[bool, str]:
        """Return (matches_expected, current_public_ipv4) without raising on mismatch."""
        actual_ip = self._ip_fetcher()
        expected = (self._risk.expected_static_ipv4 or "").strip()
        return (bool(expected) and actual_ip.strip() == expected), actual_ip

    def fetch_ltp_paise(self, exchange: str, symbol: str, token: str) -> int:
        if self._client is None:
            raise RuntimeError("SmartAPIBroker is not connected")
        self._limiter.acquire_or_raise(max_wait_sec=0.5)
        resp = self._client.ltpData(exchange, symbol, token)
        if not isinstance(resp, Mapping) or not resp.get("status"):
            raise RuntimeError(f"SmartAPI ltpData failed for {symbol}")
        data = resp.get("data")
        if not isinstance(data, Mapping):
            raise RuntimeError(f"Missing ltpData payload for {symbol}")
        ltp = _parse_price_paise(data.get("ltp"))
        if ltp is None:
            raise RuntimeError(f"Invalid LTP returned for {symbol}")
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
    ) -> OrderUpdate | None:
        status = _map_order_status(str(row.get("status") or ""))
        filled_raw = row.get("filledshares")
        filled_qty = round(float(str(filled_raw))) if filled_raw not in (None, "") else 0
        prev = self._emitted_order_states.get(oid)
        if prev == (status, filled_qty):
            return None
        if status in (OrderStatus.COMPLETE, OrderStatus.REJECTED, OrderStatus.CANCELLED):
            self._emitted_order_states[oid] = (status, filled_qty)
            avg_raw = row.get("averageprice")
            avg_px = round(float(str(avg_raw)) * 100) if avg_raw not in (None, "") else 0
            variety_str = str(row.get("variety") or "NORMAL").upper()
            variety = (
                OrderVariety.STOPLOSS if variety_str == "STOPLOSS" else OrderVariety.NORMAL
            )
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
        return None

    def on_tick(self, tick: Tick) -> list[OrderUpdate]:
        del tick
        return []

    def submit_intent(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
        del ts_ns
        self._last_order_id = None
        if self._client is None:
            raise RuntimeError("SmartAPIBroker is not connected")
        self._ensure_static_ip()

        is_emergency = intent.intent_type in (
            IntentType.CANCEL_ORDER,
            IntentType.EXIT_MARKET,
            IntentType.EMERGENCY_UNWIND,
        )
        self._limiter.acquire_or_raise(max_wait_sec=0.5 if is_emergency else 0.0)

        if intent.intent_type is IntentType.CANCEL_ORDER:
            return self._cancel_and_verify(intent)
        if intent.intent_type is IntentType.MODIFY_SL:
            self._modify_sl(intent)
            return []
        self._place_order(intent)
        return []

    def _cancel_and_verify(self, intent: OrderIntent) -> list[OrderUpdate]:
        if not intent.order_id or self._client is None:
            return []
        self._client.cancelOrder(intent.order_id, intent.variety.value)
        self._last_order_id = intent.order_id
        # Verify against orderBook whether SL already filled before cancel arrived.
        return self.poll_order_updates([intent.order_id])

    def _modify_sl(self, intent: OrderIntent) -> None:
        if not intent.order_id or self._client is None:
            raise ValueError("MODIFY_SL requires a non-empty order_id")
        params = {
            "variety": intent.variety.value,
            "orderid": intent.order_id,
            "ordertype": intent.order_type.value,
            "producttype": "NRML",
            "duration": "DAY",
            "price": _paise_to_rupee_str(intent.price_paise),
            "triggerprice": _paise_to_rupee_str(intent.trigger_paise),
            "quantity": str(intent.qty),
            "tradingsymbol": intent.contract.symbol,
            "symboltoken": intent.contract.token,
            "exchange": intent.contract.exchange,
        }
        resp = self._client.modifyOrder(params)
        if isinstance(resp, Mapping) and resp.get("status") is False:
            raise RuntimeError(f"SmartAPI modifyOrder rejected: {resp.get('message', 'unknown')}")
        self._last_order_id = intent.order_id

    def _place_order(self, intent: OrderIntent) -> None:
        if self._client is None:
            raise RuntimeError("SmartAPIBroker is not connected")
        params = {
            "variety": intent.variety.value,
            "tradingsymbol": intent.contract.symbol,
            "symboltoken": intent.contract.token,
            "transactiontype": intent.transaction_type.value,
            "exchange": intent.contract.exchange,
            "ordertype": intent.order_type.value,
            "producttype": "NRML",
            "duration": "DAY",
            "quantity": str(intent.qty),
            "price": _paise_to_rupee_str(intent.price_paise) if intent.price_paise > 0 else "0",
            "triggerprice": (
                _paise_to_rupee_str(intent.trigger_paise) if intent.trigger_paise > 0 else "0"
            ),
            "squareoff": "0",
            "stoploss": "0",
        }
        raw_oid = self._client.placeOrder(params)
        if not isinstance(raw_oid, str) or not raw_oid.strip():
            raise RuntimeError(f"SmartAPI placeOrder returned invalid order id: {raw_oid!r}")
        self._last_order_id = raw_oid.strip()

    def start_websocket(
        self,
        bfo_tokens: list[str],
        tick_queue: queue.SimpleQueue[Tick],
        ist_sec_provider: Callable[[], int],
        bse_cm_spot_token: str | None = None,
    ) -> None:
        """Pump SmartWebSocketV2 ticks into SimpleQueue without blocking callbacks."""
        if not self._jwt_token or not self._feed_token:
            raise RuntimeError("Cannot start WebSocket before connect() establishes tokens")
        if self._ws_thread is not None and self._ws_thread.is_alive():
            return

        ws_cls = importlib.import_module("SmartApi.smartWebSocketV2").SmartWebSocketV2
        self._ws_stop.clear()
        token_list: list[dict[str, object]] = [{"exchangeType": 4, "tokens": bfo_tokens}]
        if bse_cm_spot_token:
            token_list.append({"exchangeType": 3, "tokens": [bse_cm_spot_token]})

        self._ws_thread = threading.Thread(
            target=self._run_ws_loop,
            args=(ws_cls, token_list, tick_queue, ist_sec_provider),
            name="smartapi-ws",
            daemon=True,
        )
        self._ws_thread.start()

    def _run_ws_loop(
        self,
        ws_cls: Callable[[str, str, str, str], _WsClientProtocol],
        token_list: list[dict[str, object]],
        tick_queue: queue.SimpleQueue[Tick],
        ist_sec_provider: Callable[[], int],
    ) -> None:
        def _on_data(_ws: object, msg: Mapping[str, object]) -> None:
            try:
                tick = parse_ws_quote(msg, time.monotonic_ns(), ist_sec_provider())
                if tick is not None:
                    tick_queue.put(tick)
            except (TypeError, ValueError) as exc:
                logger.warning("Malformed WS tick dropped: %s", exc)

        backoff = self._cfg.ws_reconnect_base_sec
        while not self._ws_stop.is_set():
            sws = ws_cls(
                self._jwt_token, self._cfg.api_key, self._cfg.client_code, self._feed_token
            )
            self._ws_client = sws
            sws.on_data = _on_data
            sws.on_open = lambda _ws, c=sws: c.subscribe(
                correlation_id="sensex_strangle",
                mode=3,
                token_list=token_list,
            )
            try:
                sws.connect()
            except (OSError, RuntimeError, ValueError):
                logger.exception("SmartWebSocketV2 disconnected; retrying in %.1fs", backoff)
            if self._ws_stop.wait(backoff):
                break
            backoff = min(backoff * 2.0, self._cfg.ws_reconnect_max_sec)


def _attach_submitted_id(
    engine: StrangleEngine,
    state: StrangleState,
    intent: OrderIntent,
    oid: str | None,
) -> StrangleState:
    if oid is None:
        return state
    if intent.intent_type is IntentType.PLACE_ENTRY:
        return engine.attach_order_id(state, intent.leg_side, oid, OrderSlot.ENTRY)
    if intent.intent_type is IntentType.PLACE_SL:
        return engine.attach_order_id(state, intent.leg_side, oid, OrderSlot.SL)
    if intent.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
        return engine.attach_order_id(state, intent.leg_side, oid, OrderSlot.EXIT)
    return state


def _is_leg_already_closed(state: StrangleState, leg_side: OptionType) -> bool:
    leg = state.ce_leg if leg_side is OptionType.CE else state.pe_leg
    return leg is not None and leg.status is LegStatus.CLOSED


def _apply_immediate_update(
    engine: StrangleEngine,
    broker: BrokerAdapter,
    state: StrangleState,
    upd: OrderUpdate,
    ts_ns: int,
    on_state_step: Callable[[StrangleState], None] | None,
) -> StrangleState:
    state, followups = engine.on_order_update(state, upd)
    if on_state_step is not None:
        on_state_step(state)
    if followups:
        state = dispatch_intents(engine, broker, state, followups, ts_ns, on_state_step)
    return state


def dispatch_intents(
    engine: StrangleEngine,
    broker: BrokerAdapter,
    state: StrangleState,
    intents: tuple[OrderIntent, ...],
    ts_ns: int = 0,
    on_state_step: Callable[[StrangleState], None] | None = None,
) -> StrangleState:
    """Execute intents via broker, preventing naked double-exits if SL filled before cancel."""
    deferred: list[OrderUpdate] = []
    for intent in intents:
        if (
            intent.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND)
            and _is_leg_already_closed(state, intent.leg_side)
        ):
            continue

        upds = broker.submit_intent(intent, ts_ns)
        state = _attach_submitted_id(engine, state, intent, broker.last_order_id)
        if on_state_step is not None:
            on_state_step(state)

        for upd in upds:
            if upd.status is OrderStatus.COMPLETE and intent.intent_type is IntentType.CANCEL_ORDER:
                state = _apply_immediate_update(engine, broker, state, upd, ts_ns, on_state_step)
            else:
                deferred.append(upd)

    for upd in deferred:
        state = _apply_immediate_update(engine, broker, state, upd, ts_ns, on_state_step)
    return state
