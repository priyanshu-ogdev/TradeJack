from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader.broker import (
    PaperBroker,
    SmartAPIBroker,
    SmartAPIDeps,
    _SecretRedactingFilter,
)
from algotrader.config import (
    BrokerConfig,
    CostConfig,
    RiskConfig,
    StrategyConfig,
    parse_ist_time_sec,
)
from algotrader.ledger import TradeLedger
from algotrader.models import (
    EntryQuotes,
    ExitReason,
    IntentType,
    LegPosition,
    LegStatus,
    OptionType,
    OrderIntent,
    OrderSlot,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.risk_guard import TokenBucketRateLimiter
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.state_store import reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine


class _AuditFakeClient:
    def __init__(self) -> None:
        self.placed: list[dict[str, str]] = []
        self.modified: list[dict[str, str]] = []
        self.order_book_resp: dict[str, object] = {"status": True, "data": []}
        self.cancel_resp: dict[str, object] = {"status": True}
        self.modify_resp: dict[str, object] = {"status": True}
        self.ltp_val: object = 80000

    def generateSession(self, client_code: str, pin: str, totp: str) -> dict[str, object]:
        del client_code, pin, totp
        return {"status": True, "data": {"jwtToken": "JWT", "refreshToken": "REF"}}

    def getfeedToken(self) -> str:
        return "FEED"

    def placeOrder(self, params: dict[str, str]) -> str:
        self.placed.append(dict(params))
        return f"ORD_{len(self.placed)}"

    def modifyOrder(self, params: dict[str, str]) -> dict[str, object]:
        self.modified.append(dict(params))
        return dict(self.modify_resp)

    def cancelOrder(self, order_id: str, variety: str) -> dict[str, object]:
        del order_id, variety
        return dict(self.cancel_resp)

    def orderBook(self) -> dict[str, object]:
        return dict(self.order_book_resp)

    def tradeBook(self) -> dict[str, object]:
        return {"status": True, "data": []}

    def rmsLimit(self) -> dict[str, object]:
        return {"status": True, "data": {"net": "0", "availablecash": "0", "utiliseddebits": "0"}}

    def position(self) -> dict[str, object]:
        return {"status": True, "data": []}

    def holding(self) -> dict[str, object]:
        return {"status": True, "data": []}

    def ltpData(self, exchange: str, tradingsymbol: str, symboltoken: str) -> dict[str, object]:
        del exchange, tradingsymbol, symboltoken
        return {"status": True, "data": {"ltp": self.ltp_val}}

    def terminateSession(self, client_code: str) -> dict[str, object]:
        del client_code
        return {"status": True}


def test_broker_product_type_ordertag_ltp_int_and_preflight_validation() -> None:
    ce, _ = make_test_contracts()
    client = _AuditFakeClient()
    cfg = BrokerConfig(
        api_key="K",
        client_code="TJDEMO01",
        pin="1234",
        totp_secret="SECRET",
        use_ipv6_endpoint=True,
    )
    risk = RiskConfig(
        expected_static_ipv6="2606:2800:220:1:248:1893:25c8:1946", require_static_ip_for_live=True
    )
    broker = SmartAPIBroker(
        cfg,
        risk,
        TokenBucketRateLimiter(8),
        SmartAPIDeps(
            client,
            lambda _s: "123456",
            lambda: "203.0.113.1",
            lambda: "2606:2800:220:1:248:1893:25c8:1946",
        ),
    )
    broker.connect()
    assert "TJDEMO01" not in repr(cfg)

    ok, current = broker.check_static_ip_status()
    assert ok is True and current == "2606:2800:220:1:248:1893:25c8:1946"

    # Integer rupee LTP must scale to paise (80000 -> 8_000_000), not 80000 paise!
    assert broker.fetch_ltp_paise("BSE", "SENSEX", "99919000") == 8_000_000

    # Valid order uses INTRADAY (not NRML) and tags TRADEJACK
    broker.submit_intent(
        OrderIntent(
            IntentType.PLACE_ENTRY,
            OptionType.CE,
            ce,
            Side.BUY,
            OrderVariety.NORMAL,
            OrderType.MARKET,
            20,
        ),
        ts_ns=1_000,
    )
    assert client.placed[0]["producttype"] == "INTRADAY"
    assert client.placed[0]["ordertag"] == "TRADEJACK"

    # Bad lot multiple & inverted SL-L rejected before reaching exchange
    with pytest.raises(ValueError, match="qty"):
        broker.submit_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                ce,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.MARKET,
                15,
            ),
            ts_ns=1_000,
        )
    with pytest.raises(ValueError, match="STOPLOSS_LIMIT"):
        broker.submit_intent(
            OrderIntent(
                IntentType.PLACE_SL,
                OptionType.CE,
                ce,
                Side.SELL,
                OrderVariety.STOPLOSS,
                OrderType.STOPLOSS_LIMIT,
                20,
                price_paise=5_100,
                trigger_paise=5_000,
            ),
            ts_ns=1_000,
        )

    # Valid BUY STOPLOSS_LIMIT (breakout/trigger entry: price >= trigger) passes validation
    broker.submit_intent(
        OrderIntent(
            IntentType.PLACE_ENTRY,
            OptionType.CE,
            ce,
            Side.BUY,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=10_500,
            trigger_paise=10_300,
        ),
        ts_ns=1_000,
    )
    assert client.placed[-1]["transactiontype"] == "BUY"
    assert client.placed[-1]["variety"] == "STOPLOSS"
    assert client.placed[-1]["ordertype"] == "STOPLOSS_LIMIT"
    assert CostConfig().stt_sell_ppm == 1500

    # Non-True modifyOrder status must raise
    client.modify_resp = {"message": "missing status"}
    with pytest.raises(RuntimeError, match="modifyOrder rejected"):
        broker.submit_intent(
            OrderIntent(
                IntentType.MODIFY_SL,
                OptionType.CE,
                ce,
                Side.SELL,
                OrderVariety.STOPLOSS,
                OrderType.STOPLOSS_LIMIT,
                20,
                price_paise=4_750,
                trigger_paise=5_000,
                order_id="SL1",
            ),
            ts_ns=1_000,
        )


def test_broker_orderbook_error_and_unconfirmed_cancel_refuses_blind_exit() -> None:
    ce, _ = make_test_contracts()
    client = _AuditFakeClient()
    broker = SmartAPIBroker(
        BrokerConfig(api_key="K", client_code="C1", pin="1", totp_secret="S"),
        RiskConfig(require_static_ip_for_live=False),
        TokenBucketRateLimiter(8),
        SmartAPIDeps(client, lambda _s: "123456", lambda: "203.0.113.1"),
    )
    broker.connect()

    client.order_book_resp = {"status": False, "message": "gateway error", "data": None}
    with pytest.raises(RuntimeError, match="orderBook"):
        broker.fetch_order_book()

    # Still trigger pending in orderBook -> must refuse blind EXIT_MARKET
    client.order_book_resp = {
        "status": True,
        "data": [{"orderid": "SL1", "status": "trigger pending", "filledshares": "0"}],
    }
    with pytest.raises(RuntimeError, match="not confirmed terminal"):
        broker.submit_intent(
            OrderIntent(
                IntentType.CANCEL_ORDER,
                OptionType.CE,
                ce,
                Side.SELL,
                OrderVariety.STOPLOSS,
                OrderType.STOPLOSS_LIMIT,
                20,
                order_id="SL1",
            ),
            ts_ns=1_000,
        )


def test_logzero_secret_redaction_filter() -> None:
    import logging

    flt = _SecretRedactingFilter()
    rec = logging.LogRecord(
        "SmartApi",
        logging.ERROR,
        "",
        0,
        "Headers: {'X-PrivateKey': 'SUPERSECRETKEY', 'Authorization': 'Bearer JWT12345'}",
        (),
        None,
    )
    assert flt.filter(rec) is True
    msg = rec.getMessage()
    assert "SUPERSECRETKEY" not in msg
    assert "JWT12345" not in msg
    assert "[REDACTED]" in msg


def test_partial_fills_and_external_sl_cancel_prevent_naked_exposure() -> None:
    ce, pe = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(sl_pct=0.50), CostConfig())
    t0 = parse_ist_time_sec("09:21:00")
    state, _ = engine.request_entry(
        engine.initial_state("2026-12-15"),
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 10_000, 9_980, 10_020, 1_000, t0),
            Tick(pe.token, 10_000, 9_980, 10_020, 1_000, t0),
            8_000_000,
        ),
    )
    state = engine.attach_order_id(state, OptionType.CE, "E1", OrderSlot.ENTRY)
    state = engine.attach_order_id(state, OptionType.PE, "E2", OrderSlot.ENTRY)

    # Cancelled entry with partial fill (20 of 40) must remain OPEN with SL on 20 qty
    state, intents = engine.on_order_update(
        state, OrderUpdate("E1", ce.token, OrderStatus.CANCELLED, 20, 10_000, 2_000)
    )
    assert state.ce_leg is not None and state.ce_leg.status is LegStatus.OPEN
    assert state.ce_leg.qty == 20
    assert intents[0].intent_type is IntentType.PLACE_SL and intents[0].qty == 20
    state = engine.attach_order_id(state, OptionType.CE, "SL1", OrderSlot.SL)

    # Partial exit on cancelled SL reduces qty instead of overselling full position
    state, exit_intents = engine.on_order_update(
        state, OrderUpdate("SL1", ce.token, OrderStatus.CANCELLED, 10, 5_000, 3_000)
    )
    assert state.ce_leg is not None and state.ce_leg.qty == 10
    assert exit_intents[0].intent_type is IntentType.EXIT_MARKET
    assert exit_intents[0].qty == 10

    # External CANCELLED SL (0 filled) on a clean OPEN leg must exit immediately
    state2, _ = engine.request_entry(
        engine.initial_state("2026-12-16"),
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 10_000, 9_980, 10_020, 1_000, t0),
            Tick(pe.token, 10_000, 9_980, 10_020, 1_000, t0),
            8_000_000,
        ),
    )
    state2 = engine.attach_order_id(state2, OptionType.CE, "E3", OrderSlot.ENTRY)
    state2 = engine.attach_order_id(state2, OptionType.PE, "E4", OrderSlot.ENTRY)
    state2, _ = engine.on_order_update(
        state2, OrderUpdate("E3", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2_000)
    )
    state2, _ = engine.on_order_update(
        state2, OrderUpdate("E4", pe.token, OrderStatus.COMPLETE, 20, 10_000, 2_100)
    )
    state2 = engine.attach_order_id(state2, OptionType.PE, "SL2", OrderSlot.SL)
    state2, pe_exit = engine.on_order_update(
        state2, OrderUpdate("SL2", pe.token, OrderStatus.CANCELLED, 0, 0, 3_200)
    )
    assert pe_exit[0].intent_type is IntentType.EXIT_MARKET
    assert pe_exit[0].reason == ExitReason.SL_REJECTED_EXIT


def test_ledger_preserves_sl_exit_order_id_dedupes_and_sanitizes_csv(tmp_path: Path) -> None:
    ce, pe = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(sl_pct=0.50), CostConfig())
    t0 = parse_ist_time_sec("09:21:00")
    state, _ = engine.request_entry(
        engine.initial_state("2026-12-25"),
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 10_000, 9_980, 10_020, 1_000, t0),
            Tick(pe.token, 10_000, 9_980, 10_020, 1_000, t0),
            8_000_000,
        ),
    )
    state = engine.attach_order_id(state, OptionType.CE, "E1", OrderSlot.ENTRY)
    state = engine.attach_order_id(state, OptionType.PE, "E2", OrderSlot.ENTRY)
    state, _ = engine.on_order_update(
        state, OrderUpdate("E1", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2_000)
    )
    state, _ = engine.on_order_update(
        state, OrderUpdate("E2", pe.token, OrderStatus.COMPLETE, 20, 10_000, 2_100)
    )
    state = engine.attach_order_id(state, OptionType.CE, "SL_CE", OrderSlot.SL)
    state = engine.attach_order_id(state, OptionType.PE, "SL_PE", OrderSlot.SL)
    state, _ = engine.on_order_update(
        state, OrderUpdate("SL_CE", ce.token, OrderStatus.COMPLETE, 20, 5_000, 3_000)
    )
    state, _ = engine.on_order_update(
        state, OrderUpdate("SL_PE", pe.token, OrderStatus.COMPLETE, 20, 5_000, 3_100)
    )

    ledger = TradeLedger(tmp_path / "ledger.jsonl")
    first = ledger.record_strangle_state(state, CostConfig(), mode="PAPER")
    second = ledger.record_strangle_state(state, CostConfig(), mode="PAPER")
    assert len(first) == 2 and second == []
    assert {e.exit_order_id for e in first} == {"SL_CE", "SL_PE"}

    # CSV formula injection neutralization
    evil_entry = first[0]
    from dataclasses import replace

    ledger.append(replace(evil_entry, entry_order_id="=CMD()", exit_order_id="EVIL_1"))
    csv_path = ledger.export_csv(tmp_path / "out.csv")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert any(r["entry_order_id"] == "'=CMD()" for r in rows)


def test_reconcile_detects_double_fill_and_orphan_entry() -> None:
    ce, pe = make_test_contracts()
    dbl_state = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.EXIT_PENDING,
            entry_price_paise=10_000,
            sl_order_id="SL1",
            exit_order_id="EX1",
        ),
    )
    rec, _ = reconcile_with_broker_snapshot(
        dbl_state,
        [
            {"orderid": "SL1", "status": "complete", "filledshares": "20", "averageprice": "50"},
            {"orderid": "EX1", "status": "complete", "filledshares": "20", "averageprice": "49"},
        ],
    )
    assert rec.phase is StranglePhase.HALTED and rec.halt_reason == "DOUBLE_FILL_DETECTED"

    orphan_state = StrangleState(
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce, qty=20, status=LegStatus.ENTRY_PENDING, entry_order_id="E1"
        ),
        pe_leg=LegPosition(
            contract=pe, qty=20, status=LegStatus.ENTRY_PENDING, entry_order_id="E2"
        ),
    )
    rec_orph, intents = reconcile_with_broker_snapshot(
        orphan_state,
        [
            {"orderid": "E1", "status": "complete", "filledshares": "20", "averageprice": "100"},
            {"orderid": "E2", "status": "rejected", "filledshares": "0"},
        ],
    )
    assert rec_orph.phase is StranglePhase.EXITING
    assert len(intents) == 1 and intents[0].intent_type is IntentType.EMERGENCY_UNWIND


def test_runner_empty_queue_time_squareoff_and_paper_resting_limit(tmp_path: Path) -> None:
    ce, pe = make_test_contracts()
    master = make_test_master()
    costs = CostConfig()
    s_cfg = StrategyConfig(entry_start_ist="09:20:00", entry_end_ist="09:30:00")
    r_cfg = RiskConfig(kill_switch_file=str(tmp_path / "KILL_SWITCH"))
    ledger = TradeLedger(tmp_path / "paper.jsonl")
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 15), s_cfg, costs, r_cfg),
        master,
        PaperBroker(costs),
        ledger=ledger,
    )
    t_entry = parse_ist_time_sec("09:21:00")
    runner.process_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000, t_entry))
    runner.process_tick(Tick(pe.token, 10_000, 9_990, 10_010, 1_000, t_entry))
    runner.process_tick(Tick("99919000", 8_000_000, 0, 0, 2_000, t_entry))
    assert runner.state.phase is StranglePhase.ACTIVE_BOTH

    # Empty tick queue at 15:10:00 must still square off & write ledger immediately
    runner.drain_queue(now_ist_sec=parse_ist_time_sec("15:10:00"))
    assert runner.state.phase is StranglePhase.CLOSED
    assert len(ledger.load_entries(mode="PAPER")) == 2

    # PaperBroker holds unfilled LIMIT order until tick reaches limit price
    pb = PaperBroker(costs)
    pb.on_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000, t_entry))
    ack = pb.submit_intent(
        OrderIntent(
            IntentType.PLACE_ENTRY,
            OptionType.CE,
            ce,
            Side.BUY,
            OrderVariety.NORMAL,
            OrderType.LIMIT,
            20,
            price_paise=9_500,
        ),
        ts_ns=2_000,
    )
    assert ack == []
    assert pb.on_tick(Tick(ce.token, 9_800, 9_790, 9_810, 3_000, t_entry + 1)) == []
    fills = pb.on_tick(Tick(ce.token, 9_400, 9_390, 9_410, 4_000, t_entry + 2))
    assert len(fills) == 1 and fills[0].status is OrderStatus.COMPLETE
