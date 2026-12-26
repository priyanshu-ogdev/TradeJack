from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader.backtest import Backtester, HistoricalTickRow
from algotrader.broker import (
    PaperBroker,
    SmartAPIBroker,
    SmartAPIDeps,
    dispatch_intents,
    parse_ws_quote,
    parse_ws_tick_paise,
)
from algotrader.config import (
    BrokerConfig,
    CostConfig,
    RiskConfig,
    StrategyConfig,
    parse_ist_time_sec,
)
from algotrader.models import (
    IntentType,
    LegPosition,
    LegStatus,
    OptionType,
    OrderIntent,
    OrderType,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.risk_guard import TokenBucketRateLimiter
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.state_store import JsonStateStore, reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine


class _FakeSmartConnect:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.placed: list[dict[str, str]] = []
        self.modified: list[dict[str, str]] = []
        self.cancelled: list[tuple[str, str]] = []
        self.order_book_rows: list[dict[str, object]] = []
        self.logged_out = False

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
        return {"status": True}

    def cancelOrder(self, order_id: str, variety: str) -> dict[str, object]:
        self.cancelled.append((order_id, variety))
        return {"status": True}

    def orderBook(self) -> dict[str, object]:
        return {"status": True, "data": list(self.order_book_rows)}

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
        return {"status": True, "data": {"ltp": 80000.0}}

    def terminateSession(self, client_code: str) -> dict[str, object]:
        del client_code
        self.logged_out = True
        return {"status": True}


def test_atomic_state_store_and_entry_reconciliation(tmp_path: Path) -> None:
    ce, pe = make_test_contracts()
    store = JsonStateStore(tmp_path / "state.json")
    state = StrangleState(
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce, qty=20, status=LegStatus.ENTRY_PENDING, entry_order_id="E1"
        ),
        pe_leg=LegPosition(
            contract=pe,
            qty=20,
            status=LegStatus.OPEN,
            entry_order_id="E2",
            entry_price_paise=10_000,
            highest_ltp_paise=10_000,
            sl_order_id="SL2",
            sl_trigger_paise=5_000,
            sl_limit_paise=4_750,
        ),
        spot_at_entry_paise=8_000_000,
        trades_today=1,
    )
    store.save(state)
    loaded = store.load()
    assert loaded == state

    # E1 filled offline, SL2 also filled offline -> CE gets PLACE_SL, PE closes cleanly
    order_book = [
        {"orderid": "E1", "status": "complete", "filledshares": "20", "averageprice": "100.00"},
        {"orderid": "SL2", "status": "complete", "filledshares": "20", "averageprice": "50.00"},
    ]
    reconciled, repair_intents = reconcile_with_broker_snapshot(loaded, order_book)
    assert reconciled.ce_leg is not None and reconciled.ce_leg.status is LegStatus.OPEN
    assert reconciled.pe_leg is not None and reconciled.pe_leg.status is LegStatus.CLOSED
    assert reconciled.charges_paise > 0
    assert any(
        i.intent_type is IntentType.PLACE_SL and i.leg_side is OptionType.CE for i in repair_intents
    )


def test_paper_broker_slippage_and_gap_skip() -> None:
    ce, _ = make_test_contracts()
    broker = PaperBroker(CostConfig(slippage_bps=0, slippage_ticks=1))
    broker.on_tick(Tick("802", 10_000, 9_990, 10_010, 1_000, 34_000))

    entry_updates = broker.submit_intent(
        OrderIntent(
            IntentType.PLACE_ENTRY,
            OptionType.CE,
            ce,
            Side.BUY,
            OrderVariety.NORMAL,
            OrderType.MARKET,
            20,
        ),
        ts_ns=2_000,
    )
    assert entry_updates[0].avg_price_paise == 10_015

    sl_ack = broker.submit_intent(
        OrderIntent(
            IntentType.PLACE_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=4_750,
            trigger_paise=5_000,
        ),
        ts_ns=3_000,
    )
    assert sl_ack == []
    gap_upd = broker.on_tick(Tick("802", 4_000, 3_950, 4_050, 4_000, 34_100))
    assert len(gap_upd) == 1 and gap_upd[0].filled_qty == 0
    fill_updates = broker.on_tick(Tick("802", 4_800, 4_790, 4_810, 5_000, 34_110))
    assert len(fill_updates) == 1 and fill_updates[0].avg_price_paise == 4_790


def test_smartapi_broker_static_ip_ws_parsing_and_cancel_race() -> None:
    ce, pe = make_test_contracts()
    cfg = BrokerConfig(api_key="K", client_code="C123", pin="1234", totp_secret="BASE32")
    risk = RiskConfig(expected_static_ipv4="203.0.113.10", require_static_ip_for_live=True)
    fake_client = _FakeSmartConnect("K")

    bad_broker = SmartAPIBroker(
        cfg,
        risk,
        TokenBucketRateLimiter(8),
        SmartAPIDeps(fake_client, lambda _s: "123456", lambda: "198.51.100.99"),
    )
    with pytest.raises(PermissionError, match="Static IP mismatch"):
        bad_broker.connect()

    ok_broker = SmartAPIBroker(
        cfg,
        risk,
        TokenBucketRateLimiter(8),
        SmartAPIDeps(fake_client, lambda _s: "123456", lambda: "203.0.113.10"),
    )
    ok_broker.connect()
    assert "K" not in repr(cfg) and "1234" not in repr(cfg)

    # Simulate race where SL_1 filled just before cancelOrder -> dispatch must NOT send EXIT_MARKET!
    fake_client.order_book_rows = [
        {
            "orderid": "SL_1",
            "symboltoken": "802",
            "variety": "STOPLOSS",
            "status": "complete",
            "filledshares": "20",
            "averageprice": "50.00",
        }
    ]
    engine = StrangleEngine(StrategyConfig(), CostConfig())
    state = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce, qty=20, status=LegStatus.OPEN, entry_price_paise=10_000, sl_order_id="SL_1"
        ),
        pe_leg=LegPosition(
            contract=pe, qty=20, status=LegStatus.OPEN, entry_price_paise=10_000, sl_order_id="SL_2"
        ),
    )
    intents = (
        OrderIntent(
            IntentType.CANCEL_ORDER,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            order_id="SL_1",
        ),
        OrderIntent(
            IntentType.EXIT_MARKET,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.NORMAL,
            OrderType.MARKET,
            20,
        ),
    )
    next_state = dispatch_intents(engine, ok_broker, state, intents, ts_ns=1_000)
    assert next_state.ce_leg is not None and next_state.ce_leg.status is LegStatus.CLOSED
    assert fake_client.placed == []  # Naked short sell avoided!

    ok_broker.disconnect()
    assert fake_client.logged_out is True

    # WS parsing handles int paise, float rupees, and depth bid/ask
    assert parse_ws_tick_paise({"token": "802", "last_traded_price": 12505}) == ("802", 12505)
    assert parse_ws_tick_paise({"token": "802", "last_traded_price": 125.05}) == ("802", 12505)
    assert parse_ws_tick_paise({"token": "802", "last_traded_price": True}) is None
    tick = parse_ws_quote(
        {
            "token": "802",
            "last_traded_price": 12505,
            "best_5_buy_data": [{"price": 12495, "quantity": 20}],
            "best_5_sell_data": [{"price": 12515, "quantity": 20}],
        },
        ts_ns=100,
        ist_sec=34_000,
    )
    assert tick is not None and tick.bid_paise == 12495 and tick.ask_paise == 12515


def test_runner_kill_switch_preserves_state_and_backtest_exact_pnl(tmp_path: Path) -> None:
    master = make_test_master()
    cfg = StrategyConfig(
        lots=1,
        otm_offset_mode="points",
        otm_offset_value=500.0,
        sl_pct=0.50,
        tp_multiplier=4.0,
        move_winner_sl_to_cost=True,
    )
    cost_cfg = CostConfig(slippage_bps=0, slippage_ticks=0)

    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 15),
            cfg,
            cost_cfg,
            RiskConfig(kill_switch_file=str(tmp_path / "KILL")),
            spot_token="999999",
        ),
        master,
        PaperBroker(cost_cfg),
        JsonStateStore(tmp_path / "runner_state.json"),
    )
    t0 = parse_ist_time_sec("09:21:00")
    runner.push_tick(Tick("802", 10_000, 9_980, 10_020, 1_000, t0))
    runner.push_tick(Tick("803", 10_000, 9_980, 10_020, 2_000, t0))
    runner.push_tick(Tick("999999", 8_000_000, 8_000_000, 8_000_000, 3_000, t0))
    runner.drain_queue()
    assert runner.state.phase is StranglePhase.ACTIVE_BOTH

    (tmp_path / "KILL").write_text("STOP", encoding="utf-8")
    runner.push_tick(Tick("802", 10_100, 10_080, 10_120, 300_000_000, t0 + 10))
    runner.drain_queue()
    assert runner.state.phase is StranglePhase.HALTED
    assert runner.state.ce_leg is not None and runner.state.pe_leg is not None
    assert runner.state.trades_today == 1

    # 3-day Backtest with exact PnL verification (especially Day 3 EOD PE at 6,000!)
    rows = [
        HistoricalTickRow("2026-12-14", "09:21:00", 8_000_000, 10_000, 10_000),
        HistoricalTickRow("2026-12-14", "10:30:00", 7_930_000, 5_000, 18_000),
        HistoricalTickRow("2026-12-14", "13:00:00", 7_850_000, 2_000, 40_000),
        HistoricalTickRow("2026-12-15", "09:21:00", 8_000_000, 10_000, 10_000),
        HistoricalTickRow("2026-12-15", "10:15:00", 7_960_000, 5_000, 11_000),
        HistoricalTickRow("2026-12-15", "11:45:00", 8_010_000, 6_000, 5_000),
        HistoricalTickRow("2026-12-16", "09:21:00", 8_000_000, 10_000, 10_000),
        HistoricalTickRow("2026-12-16", "15:10:00", 8_001_000, 6_000, 6_000),
    ]
    report = Backtester(cfg, cost_cfg, master).run(rows)
    assert report.total_trades == 3
    assert report.trades[0].gross_pnl_paise == 500_000  # CE -100k, PE +600k
    assert report.trades[1].gross_pnl_paise == -200_000  # CE -100k, PE -100k
    assert report.trades[2].gross_pnl_paise == -160_000  # CE -80k, PE -80k (both 10k -> 6k!)
    assert report.net_pnl_paise == report.gross_pnl_paise - report.total_charges_paise
