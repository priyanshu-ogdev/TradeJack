from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_test_contracts

from algotrader.broker import PaperBroker, SmartAPIBroker, SmartAPIDeps, dispatch_intents
from algotrader.config import (
    BrokerConfig,
    CostConfig,
    RiskConfig,
    StrategyConfig,
    load_broker_config_from_env,
    parse_ist_time_sec,
)
from algotrader.ledger import TradeLedger
from algotrader.models import (
    ExitReason,
    IntentType,
    LegPosition,
    LegStatus,
    OptionType,
    OrderIntent,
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
from algotrader.state_store import reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine


class _SinglePollFakeClient:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows
        self.order_book_calls = 0
        self.placed: list[dict[str, str]] = []

    def generateSession(self, client_code: str, pin: str, totp: str) -> dict[str, object]:
        del client_code, pin, totp
        return {"status": True, "data": {"jwtToken": "JWT", "refreshToken": "REF"}}

    def getfeedToken(self) -> str:
        return "FEED"

    def placeOrder(self, params: dict[str, str]) -> str:
        self.placed.append(dict(params))
        return f"ORD_{len(self.placed)}"

    def modifyOrder(self, params: dict[str, str]) -> dict[str, object]:
        del params
        return {"status": True}

    def cancelOrder(self, order_id: str, variety: str) -> dict[str, object]:
        del order_id, variety
        return {"status": True}

    def orderBook(self) -> dict[str, object]:
        self.order_book_calls += 1
        return {"status": True, "data": list(self.rows)}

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
        return {"status": True, "data": {"ltp": 80000}}

    def terminateSession(self, client_code: str) -> dict[str, object]:
        del client_code
        return {"status": True}


def test_cancel_and_verify_single_orderbook_fetch_and_partial_qty_dispatch() -> None:
    ce, _ = make_test_contracts()
    client = _SinglePollFakeClient(
        [
            {
                "orderid": "SL1",
                "symboltoken": ce.token,
                "variety": "STOPLOSS",
                "status": "cancelled",
                "filledshares": "20",
                "averageprice": "50.00",
            }
        ]
    )
    broker = SmartAPIBroker(
        BrokerConfig(api_key="K", client_code="C1", pin="1", totp_secret="S"),
        RiskConfig(require_static_ip_for_live=False),
        TokenBucketRateLimiter(8),
        SmartAPIDeps(client, lambda _s: "123456", lambda: "203.0.113.1"),
    )
    broker.connect()

    engine = StrangleEngine(StrategyConfig(), CostConfig())
    state = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce, qty=40, status=LegStatus.OPEN, entry_price_paise=10_000, sl_order_id="SL1"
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
            40,
            order_id="SL1",
        ),
        OrderIntent(
            IntentType.EXIT_MARKET,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.NORMAL,
            OrderType.MARKET,
            40,
        ),
    )
    dispatch_intents(engine, broker, state, intents, ts_ns=1_000)
    assert client.order_book_calls == 1
    # Must submit ONLY ONE EXIT_MARKET for the REMAINING 20 qty (no recursive double-exit)!
    assert len(client.placed) == 1
    assert client.placed[0]["quantity"] == "20"


def test_exit_pending_sl_cancel_deadlock_and_urgent_limit_escalation() -> None:
    ce, _ = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(exit_order_type="LIMIT"), CostConfig())

    # EXIT_PENDING with sl_order_id="SL1" and exit_order_id=None -> SL CANCELLED must exit!
    stuck = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.EXIT_PENDING,
            entry_price_paise=10_000,
            sl_order_id="SL1",
            exit_reason=ExitReason.TARGET_PROFIT,
        ),
    )
    _, intents = engine.on_order_update(
        stuck, OrderUpdate("SL1", ce.token, OrderStatus.CANCELLED, 0, 0, 2_000)
    )
    assert len(intents) == 1 and intents[0].intent_type is IntentType.EXIT_MARKET

    # Resting LIMIT exit (TP) must be cancelled and escalated to MARKET on KILL_SWITCH
    resting = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.EXIT_PENDING,
            entry_price_paise=10_000,
            exit_order_id="EX_LIM",
            exit_reason=ExitReason.TARGET_PROFIT,
            exit_order_is_limit=True,
        ),
    )
    halted, kill_intents = engine.force_squareoff(resting, ExitReason.KILL_SWITCH)
    assert halted.phase is StranglePhase.HALTED
    # BS-HIGH-8: emit CANCEL_ORDER only first so a resting LIMIT exit cannot double-SELL.
    assert [i.intent_type for i in kill_intents] == [IntentType.CANCEL_ORDER]
    assert halted.ce_leg is not None and halted.ce_leg.pending_cancel_order_id == "EX_LIM"

    # Once resting LIMIT exit is confirmed cancelled, escalate to EMERGENCY_UNWIND MARKET.
    halted_after_cancel, unwind_intents = engine.on_order_update(
        halted, OrderUpdate("EX_LIM", ce.token, OrderStatus.CANCELLED, 0, 0, 2_500)
    )
    assert len(unwind_intents) == 1
    assert unwind_intents[0].intent_type is IntentType.EMERGENCY_UNWIND
    assert unwind_intents[0].order_type is OrderType.MARKET

    # Once market exit ID is attached, repeating KILL_SWITCH must not re-emit duplicate cancel
    from algotrader.models import OrderSlot

    halted_with_id = engine.attach_order_id(
        halted_after_cancel, OptionType.CE, "EX_KILL", OrderSlot.EXIT
    )
    _, dup_intents = engine.force_squareoff(halted_with_id, ExitReason.KILL_SWITCH)
    assert dup_intents == ()


def test_partial_exits_preserve_full_qty_and_weighted_avg_in_ledger(tmp_path: Path) -> None:
    ce, _ = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(), CostConfig())
    state = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=40,
            status=LegStatus.EXIT_PENDING,
            entry_order_id="E1",
            entry_price_paise=10_000,
            sl_order_id="SL1",
            exit_order_id="EX1",
            exit_reason=ExitReason.STOP_LOSS,
        ),
    )
    # 20 filled on SL1 @ 5000, remaining 20 filled on EX1 @ 4000 -> total 40 @ 4500 = -220000 paise
    state, _ = engine.on_order_update(
        state, OrderUpdate("SL1", ce.token, OrderStatus.CANCELLED, 20, 5_000, 1_000)
    )
    state, _ = engine.on_order_update(
        state, OrderUpdate("EX1", ce.token, OrderStatus.COMPLETE, 20, 4_000, 2_000)
    )
    assert state.realized_pnl_paise == -220_000
    assert state.ce_leg is not None and state.ce_leg.qty == 40
    assert state.ce_leg.exit_price_paise == 4_500

    ledger = TradeLedger(tmp_path / "ledger.jsonl")
    entries = ledger.record_strangle_state(state, CostConfig(), mode="PAPER")
    assert len(entries) == 1
    assert entries[0].qty == 40 and entries[0].gross_pnl_paise == -220_000


def test_reconcile_halted_entry_orphan_with_sl_and_masked_double_fill() -> None:
    ce, pe = make_test_contracts()

    # (a) HALTED ENTRY_PENDING that filled offline must EMERGENCY_UNWIND, not PLACE_SL
    halted_entry = StrangleState(
        phase=StranglePhase.HALTED,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.ENTRY_PENDING,
            entry_order_id="E1",
            exit_reason=ExitReason.KILL_SWITCH,
        ),
    )
    rec, intents = reconcile_with_broker_snapshot(
        halted_entry,
        [{"orderid": "E1", "status": "complete", "filledshares": "20", "averageprice": "100"}],
    )
    assert rec.ce_leg is not None and rec.ce_leg.status is LegStatus.EXIT_PENDING
    assert [i.intent_type for i in intents] == [IntentType.EMERGENCY_UNWIND]

    # (b) Surviving OPEN leg with existing SL1 must cancel SL1 & unwind when sibling entry fails
    orphan_with_sl = StrangleState(
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_order_id="E1",
            entry_price_paise=10_000,
            sl_order_id="SL1",
        ),
        pe_leg=LegPosition(
            contract=pe, qty=20, status=LegStatus.ENTRY_PENDING, entry_order_id="E2"
        ),
    )
    _, orphan_intents = reconcile_with_broker_snapshot(
        orphan_with_sl,
        [{"orderid": "E2", "status": "rejected", "filledshares": "0"}],
    )
    assert [i.intent_type for i in orphan_intents] == [
        IntentType.CANCEL_ORDER,
        IntentType.EMERGENCY_UNWIND,
    ]

    # (c) Partial SL (10) + COMPLETE exit (20) on 20-qty leg must halt as DOUBLE_FILL_DETECTED
    masked = StrangleState(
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
    rec_dbl, _ = reconcile_with_broker_snapshot(
        masked,
        [
            {"orderid": "SL1", "status": "cancelled", "filledshares": "10", "averageprice": "50"},
            {"orderid": "EX1", "status": "complete", "filledshares": "20", "averageprice": "49"},
        ],
    )
    assert rec_dbl.phase is StranglePhase.HALTED and rec_dbl.halt_reason == "DOUBLE_FILL_DETECTED"


def test_paper_limit_cancel_and_invalid_env_product_type(tmp_path: Path) -> None:
    ce, _ = make_test_contracts()
    pb = PaperBroker(CostConfig())
    t0 = parse_ist_time_sec("09:21:00")
    pb.on_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000, t0))
    assert (
        pb.submit_intent(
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
        == []
    )
    oid = pb.last_order_id
    assert oid is not None
    cancel_upds = pb.submit_intent(
        OrderIntent(
            IntentType.CANCEL_ORDER,
            OptionType.CE,
            ce,
            Side.BUY,
            OrderVariety.NORMAL,
            OrderType.LIMIT,
            20,
            order_id=oid,
        ),
        ts_ns=3_000,
    )
    assert len(cancel_upds) == 1 and cancel_upds[0].status is OrderStatus.CANCELLED

    bad_env = tmp_path / ".env"
    bad_env.write_text("ANGEL_PRODUCT_TYPE=NRML\n", encoding="utf-8")
    with pytest.raises(ValueError, match="product_type"):
        load_broker_config_from_env(bad_env)


def test_freeze_qty_non_bfo_rejection_sl_rollback_and_missing_sl_repair(tmp_path: Path) -> None:
    from dataclasses import replace
    from datetime import date

    from conftest import make_test_master

    from algotrader.runner import SessionConfig, TradingSessionRunner

    ce, pe = make_test_contracts()
    client = _SinglePollFakeClient([])
    broker = SmartAPIBroker(
        BrokerConfig(api_key="K", client_code="C1", pin="1", totp_secret="S"),
        RiskConfig(require_static_ip_for_live=False),
        TokenBucketRateLimiter(8),
        SmartAPIDeps(client, lambda _s: "123456", lambda: "203.0.113.1"),
    )
    broker.connect()

    # Over-freeze qty (> 1000) and non-BFO stock exchange rejected safely before API call
    with pytest.raises(ValueError, match="freeze_qty"):
        broker.submit_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                ce,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.MARKET,
                1020,
            ),
            ts_ns=1_000,
        )
    nse_stock = replace(ce, exchange="NSE", symbol="RELIANCE-EQ", lot_size=1)
    with pytest.raises(ValueError, match="BFO"):
        broker.submit_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                nse_stock,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.MARKET,
                1,
            ),
            ts_ns=1_000,
        )
    assert client.placed == []

    # MODIFY_SL failure rolls back optimistic SL trigger/limit/trail_active in runner
    class _RejectModifyBroker(PaperBroker):
        def submit_intent(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
            if intent.intent_type is IntentType.MODIFY_SL:
                raise RuntimeError("modifyOrder rejected")
            return super().submit_intent(intent, ts_ns)

    costs = CostConfig()
    s_cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="09:30:00",
        trail_activate_pct=1.0,
        trail_distance_pct=0.25,
        trail_step_ticks=10,
    )
    r_cfg = RiskConfig(kill_switch_file=str(tmp_path / "KILL_SWITCH"))
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 15), s_cfg, costs, r_cfg),
        make_test_master(),
        _RejectModifyBroker(costs),
    )
    t_entry = parse_ist_time_sec("09:21:00")
    runner.process_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000, t_entry))
    runner.process_tick(Tick(pe.token, 10_000, 9_990, 10_010, 1_000, t_entry))
    runner.process_tick(Tick("99919000", 8_000_000, 0, 0, 2_000, t_entry))
    assert runner.state.ce_leg is not None
    orig_trigger = runner.state.ce_leg.sl_trigger_paise

    # Rally triggers trailing MODIFY_SL which fails -> prior SL state preserved!
    runner.process_tick(Tick(ce.token, 22_000, 21_990, 22_010, 3_000, t_entry + 60))
    assert runner.state.ce_leg is not None
    assert runner.state.ce_leg.sl_trigger_paise == orig_trigger
    assert runner.state.ce_leg.trail_active is False

    # Missing SL on OPEN leg gets repaired by poll_open_orders()
    naked = replace(runner.state, ce_leg=replace(runner.state.ce_leg, sl_order_id=None))
    runner._state = naked
    runner.poll_open_orders()
    assert runner.state.ce_leg is not None and runner.state.ce_leg.sl_order_id is not None
