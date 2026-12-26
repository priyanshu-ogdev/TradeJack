from __future__ import annotations

import logging
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader.broker import (
    AccountFunds,
    PaperBroker,
    SmartAPIBroker,
    SmartAPIDeps,
    _attach_redactor,
    dispatch_intents_safe,
    extract_ws_depth,
    validate_bfo_order_intent,
)
from algotrader.broker_errors import (
    BrokerAmbiguousOrderError,
    BrokerAuthError,
    BrokerRateLimitError,
    BrokerRejectedError,
    BrokerStaticIpError,
    BrokerTransientError,
    classify_broker_exception,
)
from algotrader.config import BrokerConfig, CostConfig, RiskConfig, StrategyConfig
from algotrader.costs import compute_order_charges_paise
from algotrader.models import (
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
from algotrader.paper_sim import DepthLevel
from algotrader.reconcile import reconcile_full_broker_snapshot
from algotrader.risk_guard import TokenBucketRateLimiter
from algotrader.runner import CapitalSizingConfig, SessionConfig, TradingSessionRunner
from algotrader.runtime import PendingIntentQueue, build_order_tag
from algotrader.sizing import slice_intent
from algotrader.state_store import JsonStateStore, reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine


def _active_state(
    *, ce_qty: int = 40, pe_qty: int = 40, trade_date: str = "2026-12-15"
) -> StrangleState:
    ce, pe = make_test_contracts()
    return StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date=trade_date,
        ce_leg=LegPosition(
            contract=ce,
            qty=ce_qty,
            status=LegStatus.OPEN,
            entry_price_paise=5_000,
            entry_order_id="E1",
            sl_order_id="SL1",
            sl_trigger_paise=2_500,
            sl_limit_paise=2_250,
            entry_filled_qty=ce_qty,
            entry_filled_value_paise=ce_qty * 5_000,
            buy_order_count=1,
        ),
        pe_leg=LegPosition(
            contract=pe,
            qty=pe_qty,
            status=LegStatus.OPEN,
            entry_price_paise=5_000,
            entry_order_id="E2",
            sl_order_id="SL2",
            sl_trigger_paise=2_500,
            sl_limit_paise=2_250,
            entry_filled_qty=pe_qty,
            entry_filled_value_paise=pe_qty * 5_000,
            buy_order_count=1,
        ),
        trades_today=1,
    )


def test_p0_01_recursive_cancel_no_double_sell_and_tagged_exit() -> None:
    ce, _ = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(), CostConfig())
    state = _active_state()
    state, intents = engine.force_squareoff(state, ExitReason.TIME_SQUAREOFF)
    submitted: list[OrderIntent] = []

    class _CancelOkExitFailBroker:
        last_order_id: str | None = None

        def submit_intent(self, intent: OrderIntent, ts_ns: int = 0) -> list[OrderUpdate]:
            submitted.append(intent)
            if intent.intent_type is IntentType.CANCEL_ORDER:
                self.last_order_id = intent.order_id
                return [
                    OrderUpdate(intent.order_id or "", ce.token, OrderStatus.CANCELLED, 0, 0, ts_ns)
                ]
            raise BrokerAmbiguousOrderError("timeout after write")

        def on_tick(self, tick: Tick) -> list[OrderUpdate]:
            return []

        def fetch_order_book(self) -> list[dict[str, object]]:
            return []

        def poll_order_updates(self, order_ids: Any) -> list[OrderUpdate]:
            return []

    tags: list[str] = []

    def _tagger(st: StrangleState, it: OrderIntent) -> tuple[StrangleState, OrderIntent]:
        tag = f"TJ15TEST{len(tags) + 1}"
        tags.append(tag)
        return st, replace(it, order_tag=tag)

    _, failures = dispatch_intents_safe(
        engine,
        cast(Any, _CancelOkExitFailBroker()),
        state,
        intents,
        ts_ns=1_000,
        tag_intent=_tagger,
    )
    exits = [i for i in submitted if i.intent_type is IntentType.EXIT_MARKET]
    # Must submit at most ONE exit per leg (never recursive + outer double sell).
    assert len([i for i in exits if i.leg_side is OptionType.CE]) == 1
    assert len([i for i in exits if i.leg_side is OptionType.PE]) == 1
    assert len(failures) == 2


def test_p0_02_zero_price_cancel_fill_blocks_outer_exit_and_sl_clear() -> None:
    ce, _ = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(), CostConfig())
    state = _active_state()
    state, intents = engine.force_squareoff(state, ExitReason.KILL_SWITCH)
    exit_calls: list[OrderIntent] = []

    class _ZeroPriceCompleteBroker:
        last_order_id: str | None = None

        def submit_intent(self, intent: OrderIntent, ts_ns: int = 0) -> list[OrderUpdate]:
            if intent.intent_type is IntentType.CANCEL_ORDER:
                self.last_order_id = intent.order_id
                return [
                    OrderUpdate(intent.order_id or "", ce.token, OrderStatus.COMPLETE, 40, 0, ts_ns)
                ]
            exit_calls.append(intent)
            return []

        def on_tick(self, tick: Tick) -> list[OrderUpdate]:
            return []

        def fetch_order_book(self) -> list[dict[str, object]]:
            return []

        def poll_order_updates(self, order_ids: Any) -> list[OrderUpdate]:
            return []

    out_state, _ = dispatch_intents_safe(
        engine, cast(Any, _ZeroPriceCompleteBroker()), state, intents, 1_000
    )
    assert exit_calls == []
    assert out_state.ce_leg is not None and out_state.ce_leg.pending_cancel_order_id == "SL1"

    # Partial CANCELLED with avg_price_paise=0 must NOT clear sl_order_id or fire full-qty EXIT.
    leg_state = _active_state()
    after, followups = engine.on_order_update(
        leg_state, OrderUpdate("SL1", ce.token, OrderStatus.CANCELLED, 20, 0, 2_000)
    )
    assert followups == ()
    assert after.ce_leg is not None and after.ce_leg.sl_order_id == "SL1"
    assert after.ce_leg.qty == 40


def test_p0_03_split_exit_retry_resets_dead_exit_order_accumulators() -> None:
    ce, pe = make_test_contracts()
    costs = CostConfig()
    engine = StrangleEngine(StrategyConfig(), costs)
    state = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=60,
            status=LegStatus.EXIT_PENDING,
            entry_price_paise=10_000,
            entry_order_id="E1",
            exit_order_id="EX1",
            entry_filled_qty=60,
            entry_filled_value_paise=600_000,
            buy_order_count=1,
        ),
        pe_leg=LegPosition(
            contract=pe,
            qty=60,
            status=LegStatus.CLOSED,
            entry_price_paise=10_000,
            exit_price_paise=10_000,
            entry_order_id="E2",
            exit_order_id="EX2P",
        ),
    )
    # EX1 fills 20 @ 6500 then cancels; EX2 fills remaining 40 @ 6000.
    s1, _ = engine.on_order_update(
        state, OrderUpdate("EX1", ce.token, OrderStatus.CANCELLED, 20, 6_500, 1_000)
    )
    assert s1.ce_leg is not None and s1.ce_leg.qty == 40
    assert s1.ce_leg.exit_filled_qty == 0 and s1.ce_leg.exit_filled_value_paise == 0
    s2 = engine.attach_order_id(s1, OptionType.CE, "EX2", OrderSlot.EXIT)
    s3, _ = engine.on_order_update(
        s2, OrderUpdate("EX2", ce.token, OrderStatus.COMPLETE, 40, 6_000, 2_000)
    )
    assert s3.ce_leg is not None and s3.ce_leg.status is LegStatus.CLOSED
    assert s3.ce_leg.sell_order_count == 2
    assert s3.realized_pnl_paise == (20 * 6_500 + 40 * 6_000) - 600_000
    exp_chg = compute_order_charges_paise(Side.SELL, 130_000, costs) + compute_order_charges_paise(
        Side.SELL, 240_000, costs
    )
    assert s3.charges_paise == exp_chg

    # Same reset in state_store.reconcile_with_broker_snapshot for partial CANCELLED EX1 -> EX2
    rec, _ = reconcile_with_broker_snapshot(
        state,
        [{"orderid": "EX1", "status": "cancelled", "filledshares": "20", "averageprice": "65.00"}],
    )
    assert rec.ce_leg is not None and rec.ce_leg.exit_filled_qty == 0
    assert rec.ce_leg.exit_filled_value_paise == 0


def test_p0_04_write_error_classification_and_word_boundary_429() -> None:
    assert isinstance(
        classify_broker_exception(ValueError("bad parse"), "placeOrder", is_write=True),
        BrokerAmbiguousOrderError,
    )
    assert isinstance(
        classify_broker_exception(RuntimeError("err=1429"), "placeOrder", is_write=True),
        BrokerAmbiguousOrderError,
    )
    assert isinstance(
        classify_broker_exception(RuntimeError("err=1429"), "orderBook", is_write=False),
        BrokerTransientError,
    )
    assert isinstance(
        classify_broker_exception(RuntimeError("HTTP 429 too busy"), "orderBook", is_write=False),
        BrokerRateLimitError,
    )


def test_p0_07_08_pending_queue_coalescing_and_order_tag_len_19() -> None:
    ce, _ = make_test_contracts()
    q = PendingIntentQueue()
    c1 = OrderIntent(
        IntentType.CANCEL_ORDER,
        OptionType.CE,
        ce,
        Side.SELL,
        OrderVariety.STOPLOSS,
        OrderType.STOPLOSS_LIMIT,
        20,
        order_id="SL1",
    )
    c2 = OrderIntent(
        IntentType.CANCEL_ORDER,
        OptionType.CE,
        ce,
        Side.SELL,
        OrderVariety.NORMAL,
        OrderType.LIMIT,
        20,
        order_id="EX1",
    )
    assert q.enqueue(c1, 100) and q.enqueue(c2, 100)
    assert len(q) == 2 and q.has_key(OptionType.CE, IntentType.CANCEL_ORDER, "SL1")
    e1 = OrderIntent(
        IntentType.EXIT_MARKET,
        OptionType.CE,
        ce,
        Side.SELL,
        OrderVariety.NORMAL,
        OrderType.MARKET,
        20,
    )
    e2 = OrderIntent(
        IntentType.EMERGENCY_UNWIND,
        OptionType.CE,
        ce,
        Side.SELL,
        OrderVariety.NORMAL,
        OrderType.MARKET,
        20,
    )
    q.enqueue(e2, 100)
    q.enqueue(e1, 100)
    assert len(q) == 3
    due = q.pop_due(5_000_000_000)
    exits = [
        d.intent
        for d in due
        if d.intent.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND)
    ]
    assert len(exits) == 1 and exits[0].intent_type is IntentType.EMERGENCY_UNWIND

    base_tag = build_order_tag("2026-12-28", OptionType.CE, OrderSlot.ENTRY, 999, "abcd")
    assert len(base_tag) <= 15
    big_ok = OrderIntent(
        IntentType.PLACE_ENTRY,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.MARKET,
        2400,
        order_tag=base_tag,
    )
    sliced = slice_intent(big_ok)
    assert [c.order_tag for c in sliced] == [f"{base_tag}S1", f"{base_tag}S2", f"{base_tag}S3"]
    assert all(len(c.order_tag) <= 19 for c in sliced)

    big_overlong = OrderIntent(
        IntentType.PLACE_ENTRY,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.MARKET,
        2400,
        order_tag="TJ28ABCDCE123456789",
    )
    # BS-LOW-16: refuse silent truncation of attempt digits on overlong base tags.
    with pytest.raises(ValueError, match="insufficient room for slice suffix"):
        slice_intent(big_overlong)
    with pytest.raises(ValueError, match="order_tag"):
        validate_bfo_order_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                ce,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.MARKET,
                20,
                order_tag="A" * 20,
            )
        )


def test_p0_09_place_order_full_response_and_proxy_env_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ce, _ = make_test_contracts()

    class _FullRespClient:
        def generateSession(self, *_args: object) -> dict[str, object]:
            return {"status": True, "data": {"jwtToken": "J", "refreshToken": "R"}}

        def getfeedToken(self) -> str:
            return "F"

        def placeOrderFullResponse(self, _params: dict[str, object]) -> dict[str, object]:
            return {"status": False, "errorcode": "AB1019", "message": "Margin shortfall"}

        def placeOrder(self, _params: dict[str, object]) -> None:
            raise AssertionError("Should prefer placeOrderFullResponse")

    cfg = BrokerConfig(api_key="k", client_code="c", pin="1", totp_secret="s")
    risk = RiskConfig(expected_static_ipv4="203.0.113.10", require_static_ip_for_live=True)
    broker = SmartAPIBroker(
        cfg,
        risk,
        TokenBucketRateLimiter(8),
        deps=SmartAPIDeps(
            smart_client=cast(Any, _FullRespClient()),
            totp_provider=lambda _s: "123456",
            ip_fetcher=lambda: "203.0.113.10",
        ),
    )
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8080")
    with pytest.raises(BrokerStaticIpError, match="HTTPS_PROXY"):
        broker.connect()
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    broker.connect()
    with pytest.raises(BrokerRejectedError, match="AB1019"):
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
            1_000,
        )


def test_p0_15_handler_redacts_propagated_child_logger_records() -> None:
    root = logging.getLogger("tj_test_root")
    root.setLevel(logging.INFO)
    root.propagate = False
    captured: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(self.format(record))

    handler = _ListHandler()
    root.addHandler(handler)
    _attach_redactor(root)
    try:
        child = logging.getLogger("tj_test_root.child")
        child.info("x-api-key: SUPERSECRET99 Authorization: Bearer JWTXYZ")
    finally:
        root.removeHandler(handler)
    assert captured
    assert "SUPERSECRET99" not in captured[0] and "JWTXYZ" not in captured[0]


def test_p0_13_urgent_escalation_cancel_does_not_exhaust_retries() -> None:
    ce, pe = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(max_exit_retries=3), CostConfig())
    state = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.EXIT_PENDING,
            entry_price_paise=5_000,
            exit_order_id="EX_4",
            exit_order_is_limit=True,
            exit_retries=3,
            exit_reason=ExitReason.KILL_SWITCH,
            pending_cancel_order_id="EX_4",
            pending_cancel_reason=ExitReason.KILL_SWITCH,
        ),
        pe_leg=LegPosition(contract=pe, qty=20, status=LegStatus.CLOSED),
    )
    out, intents = engine.on_order_update(
        state, OrderUpdate("EX_4", ce.token, OrderStatus.CANCELLED, 0, 0, 1_000)
    )
    assert out.phase is not StranglePhase.HALTED
    assert any(i.intent_type is IntentType.EMERGENCY_UNWIND for i in intents)


def test_p0_20_paper_broker_clears_ghost_depth_and_extracts_empty_keys() -> None:
    ce, _ = make_test_contracts()
    assert extract_ws_depth({"token": ce.token, "best_5_buy_data": [], "best_5_sell_data": []}) == (
        ce.token,
        (),
        (),
    )
    pb = PaperBroker(CostConfig())
    pb.update_depth(ce.token, (DepthLevel(10_000, 100),), ())
    pb.submit_intent(
        OrderIntent(
            IntentType.PLACE_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=6_650,
            trigger_paise=7_000,
        ),
        1_000,
    )
    # Crash tick with contradicting BBO clears stale Rs 100 depth -> must gap-skip (0-fill)!
    upds = pb.on_tick(Tick(ce.token, 4_000, 3_950, 4_050, 2_000, 34_000))
    assert len(upds) == 1 and upds[0].status is OrderStatus.OPEN and upds[0].filled_qty == 0
    assert pb._depth_bids[ce.token] == () and pb.stats.gap_skips == 1


def test_p0_05_06_10_11_12_runner_safety_guards(tmp_path: Path) -> None:
    ce, pe = make_test_contracts()
    master = make_test_master()
    kill_path = tmp_path / "KILL_SWITCH"
    store = JsonStateStore(tmp_path / "state.json")

    # P0-12: CARRYFORWARD rollover updates trade_date, expiry flag & resets day orders.
    carry_state = _active_state(trade_date="2026-12-16")
    store.save(carry_state)

    class _RolloverBroker(PaperBroker):
        is_connected = True
        funds_calls = 0
        reject_mode = ""

        def submit_intent(self, intent: OrderIntent, ts_ns: int = 0) -> list[OrderUpdate]:
            if self.reject_mode == "SL" and intent.intent_type is IntentType.PLACE_SL:
                raise BrokerRejectedError("invalid trigger")
            if self.reject_mode == "ENTRY" and intent.leg_side is OptionType.CE:
                raise BrokerRejectedError("RMS rejected")
            if self.reject_mode == "CANCEL" and intent.intent_type is IntentType.CANCEL_ORDER:
                raise BrokerRejectedError("already filled")
            if self.reject_mode == "EXIT" and intent.intent_type in (
                IntentType.EXIT_MARKET,
                IntentType.EMERGENCY_UNWIND,
            ):
                raise BrokerRejectedError("Market Order Out Of Range")
            if self.reject_mode == "RATE":
                raise BrokerRateLimitError("AB1004")
            return super().submit_intent(intent, ts_ns)

        def fetch_funds(self) -> AccountFunds:
            self.funds_calls += 1
            if self.reject_mode == "RATE":
                raise BrokerRateLimitError("AB1004")
            if self.reject_mode == "AUTH":
                raise BrokerAuthError("AG8001")
            return AccountFunds(
                net_available_paise=5_000_000,
                available_cash_paise=5_000_000,
                utilized_margin_paise=0,
            )

    rb = _RolloverBroker(CostConfig())
    runner = TradingSessionRunner(
        SessionConfig(
            trade_date=date(2026, 12, 17),  # matches contract expiry 2026-12-17!
            strategy=StrategyConfig(max_exit_retries=1),
            costs=CostConfig(),
            risk=RiskConfig(kill_switch_file=str(kill_path)),
            product_type="CARRYFORWARD",
            enforce_market_hours=False,
        ),
        master,
        rb,
        store,
    )
    assert runner.state.trade_date == "2026-12-17"
    assert runner.state.is_expiry_day is True
    assert runner.state.trades_today == 0
    # Expired day-1 "SL1" was cleared and day-2 reconcile immediately placed fresh "PSL_1".
    assert runner.state.ce_leg is not None
    assert runner.state.ce_leg.sl_order_id is not None and runner.state.ce_leg.sl_order_id != "SL1"

    # P0-05: HALTED reconcile returns no repair intents.
    halted_state, repairs = reconcile_full_broker_snapshot(
        StrangleState(
            phase=StranglePhase.HALTED,
            trade_date="2026-12-15",
            ce_leg=carry_state.ce_leg,
            pe_leg=carry_state.pe_leg,
            halt_reason="EXIT_ORDER_RETRIES_EXHAUSTED",
        ),
        [],
        [],
        [],
    )
    assert halted_state.phase is StranglePhase.HALTED and repairs == ()

    # P0-10: RMS rate limit must NOT crash _handle_spot_tick, and fetch_funds is cached.
    rb.reject_mode = "RATE"
    r2 = TradingSessionRunner(
        SessionConfig(
            trade_date=date(2026, 12, 15),
            strategy=StrategyConfig(),
            costs=CostConfig(),
            risk=RiskConfig(kill_switch_file=str(tmp_path / "k2")),
            sizing=CapitalSizingConfig(mode="rms"),
            enforce_market_hours=False,
        ),
        master,
        rb,
    )
    r2.process_tick(Tick(ce.token, 5_000, 4_990, 5_010, 1_000, 33_660))
    r2.process_tick(Tick(pe.token, 5_000, 4_990, 5_010, 1_000, 33_660))
    r2.process_tick(Tick("SENSEX_SPOT", 8_000_000, 0, 0, 2_000, 33_660))
    assert r2.state.phase is StranglePhase.IDLE

    # TST-03: _handle_rejected_order branches (PLACE_ENTRY, CANCEL_ORDER, EXIT_MARKET halt)
    r3 = TradingSessionRunner(
        SessionConfig(
            trade_date=date(2026, 12, 15),
            strategy=StrategyConfig(max_exit_retries=1),
            costs=CostConfig(),
            risk=RiskConfig(kill_switch_file=str(tmp_path / "k3")),
            enforce_market_hours=False,
        ),
        master,
        rb,
    )
    r3._state = StrangleState(
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(contract=ce, qty=20, status=LegStatus.ENTRY_PENDING),
        pe_leg=LegPosition(contract=pe, qty=20, status=LegStatus.OPEN, sl_order_id="SL2"),
    )
    r3._handle_rejected_order(
        OrderIntent(
            IntentType.PLACE_ENTRY,
            OptionType.CE,
            ce,
            Side.BUY,
            OrderVariety.NORMAL,
            OrderType.MARKET,
            20,
        ),
        1_000,
    )
    assert r3.state.ce_leg is not None and r3.state.ce_leg.status is LegStatus.CLOSED
    r3._handle_rejected_order(
        OrderIntent(
            IntentType.CANCEL_ORDER,
            OptionType.PE,
            pe,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            order_id="SL2",
        ),
        2_000,
    )
    assert r3._reconcile_needed is True
    exit_it = OrderIntent(
        IntentType.EXIT_MARKET,
        OptionType.PE,
        pe,
        Side.SELL,
        OrderVariety.NORMAL,
        OrderType.MARKET,
        20,
    )
    r3._handle_rejected_order(exit_it, 3_000)
    assert r3.state.pe_leg is not None and r3.state.pe_leg.exit_retries == 1
    r3._handle_rejected_order(exit_it, 4_000)
    assert r3.state.phase is StranglePhase.HALTED
    assert r3.state.halt_reason == "EXIT_ORDER_RETRIES_EXHAUSTED"

    # P0-06: _should_skip_pending_intent blocks PLACE_SL under KILL_SWITCH & EXIT_MARKET over SL.
    open_leg = carry_state.ce_leg
    assert open_leg is not None
    assert r3._should_skip_pending_intent(
        open_leg,
        OrderIntent(
            IntentType.PLACE_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            40,
            price_paise=2_000,
            trigger_paise=2_500,
        ),
        kill_active=True,
    )
    assert r3._should_skip_pending_intent(
        open_leg,
        OrderIntent(
            IntentType.EXIT_MARKET,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.NORMAL,
            OrderType.MARKET,
            40,
        ),
        kill_active=False,
    )
