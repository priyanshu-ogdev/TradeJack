from __future__ import annotations

import logging
import subprocess
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader import cli
from algotrader.broker import PaperBroker, SmartAPIBroker, SmartAPIDeps
from algotrader.broker_errors import BrokerAmbiguousOrderError
from algotrader.config import (
    BrokerConfig,
    CostConfig,
    RiskConfig,
    StrategyConfig,
    parse_ist_time_sec,
)
from algotrader.dynamic_entry import DynamicEntryConfig
from algotrader.dynamic_pair import DynamicPairConfig
from algotrader.ledger import TradeLedger
from algotrader.limit_ladder import LimitLadderConfig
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
from algotrader.move_gate import LiveGateDecision
from algotrader.paper_sim import PaperSimConfig
from algotrader.reconcile import reconcile_full_broker_snapshot
from algotrader.risk_guard import RateLimitExceeded, TokenBucketRateLimiter
from algotrader.runner import MoveGateConfig, SessionConfig, TradingSessionRunner
from algotrader.scrip_master import SensexScripMaster
from algotrader.sizing import slice_intent
from algotrader.state_store import JsonStateStore, reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine


def test_bs_crit_1_flat_sibling_applied_before_flat_cancels_on_halt() -> None:
    ce, pe = make_test_contracts()
    state = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            ce,
            20,
            LegStatus.OPEN,
            entry_order_id="CE_E",
            entry_price_paise=10_000,
            sl_order_id="CE_SL",
            sl_trigger_paise=5_000,
            sl_limit_paise=4_800,
        ),
        pe_leg=LegPosition(
            pe,
            20,
            LegStatus.OPEN,
            entry_order_id="PE_E",
            entry_price_paise=10_000,
            sl_order_id="PE_SL",
            sl_trigger_paise=5_000,
            sl_limit_paise=4_800,
        ),
        trades_today=1,
    )
    orders = [
        {"orderid": "CE_E", "status": "complete", "filledshares": "20", "averageprice": "100.00"},
        {"orderid": "PE_E", "status": "complete", "filledshares": "20", "averageprice": "100.00"},
        {"orderid": "CE_SL", "status": "open", "variety": "STOPLOSS", "filledshares": "0"},
        {"orderid": "PE_SL", "status": "open", "variety": "STOPLOSS", "filledshares": "0"},
    ]
    # CE is flat with a tradebook SELL fill, while PE has unexpected short netqty=-20 (halting).
    trades = [
        {
            "orderid": "CE_SL",
            "symboltoken": ce.token,
            "transactiontype": "SELL",
            "fillsize": "20",
            "fillprice": "50.00",
        }
    ]
    positions = [
        {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": ce.token, "netqty": "0"},
        {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": pe.token, "netqty": "-20"},
    ]
    next_state, intents = reconcile_full_broker_snapshot(
        state, orders, trades, positions, cost_config=CostConfig()
    )
    assert next_state.phase is StranglePhase.HALTED
    assert next_state.ce_leg is not None and next_state.ce_leg.status is LegStatus.CLOSED
    assert next_state.ce_leg.qty == 20
    assert next_state.realized_pnl_paise == (5_000 - 10_000) * 20
    assert next_state.pe_leg is not None and next_state.pe_leg.status is LegStatus.OPEN
    assert all(
        it.leg_side is OptionType.CE and it.intent_type is IntentType.CANCEL_ORDER for it in intents
    )


def test_bs_crit_2_recovery_and_repair_exits_use_safe_limits() -> None:
    ce, pe = make_test_contracts()
    ladder = LimitLadderConfig(buffer_steps_bps=(100, 300), allow_raw_market_fallback=False)
    cfg = StrategyConfig(
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        limit_ladder=ladder,
    )
    # 1) _reconcile_pending_entry emergency unwind under EXITING
    st_pending = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(ce, 20, LegStatus.ENTRY_PENDING, entry_order_id="E1"),
        pe_leg=LegPosition(pe, 0, LegStatus.CLOSED, exit_reason=ExitReason.ORPHAN_UNWIND),
        trades_today=1,
    )
    rec, ints = reconcile_with_broker_snapshot(
        st_pending,
        [{"orderid": "E1", "status": "complete", "filledshares": "20", "averageprice": "100.00"}],
        cfg,
        CostConfig(),
    )
    assert len(ints) == 1
    assert ints[0].order_type is OrderType.LIMIT and ints[0].price_paise > 0
    assert rec.ce_leg is not None and rec.ce_leg.exit_order_is_limit is True

    # 2) _build_repair_intents EXIT_PENDING without order IDs
    st_repair = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            ce, 20, LegStatus.EXIT_PENDING, entry_price_paise=8_000, exit_reason=ExitReason.MANUAL
        ),
        pe_leg=LegPosition(pe, 20, LegStatus.CLOSED, exit_reason=ExitReason.STOP_LOSS),
        trades_today=1,
    )
    rec2, ints2 = reconcile_with_broker_snapshot(st_repair, [], cfg, CostConfig())
    assert len(ints2) == 1 and ints2[0].order_type is OrderType.LIMIT and ints2[0].price_paise > 0
    assert rec2.ce_leg is not None and rec2.ce_leg.exit_order_is_limit is True

    # 3) _unwind_orphan_intents when PE closed qty=0 and CE OPEN
    st_orphan = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-15",
        ce_leg=LegPosition(ce, 20, LegStatus.OPEN, entry_price_paise=9_000, sl_order_id="SL1"),
        pe_leg=LegPosition(pe, 0, LegStatus.CLOSED, exit_reason=ExitReason.ORPHAN_UNWIND),
        trades_today=1,
    )
    rec3, ints3 = reconcile_with_broker_snapshot(
        st_orphan,
        [{"orderid": "SL1", "status": "trigger pending", "variety": "NORMAL"}],
        cfg,
        CostConfig(),
    )
    assert [it.intent_type for it in ints3] == [
        IntentType.CANCEL_ORDER,
        IntentType.EMERGENCY_UNWIND,
    ]
    assert ints3[0].variety is OrderVariety.NORMAL  # BL-3c
    assert ints3[1].order_type is OrderType.LIMIT and ints3[1].price_paise > 0
    assert rec3.ce_leg is not None and rec3.ce_leg.exit_order_is_limit is True

    # 4) runner._repair_missing_exchange_orders never emits raw MARKET under reject_market_orders
    sent_intents: list[OrderIntent] = []

    class _RecPaperBroker(PaperBroker):
        def submit_intent(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
            sent_intents.append(intent)
            return super().submit_intent(intent, ts_ns)

    broker = _RecPaperBroker(
        CostConfig(), sim_config=PaperSimConfig(order_latency_ns=0, reject_market_orders=True)
    )
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 15), cfg, CostConfig(), RiskConfig()),
        make_test_master(),
        broker,
    )
    t0 = parse_ist_time_sec("09:25:00")
    runner.process_tick(Tick(ce.token, 8_000, 7_990, 8_010, 1_000_000_000, t0))
    runner._state = st_repair  # noqa: SLF001
    runner._repair_missing_exchange_orders(1_500_000_000)  # noqa: SLF001
    assert len(sent_intents) == 1
    assert sent_intents[0].order_type is OrderType.LIMIT and sent_intents[0].price_paise > 0
    assert runner.state.phase is StranglePhase.CLOSED


def test_bs_crit_3_closed_leg_preserves_and_polls_pending_cancel() -> None:
    ce, pe = make_test_contracts()
    state = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-15",
        ce_leg=LegPosition(ce, 20, LegStatus.OPEN, entry_price_paise=10_000, sl_order_id="CE_SL"),
        pe_leg=LegPosition(pe, 20, LegStatus.CLOSED, exit_reason=ExitReason.STOP_LOSS),
        trades_today=1,
    )
    orders = [{"orderid": "CE_SL", "status": "open", "variety": "STOPLOSS", "filledshares": "0"}]
    trades = [
        {
            "orderid": "EX_FLAT",
            "symboltoken": ce.token,
            "transactiontype": "SELL",
            "fillsize": "20",
            "fillprice": "60.00",
        }
    ]
    positions = [
        {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": ce.token, "netqty": "0"},
        {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": pe.token, "netqty": "0"},
    ]
    rec, intents = reconcile_full_broker_snapshot(state, orders, trades, positions)
    assert rec.ce_leg is not None and rec.ce_leg.status is LegStatus.CLOSED
    assert rec.ce_leg.pending_cancel_order_id == "CE_SL"
    assert len(intents) == 1 and intents[0].order_id == "CE_SL"

    polled: list[str] = []

    class _PollBroker(PaperBroker):
        def poll_order_updates(self, order_ids: list[str]) -> list[OrderUpdate]:
            polled.extend(order_ids)
            return []

    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 15), StrategyConfig(), CostConfig(), RiskConfig()),
        make_test_master(),
        _PollBroker(CostConfig()),
    )
    runner._state = rec  # noqa: SLF001
    assert not runner._should_skip_pending_intent(rec.ce_leg, intents[0])  # noqa: SLF001
    runner.poll_open_orders(1_000)
    assert "CE_SL" in polled


def test_bs_crit_4_and_high_5_6_dynamic_pair_handoff_abort_and_kill(tmp_path: Path) -> None:
    ce, pe = make_test_contracts()
    sim = PaperSimConfig(
        order_latency_ns=0, cancel_latency_ns=0, depth_book_enabled=False, reject_market_orders=True
    )
    broker = PaperBroker(CostConfig(), sim_config=sim)
    cfg = StrategyConfig(
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        trail_activate_pct=0.20,
        trail_distance_pct=0.10,
        entry_mode="dynamic_buy_stop",
        dynamic_pair=DynamicPairConfig(
            entry=DynamicEntryConfig(
                rebound_bps=200,
                buy_limit_buffer_bps=200,
                min_entry_price_paise=1_000,
                max_entry_price_paise=20_000,
                step_ticks=1,
            ),
            pair_fill_timeout_sec=300,
        ),
    )
    kill_path = tmp_path / "KILL"
    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 15),
            cfg,
            CostConfig(),
            RiskConfig(kill_switch_file=str(kill_path)),
        ),
        make_test_master(),
        broker,
        JsonStateStore(tmp_path / "state.json"),
    )
    t0 = parse_ist_time_sec("09:21:00")
    runner.process_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000_000_000, t0))
    runner.process_tick(Tick(pe.token, 10_000, 9_990, 10_010, 1_000_000_000, t0))
    runner.process_tick(Tick("99919000", 8_000_000, 0, 0, 1_000_000_000, t0))
    assert runner._pair_state is not None  # noqa: SLF001

    # CE triggers and fills while PE stays resting (pair_state still active!).
    runner.process_tick(Tick(ce.token, 10_300, 10_290, 10_310, 2_000_000_000, t0 + 1))
    assert runner.state.ce_leg is not None and runner.state.ce_leg.status is LegStatus.OPEN
    assert runner._pair_state is not None  # noqa: SLF001
    # Subsequent tick on handed-off CE leg must still feed StrangleEngine (trailing/highest LTP).
    runner.process_tick(Tick(ce.token, 15_000, 14_990, 15_010, 3_000_000_000, t0 + 2))
    assert runner.state.ce_leg.highest_ltp_paise >= 15_000
    assert runner._engine._last_ltp_by_token[ce.token] == 15_000  # noqa: SLF001

    # Trigger KILL_SWITCH inside process_tick: PE watch cancels and CE unwinds cleanly.
    kill_path.write_text("STOP", encoding="utf-8")
    runner._risk.is_kill_switch_active(force=True)  # noqa: SLF001 — avoid 10ms cache flakiness
    runner.process_tick(Tick(pe.token, 9_900, 9_890, 9_910, 4_000_000_000, t0 + 3))
    assert runner._pair_state is None  # noqa: SLF001
    assert runner.state.pe_leg is not None and runner.state.pe_leg.status is LegStatus.CLOSED

    # Verify ABORTED closes unfilled ENTRY_PENDING legs and marks CLOSED + ORPHAN_UNWIND.
    runner2 = TradingSessionRunner(
        SessionConfig(date(2026, 12, 15), cfg, CostConfig(), RiskConfig()),
        make_test_master(),
        PaperBroker(CostConfig(), sim_config=sim),
    )
    runner2.process_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000_000_000, t0))
    runner2.process_tick(Tick(pe.token, 10_000, 9_990, 10_010, 1_000_000_000, t0))
    runner2.process_tick(Tick("99919000", 8_000_000, 0, 0, 1_000_000_000, t0))
    assert runner2._pair_state is not None  # noqa: SLF001
    ce_oid = runner2._pair_state.ce_watch.order_id  # noqa: SLF001
    pe_oid = runner2._pair_state.pe_watch.order_id  # noqa: SLF001
    assert ce_oid is not None and pe_oid is not None
    runner2._handle_pair_update(  # noqa: SLF001
        OrderUpdate(ce_oid, ce.token, OrderStatus.CANCELLED, 0, 0, 2_000_000_000)
    )
    assert runner2.state.phase is StranglePhase.CLOSED
    assert runner2.state.last_exit_reason is ExitReason.ORPHAN_UNWIND
    assert runner2._pair_state is None  # noqa: SLF001
    assert runner2.state.ce_leg is not None and runner2.state.ce_leg.status is LegStatus.CLOSED
    assert runner2.state.pe_leg is not None and runner2.state.pe_leg.status is LegStatus.CLOSED


def test_bs_high_7b_8_9_10_and_bl_6d_strategy_guards() -> None:
    ce, pe = make_test_contracts()
    cfg = StrategyConfig(
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        allow_reentry=True,
        ltp_max_age_ns=5_000_000_000,
    )
    eng = StrangleEngine(cfg, CostConfig())

    # BS-HIGH-7b & BL-6d: failed entry cancels ENTRY_PENDING sibling and sets ORPHAN_UNWIND.
    st_ent = StrangleState(
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(ce, 20, LegStatus.ENTRY_PENDING, entry_order_id="E1"),
        pe_leg=LegPosition(pe, 20, LegStatus.ENTRY_PENDING, entry_order_id="E2"),
        trades_today=1,
    )
    st_fail, fail_ints = eng.on_order_update(
        st_ent, OrderUpdate("E1", ce.token, OrderStatus.REJECTED, 0, 0, 1_000)
    )
    assert st_fail.last_exit_reason is ExitReason.ORPHAN_UNWIND
    assert len(fail_ints) == 1
    assert fail_ints[0].intent_type is IntentType.CANCEL_ORDER and fail_ints[0].order_id == "E2"

    # BS-HIGH-8: urgent escalation on resting LIMIT exit emits CANCEL_ORDER ONLY.
    st_ex = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            ce,
            20,
            LegStatus.EXIT_PENDING,
            entry_price_paise=10_000,
            exit_order_id="EX1",
            exit_reason=ExitReason.STOP_LOSS,
            exit_order_is_limit=True,
        ),
        pe_leg=LegPosition(pe, 20, LegStatus.CLOSED, exit_reason=ExitReason.STOP_LOSS),
        trades_today=1,
    )
    st_esc, esc_ints = eng.force_squareoff(st_ex, ExitReason.KILL_SWITCH)
    assert len(esc_ints) == 1 and esc_ints[0].intent_type is IntentType.CANCEL_ORDER
    assert st_esc.ce_leg is not None and st_esc.ce_leg.pending_cancel_order_id == "EX1"

    # BS-HIGH-9: partial OPEN SL fill arms sl_breached_ts_ns (both strategy and state_store).
    st_sl = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            ce,
            40,
            LegStatus.OPEN,
            entry_price_paise=10_000,
            sl_order_id="SL1",
            sl_trigger_paise=5_000,
        ),
        pe_leg=LegPosition(pe, 40, LegStatus.CLOSED, exit_reason=ExitReason.ORPHAN_UNWIND),
        trades_today=1,
        last_exit_reason=ExitReason.ORPHAN_UNWIND,
    )
    st_part, _ = eng.on_order_update(
        st_sl, OrderUpdate("SL1", ce.token, OrderStatus.OPEN, 20, 5_000, 9_000_000_000)
    )
    assert st_part.ce_leg is not None and st_part.ce_leg.sl_triggered is True
    assert st_part.ce_leg.sl_breached_ts_ns == 9_000_000_000
    # BL-6d: completing remaining fill must keep sticky ORPHAN_UNWIND blocking reason!
    st_done, _ = eng.on_order_update(
        st_part, OrderUpdate("SL1", ce.token, OrderStatus.COMPLETE, 40, 5_000, 10_000_000_000)
    )
    assert st_done.last_exit_reason is ExitReason.ORPHAN_UNWIND

    # state_store partial OPEN fill sync
    rec_part, _ = reconcile_with_broker_snapshot(
        st_sl,
        [{"orderid": "SL1", "status": "open", "filledshares": "20", "averageprice": "50.00"}],
        cfg,
        CostConfig(),
    )
    assert rec_part.ce_leg is not None and rec_part.ce_leg.qty == 20
    assert rec_part.ce_leg.sl_triggered is True and rec_part.ce_leg.sl_breached_ts_ns >= 0

    # BFO-20: REST fallback clears stale bid and stale LTP returns 0.
    eng.record_tick_ltp(ce.token, 10_000, bid_paise=9_900, ts_ns=1_000_000_000)
    eng.record_tick_ltp(ce.token, 9_800, ts_ns=2_000_000_000, is_rest_fallback=True)
    assert eng._fresh_bid(ce.token, 2_500_000_000) == 0  # noqa: SLF001
    assert eng._fresh_ltp(ce.token, 2_500_000_000) == 9_800  # noqa: SLF001
    assert eng._fresh_ltp(ce.token, 9_000_000_000) == 0  # noqa: SLF001


def test_bs_med_12_res_14_and_bl_5a_broker_guards() -> None:
    ce, _ = make_test_contracts()

    # BL-5a: default PaperBroker IDs include per-instance nonce.
    pb1 = PaperBroker(CostConfig())
    pb2 = PaperBroker(CostConfig())
    assert pb1._next_id("PAPER") != pb2._next_id("PAPER")  # noqa: SLF001

    # BS-MED-12: submit_sliced_intent separates ambiguous_qty and error_type.
    calls = 0

    class _AmbClient:
        def generateSession(self, *_args: object) -> dict[str, object]:
            return {"status": True, "data": {"jwtToken": "j", "refreshToken": "r"}}

        def getfeedToken(self) -> str:
            return "f"

        def placeOrder(self, _params: dict[str, str]) -> str:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise BrokerAmbiguousOrderError("timeout on child 2")
            return f"OID_{calls}"

        def modifyOrder(self, _params: dict[str, str]) -> dict[str, object]:
            return {"status": True}

        def cancelOrder(self, _oid: str, _var: str) -> dict[str, object]:
            return {"status": True}

        def orderBook(self) -> dict[str, object]:
            return {"status": True, "data": []}

        def tradeBook(self) -> dict[str, object]:
            return {"status": True, "data": []}

        def rmsLimit(self) -> dict[str, object]:
            return {"status": True, "data": {"net": "100000", "availablecash": "100000"}}

        def position(self) -> dict[str, object]:
            return {"status": True, "data": []}

        def holding(self) -> dict[str, object]:
            return {"status": True, "data": []}

        def ltpData(self, *_args: object) -> dict[str, object]:
            return {"status": True, "data": {"ltp": "100.00"}}

        def terminateSession(self, _cc: str) -> dict[str, object]:
            return {"status": True}

    limiter = TokenBucketRateLimiter(4)
    broker = SmartAPIBroker(
        BrokerConfig(api_key="K", client_code="C", pin="1", totp_secret="S"),
        RiskConfig(require_static_ip_for_live=False),
        limiter,
        SmartAPIDeps(_AmbClient(), lambda _s: "123456", lambda: "203.0.113.1"),
    )
    broker.connect()
    big = OrderIntent(
        IntentType.PLACE_ENTRY,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.LIMIT,
        2400,
        price_paise=10_000,
    )
    res = broker.submit_sliced_intent(big, ts_ns=1_000)
    assert res.submitted_qty == 1000
    assert res.ambiguous_qty == 1000
    assert res.failed_qty == 400
    assert res.error_type == "BrokerAmbiguousOrderError"

    # RES-14: reserve_headroom keeps headroom on shared limiter for cancel-verify.
    rl = TokenBucketRateLimiter(4)
    assert rl.try_acquire(reserve_headroom=2) is True
    assert rl.try_acquire(reserve_headroom=2) is True
    assert rl.try_acquire(reserve_headroom=2) is False
    assert rl.try_acquire(reserve_headroom=0) is True
    with pytest.raises(RateLimitExceeded):
        rl.acquire_or_raise(reserve_headroom=2)


def test_bs_low_16_slice_intent_rejects_tag_overflow() -> None:
    ce, _ = make_test_contracts()
    intent = OrderIntent(
        IntentType.PLACE_ENTRY,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.LIMIT,
        2400,
        price_paise=10_000,
        order_tag="TJ1234567890123456",  # 18 chars + "S3" = 20 > 19
    )
    with pytest.raises(ValueError, match="insufficient room for slice suffix"):
        slice_intent(intent)


def test_bl_3a_3b_no_trade_blending_and_marginal_brokerage() -> None:
    ce, pe = make_test_contracts()
    state = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            ce, 20, LegStatus.OPEN, entry_price_paise=10_000, sl_order_id="SL_TRADE2"
        ),
        pe_leg=LegPosition(pe, 20, LegStatus.CLOSED, exit_reason=ExitReason.STOP_LOSS),
        trades_today=2,
    )
    # Trade #1 and Trade #2 share same CE token; tradebook must NOT blend them!
    trades = [
        {
            "orderid": "SL_TRADE1",
            "symboltoken": ce.token,
            "transactiontype": "SELL",
            "fillsize": "20",
            "fillprice": "50.00",
        },
        {
            "orderid": "SL_TRADE2",
            "symboltoken": ce.token,
            "transactiontype": "SELL",
            "fillsize": "20",
            "fillprice": "180.00",
        },
    ]
    positions = [
        {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": ce.token, "netqty": "0"},
        {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": pe.token, "netqty": "0"},
    ]
    rec, _ = reconcile_full_broker_snapshot(state, [], trades, positions, cost_config=CostConfig())
    assert rec.ce_leg is not None and rec.ce_leg.status is LegStatus.CLOSED
    assert rec.ce_leg.exit_price_paise == 18_000
    assert rec.realized_pnl_paise == (18_000 - 10_000) * 20

    # BL-3b: second partial fill on same order skips flat Rs 20 brokerage.
    st_p = replace(
        state,
        ce_leg=LegPosition(
            ce,
            20,
            LegStatus.OPEN,
            entry_price_paise=10_000,
            sl_order_id="SL_P",
            sl_filled_qty=20,
            sl_filled_value_paise=200_000,
        ),
    )
    tr_p = [
        {
            "orderid": "SL_P",
            "symboltoken": ce.token,
            "transactiontype": "SELL",
            "fillsize": "40",
            "fillprice": "100.00",
        }
    ]
    rec_p, _ = reconcile_full_broker_snapshot(st_p, [], tr_p, positions, cost_config=CostConfig())
    # Charges on 200_000 without Rs 20 flat brokerage must be < Rs 20 (2_000 paise).
    assert 0 < rec_p.charges_paise < 2_000


def test_bl_4a_5b_6a_6b_6c_and_7_backlog_fixes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    # BL-4a: inward nudge tiebreak prefers outward equidistant contract.
    rows = [
        {
            "token": "C1",
            "symbol": "SENSEX26DEC80500CE",
            "name": "SENSEX",
            "expiry": "31DEC2026",
            "strike": "8050000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
        {
            "token": "C2",
            "symbol": "SENSEX26DEC80600CE",
            "name": "SENSEX",
            "expiry": "31DEC2026",
            "strike": "8060000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
        {
            "token": "C3",
            "symbol": "SENSEX26DEC80400CE",
            "name": "SENSEX",
            "expiry": "31DEC2026",
            "strike": "8040000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
        {
            "token": "P1",
            "symbol": "SENSEX26DEC79500PE",
            "name": "SENSEX",
            "expiry": "31DEC2026",
            "strike": "7950000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
    ]
    master = SensexScripMaster.from_records(rows)
    ce_sel, _ = master.select_balanced_strangle_contracts(
        date(2026, 12, 31),
        8_000_000,
        "points",
        500,
        ltp_by_token={"C1": 7_000, "C2": 10_000, "C3": 10_000, "P1": 10_000},
        max_adjust_steps=1,
    )
    assert ce_sel.token == "C2"  # Outward 80600 preferred over inward 80400 at equal skew/distance

    # BL-5b: mixed ledger modes emit warning in ledger + CLI tax-report.
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = TradeLedger(ledger_path)
    ce, pe = make_test_contracts()
    for mode, tag in (("PAPER", "t1"), ("LIVE", "t2")):
        st = StrangleState(
            phase=StranglePhase.CLOSED,
            trade_date="2026-12-15",
            ce_leg=LegPosition(
                ce,
                20,
                LegStatus.CLOSED,
                entry_price_paise=10_000,
                exit_price_paise=12_000,
                exit_order_id=tag,
                exit_reason=ExitReason.TARGET_PROFIT,
            ),
            pe_leg=LegPosition(
                pe,
                20,
                LegStatus.CLOSED,
                entry_price_paise=10_000,
                exit_price_paise=5_000,
                exit_order_id=f"{tag}_p",
                exit_reason=ExitReason.STOP_LOSS,
            ),
            trades_today=1,
        )
        ledger.record_strangle_state(st, CostConfig(), mode=mode)  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING):
        ledger.summarize_fy("FY2026-27", mode=None)
    assert any("Mixing multiple ledger modes" in r.message for r in caplog.records)
    rc = cli.main(["tax-report", "--ledger", str(ledger_path), "--fy", "FY2026-27"])
    assert rc == 0
    assert "warning=MIXED_LEDGER_MODES" in capsys.readouterr().err

    # BL-6a & BL-6b: persisted gate decision sidecar survives restart.
    store = JsonStateStore(tmp_path / "gstate.json")
    dec = LiveGateDecision(date(2026, 12, 15), 70, 0.50, 0.72, 95.0, True, 120, "GATE_PASS")
    store.save_gate_decision(dec)
    assert store.load_gate_decision(date(2026, 12, 15)) == dec
    assert store.load_gate_decision(date(2026, 12, 16)) is None
    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 15),
            StrategyConfig(),
            CostConfig(),
            RiskConfig(),
            move_gate=MoveGateConfig(history_csv=str(tmp_path / "missing.csv")),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
        store,
    )
    assert runner._gate_decision == dec  # noqa: SLF001
    runner._evaluate_or5_decision()  # noqa: SLF001
    assert runner._gate_decision == dec  # noqa: SLF001

    # BL-6c: fetch_sensex_history rejects invalid candles & bad headers.
    import scripts.fetch_sensex_history as fsh

    assert fsh._validate_candle_row("2026-12-15T09:15:00+05:30", 100, 110, 90, 105, 0) is not None  # noqa: SLF001
    assert fsh._validate_candle_row("bad-ts", 100, 110, 90, 105, 0) is None  # noqa: SLF001
    assert fsh._validate_candle_row("2026-12-15T09:15:00+05:30", 100, 95, 90, 105, 0) is None  # noqa: SLF001
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        fsh._load_existing_rows(bad_csv)  # noqa: SLF001

    # BL-7: WireGuard script documents & validates client public key format.
    sh_text = Path("infra/oracle-wireguard/server-setup.sh").read_text(encoding="utf-8")
    assert "^[A-Za-z0-9+/]{43}=$" in sh_text
    assert "SEC-07" in sh_text
    readme_text = Path("infra/oracle-wireguard/README.md").read_text(encoding="utf-8")
    assert "client_private.key" in readme_text
    _ = subprocess.CompletedProcess
    _ = SimpleNamespace
