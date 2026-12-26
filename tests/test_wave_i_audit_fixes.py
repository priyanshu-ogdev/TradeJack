from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader.backtest import Backtester, HistoricalTickRow
from algotrader.broker import (
    PaperBroker,
    SmartAPIBroker,
    SmartAPIDeps,
    _SecretRedactingFilter,
    parse_ws_quote,
)
from algotrader.broker_errors import (
    BrokerAmbiguousOrderError,
    classify_smartapi_response,
    redact_secret_text,
)
from algotrader.config import (
    BrokerConfig,
    CostConfig,
    RiskConfig,
    StrategyConfig,
)
from algotrader.dynamic_entry import (
    DynamicBuyWatchEngine,
    DynamicEntryConfig,
    LegEntryWatch,
    WatchStatus,
    watch_from_dict,
)
from algotrader.dynamic_pair import (
    DynamicPairConfig,
    DynamicPairCoordinator,
    DynamicPairState,
    PairStatus,
    pair_from_dict,
)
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
)
from algotrader.paper_sim import PaperSimConfig
from algotrader.reconcile import reconcile_full_broker_snapshot
from algotrader.risk_guard import (
    DailyRiskGuard,
    RateLimitExceeded,
    TokenBucketRateLimiter,
    fetch_public_ipv4,
    verify_static_ipv6,
)
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.scrip_master import SensexScripMaster
from algotrader.state_store import JsonStateStore, reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine


def test_broker_errors_ambiguous_codes_and_escaped_redaction() -> None:
    for code in ("AB1000", "AB2001"):
        err = classify_smartapi_response(
            {"status": False, "errorcode": code, "message": "failed"},
            "placeOrder",
            is_write=True,
        )
        assert isinstance(err, BrokerAmbiguousOrderError)

    for status_msg in (
        "HTTP 408 timeout",
        "HTTP 500 internal error",
        "status: 524 origin timed out",
        "something went wrong",
    ):
        err = classify_smartapi_response(
            {"status": False, "errorcode": "ERR", "message": status_msg},
            "placeOrder",
            is_write=True,
        )
        assert isinstance(err, BrokerAmbiguousOrderError)

    raw = r'{"access_token\":\"secret123\",\"passphrase\":\"p@ss\",\"signature\":\"sig99\"}'
    redacted = redact_secret_text(raw)
    assert "secret123" not in redacted
    assert "p@ss" not in redacted
    assert "sig99" not in redacted

    filt = _SecretRedactingFilter()
    rec = logging.LogRecord(
        "test", logging.INFO, __file__, 1, "token=%s", ("my_super_token",), None
    )
    assert filt.filter(rec) is True
    assert "my_super_token" not in rec.getMessage()

    class _ExplodingMsg:
        def __str__(self) -> str:
            raise RuntimeError("boom")

    bad_rec = logging.LogRecord("test", logging.INFO, __file__, 1, _ExplodingMsg(), (), None)
    assert filt.filter(bad_rec) is True
    assert bad_rec.getMessage() == "[REDACTED_LOG_RECORD]"


def test_broker_ws_parsing_guards_and_read_limiter_order() -> None:
    assert parse_ws_quote("not-a-dict", ts_ns=1, ist_sec=34_000) is None  # type: ignore[arg-type]
    assert (
        parse_ws_quote({"token": "802", "last_traded_price": 1e308}, ts_ns=1, ist_sec=34_000)
        is None
    )
    # None depth list and missing-quantity entries must not yield ghost bids/asks
    tick = parse_ws_quote(
        {
            "token": "802",
            "last_traded_price": 12_505,
            "best_5_buy_data": None,
            "best_5_sell_data": [{"price": 12_515}],
            "exchange_timestamp": "9999999999999999",
        },
        ts_ns=100,
        ist_sec=34_000,
    )
    assert tick is not None
    assert tick.bid_paise == 0
    assert tick.ask_paise == 0
    assert tick.exchange_ts_ms == 0

    cfg = BrokerConfig(api_key="K", client_code="C1", pin="1234", totp_secret="SECRET")
    risk = RiskConfig(require_static_ip_for_live=False)

    class _RateLimitedBookClient:
        def orderBook(self) -> dict[str, object]:
            return {"status": False, "errorcode": "AB1001", "message": "Access denied rate limit"}

        def cancelOrder(self, order_id: str, variety: str) -> dict[str, object]:
            del order_id, variety
            return {"status": True}

    broker = SmartAPIBroker(
        cfg,
        risk,
        TokenBucketRateLimiter(8),
        SmartAPIDeps(_RateLimitedBookClient(), lambda _s: "123456", lambda: "203.0.113.1"),
    )
    ce, _ = make_test_contracts()
    intent = OrderIntent(
        IntentType.CANCEL_ORDER,
        OptionType.CE,
        ce,
        Side.SELL,
        OrderVariety.NORMAL,
        OrderType.LIMIT,
        qty=20,
        order_id="ORD1",
    )
    with pytest.raises(BrokerAmbiguousOrderError):
        broker._cancel_and_verify(intent)  # noqa: SLF001

    # Verify _acquire_read rejects on _read_limiter without consuming shared _limiter tokens
    shared = TokenBucketRateLimiter(5)
    broker2 = SmartAPIBroker(
        cfg,
        risk,
        shared,
        SmartAPIDeps(_RateLimitedBookClient(), lambda _s: "123456", lambda: "203.0.113.1"),
    )
    broker2._read_limiter = TokenBucketRateLimiter(1)  # noqa: SLF001
    broker2._read_limiter.acquire_or_raise(max_wait_sec=0.0)  # noqa: SLF001
    with pytest.raises(RateLimitExceeded):
        broker2._acquire_read(allow_reserved=False)  # noqa: SLF001
    # Shared limiter still has all 5 tokens free
    for _ in range(5):
        shared.acquire_or_raise(max_wait_sec=0.0)


def test_broker_fetch_order_book_filters_non_mapping_rows() -> None:
    class _MixedBookClient:
        def orderBook(self) -> dict[str, object]:
            return {
                "status": True,
                "data": [{"orderid": "1"}, "bad-row", None, 42, {"orderid": "2"}],
            }

    broker = SmartAPIBroker(
        BrokerConfig(api_key="K", client_code="C1", pin="1234", totp_secret="SECRET"),
        RiskConfig(require_static_ip_for_live=False),
        TokenBucketRateLimiter(8),
        SmartAPIDeps(_MixedBookClient(), lambda _s: "123456", lambda: "203.0.113.1"),
    )
    rows = broker.fetch_order_book()
    assert [r["orderid"] for r in rows] == ["1", "2"]


def test_dynamic_entry_and_pair_invariants_and_rollback_preserves_fills() -> None:
    ce, pe = make_test_contracts()
    ecfg = DynamicEntryConfig(
        min_entry_price_paise=1_000,
        rebound_bps=500,
        step_ticks=1,
        modify_cooldown_ns=5_000_000_000,
        entry_end_sec=40_000,
    )
    engine = DynamicBuyWatchEngine(ecfg)
    # WATCHING branch enforces cooldown after rollback_place
    w = LegEntryWatch(
        contract=ce,
        qty=20,
        status=WatchStatus.WATCHING,
        lowest_ltp_paise=10_000,
        last_modify_ts_ns=2_000_000_000,
    )
    w_wait, ints_wait = engine.on_tick(w, 9_500, 3_000_000_000, 34_000)
    assert ints_wait == ()
    assert w_wait.status is WatchStatus.WATCHING

    # COMPLETE with zero avg price and matching prior partial qty uses prior avg fallback;
    # higher filled_qty with zero avg price holds watch until real avg arrives
    w_part = LegEntryWatch(
        contract=ce,
        qty=40,
        status=WatchStatus.ORDER_RESTING,
        order_id="O1",
        filled_qty=20,
        avg_fill_paise=6_200,
        filled_value_paise=124_000,
        order_triggered=True,
    )
    w_held = engine.on_order_update(
        w_part,
        OrderUpdate("O1", ce.token, OrderStatus.COMPLETE, 40, 0, 4_000_000_000),
    )
    assert w_held == w_part
    w_done = engine.on_order_update(
        w_part,
        OrderUpdate("O1", ce.token, OrderStatus.COMPLETE, 20, 0, 4_000_000_000),
    )
    assert w_done.status is WatchStatus.FILLED
    assert w_done.filled_qty == 20
    assert w_done.avg_fill_paise == 6_200

    # watch_from_dict invariants: limit=0 < trigger and CANCELLED with filled_qty > 0
    bad_lim = {
        "contract": {
            "symbol": ce.symbol,
            "token": ce.token,
            "expiry": ce.expiry,
            "strike_paise": ce.strike_paise,
            "option_type": "CE",
            "lot_size": 20,
            "tick_size_paise": 5,
            "exchange": "BFO",
            "freeze_qty": 1000,
        },
        "qty": 20,
        "status": "ORDER_RESTING",
        "trigger_paise": 5_000,
        "limit_paise": 0,
        "filled_qty": 0,
        "avg_fill_paise": 0,
        "filled_value_paise": 0,
        "lowest_ltp_paise": 4_500,
        "last_modify_ts_ns": -1,
        "order_id": "O1",
        "order_triggered": False,
        "pending_cancel_reason": "",
        "cancel_is_expiry": False,
    }
    with pytest.raises(ValueError, match="below trigger"):
        watch_from_dict(bad_lim)

    bad_cancel = dict(bad_lim, status="CANCELLED", limit_paise=5_100, filled_qty=20)
    with pytest.raises(ValueError, match="filled_qty > 0"):
        watch_from_dict(bad_cancel)

    # rollback_modify preserves live order_triggered and filled_qty on cur
    coord = DynamicPairCoordinator(DynamicPairConfig(entry=ecfg))
    pair = coord.start_pair(ce, pe, 20, 20, ce_ltp_paise=10_000, pe_ltp_paise=10_000)
    prev_w = LegEntryWatch(
        contract=ce,
        qty=20,
        status=WatchStatus.ORDER_RESTING,
        order_id="CE_1",
        trigger_paise=10_500,
        limit_paise=10_600,
        lowest_ltp_paise=10_000,
    )
    live_w = LegEntryWatch(
        contract=ce,
        qty=20,
        status=WatchStatus.ORDER_RESTING,
        order_id="CE_1",
        trigger_paise=10_200,
        limit_paise=10_300,
        lowest_ltp_paise=9_700,
        order_triggered=True,
        filled_qty=20,
        avg_fill_paise=10_250,
        filled_value_paise=205_000,
    )
    cur_pair = DynamicPairState(
        status=PairStatus.WATCHING,
        ce_watch=live_w,
        pe_watch=pair.pe_watch,
    )
    reverted = coord.rollback_modify(cur_pair, OptionType.CE, prev_w, 9_700, failed_ts_ns=5_000)
    assert reverted.ce_watch.trigger_paise == 10_500
    assert reverted.ce_watch.limit_paise == 10_600
    assert reverted.ce_watch.order_triggered is True
    assert reverted.ce_watch.filled_qty == 20

    # pair_from_dict rejects duplicate order_id across CE/PE
    dup_raw = {
        "status": "WATCHING",
        "ce_watch": dict(bad_lim, limit_paise=5_100, order_id="SAME"),
        "pe_watch": dict(
            bad_lim,
            contract=dict(bad_lim["contract"], symbol=pe.symbol, token=pe.token, option_type="PE"),
            limit_paise=5_100,
            order_id="SAME",
        ),
        "first_fill_ist_sec": -1,
        "first_fill_ts_ns": -1,
        "abort_reason": "",
        "ce_handed_off": False,
        "pe_handed_off": False,
    }
    with pytest.raises(ValueError, match="share the same order_id"):
        pair_from_dict(dup_raw)


def test_strategy_wave_i_guards_and_dynamic_cancel_variety() -> None:
    ce, pe = make_test_contracts()
    cfg = StrategyConfig(
        entry_mode="dynamic_buy_stop",
        dynamic_pair=DynamicPairConfig(),
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        sl_pct=0.50,
    )
    eng = StrangleEngine(cfg, CostConfig())
    st = StrangleState(
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce, qty=20, status=LegStatus.ENTRY_PENDING, entry_order_id="CE1"
        ),
        pe_leg=LegPosition(
            contract=pe, qty=20, status=LegStatus.ENTRY_PENDING, entry_order_id="PE1"
        ),
    )
    # hand_off_filled_entry refuses zero qty/price
    same, ints = eng.hand_off_filled_entry(st, OptionType.CE, 0, 10_000, "CE1", ts_ns=123)
    assert same is st and ints == ()
    same2, ints2 = eng.hand_off_filled_entry(st, OptionType.CE, 20, 0, "CE1", ts_ns=123)
    assert same2 is st and ints2 == ()

    # dynamic_buy_stop sibling cancel uses STOPLOSS / STOPLOSS_LIMIT
    _, fail_ints = eng.mark_entry_rejected(st, OptionType.CE)
    assert len(fail_ints) == 1
    assert fail_ints[0].variety is OrderVariety.STOPLOSS
    assert fail_ints[0].order_type is OrderType.STOPLOSS_LIMIT

    # _maybe_move_sibling_sl_to_cost refuses when sl_breached_ts_ns >= 0
    eng.record_tick_ltp(pe.token, 15_000, bid_paise=14_990, ts_ns=1_000)
    breaching_sib = LegPosition(
        contract=pe,
        qty=20,
        status=LegStatus.OPEN,
        entry_price_paise=10_000,
        sl_order_id="PSL1",
        sl_trigger_paise=5_000,
        sl_limit_paise=4_800,
        sl_breached_ts_ns=500,
    )
    unchanged_sib, mv_ints = eng._maybe_move_sibling_sl_to_cost(  # noqa: SLF001
        breaching_sib, OptionType.PE, now_ns=1_000
    )
    assert unchanged_sib is breaching_sib and mv_ints == ()

    # _handle_exit_update OPEN with ts_ns=0 must not stamp sl_breached_ts_ns=0
    open_st = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=10_000,
            sl_order_id="SL1",
            sl_trigger_paise=5_000,
            sl_limit_paise=4_800,
            sl_breached_ts_ns=-1,
        ),
    )
    st_upd, _ = eng.on_order_update(
        open_st, OrderUpdate("SL1", ce.token, OrderStatus.OPEN, 0, 0, ts_ns=0)
    )
    assert st_upd.ce_leg is not None
    assert st_upd.ce_leg.sl_triggered is True
    assert st_upd.ce_leg.sl_breached_ts_ns == -1

    # Signed val_delta when downward avg revision occurs on partial exit
    part_st = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.EXIT_PENDING,
            entry_price_paise=10_000,
            exit_order_id="EX1",
            exit_filled_qty=20,
            exit_filled_value_paise=240_000,
            closed_exit_qty=20,
            closed_exit_value_paise=240_000,
        ),
    )
    next_p, upd_leg = eng._apply_partial_exit_fill(  # noqa: SLF001
        part_st,
        OptionType.CE,
        LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.EXIT_PENDING,
            entry_price_paise=10_000,
            exit_order_id="EX1",
            exit_filled_qty=20,
            exit_filled_value_paise=240_000,
            closed_exit_qty=20,
            closed_exit_value_paise=240_000,
            sell_order_count=0,
        ),
        OrderUpdate("EX1", ce.token, OrderStatus.OPEN, 40, 5_000, ts_ns=1_000),
        increment_order_count=False,
    )
    # 40*5000=200_000 minus prev 240_000 -> -40_000 signed val_delta
    assert upd_leg.closed_exit_value_paise == 200_000
    assert next_p.realized_pnl_paise == -40_000 - 20 * 10_000


def test_reconcile_product_filter_tradeid_dedup_and_state_store_fixes() -> None:
    ce, _ = make_test_contracts()
    cfg = StrategyConfig(
        allow_raw_market_orders=False,
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
    )
    costs = CostConfig()

    # Cross-product NRML SELL order must NOT close INTRADAY leg
    state = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-28",
        trades_today=1,
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=10_000,
            sl_order_id="MISSING_SL",
            sl_tag="TJSL1",
        ),
    )
    orders = [
        {
            "orderid": "OTHER_PROD",
            "symboltoken": ce.token,
            "exchange": "BFO",
            "producttype": "CARRYFORWARD",
            "transactiontype": "SELL",
            "status": "complete",
            "filledshares": "20",
            "averageprice": "150.00",
            "ordertag": "TJSL1",
        }
    ]
    rec, _ = reconcile_full_broker_snapshot(
        state,
        orders,
        [],
        [{"symboltoken": ce.token, "exchange": "BFO", "producttype": "INTRADAY", "netqty": "0"}],
        strategy_config=cfg,
        cost_config=costs,
        product_type="INTRADAY",
    )
    assert rec.phase is StranglePhase.HALTED

    # Duplicate tradeid rows must be deduplicated cleanly
    dup_trades = [
        {
            "orderid": "ORD1",
            "tradeid": "T1",
            "symboltoken": ce.token,
            "exchange": "BFO",
            "producttype": "INTRADAY",
            "transactiontype": "SELL",
            "fillsize": "20",
            "fillprice": "120.00",
        },
        {
            "orderid": "ORD1",
            "tradeid": "T1",
            "symboltoken": ce.token,
            "exchange": "BFO",
            "producttype": "INTRADAY",
            "transactiontype": "SELL",
            "fillsize": "20",
            "fillprice": "120.00",
        },
    ]
    match_orders = [
        {
            "orderid": "ORD1",
            "symboltoken": ce.token,
            "exchange": "BFO",
            "producttype": "INTRADAY",
            "transactiontype": "SELL",
            "status": "complete",
            "filledshares": "20",
            "averageprice": "0",
            "ordertag": "TJSL1",
        }
    ]
    rec_dedup, _ = reconcile_full_broker_snapshot(
        state,
        match_orders,
        dup_trades,
        [{"symboltoken": ce.token, "exchange": "BFO", "producttype": "INTRADAY", "netqty": "0"}],
        strategy_config=cfg,
        cost_config=costs,
        product_type="INTRADAY",
    )
    assert rec_dedup.ce_leg is not None
    assert rec_dedup.ce_leg.status is LegStatus.CLOSED
    assert rec_dedup.ce_leg.closed_exit_value_paise == 240_000

    # Split-complete SL (10) + EXIT (10) on 20-qty leg must NOT false-trigger DOUBLE_FILL_DETECTED
    split_state = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.EXIT_PENDING,
            entry_price_paise=10_000,
            sl_order_id="SL1",
            exit_order_id="EX1",
        ),
    )
    split_rec, _ = reconcile_with_broker_snapshot(
        split_state,
        [
            {
                "orderid": "SL1",
                "status": "complete",
                "filledshares": "10",
                "averageprice": "80.00",
            },
            {
                "orderid": "EX1",
                "status": "complete",
                "filledshares": "10",
                "averageprice": "75.00",
            },
        ],
        cfg,
        costs,
    )
    assert split_rec.halt_reason != "DOUBLE_FILL_DETECTED"


def test_state_store_rejects_bad_schema_ver(tmp_path: Path) -> None:
    p = tmp_path / "state.json"
    p.write_text('{"schema_version": 0}', encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        JsonStateStore(p).load()


def test_runner_flat_cancels_under_kill_switch_and_carryforward_rollover() -> None:
    ce, pe = make_test_contracts()
    cfg = StrategyConfig(
        entry_mode="dynamic_buy_stop",
        dynamic_pair=DynamicPairConfig(),
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
    )

    class _FlatCancelBroker(PaperBroker):
        def __init__(self) -> None:
            super().__init__(CostConfig())
            self.submitted: list[OrderIntent] = []

        def fetch_order_book(self) -> list[dict[str, object]]:
            return [
                {
                    "orderid": "SELL_DONE",
                    "symboltoken": ce.token,
                    "exchange": "BFO",
                    "producttype": "INTRADAY",
                    "transactiontype": "SELL",
                    "status": "complete",
                    "filledshares": "20",
                    "averageprice": "120.00",
                    "ordertag": "TJEX1",
                },
                {
                    "orderid": "SL_STALE",
                    "symboltoken": ce.token,
                    "exchange": "BFO",
                    "producttype": "INTRADAY",
                    "transactiontype": "SELL",
                    "status": "trigger pending",
                    "filledshares": "0",
                    "averageprice": "0",
                    "ordertag": "TJSL1",
                },
            ]

        def fetch_trade_book(self) -> list[dict[str, object]]:
            return []

        def fetch_positions(self) -> list[dict[str, object]]:
            return [
                {
                    "symboltoken": ce.token,
                    "exchange": "BFO",
                    "producttype": "INTRADAY",
                    "netqty": "0",
                }
            ]

        def submit_intent(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
            self.submitted.append(intent)
            return []

    brk = _FlatCancelBroker()
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), cfg, CostConfig(), RiskConfig()),
        make_test_master(),
        brk,
    )
    target = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=10_000,
            sl_order_id="SL_STALE",
            sl_tag="TJSL1",
            exit_tag="TJEX1",
        ),
    )
    runner._reconcile_state_snapshot(target, allow_repairs=False)  # noqa: SLF001
    assert any(
        i.intent_type is IntentType.CANCEL_ORDER and i.order_id == "SL_STALE" for i in brk.submitted
    )

    # CARRYFORWARD rollover clears prior-day PnL, charges, tags, and timers
    prev = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-24",
        trades_today=1,
        realized_pnl_paise=50_000,
        charges_paise=4_000,
        last_closed_ist_sec=45_000,
        last_exit_reason=ExitReason.STOP_LOSS,
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=10_000,
            sl_order_id="SL1",
            sl_tag="TJSL1",
            exit_tag="TJEX1",
            sl_triggered=True,
            sl_breached_ts_ns=123,
            exit_order_is_limit=True,
            exit_order_sent_ns=456,
        ),
        pe_leg=LegPosition(contract=pe, qty=20, status=LegStatus.OPEN, entry_price_paise=10_000),
    )
    rolled = runner._rollover_carryforward_state(prev)  # noqa: SLF001
    assert rolled.realized_pnl_paise == 0
    assert rolled.charges_paise == 0
    assert rolled.last_closed_ist_sec == -1
    assert rolled.last_exit_reason is None
    assert rolled.ce_leg is not None
    assert rolled.ce_leg.sl_tag == ""
    assert rolled.ce_leg.exit_tag == ""
    assert rolled.ce_leg.sl_triggered is False
    assert rolled.ce_leg.sl_breached_ts_ns == -1
    assert rolled.ce_leg.exit_order_is_limit is False
    assert rolled.ce_leg.exit_order_sent_ns == -1

    # WATCHING+WATCHING -> ABORTED on ENTRY_WINDOW_EXPIRED clears pair without ORPHAN_UNWIND
    r_exp = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(
                entry_mode="dynamic_buy_stop",
                dynamic_pair=DynamicPairConfig(entry=DynamicEntryConfig(entry_end_sec=34_200)),
                entry_order_type="LIMIT",
                exit_order_type="LIMIT",
                entry_end_ist="09:30:00",
                allow_raw_market_orders=False,
            ),
            CostConfig(),
            RiskConfig(),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
    )
    coord = DynamicPairCoordinator(
        DynamicPairConfig(entry=DynamicEntryConfig(entry_end_sec=34_200))
    )
    r_exp._pair_coord = coord  # noqa: SLF001
    r_exp._pair_state = coord.start_pair(ce, pe, 20, 20, ce_ltp_paise=10_000, pe_ltp_paise=10_000)  # noqa: SLF001
    r_exp._state = StrangleState(  # noqa: SLF001
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-28",
        ce_leg=LegPosition(contract=ce, qty=20, status=LegStatus.ENTRY_PENDING),
        pe_leg=LegPosition(contract=pe, qty=20, status=LegStatus.ENTRY_PENDING),
    )
    r_exp._run_cycle_timeouts(34_201, 2_000_000_000)  # noqa: SLF001
    assert r_exp._pair_state is None  # noqa: SLF001
    assert r_exp.state.phase is StranglePhase.CLOSED
    assert r_exp.state.last_exit_reason is None


def test_risk_guard_config_scrip_master_and_backtest_wave_i(tmp_path: Path) -> None:
    # Reject RFC 3849 doc IPv6 under is_global requirement
    with pytest.raises(PermissionError, match="globally routable"):
        verify_static_ipv6("2001:db8::1", "2001:db8::1", require_for_live=True)

    # Reject ".." traversal in kill switch path
    guard = DailyRiskGuard(RiskConfig(kill_switch_file=str(tmp_path / "sub" / ".." / "KILL")))
    with pytest.raises(PermissionError, match="traversal"):
        guard.trigger_kill_switch()

    # BrokerConfig rejects NaN/Inf timeouts
    with pytest.raises(ValueError, match="finite > 0"):
        BrokerConfig(
            api_key="K",
            client_code="C1",
            pin="1234",
            totp_secret="SECRET",
            ws_ping_timeout_sec=float("nan"),
        )

    # ScripMaster rejects non-finite strike and skips non-finite lotsize
    with pytest.raises(ValueError, match="Non-finite strike"):
        SensexScripMaster.from_records(
            [
                {
                    "exch_seg": "BFO",
                    "name": "SENSEX",
                    "instrumenttype": "OPTIDX",
                    "symbol": "SENSEX26D3180000CE",
                    "token": "901",
                    "expiry": "31DEC2026",
                    "strike": "nan",
                    "lotsize": "20",
                    "tick_size": "5",
                }
            ]
        )
    master = SensexScripMaster.from_records(
        [
            {
                "exch_seg": "BFO",
                "name": "SENSEX",
                "instrumenttype": "OPTIDX",
                "symbol": "SENSEX26D3180500CE",
                "token": "902",
                "expiry": "31DEC2026",
                "strike": "8050000",
                "lotsize": "inf",
                "tick_size": "5",
            },
        ]
    )
    with pytest.raises(LookupError):
        master.select_expiry(date(2026, 12, 28))

    # Backtester raises explicit ValueError when balance_premium_max_steps > 0
    bt_cfg = StrategyConfig(
        otm_offset_mode="points",
        otm_offset_value=500.0,
        balance_premium_max_steps=2,
    )
    sim = PaperSimConfig(require_trade_through_for_limit=True)
    bt = Backtester(bt_cfg, CostConfig(), make_test_master(), sim_config=sim)
    rows = [
        HistoricalTickRow(
            trade_date="2026-12-15",
            ist_time="09:20:00",
            spot_paise=8_000_000,
            ce_ltp_paise=10_000,
            pe_ltp_paise=10_000,
        )
    ]
    with pytest.raises(ValueError, match="balance_premium_max_steps"):
        bt.run(rows)

    # EOD flush with require_trade_through_for_limit closes resting LIMIT exits cleanly
    bt_tt = Backtester(
        StrategyConfig(
            otm_offset_mode="points",
            otm_offset_value=500.0,
            allow_raw_market_orders=False,
            entry_order_type="LIMIT",
            exit_order_type="LIMIT",
        ),
        CostConfig(),
        make_test_master(),
        sim_config=PaperSimConfig(require_trade_through_for_limit=True),
    )
    res_tt = bt_tt.run(
        [
            HistoricalTickRow(
                trade_date="2026-12-15",
                ist_time="09:20:00",
                spot_paise=8_000_000,
                ce_ltp_paise=10_000,
                pe_ltp_paise=10_000,
            ),
            HistoricalTickRow(
                trade_date="2026-12-15",
                ist_time="15:16:40",
                spot_paise=8_000_000,
                ce_ltp_paise=9_800,
                pe_ltp_paise=9_800,
            ),
        ]
    )
    assert len(res_tt.trades) == 1

    # Verify 65-byte echo rejection
    class _OverlongResp:
        status = 200

        def __enter__(self) -> _OverlongResp:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

        def read(self, n: int) -> bytes:
            return b"203.0.113.1" + b" " * max(0, n)

    with patch("algotrader.risk_guard._make_direct_https_opener") as mock_open:
        mock_open.return_value.open.return_value = _OverlongResp()
        with pytest.raises(ConnectionError):
            fetch_public_ipv4(timeout_sec=0.1)
