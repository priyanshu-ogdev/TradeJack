from __future__ import annotations

import json
import queue
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader import cli
from algotrader.broker import (
    AccountFunds,
    PaperBroker,
    SmartAPIBroker,
    parse_ws_quote,
)
from algotrader.broker_errors import BrokerRateLimitError, BrokerRejectedError
from algotrader.config import (
    BrokerConfig,
    CostConfig,
    RiskConfig,
    StrategyConfig,
    parse_ist_time_sec,
)
from algotrader.dynamic_entry import DynamicBuyWatchEngine, DynamicEntryConfig, WatchStatus
from algotrader.models import (
    DepthLevel,
    EntryQuotes,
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
    StranglePhase,
    Tick,
)
from algotrader.paper_sim import PaperSimConfig
from algotrader.risk_guard import TokenBucketRateLimiter
from algotrader.runner import (
    CapitalSizingConfig,
    MoveGateConfig,
    SessionConfig,
    TradingSessionRunner,
)
from algotrader.sizing import allocate_strangle_lots, slice_intent
from algotrader.state_store import JsonStateStore, reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine

_IST = timezone(timedelta(hours=5, minutes=30))


def test_ws_inf_depth_unsorted_cache_and_bfo09_triggered_sl_blocks_modify() -> None:
    # (a) WS payload with quantity="inf" must NOT raise OverflowError!
    b = SmartAPIBroker(
        BrokerConfig(api_key="K", client_code="C1", pin="1", totp_secret="S"),
        RiskConfig(require_static_ip_for_live=False),
        TokenBucketRateLimiter(8),
    )
    q: queue.SimpleQueue[Tick] = queue.SimpleQueue()
    b._handle_ws_message(
        {
            "token": "802",
            "last_traded_price": 10000,
            "best_5_buy_data": [
                {"price": 9990, "quantity": "inf"},
                {"price": 9980, "quantity": 20},
            ],
            "best_5_sell_data": [{"price": 10020, "quantity": "NaN"}],
        },
        q,
        lambda: 34_000,
        None,
    )
    ws_tick = q.get_nowait()
    assert ws_tick.bids == (DepthLevel(9980, 20),)
    assert ws_tick.asks == ()

    # (b) Unsorted depth snapshot does NOT get falsely cleared when BBO matches true max/min
    ce, pe = make_test_contracts()
    pb = PaperBroker(CostConfig(), sim_config=PaperSimConfig(depth_book_enabled=True))
    pb.update_depth(
        ce.token,
        (DepthLevel(9_900, 20), DepthLevel(9_950, 20)),
        (DepthLevel(10_100, 20), DepthLevel(10_050, 20)),
    )
    pb.on_tick(Tick(ce.token, 10_000, 9_950, 10_050, 1_000, 34_000))
    assert len(pb._depth_bids[ce.token]) == 2
    assert len(pb._depth_asks[ce.token]) == 2

    # (c) SmartAPIBroker._row_to_order_update emits 0-fill OPEN for triggered STOPLOSS once
    upd1 = b._row_to_order_update(
        {
            "orderid": "SL9",
            "symboltoken": ce.token,
            "variety": "STOPLOSS",
            "status": "open",
            "filledshares": "0",
            "averageprice": "0",
        },
        "SL9",
        100,
    )
    assert upd1 is not None and upd1.status is OrderStatus.OPEN and upd1.filled_qty == 0
    assert (
        b._row_to_order_update(
            {
                "orderid": "SL9",
                "symboltoken": ce.token,
                "variety": "STOPLOSS",
                "status": "open",
                "filledshares": "0",
                "averageprice": "0",
            },
            "SL9",
            200,
        )
        is None
    )

    # (d) StrangleEngine blocks MODIFY_SL (trail & move-to-cost) once sl_triggered=True
    t0 = parse_ist_time_sec("09:21:00")
    eng = StrangleEngine(
        StrategyConfig(
            trail_activate_pct=0.20,
            trail_distance_pct=0.10,
            move_winner_sl_to_cost=True,
            sl_fill_grace_ns=5_000_000_000,
        ),
        CostConfig(),
    )
    st = eng.initial_state("2026-12-28")
    st, _ = eng.request_entry(
        st,
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 10_000, 9_990, 10_010, 1, t0),
            Tick(pe.token, 10_000, 9_990, 10_010, 1, t0),
            8_000_000,
        ),
    )
    st = eng.attach_order_id(st, OptionType.CE, "E1")
    st = eng.attach_order_id(st, OptionType.PE, "E2")
    st, _ = eng.on_order_update(
        st, OrderUpdate("E1", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2)
    )
    st, _ = eng.on_order_update(
        st, OrderUpdate("E2", pe.token, OrderStatus.COMPLETE, 20, 10_000, 2)
    )
    st = eng.attach_order_id(st, OptionType.CE, "SL_CE", OrderSlot.SL)
    st = eng.attach_order_id(st, OptionType.PE, "SL_PE", OrderSlot.SL)
    st, _ = eng.on_order_update(
        st,
        OrderUpdate("SL_PE", pe.token, OrderStatus.OPEN, 0, 0, 5_000, OrderVariety.STOPLOSS),
    )
    assert st.pe_leg is not None and st.pe_leg.sl_triggered is True
    assert st.pe_leg.sl_breached_ts_ns == 5_000
    # Rallying PE must NOT emit MODIFY_SL while already triggered
    st, pe_ints = eng.on_option_tick(st, Tick(pe.token, 15_000, 14_990, 15_010, 10_000, t0 + 5))
    assert pe_ints == ()
    # Sibling CE closing must NOT emit move-to-cost MODIFY_SL onto triggered PE SL
    st, sib_ints = eng.on_order_update(
        st,
        OrderUpdate(
            "SL_CE", ce.token, OrderStatus.COMPLETE, 20, 5_000, 20_000, OrderVariety.STOPLOSS
        ),
    )
    assert sib_ints == ()

    # (e) state_store reconcile marks open SL row as sl_triggered=True
    re_state, _ = reconcile_with_broker_snapshot(
        st,
        [
            {
                "orderid": "SL_PE",
                "status": "open",
                "filledshares": "0",
                "averageprice": "0",
                "variety": "STOPLOSS",
            }
        ],
    )
    assert re_state.pe_leg is not None and re_state.pe_leg.sl_triggered is True
    assert parse_ws_quote({"token": "802", "last_traded_price": 100}, 1, 34_000) is not None


def test_bfo14_limit_bounds_exit_bid_pricing_and_bfo17_rms_limit_sizing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="entry_limit_slippage_bps"):
        StrategyConfig(entry_limit_slippage_bps=10_000)
    with pytest.raises(ValueError, match="exit order settings"):
        StrategyConfig(exit_limit_slippage_bps=10_000)

    ce, pe = make_test_contracts()
    eng = StrangleEngine(
        StrategyConfig(exit_order_type="LIMIT", exit_limit_slippage_bps=1),
        CostConfig(),
    )
    st = eng.initial_state("2026-12-28")
    st, _ = eng.request_entry(
        st,
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 10_000, 9_800, 10_010, 1, parse_ist_time_sec("09:21:00")),
            Tick(pe.token, 10_000, 9_900, 10_010, 1, parse_ist_time_sec("09:21:00")),
            8_000_000,
        ),
    )
    st = eng.attach_order_id(st, OptionType.CE, "E1")
    st = eng.attach_order_id(st, OptionType.PE, "E2")
    st, _ = eng.on_order_update(
        st, OrderUpdate("E1", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2)
    )
    st, _ = eng.on_order_update(
        st, OrderUpdate("E2", pe.token, OrderStatus.COMPLETE, 20, 10_000, 2)
    )
    assert st.ce_leg is not None
    # Uses bid 9800 (NOT ltp 10000!) and enforces min 1 tick (5 paise) buffer even at 1 bps
    o_type, lim_px = eng._build_exit_order_pricing(st.ce_leg, force_market=False)
    assert o_type is OrderType.LIMIT and lim_px == 9_795

    # BFO-17: RMS sizing uses min(net, cash) AND caches rate-limit failure
    calls = {"funds": 0}

    class _RmsBroker(PaperBroker):
        def fetch_funds(self) -> AccountFunds:
            calls["funds"] += 1
            if calls["funds"] == 2:
                raise BrokerRateLimitError("rate limited")
            return AccountFunds(
                net_available_paise=400_000,
                available_cash_paise=900_000,
                utilized_margin_paise=500_000,
            )

    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(entry_order_type="LIMIT", entry_limit_slippage_bps=500),
            CostConfig(),
            RiskConfig(kill_switch_file=str(tmp_path / "KILL")),
            sizing=CapitalSizingConfig(mode="rms", safety_buffer_bps=0),
        ),
        make_test_master(),
        _RmsBroker(CostConfig()),
    )
    # Ask=9000 -> LIMIT=9450 (+5%): with net=400k (min of 400k,900k), max 2 lots (378k+chg)
    lots = runner._resolve_entry_lots(ce, pe, 9_450, 9_450)
    assert lots == 1  # 20*9450*2 = 378k + fees <= 400k -> 1 lot; wait 1 lot = 20 qty each
    assert runner._resolve_entry_lots(ce, pe, 9_450, 9_450) == 1
    assert calls["funds"] == 1  # cached!

    # Force expiry -> rate-limit error advances _last_funds_ns so next call stays cached
    runner._last_funds_ns = 0
    with pytest.raises(BrokerRateLimitError):
        runner._resolve_entry_lots(ce, pe, 9_450, 9_450)
    assert runner._resolve_entry_lots(ce, pe, 9_450, 9_450) == 1
    assert calls["funds"] == 2


def test_runner_stale_move_gate_bfo22_sync_close_and_fresh_retry_tag(tmp_path: Path) -> None:
    # (a) Stale CSV reports HISTORY_STALE (never masked as INSUFFICIENT_HISTORY)
    hist_csv = tmp_path / "stale.csv"
    lines = ["timestamp,open,high,low,close,volume"]
    start = date(2025, 1, 6)
    for off in range(120):
        d = start + timedelta(days=off)
        if d.weekday() >= 5:
            continue
        for k in range(75):
            hh, mm = divmod(9 * 60 + 15 + k * 5, 60)
            ts = datetime(d.year, d.month, d.day, hh, mm, tzinfo=_IST).isoformat()
            lines.append(f"{ts},80000,80100,79900,80050,0")
    hist_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(allow_reentry=True),
            CostConfig(),
            RiskConfig(kill_switch_file=str(tmp_path / "KILL"), max_trades_per_day=2),
            move_gate=MoveGateConfig(history_csv=str(hist_csv), fail_open=False),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
    )
    runner.process_tick(Tick("99919000", 8_000_000, 0, 0, 1_000, parse_ist_time_sec("09:15:30")))
    runner.process_tick(Tick("99919000", 8_005_000, 0, 0, 2_000, parse_ist_time_sec("09:20:05")))
    assert runner.gate_decision is not None
    assert runner.gate_decision.reason == "HISTORY_STALE"

    # (b) BFO-22 sync close stamps last_closed_ist_sec + rejected EXIT clears order_tag
    ce, pe = make_test_contracts()
    r2 = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 15),
            StrategyConfig(allow_reentry=True, max_exit_retries=3),
            CostConfig(),
            RiskConfig(kill_switch_file=str(tmp_path / "KILL2"), max_trades_per_day=2),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
    )
    t0 = parse_ist_time_sec("09:21:00")
    r2.process_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000, t0))
    r2.process_tick(Tick(pe.token, 10_000, 9_990, 10_010, 1_000, t0))
    r2.process_tick(Tick("99919000", 8_000_000, 0, 0, 2_000, t0))
    assert r2.state.phase is StranglePhase.ACTIVE_BOTH
    r2._last_ist_sec = t0 + 120
    sq_state, sq_int = r2._engine.force_squareoff(r2.state, ExitReason.TIME_SQUAREOFF)
    r2._dispatch_resilient(sq_state, sq_int, 3_000)
    assert r2.state.phase is StranglePhase.CLOSED
    assert r2.state.last_closed_ist_sec == t0 + 120

    # Rejected EXIT_MARKET clears order_tag so retried exit mints a fresh tag
    r3 = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 15),
            StrategyConfig(max_exit_retries=3),
            CostConfig(),
            RiskConfig(kill_switch_file=str(tmp_path / "KILL3")),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
    )
    r3.process_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000, t0))
    r3.process_tick(Tick(pe.token, 10_000, 9_990, 10_010, 1_000, t0))
    r3.process_tick(Tick("99919000", 8_000_000, 0, 0, 2_000, t0))
    ex_int = OrderIntent(
        IntentType.EXIT_MARKET,
        OptionType.CE,
        ce,
        Side.SELL,
        OrderVariety.NORMAL,
        OrderType.MARKET,
        20,
        order_tag="TJ28abcdCX1",
    )
    r3._handle_rejected_order(ex_int, 10_000)
    queued = r3._pending.pop_due(10_000_000_000)
    assert len(queued) == 1 and queued[0].intent.order_tag == ""

    # Rejected MODIFY_SL marks _reconcile_needed to check triggered state
    assert r3.state.ce_leg is not None
    r3._handle_dispatch_failure(
        OrderIntent(
            IntentType.MODIFY_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=4_800,
            trigger_paise=5_000,
            order_id="SL1",
        ),
        BrokerRejectedError("already triggered"),
        10_000,
        {OptionType.CE: r3.state.ce_leg},
    )
    assert r3._reconcile_needed is True


def test_dynamic_entry_triggered_expiry_zero_price_and_sizing_boundaries() -> None:
    ce, pe = make_test_contracts()
    eng = DynamicBuyWatchEngine(DynamicEntryConfig(entry_end_sec=34_200))
    w = eng.start_watch(ce, 20, initial_ltp_paise=6_000)
    w, place = eng.on_tick(w, 6_000, 1_000_000_000, 34_000)
    assert len(place) == 1
    w = eng.attach_order_id(w, "BSL_1")

    # Zero-price partial/complete update must NOT mark FILLED with avg_fill_paise=0
    assert (
        eng.on_order_update(w, OrderUpdate("BSL_1", ce.token, OrderStatus.COMPLETE, 20, 0, 2)) == w
    )

    # OPEN sets order_triggered=True -> blocks MODIFY_ENTRY on subsequent dip
    w_trig = eng.on_order_update(w, OrderUpdate("BSL_1", ce.token, OrderStatus.OPEN, 0, 0, 3))
    assert w_trig.order_triggered is True
    w_dip, dip_ints = eng.on_tick(w_trig, 4_500, 5_000_000_000, 34_050)
    assert dip_ints == () and w_dip.lowest_ltp_paise == 4_500

    # Clock-driven check_expiry works even with silent ticks
    w_exp, exp_ints = eng.check_expiry(w_trig, 34_200)
    assert w_exp.status is WatchStatus.EXPIRED
    assert len(exp_ints) == 1 and exp_ints[0].intent_type is IntentType.CANCEL_ORDER

    # sizing.py max_combined_premium_paise cap & non-divisible freeze_qty
    alloc = allocate_strangle_lots(
        10_000_000,
        ce,
        pe,
        5_000,
        5_000,
        CostConfig(),
        max_combined_premium_paise=450_000,
        safety_buffer_bps=0,
    )
    assert alloc.can_enter and alloc.total_estimated_cost_paise <= 450_000
    with pytest.raises(ValueError, match="max_combined_premium_paise"):
        allocate_strangle_lots(
            1_000_000, ce, pe, 5_000, 5_000, CostConfig(), max_combined_premium_paise=0
        )

    bound = OrderIntent(
        IntentType.PLACE_ENTRY,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.MARKET,
        1020,
        order_id="EXISTING",
    )
    with pytest.raises(ValueError, match="bound to an existing order_id"):
        slice_intent(bound)


def test_cli_paper_live_e2e_disconnect_error_and_fetch_history_429(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (a) End-to-end paper-live smoke: disconnect() raising still writes ledger & summary!
    scrip_path = tmp_path / "scrip.json"
    scrip_path.write_text(
        json.dumps(
            [
                {
                    "token": "802",
                    "symbol": "SENSEX26D3180500CE",
                    "name": "SENSEX",
                    "expiry": "31DEC2026",
                    "strike": "8050000.000000",
                    "lotsize": "20",
                    "instrumenttype": "OPTIDX",
                    "exch_seg": "BFO",
                    "tick_size": "5.000000",
                },
                {
                    "token": "803",
                    "symbol": "SENSEX26D3179500PE",
                    "name": "SENSEX",
                    "expiry": "31DEC2026",
                    "strike": "7950000.000000",
                    "lotsize": "20",
                    "instrumenttype": "OPTIDX",
                    "exch_seg": "BFO",
                    "tick_size": "5.000000",
                },
            ]
        ),
        encoding="utf-8",
    )
    env_path = tmp_path / "paper.env"
    env_path.write_text(f"ALGOTRADER_SCRIP_MASTER={scrip_path}\n", encoding="utf-8")

    class _MockFeed:
        def __init__(self, *_a: object, **_k: object) -> None:
            self.ws_reconnect_count = 0
            self.ws_last_tick_ns = -1

        def connect(self) -> None:
            return None

        def fetch_ltp_paise(self, _e: str, _s: str, _t: str) -> int:
            return 8_000_000

        def start_websocket(
            self,
            _tokens: list[str],
            tick_q: queue.SimpleQueue[Tick],
            _ist: object,
            _spot: str,
        ) -> None:
            import threading

            t0 = parse_ist_time_sec("09:21:00")
            tick_q.put(Tick("802", 10_000, 9_990, 10_010, time.monotonic_ns(), t0))
            tick_q.put(Tick("803", 10_000, 9_990, 10_010, time.monotonic_ns(), t0))
            tick_q.put(Tick("99919000", 8_000_000, 0, 0, time.monotonic_ns(), t0))

            def _stream_followup() -> None:
                for _ in range(8):
                    time.sleep(0.08)
                    tick_q.put(Tick("802", 10_000, 9_990, 10_010, time.monotonic_ns(), t0 + 1))
                    tick_q.put(Tick("803", 10_000, 9_990, 10_010, time.monotonic_ns(), t0 + 1))

            threading.Thread(target=_stream_followup, daemon=True).start()

        def consume_reconnected_flag(self) -> bool:
            return False

        def check_ws_watchdog(self, _s: int, _n: int) -> None:
            return None

        def disconnect(self) -> None:
            raise RuntimeError("socket close boom")

    monkeypatch.setattr(cli, "SmartAPIBroker", _MockFeed)
    monkeypatch.setattr(cli, "_now_ist_sec", lambda: parse_ist_time_sec("09:21:00"))
    monkeypatch.setattr(cli, "now_ist_datetime", lambda: datetime(2026, 12, 28, 9, 21, tzinfo=_IST))
    monkeypatch.setattr(cli, "_EXIT_PENDING_GRACE_SEC", 1.5)
    ledger_path = tmp_path / "ledger.jsonl"
    state_path = tmp_path / "state.json"
    rc = cli.main(
        [
            "paper-live",
            "--env-file",
            str(env_path),
            "--duration-sec",
            "1",
            "--squareoff-on-exit",
            "--latency-ms",
            "50",
            "--entry-order-type",
            "LIMIT",
            "--exit-order-type",
            "LIMIT",
            "--ledger",
            str(ledger_path),
            "--state-path",
            str(state_path),
            "--kill-switch-file",
            str(tmp_path / "KILL"),
            "--log-file",
            str(tmp_path / "test.log"),
        ]
    )
    assert rc == 0
    assert state_path.exists()
    loaded = JsonStateStore(state_path).load()
    assert loaded is not None and loaded.phase is StranglePhase.CLOSED
    assert ledger_path.exists()
    assert LegStatus.CLOSED and loaded.trade_date == "2026-12-28"

    # (b) fetch_sensex_history _is_rate_error uses word boundary \b429\b
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.syspath_prepend(str(repo_root / "scripts"))
    import fetch_sensex_history as fsh

    assert fsh._is_rate_error("HTTP 429 Too Many") is True
    assert fsh._is_rate_error("AB1429 invalid symbol") is False

    class _ErrClient:
        def getCandleData(self, _payload: dict[str, str], /) -> object:
            return {"status": False, "errorcode": "AB1429", "message": "AB1429 bad token"}

    with pytest.raises(RuntimeError, match="AB1429"):
        fsh._fetch_chunk(
            cast(Any, _ErrClient()), date(2026, 12, 1), date(2026, 12, 2), "FIVE_MINUTE", 0.0
        )
