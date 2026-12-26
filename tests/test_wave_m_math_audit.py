from __future__ import annotations

import importlib.util
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader.backtest import Backtester, HistoricalTickRow
from algotrader.broker import (
    PaperBroker,
    _parse_price_paise,
    _parse_rupee_str_paise,
    _safe_nonneg_int,
    parse_ws_quote,
)
from algotrader.broker_errors import _HTTP_429_PATTERN, _HTTP_TRANSIENT_PATTERN
from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.decision_math import (
    compute_midtrade_snapshot,
    compute_strangle_decision_card,
    default_sensex_lot_size,
    solve_black76_iv,
)
from algotrader.dynamic_entry import (
    DynamicBuyWatchEngine,
    DynamicEntryConfig,
    LegEntryWatch,
    WatchStatus,
)
from algotrader.dynamic_pair import DynamicPairConfig, DynamicPairCoordinator, PairStatus
from algotrader.ledger import TradeLedger
from algotrader.limit_ladder import resolve_reference_price_paise
from algotrader.models import (
    DepthLevel,
    EntryQuotes,
    IntentType,
    LegPosition,
    LegStatus,
    OptionType,
    OrderSlot,
    OrderStatus,
    OrderUpdate,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.move_gate import Bar5m, build_daily_samples, compute_strangle_breakeven_metrics
from algotrader.paper_sim import PaperSimConfig
from algotrader.reconcile import _enrich_order_book_with_trades, reconcile_full_broker_snapshot
from algotrader.risk_guard import DailyRiskGuard
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.scrip_master import SensexScripMaster
from algotrader.sizing import compute_total_buy_cost_paise
from algotrader.state_store import reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine

_REPO_ROOT = Path(__file__).resolve().parents[1]
_IST = timezone(timedelta(hours=5, minutes=30))


def _load_script(rel_path: str) -> ModuleType:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wave_m_retired_tag_cleared_and_strict_reconcile_qty() -> None:
    ce, pe = make_test_contracts()
    st = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce,
            qty=40,
            status=LegStatus.OPEN,
            entry_price_paise=10_000,
            entry_order_id="E1",
            sl_order_id="SL1",
            sl_tag="TJ31ABCDCS1",
            sl_trigger_paise=5_000,
            sl_limit_paise=4_750,
        ),
        pe_leg=LegPosition(
            contract=pe,
            qty=20,
            status=LegStatus.CLOSED,
            entry_price_paise=10_000,
            exit_price_paise=10_000,
            entry_order_id="E2",
            exit_order_id="X2",
        ),
        trades_today=1,
    )
    # Partial SL1 fill 20 of 40 retires sl_order_id AND must clear sl_tag.
    eng = StrangleEngine(StrategyConfig(), CostConfig())
    st_after, _ = eng.on_order_update(
        st,
        OrderUpdate("SL1", ce.token, OrderStatus.COMPLETE, 20, 5_000, 100, OrderVariety.STOPLOSS),
    )
    assert st_after.ce_leg is not None
    assert st_after.ce_leg.sl_order_id is None and st_after.ce_leg.sl_tag == ""
    # Reconciling retired SL1 while broker still holds netqty=20 must NOT double-book!
    rec, _ = reconcile_full_broker_snapshot(
        st_after,
        [
            {
                "orderid": "SL1",
                "symboltoken": ce.token,
                "exchange": "BFO",
                "producttype": "INTRADAY",
                "transactiontype": "SELL",
                "variety": "STOPLOSS",
                "ordertype": "STOPLOSS_LIMIT",
                "ordertag": "TJ31ABCDCS1",
                "status": "complete",
                "filledshares": "20",
                "averageprice": "50.00",
            }
        ],
        [
            {
                "orderid": "SL1",
                "tradeid": "T1",
                "symboltoken": ce.token,
                "exchange": "BFO",
                "producttype": "INTRADAY",
                "transactiontype": "SELL",
                "fillsize": "20",
                "fillprice": "50.00",
            }
        ],
        [
            {
                "symboltoken": ce.token,
                "exchange": "BFO",
                "producttype": "INTRADAY",
                "netqty": "20",
            }
        ],
    )
    assert rec.ce_leg is not None and rec.ce_leg.status is LegStatus.OPEN
    assert rec.ce_leg.qty == 20 and rec.ce_leg.closed_exit_qty == 20

    # state_store retired partial cancel must also clear sl_tag.
    rec_ss, _ = reconcile_with_broker_snapshot(
        st,
        [
            {
                "orderid": "SL1",
                "symboltoken": ce.token,
                "status": "cancelled",
                "filledshares": "20",
                "averageprice": "50.00",
            }
        ],
    )
    assert rec_ss.ce_leg is not None and rec_ss.ce_leg.sl_tag == ""

    # Over-sized fill (40 vs leg.qty=20) on flat position must fail closed.
    flat_st = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2027-01-07",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=10_000,
            sl_order_id="SLX",
        ),
        trades_today=1,
    )
    flat_rec, _ = reconcile_full_broker_snapshot(
        flat_st,
        [],
        [
            {
                "orderid": "SLX",
                "tradeid": "TX1",
                "symboltoken": ce.token,
                "exchange": "BFO",
                "producttype": "INTRADAY",
                "transactiontype": "SELL",
                "fillsize": "40",
                "fillprice": "100.00",
            }
        ],
        [{"symboltoken": ce.token, "exchange": "BFO", "producttype": "INTRADAY", "netqty": "0"}],
    )
    assert flat_rec.phase is StranglePhase.HALTED
    assert flat_rec.halt_reason == "EXTERNAL_CLOSE_PRICE_UNKNOWN"

    # VWAP rounding & "0.00" fillprice fallback
    enriched = _enrich_order_book_with_trades(
        [{"orderid": "O1", "filledshares": "0", "averageprice": "0"}],
        [
            {"orderid": "O1", "tradeid": "A", "fillsize": "20", "fillprice": "100.05"},
            {
                "orderid": "O1",
                "tradeid": "B",
                "fillsize": "20",
                "fillprice": "0.00",
                "averageprice": "100.10",
            },
        ],
    )
    assert enriched[0]["filledshares"] == "40"
    assert enriched[0]["averageprice"] == "100.08"


def test_wave_m_backtest_eod_flush_uses_final_bar_price() -> None:
    master = make_test_master()
    cfg = StrategyConfig(
        lots=1,
        sl_pct=0.95,
        trail_activate_pct=0.20,
        trail_distance_pct=0.50,
        entry_order_type="MARKET",
        exit_order_type="MARKET",
    )
    rows = [
        HistoricalTickRow("2026-12-15", "09:20:05", 8_000_000, 20_000, 20_000, 20_000, 20_000),
        HistoricalTickRow("2026-12-15", "09:20:06", 8_000_000, 20_000, 20_000, 20_000, 20_000),
        HistoricalTickRow("2026-12-15", "11:00:00", 8_040_000, 40_000, 15_000, 40_000, 15_000),
        HistoricalTickRow("2026-12-15", "15:09:50", 8_000_000, 5_000, 20_000, 5_000, 20_000),
    ]
    sim = PaperSimConfig.realistic_live(latency_ms=350, cancel_latency_ms=300)
    rep = Backtester(cfg, CostConfig(), master, sim_config=sim).run(rows)
    assert len(rep.trades) == 1
    # CE entered 200 and ended at 50 (never flushed at peak 400).
    assert rep.trades[0].gross_pnl_paise < -200_000
    assert rep.trades[0].net_pnl_paise < -200_000


def test_wave_m_trailing_sl_peak_and_stale_bid_protection() -> None:
    ce, pe = make_test_contracts()
    cfg = StrategyConfig(
        sl_pct=0.50,
        tp_multiplier=3.0,
        trail_activate_pct=0.50,
        trail_distance_pct=0.25,
        trail_modify_cooldown_ns=500_000_000,
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
    )
    eng = StrangleEngine(cfg, CostConfig())
    t0 = parse_ist_time_sec("09:21:00")
    st = eng.initial_state("2026-12-28")
    st, _ = eng.request_entry(
        st,
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 20_000, 19_990, 20_010, 1_000_000_000, t0),
            Tick(pe.token, 20_000, 19_990, 20_010, 1_000_000_000, t0),
            8_000_000,
        ),
    )
    st = eng.attach_order_id(st, OptionType.CE, "E1")
    st = eng.attach_order_id(st, OptionType.PE, "E2")
    st, _ = eng.on_order_update(
        st, OrderUpdate("E1", ce.token, OrderStatus.COMPLETE, 20, 20_000, 1_000_000_000)
    )
    st, _ = eng.on_order_update(
        st, OrderUpdate("E2", pe.token, OrderStatus.COMPLETE, 20, 20_000, 1_000_000_000)
    )
    st = eng.attach_order_id(st, OptionType.CE, "SL1", OrderSlot.SL)
    st = eng.attach_order_id(st, OptionType.PE, "SL2", OrderSlot.SL)
    # Activate trail at 300 -> SL 225.
    st, m1 = eng.on_option_tick(st, Tick(ce.token, 30_000, 29_900, 30_100, 2_000_000_000, t0 + 1))
    assert m1[0].trigger_paise == 22_500
    # Spike to 600 inside 500ms cooldown; next tick slightly below 600 after cooldown MUST catch up.
    st, m2 = eng.on_option_tick(st, Tick(ce.token, 59_000, 58_900, 59_100, 2_200_000_000, t0 + 1))
    assert m2 == ()
    st, m3 = eng.on_option_tick(st, Tick(ce.token, 58_995, 58_900, 59_100, 3_000_000_000, t0 + 2))
    assert len(m3) == 1 and m3[0].trigger_paise == 44_250

    # WS tick with bid=0 clears stale cached bid before TARGET_PROFIT LIMIT pricing.
    st, tp = eng.on_option_tick(st, Tick(pe.token, 60_000, 0, 0, 900_000_000_000, t0 + 900))
    exit_int = [i for i in tp if i.intent_type is IntentType.EXIT_MARKET][0]
    assert exit_int.price_paise > 55_000


def test_wave_m_broker_parsing_depth_and_errors() -> None:
    assert _parse_price_paise(0.004) is None
    assert _parse_price_paise("0.004") is None
    assert _parse_price_paise("1e2") == 10_000
    assert _parse_price_paise("1e-5") is None
    q = parse_ws_quote(
        {
            "token": "802",
            "last_traded_price": 12_500,
            "best_5_sell_data": [
                {"price": 0.004, "quantity": 20},
                {"price": 12_505, "quantity": 20},
            ],
        },
        1,
        34_000,
    )
    assert q is not None and q.ask_paise == 12_505

    br = PaperBroker(CostConfig())
    assert _parse_rupee_str_paise("1e308") == 0
    assert _parse_rupee_str_paise("1,234.50") == 123_450
    assert _parse_rupee_str_paise("1.005") == 101
    assert _safe_nonneg_int(True) == 0
    assert _safe_nonneg_int("20.6") == 0
    assert _safe_nonneg_int("20.0") == 20

    # Duplicate depth price levels must not double-subtract consumed quantity.
    br.update_depth("802", (), (DepthLevel(10_000, 20), DepthLevel(10_000, 40)))
    br._consume_depth("802", Side.BUY, 20, 0)
    eff = br._effective_depth_levels("802", Side.BUY)
    assert sum(lv.qty for lv in eff) == 40

    assert _HTTP_429_PATTERN.search("http/1.1 429") is not None
    assert _HTTP_429_PATTERN.search("status_code=429") is not None
    assert _HTTP_TRANSIENT_PATTERN.search("http/1.1 502") is not None
    assert _HTTP_TRANSIENT_PATTERN.search("http/1.1 408") is not None
    assert (
        resolve_reference_price_paise(
            Side.SELL, bid_paise=25_000, ask_paise=18_000, ltp_paise=20_000
        )
        == 20_000
    )


def test_wave_m_scrip_master_dynamic_pair_and_risk_guards() -> None:
    master = make_test_master()
    exp = date(2026, 12, 17)
    # Fail closed on empty bid_ask map, penny base pair, or wide spread.
    assert not SensexScripMaster._is_spread_acceptable("80500CE", {}, 500)
    assert not SensexScripMaster._is_spread_acceptable("X", {"X": (10_000, 10_513)}, 500)
    base_ce, base_pe = master.select_strangle_contracts(exp, 8_000_000, "points", 500)
    with pytest.raises(LookupError):
        master.select_balanced_strangle_contracts(
            expiry=exp,
            spot_paise=8_000_000,
            offset_mode="points",
            offset_value=500,
            ltp_by_token={base_ce.token: 5_000, base_pe.token: 5_000},
            max_adjust_steps=1,
            min_option_premium_paise=1_000,
            bid_ask_by_token={base_ce.token: (4_000, 6_000), base_pe.token: (4_000, 6_000)},
            max_spread_bps=500,
        )

    # DynamicEntry: force_cancel with partial fill stays CANCEL_PENDING; stale update preserves avg.
    dcfg = DynamicEntryConfig(min_entry_price_paise=500, cancel_on_floor_breach=True)
    d_eng = DynamicBuyWatchEngine(dcfg)
    w = LegEntryWatch(
        base_ce,
        60,
        WatchStatus.ORDER_RESTING,
        order_id="D1",
        filled_qty=40,
        avg_fill_paise=6_100,
        filled_value_paise=244_000,
    )
    w_fc, _ = d_eng.force_cancel(w, "BELOW_MIN_PREMIUM_FLOOR", confirm_immediately=True)
    assert w_fc.status is WatchStatus.CANCEL_PENDING
    w_stale = d_eng.on_order_update(
        w, OrderUpdate("D1", base_ce.token, OrderStatus.OPEN, 20, 6_000, 10)
    )
    assert (
        w_stale.filled_qty == 40
        and w_stale.avg_fill_paise == 6_100
        and w_stale.filled_value_paise == 244_000
    )

    # DynamicPair: imbalanced 60/20 BOTH_FILLED surfaces IMBALANCED_FILL_QTY.
    coord = DynamicPairCoordinator(DynamicPairConfig(entry=dcfg, max_bid_ask_spread_bps=500))
    pair = coord.start_pair(base_ce, base_pe, 60, 60, ce_ltp_paise=5_000, pe_ltp_paise=5_000)
    pair = coord.attach_order_id(pair, OptionType.CE, "CE1")
    pair = coord.attach_order_id(pair, OptionType.PE, "PE1")
    pair, _ = coord.on_option_tick(
        pair, Tick(base_ce.token, 5_000, 4_990, 5_010, 1, parse_ist_time_sec("09:21:00"))
    )
    pair = coord.attach_order_id(pair, OptionType.CE, "CE1")
    pair, _, _ = coord.on_order_update(
        pair, OrderUpdate("CE1", base_ce.token, OrderStatus.COMPLETE, 60, 5_200, 2), 33_660, 2
    )
    pair, _, _ = coord.on_order_update(
        pair, OrderUpdate("PE1", base_pe.token, OrderStatus.CANCELLED, 20, 5_100, 3), 33_661, 3
    )
    assert pair.status is PairStatus.BOTH_FILLED
    assert pair.abort_reason == "IMBALANCED_FILL_QTY"

    # RiskGuard rejects negative trades_today or non-positive combined premium.
    rg = DailyRiskGuard(RiskConfig())
    assert not rg.can_open_trade(0, -1, 10_000)
    assert not rg.can_open_trade(0, 0, 0)
    with pytest.raises(ValueError, match="qty must be >= 0"):
        compute_total_buy_cost_paise(-20, 10_000, 20, 1000, CostConfig())


def test_wave_m_pricing_costs_move_gate_and_scripts(tmp_path: Path) -> None:
    # Out-of-range option price must return None (never clamp to 500% IV).
    assert solve_black76_iv(200.0, 80_000.0, 80_500.0, 0.0001 / 365.0, OptionType.CE) is None
    assert default_sensex_lot_size(date(2026, 12, 28), expiry_date=date(2027, 1, 7)) == 25
    assert default_sensex_lot_size(date(2026, 12, 28), expiry_date=date(2026, 12, 31)) == 20

    # Pre-Oct-2024 STT cutoff + strict CostConfig validation
    assert CostConfig.for_trade_date(date(2024, 9, 30)).stt_sell_ppm == 625
    assert CostConfig.for_trade_date(date(2024, 10, 1)).stt_sell_ppm == 1000
    with pytest.raises(ValueError, match="non-negative int"):
        CostConfig(stt_sell_ppm=True)
    with pytest.raises(ValueError, match="< 1_000_000"):
        CostConfig(stt_sell_ppm=2_000_000)
    with pytest.raises(ValueError, match="< 10_000"):
        CostConfig(gst_bps=12_000)

    # sl_pct rounding to 100% or tp_multiplier rounding to 1.0 rejected
    with pytest.raises(ValueError, match="9999"):
        compute_strangle_decision_card(
            date(2026, 12, 28),
            8_000_000,
            8_050_000,
            7_950_000,
            20_000,
            20_000,
            1,
            20,
            CostConfig(),
            sl_pct=0.99999,
        )
    with pytest.raises(ValueError, match="tp_multiplier"):
        compute_midtrade_snapshot(
            date(2026, 12, 28),
            20_000,
            20_000,
            20_000,
            20_000,
            20,
            20,
            CostConfig(),
            tp_multiplier=1.00001,
        )
    # Separate bid liquidation mark vs LTP stagnation band
    snap = compute_midtrade_snapshot(
        date(2026, 12, 28),
        20_000,
        20_000,
        16_000,
        16_000,
        20,
        20,
        CostConfig(),
        ce_ltp_paise=20_000,
        pe_ltp_paise=20_000,
    )
    assert snap.pnl_bps_of_cost == 0 and snap.in_stagnation_band

    # move_gate validation + custom holidays plumbed
    with pytest.raises(ValueError, match="qty_per_leg"):
        compute_strangle_breakeven_metrics(
            8_000_000,
            20_000,
            20_000,
            100.0,
            ce_strike_paise=8_050_000,
            pe_strike_paise=7_950_000,
            round_trip_charges_paise=10_000,
            qty_per_leg=0,
        )
    with pytest.raises(ValueError, match="together"):
        compute_strangle_breakeven_metrics(
            8_000_000, 20_000, 20_000, 100.0, ce_strike_paise=8_050_000
        )
    assert math.isclose(
        compute_strangle_breakeven_metrics(
            8_000_000,
            6_000_000,
            6_000_000,
            100.0,
            ce_strike_paise=8_050_000,
            pe_strike_paise=5_000_000,
        )[0],
        15_062.5,
    )
    # Ensure holidays kwarg accepted cleanly by build_daily_samples
    bar = Bar5m(datetime(2024, 3, 28, 9, 15, tzinfo=_IST), 73_000.0, 73_100.0, 72_950.0, 73_050.0)
    assert build_daily_samples([bar], holidays=frozenset({date(2024, 3, 29)})) == []

    # CARRYFORWARD rollover drops closed sibling leg so Day-2 ledger never double-books
    ce, pe = make_test_contracts()
    runner = TradingSessionRunner(
        SessionConfig(
            trade_date=date(2027, 4, 1),
            strategy=StrategyConfig(),
            costs=CostConfig(),
            risk=RiskConfig(),
            product_type="CARRYFORWARD",
            ledger_mode="PAPER",
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
        ledger=TradeLedger(tmp_path / "l.jsonl"),
    )
    rolled = runner._rollover_carryforward_state(
        StrangleState(
            phase=StranglePhase.CE_STOPPED_PE_ACTIVE,
            trade_date="2027-03-31",
            ce_leg=LegPosition(
                ce, 20, status=LegStatus.CLOSED, entry_price_paise=10_000, exit_price_paise=5_000
            ),
            pe_leg=LegPosition(
                pe, 20, status=LegStatus.OPEN, entry_price_paise=10_000, sl_order_id="OLD_SL"
            ),
        )
    )
    assert rolled.ce_leg is None and rolled.pe_leg is not None and rolled.pe_leg.sl_order_id is None

    # summarize_iv_gate_log: sbe/exp fallback (1.66 not 0.74), non-finite skipped
    iv_mod = _load_script("scripts/summarize_iv_gate_log.py")
    log_p = tmp_path / "tradejack.log"
    log_p.write_text(
        "2026-12-28 INFO entry_iv_vs_gate combined_prem_bps=50.0 "
        "strangle_be_bps=113.1 exp_exc_bps=68.0 p_move=0.642\n"
        "2026-12-28 INFO entry_iv_vs_gate combined_prem_bps=50.0 "
        f"exp_exc_bps=10.0 be_ratio=1{'0' * 400} p_move=0.5\n",
        encoding="utf-8",
    )
    rows, skipped = iv_mod._parse_iv_gate_with_stats(log_p)
    assert len(rows) == 1 and skipped == 1
    assert rows[0]["be_ratio"] == "1.66" and rows[0]["be_kind"] == "strangle"

    # audit_contract_note: Decimal ROUND_HALF_UP & zero-turnover rejection & tolerance exit 2
    acn = _load_script("scripts/audit_contract_note.py")
    assert acn._parse_nonneg_paise("--x", "1.005") == 101
    with pytest.raises(ValueError, match="both be > 0 or both be 0"):
        acn._validate_turnovers(0, 0, 2, 2)
