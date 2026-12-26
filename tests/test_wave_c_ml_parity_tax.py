from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader.backtest import Backtester, HistoricalTickRow, load_historical_csv
from algotrader.broker import PaperBroker, parse_ws_quote
from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.ledger import TradeLedger, _sanitize_csv_value
from algotrader.models import (
    DepthLevel,
    IntentType,
    OptionType,
    OrderIntent,
    OrderStatus,
    OrderType,
    OrderVariety,
    Side,
    Tick,
)
from algotrader.move_gate import (
    Bar5m,
    build_daily_samples,
    compute_duan_smearing,
    fit_logistic_l2,
    is_sensex_weekly_expiry_day,
    prepare_live_move_gate,
    score_prepared_gate,
)
from algotrader.paper_sim import PaperSimConfig
from algotrader.runner import MoveGateConfig, SessionConfig, TradingSessionRunner

_IST = timezone(timedelta(hours=5, minutes=30))


def _make_full_day(d: date, base: float = 80_000.0, n_bars: int = 75) -> list[Bar5m]:
    bars: list[Bar5m] = []
    for k in range(n_bars):
        hh, mm = divmod(9 * 60 + 15 + k * 5, 60)
        bars.append(
            Bar5m(
                ts_ist=datetime(d.year, d.month, d.day, hh, mm, tzinfo=_IST),
                open=base,
                high=base + 120.0 if (k == 4 and d.day % 2 == 0) else base + 40.0,
                low=base - 30.0,
                close=base + 20.0,
            )
        )
    return bars


def test_historical_sensex_expiry_calendar_and_stale_csv_guard() -> None:
    assert is_sensex_weekly_expiry_day(date(2023, 5, 12)) is False  # pre-relaunch
    assert is_sensex_weekly_expiry_day(date(2023, 5, 19)) is True  # Friday regime
    assert is_sensex_weekly_expiry_day(date(2024, 12, 26)) is False  # Thu in Fri regime
    assert is_sensex_weekly_expiry_day(date(2025, 1, 7)) is True  # Tuesday regime
    assert is_sensex_weekly_expiry_day(date(2025, 1, 9)) is False  # Thu in Tue regime
    assert is_sensex_weekly_expiry_day(date(2025, 9, 2)) is False  # Tue in Thu regime
    assert is_sensex_weekly_expiry_day(date(2025, 9, 4)) is True  # Thursday regime

    bars: list[Bar5m] = []
    start = date(2025, 1, 6)
    for off in range(420):
        d = start + timedelta(days=off)
        if d.weekday() < 5:
            bars.extend(_make_full_day(d))
    last_bar_date = bars[-1].ts_ist.date()

    with pytest.raises(ValueError, match="stale"):
        prepare_live_move_gate(
            bars,
            last_bar_date + timedelta(days=10),
            threshold_bps=50,
            cutoff=0.60,
            min_train_days=60,
            max_history_age_days=4,
        )

    prepared = prepare_live_move_gate(
        bars,
        last_bar_date + timedelta(days=2),
        threshold_bps=50,
        cutoff=0.60,
        min_train_days=60,
        max_history_age_days=4,
    )
    assert prepared.smear_factor >= 1.0

    bad_bar = Bar5m(datetime(2026, 12, 28, 9, 15, tzinfo=_IST), 0.0, 10.0, 0.0, 5.0)
    with pytest.raises(ValueError, match="invalid, non-finite, or out-of-order"):
        score_prepared_gate(prepared, bad_bar)
    nan_bar = Bar5m(
        datetime(2026, 12, 28, 9, 15, tzinfo=_IST), 80_000.0, math.nan, 79_900.0, 80_010.0
    )
    with pytest.raises(ValueError, match="invalid, non-finite, or out-of-order"):
        score_prepared_gate(prepared, nan_bar)


def test_duan_smearing_armijo_logistic_and_special_session_filter() -> None:
    assert compute_duan_smearing([], [], 0.0, []) == 1.0
    smear = compute_duan_smearing(
        [[0.0], [0.0]], [math.log(50.0), math.log(200.0)], math.log(100.0), [0.0]
    )
    assert abs(smear - 1.25) < 1e-9

    x_tr = [[-2.0, 0.0], [-1.5, 0.2], [1.5, -0.1], [2.2, 0.3]] * 10
    y_tr = [0, 0, 1, 1] * 10
    bias, w = fit_logistic_l2(x_tr, y_tr, l2_reg=1.0)
    assert math.isfinite(bias) and w[0] > 0.5

    with pytest.raises(ValueError, match="Invalid training arrays"):
        fit_logistic_l2([], [], l2_reg=1.0)
    with pytest.raises(ValueError, match="Invalid training arrays"):
        fit_logistic_l2(x_tr, y_tr[:-1], l2_reg=1.0)
    with pytest.raises(ValueError, match="Invalid training arrays"):
        fit_logistic_l2(x_tr, y_tr, l2_reg=-1.0)

    bars: list[Bar5m] = []
    start = date(2026, 1, 5)
    for off in range(38):
        d = start + timedelta(days=off)
        if d.weekday() == 5:  # Saturday special session -> excluded
            bars.extend(_make_full_day(d, n_bars=20))
        elif d.weekday() < 5:
            # One short weekday Muhurat session -> excluded
            n = 15 if d == date(2026, 2, 10) else 75
            bars.extend(_make_full_day(d, n_bars=n))
    samples = build_daily_samples(bars, skip_weekdays=())
    assert samples
    assert all(s.weekday < 5 for s in samples)
    assert all(s.trade_date != date(2026, 2, 10) for s in samples)


def test_runner_move_gate_validation_skip_weekday_and_date_costs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cutoff"):
        MoveGateConfig(history_csv="x.csv", cutoff=0.0)
    with pytest.raises(ValueError, match="cutoff"):
        MoveGateConfig(history_csv="x.csv", cutoff=1.0)
    with pytest.raises(ValueError, match="cutoff"):
        MoveGateConfig(history_csv="x.csv", cutoff=float("nan"))
    with pytest.raises(ValueError, match="threshold_bps"):
        MoveGateConfig(history_csv="x.csv", threshold_bps=0)

    sc = SessionConfig(date(2026, 12, 28), StrategyConfig(), CostConfig(), RiskConfig())
    assert sc.spot_token == "99919000"

    # Monday (weekday 0) with skip_weekdays=(0,), fail_open=True, missing CSV -> STILL SKIPPED!
    runner = TradingSessionRunner(
        SessionConfig(
            trade_date=date(2026, 12, 28),
            strategy=StrategyConfig(),
            costs=CostConfig(),
            risk=RiskConfig(kill_switch_file=str(tmp_path / "KILL")),
            move_gate=MoveGateConfig(
                history_csv=str(tmp_path / "missing.csv"),
                skip_weekdays=(0,),
                fail_open=True,
            ),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
    )
    runner.process_tick(Tick("99919000", 8_000_000, 0, 0, 1_000, parse_ist_time_sec("09:20:05")))
    assert runner.gate_decision is not None
    assert runner.gate_decision.allow_trade is False
    assert runner.gate_decision.reason == "SKIPPED_WEEKDAY"

    # Runner applies date-effective CostConfig on pre-Apr-2026 and Jan-2027 dates
    r_pre = TradingSessionRunner(
        SessionConfig(date(2026, 3, 25), StrategyConfig(), CostConfig(), RiskConfig()),
        make_test_master(),
        PaperBroker(CostConfig()),
    )
    assert r_pre._costs.stt_sell_ppm == 1000
    assert r_pre._costs.exchange_txn_ppm == 325

    r_custom = TradingSessionRunner(
        SessionConfig(
            date(2027, 1, 5),
            StrategyConfig(),
            CostConfig(exchange_txn_ppm=400, stt_sell_ppm=1200),
            RiskConfig(),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
    )
    assert r_custom._costs.exchange_txn_ppm == 400
    assert r_custom._costs.stt_sell_ppm == 1200


def test_paper_broker_depth_depletion_cancel_order_sell_sll_and_pending_mod() -> None:
    ce, _ = make_test_contracts()
    t0 = parse_ist_time_sec("09:21:00")

    # (a) Depth depletion: same 20-qty level is NOT filled twice within one snapshot
    sim = PaperSimConfig(depth_book_enabled=True, residual_sweep_bps=500, impact_bps_per_lot=0)
    pb = PaperBroker(CostConfig(slippage_bps=0, slippage_ticks=0), sim_config=sim)
    pb.update_depth(ce.token, (), (DepthLevel(5_000, 20),))
    pb.on_tick(Tick(ce.token, 5_000, 4_990, 5_000, 1_000, t0))
    buy_intent = OrderIntent(
        IntentType.PLACE_ENTRY,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.MARKET,
        20,
    )
    u1 = pb.submit_intent(buy_intent, ts_ns=2_000)
    assert u1[0].avg_price_paise == 5_000
    u2 = pb.submit_intent(buy_intent, ts_ns=3_000)
    # Visible 20 qty already consumed -> MARKET sweeps past worst visible price (5% above 50.00)!
    assert u2[0].filled_qty == 20 and u2[0].avg_price_paise == 5_250
    # Second partial LIMIT order against a fresh 20-qty level cannot fill twice at all
    pb.update_depth(ce.token, (), (DepthLevel(5_000, 20),))
    lim_intent = OrderIntent(
        IntentType.PLACE_ENTRY,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.LIMIT,
        20,
        price_paise=5_000,
    )
    assert pb.submit_intent(lim_intent, ts_ns=4_000)[0].status is OrderStatus.COMPLETE
    assert pb.submit_intent(lim_intent, ts_ns=5_000) == []

    # (a2) SELL depth depletion & exhausted bid sweep (symmetrical to BUY)
    pb.update_depth(ce.token, (DepthLevel(5_000, 20),), ())
    pb.on_tick(Tick(ce.token, 5_000, 5_000, 5_010, 6_000, t0))
    sell_mkt = OrderIntent(
        IntentType.EXIT_MARKET,
        OptionType.CE,
        ce,
        Side.SELL,
        OrderVariety.NORMAL,
        OrderType.MARKET,
        20,
    )
    su1 = pb.submit_intent(sell_mkt, ts_ns=7_000)
    assert su1[0].avg_price_paise == 5_000
    su2 = pb.submit_intent(sell_mkt, ts_ns=8_000)
    assert su2[0].filled_qty == 20 and su2[0].avg_price_paise == 4_750

    # (b) Cancel arriving strictly BEFORE crash tick beats the stop!
    sim_c = PaperSimConfig(order_latency_ns=0, cancel_latency_ns=300_000_000)
    pbc = PaperBroker(CostConfig(), sim_config=sim_c)
    pbc.on_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000_000_000, t0))
    pbc.submit_intent(
        OrderIntent(
            IntentType.PLACE_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=4_500,
            trigger_paise=5_000,
        ),
        ts_ns=1_000_000_000,
    )
    sl_id = pbc.last_order_id
    assert sl_id is not None
    pbc.submit_intent(
        OrderIntent(
            IntentType.CANCEL_ORDER,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            order_id=sl_id,
        ),
        ts_ns=1_000_000_000,
    )
    # effective_ts_ns = 1.30s < tick 1.35s -> cancel wins cleanly
    upd = pbc.on_tick(Tick(ce.token, 4_800, 4_790, 4_810, 1_350_000_000, t0 + 1))
    assert len(upd) == 1 and upd[0].status is OrderStatus.CANCELLED
    assert pbc.stats.cancel_races_lost == 0

    # (c) SELL SL-L gap-skip symmetry when post-trigger slippage pushes below limit_paise
    sim_s = PaperSimConfig(post_trigger_slippage_ticks=2, half_spread_fallback_bps=100)
    pbs = PaperBroker(CostConfig(), sim_config=sim_s)
    pbs.on_tick(Tick(ce.token, 10_000, 0, 0, 1_000, t0))
    pbs.submit_intent(
        OrderIntent(
            IntentType.PLACE_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=4_800,
            trigger_paise=5_000,
        ),
        ts_ns=2_000,
    )
    # bid=4800 == limit=4800, minus 2 ticks (10 paise) -> 4790 < 4800 -> gap-skipped!
    trig_s = pbs.on_tick(Tick(ce.token, 4_850, 4_800, 4_900, 3_000, t0 + 1))
    assert len(trig_s) == 1 and trig_s[0].status is OrderStatus.OPEN and trig_s[0].filled_qty == 0
    assert pbs.stats.gap_skips == 1

    # (d) Pending modify arriving after stop already triggered is ignored
    sim_m = PaperSimConfig(order_latency_ns=300_000_000, cancel_latency_ns=0)
    pbm = PaperBroker(CostConfig(), sim_config=sim_m)
    pbm.on_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000_000_000, t0))
    pbm.submit_intent(
        OrderIntent(
            IntentType.PLACE_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=4_500,
            trigger_paise=5_000,
        ),
        ts_ns=1_000_000_000,
    )
    mid = pbm.last_order_id
    assert mid is not None
    # Activate stop at 1.3s, queue modify at 1.4s (lands 1.7s)
    pbm.on_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_350_000_000, t0 + 1))
    pbm.submit_intent(
        OrderIntent(
            IntentType.MODIFY_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=8_000,
            trigger_paise=8_500,
            order_id=mid,
        ),
        ts_ns=1_400_000_000,
    )
    # Trigger at 1.5s below limit so it stays open & triggered (emits OPEN 0-fill once)
    trig_m = pbm.on_tick(Tick(ce.token, 4_200, 4_190, 4_210, 1_500_000_000, t0 + 2))
    assert len(trig_m) == 1 and trig_m[0].status is OrderStatus.OPEN and trig_m[0].filled_qty == 0
    stop_obj = pbm._open_stops[mid]
    assert stop_obj.triggered is True
    # At 1.8s pending_mod deadline passes, trigger/limit MUST remain 5000/4500
    assert pbm.on_tick(Tick(ce.token, 4_200, 4_190, 4_210, 1_800_000_000, t0 + 3)) == []
    assert stop_obj.trigger_paise == 5_000 and stop_obj.limit_paise == 4_500
    assert stop_obj.pending_mod is None

    # (e) WS exchange_timestamp drives ist_sec_of_day (2026-12-28 09:15:30 IST)
    ex_dt = datetime(2026, 12, 28, 9, 15, 30, tzinfo=_IST)
    ws_tick = parse_ws_quote(
        {
            "token": "99919000",
            "last_traded_price": 8000000,
            "exchange_timestamp": int(ex_dt.timestamp() * 1000),
        },
        ts_ns=123,
        ist_sec=parse_ist_time_sec("09:20:05"),
    )
    assert ws_tick is not None
    assert ws_tick.ist_sec_of_day == parse_ist_time_sec("09:15:30")

    # (f) Fallback spread rounds to tick_size_paise (5 paise)
    pbr = PaperBroker(CostConfig(slippage_bps=0, slippage_ticks=0), sim_config=sim_s)
    pbr.on_tick(Tick(ce.token, 10_003, 0, 0, 1_000, t0))
    buy_fill = pbr.submit_intent(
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
    assert buy_fill[0].avg_price_paise % 5 == 0


def test_backtester_ltp_spread_csv_validation_and_reentry_split(tmp_path: Path) -> None:
    master = make_test_master()
    cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="11:30:00",
        allow_reentry=True,
        reentry_cooldown_sec=60,
    )
    costs = CostConfig()
    rows = [
        HistoricalTickRow("2026-12-15", "09:21:00", 8_000_000, 10_000, 10_000),
        HistoricalTickRow("2026-12-15", "09:30:00", 8_000_000, 5_000, 5_000),
        HistoricalTickRow("2026-12-15", "09:35:00", 8_000_000, 10_000, 10_000),
        HistoricalTickRow("2026-12-15", "10:00:00", 8_000_000, 12_000, 12_000),
    ]
    base_rep = Backtester(cfg, costs, master).run(rows)
    spread_rep = Backtester(
        cfg, costs, master, sim_config=PaperSimConfig(half_spread_fallback_bps=150)
    ).run(rows)
    assert base_rep.total_trades == 2
    assert spread_rep.total_trades == 2
    assert spread_rep.net_pnl_paise < base_rep.net_pnl_paise
    assert base_rep.breakeven_trades == 0

    # PAR-06: PE rises to 120 at 09:25 (arming stale move-to-cost > 100.30 if unrefreshed!),
    # then drops to 90 on the exact tick 09:30 where CE hits SL=50. Backtester MUST refresh
    # PE LTP to 90 before on_order_update so move_winner_sl_to_cost stays suppressed!
    par06_cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="11:30:00",
        move_winner_sl_to_cost=True,
    )
    par06_rows = [
        HistoricalTickRow("2026-12-15", "09:21:00", 8_000_000, 10_000, 10_000),
        HistoricalTickRow("2026-12-15", "09:25:00", 8_000_000, 9_000, 12_000),
        HistoricalTickRow("2026-12-15", "09:30:00", 8_000_000, 5_000, 9_000),
        HistoricalTickRow("2026-12-15", "10:00:00", 8_000_000, 5_000, 12_000),
    ]
    par06_rep = Backtester(
        par06_cfg, costs, master, sim_config=PaperSimConfig(validate_bfo_rules=True)
    ).run(par06_rows)
    assert par06_rep.total_trades == 1
    assert par06_rep.trades[0].pe_exit_reason is not None
    assert par06_rep.trades[0].pe_exit_reason.value == "TIME_SQUAREOFF"

    # Positive companion: PE stays 120 at 09:30 -> move-to-cost fires; drop to 98 stops out
    par06_pos_rows = [
        HistoricalTickRow("2026-12-15", "09:21:00", 8_000_000, 10_000, 10_000),
        HistoricalTickRow("2026-12-15", "09:30:00", 8_000_000, 5_000, 12_000),
        HistoricalTickRow("2026-12-15", "09:45:00", 8_000_000, 5_000, 9_800),
    ]
    par06_pos = Backtester(
        par06_cfg, costs, master, sim_config=PaperSimConfig(validate_bfo_rules=True)
    ).run(par06_pos_rows)
    assert par06_pos.total_trades == 1
    assert par06_pos.trades[0].pe_exit_reason is not None
    assert par06_pos.trades[0].pe_exit_reason.value == "STOP_LOSS"

    bom_csv = tmp_path / "hist.csv"
    bom_csv.write_text(
        "\ufefftrade_date,ist_time,spot_paise,ce_ltp_paise,pe_ltp_paise,ce_bid_paise,ce_ask_paise\n"
        "2026-12-15,09:21:00,8000000,10000,10000,9990,10010\n",
        encoding="utf-8",
    )
    loaded = load_historical_csv(bom_csv)
    assert len(loaded) == 1 and loaded[0].ce_bid_paise == 9990

    crossed_csv = tmp_path / "crossed.csv"
    crossed_csv.write_text(
        "trade_date,ist_time,spot_paise,ce_ltp_paise,pe_ltp_paise,ce_bid_paise,ce_ask_paise\n"
        "2026-12-15,09:21:00,8000000,10000,10000,10020,10010\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="crossed CE quote"):
        load_historical_csv(crossed_csv)


def test_cost_config_budget_2026_and_ledger_unicode_escape_strict(tmp_path: Path) -> None:
    pre = CostConfig.for_trade_date(date(2026, 3, 31))
    post = CostConfig.for_trade_date(date(2026, 4, 1))
    nxt = CostConfig.for_trade_date(date(2027, 1, 1))
    assert (pre.stt_sell_ppm, pre.exchange_txn_ppm) == (1000, 325)
    assert (post.stt_sell_ppm, post.exchange_txn_ppm) == (1500, 325)
    assert (nxt.stt_sell_ppm, nxt.exchange_txn_ppm) == (1500, 355)

    custom = CostConfig(exchange_txn_ppm=400, stt_sell_ppm=1200).for_date(date(2027, 1, 5))
    assert (custom.exchange_txn_ppm, custom.stt_sell_ppm) == (400, 1200)

    assert str(_sanitize_csv_value("\ufeff=CMD()")).startswith("'")
    assert str(_sanitize_csv_value("\u200b+1+1")).startswith("'")
    assert str(_sanitize_csv_value("\u200f@SUM(A1)")).startswith("'")
    assert str(_sanitize_csv_value("\t=1")).startswith("'")

    bad_ledger_path = tmp_path / "ledger.jsonl"
    bad_ledger_path.write_text("{not valid json\n", encoding="utf-8")
    ledger = TradeLedger(bad_ledger_path)
    with pytest.raises(ValueError, match="corrupt lines"):
        ledger.summarize_fy("FY2026-27", strict=True)
    with pytest.raises(ValueError, match="corrupt lines"):
        ledger.export_csv(tmp_path / "out.csv", fy="FY2026-27", strict=True)
