from __future__ import annotations

import json
import queue
import time
from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from algotrader.broker import SmartAPIBroker
from algotrader.config import BrokerConfig, CostConfig, RiskConfig, StrategyConfig
from algotrader.intraday_bars import (
    GatePhase,
    IntradayGateState,
    IntradayGateStateMachine,
    SensexIntradayBars,
)
from algotrader.ml_store import MlFeatureStore, SensexMode3SnapshotRecord
from algotrader.models import (
    EntryQuotes,
    ExitReason,
    LegStatus,
    OptionContract,
    OptionType,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.move_gate import Bar5m
from algotrader.move_gate_intraday import (
    INTRADAY_HAR_FEATURES,
    IntradayBarrierModel,
    IntradayDailyContext,
    IntradayEwmaState,
    _build_bar_feature_row,
    _fit_ridge,
    _process_training_day,
    build_feature_vector,
    load_intraday_model,
    save_intraday_model,
    score_feature_vector,
    score_intraday_bar,
    update_ewma_intercept,
)
from algotrader.risk_guard import TokenBucketRateLimiter
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.scrip_master import SensexScripMaster
from algotrader.stage2_gate import (
    SensexLegSnapshot,
    SensexWallTracker,
    evaluate_stage2_gate,
)
from algotrader.strategy import StrangleEngine
from algotrader.vix_features import is_nifty_weekly_expiry_day


def _sample_model(tmp_path: Path) -> IntradayBarrierModel:
    n = len(INTRADAY_HAR_FEATURES)
    ctx = IntradayDailyContext(
        rv_1d_bps=80.0,
        rv_5d_bps=75.0,
        rv_22d_bps=70.0,
        signed_ret_1d_bps=-10.0,
        prev_day_vix=13.5,
        vix_20d_mean=13.0,
        tod_rv_1h_medians={560 + 5 * k: 25.0 for k in range(50)},
        tod_rng_1h_medians={560 + 5 * k: 40.0 for k in range(50)},
    )
    model = IntradayBarrierModel(
        feature_names=INTRADAY_HAR_FEATURES,
        medians=(0.0,) * n,
        means=(0.0,) * n,
        stds=(1.0,) * n,
        ridge_coef=(0.2,) + (0.0,) * (n - 1),
        ridge_intercept=3.8,
        ridge_res_var=0.04,
        barrier_kappa=0.71,
        res_coef=(1.0,) + (0.0,) * (n - 1),
        res_intercept=0.0,
        threshold_bps=50.0,
        cutoff=0.50,
        train_end_date="2025-06-23",
        train_rows=1000,
        train_days=200,
        base_rate=0.22,
        daily_ctx=ctx,
    )
    out = save_intraday_model(model, tmp_path / "m.json")
    return load_intraday_model(out)


def test_intraday_bars_rolling_no_or5_latch() -> None:
    bars = SensexIntradayBars(date(2026, 12, 29))
    # Start mid-day at 10:15 IST (no morning OR5 bar required!)
    base_sec = 10 * 3600 + 15 * 60
    done_5m = None
    for m in range(18):
        for s in (5, 25, 50):
            _, snap = bars.ingest_spot_tick(82500.0 + m * 12.0 + s * 0.1, base_sec + m * 60 + s)
            if snap is not None:
                done_5m = snap
    assert bars.bars_1m_count >= 17
    assert bars.bars_5m_count >= 3
    assert done_5m is not None
    assert done_5m.rv_15m_bps > 0.0
    assert 0.0 <= done_5m.shadow_1m.er_15m <= 1.0
    assert done_5m.shadow_1m.bpv_30m_bps >= 0.0


def test_intraday_gate_state_machine_cooldown() -> None:
    sm = IntradayGateStateMachine(cooldown_sec=7200, max_trades_per_day=2)
    st = IntradayGateState()
    assert sm.can_enter(st, 36000)
    st = sm.on_signal(st, 36000)
    assert st.phase is GatePhase.PENDING
    assert not sm.can_enter(st, 36005)
    # Aborted/expired non-fill releases PENDING -> FLAT without burning trade cap or cooldown
    st_rel = sm.on_cancel_pending(st)
    assert st_rel.phase is GatePhase.FLAT and st_rel.trades_taken == 0
    st = sm.on_signal(st_rel, 36010)
    st = sm.on_fill(st)
    assert st.phase is GatePhase.IN_POSITION and st.trades_taken == 1
    st = sm.on_exit(st, 37000)
    assert st.phase is GatePhase.COOLDOWN
    assert not sm.can_enter(st, 37000 + 7199)
    st = sm.on_tick(st, 37000 + 7200)
    assert st.phase is GatePhase.FLAT
    assert sm.can_enter(st, 44200)


def test_barrier_prior_roundtrip_clip_and_ewma(tmp_path: Path) -> None:
    model = _sample_model(tmp_path)
    bars = SensexIntradayBars(date(2026, 12, 29))
    for i in range(6):
        bars.ingest_spot_tick(82000.0 + i * 20.0, 9 * 3600 + 15 * 60 + i * 60)
    snap = bars.last_snapshot
    assert snap is not None
    dec_lo = score_intraday_bar(model, snap, date(2026, 12, 29), vix_level=13.0)
    assert 0.0 < dec_lo.p_move < 1.0
    assert dec_lo.sigma_2h_pred_bps > 0.0

    # Residual clipped to +/-0.5 and monotonic in volatility proxy feature
    hi_vec = (5.0,) + (0.0,) * (len(INTRADAY_HAR_FEATURES) - 1)
    lo_vec = (-5.0,) + (0.0,) * (len(INTRADAY_HAR_FEATURES) - 1)
    dec_hi = score_feature_vector(model, hi_vec)
    dec_min = score_feature_vector(model, lo_vec)
    assert dec_hi.p_move > dec_min.p_move
    assert dec_hi.sigma_2h_pred_bps > dec_min.sigma_2h_pred_bps

    ew = IntradayEwmaState(bias=0.0, lam=0.02)
    ew2 = update_ewma_intercept(ew, day_mean_pred=0.25, day_mean_actual=0.15, day_mean_var=0.15)
    assert ew2.bias < 0.0 and ew2.days_updated == 1
    t0 = time.perf_counter()
    for _ in range(500):
        score_feature_vector(model, hi_vec, ewma_state=ew2)
    assert (time.perf_counter() - t0) / 500 < 0.002


def test_stage2_gate_vrp_pin_unpin_spread_and_dte() -> None:
    costs = CostConfig.for_trade_date(date(2026, 12, 29))
    ce = SensexLegSnapshot(OptionType.CE, 83000.0, 6000, 5950, 6050, 100000, 50000, 6000, 500, 500)
    pe = SensexLegSnapshot(OptionType.PE, 82000.0, 6000, 5950, 6050, 100000, 50000, 6000, 500, 500)
    t_yr = 4.0 / (365.0 * 24.0)

    # DTE veto
    d_dte = evaluate_stage2_gate(
        spot_inr=82500.0,
        ce_leg=ce,
        pe_leg=pe,
        t_years=t_yr,
        dte=3,
        qty_per_leg=20,
        costs=costs,
        sigma_2h_pred_bps=80.0,
        vix_level=13.0,
        max_dte=1,
    )
    assert not d_dte.allow_trade and "VETO_DTE" in d_dte.reason

    # Wide spread veto
    wide_ce = SensexLegSnapshot(OptionType.CE, 83000.0, 6000, 5500, 6500, 1000, 100, 6000, 50, 50)
    d_sp = evaluate_stage2_gate(
        spot_inr=82500.0,
        ce_leg=wide_ce,
        pe_leg=pe,
        t_years=t_yr,
        dte=0,
        qty_per_leg=20,
        costs=costs,
        sigma_2h_pred_bps=120.0,
        vix_level=13.0,
    )
    assert not d_sp.allow_trade and "VETO_BFO_SPREAD" in d_sp.reason

    # VRP pass + live kappa populated
    d_ok = evaluate_stage2_gate(
        spot_inr=82500.0,
        ce_leg=ce,
        pe_leg=pe,
        t_years=t_yr,
        dte=0,
        qty_per_leg=20,
        costs=costs,
        sigma_2h_pred_bps=150.0,
        vix_level=13.0,
    )
    assert d_ok.allow_trade and d_ok.kappa_ce > 0.0 and d_ok.kappa_pe > 0.0

    # Wall tracker pin veto (both OI grow, IV drops, spot near wall, >= 300s elapsed)
    wt = SensexWallTracker(window_sec=600, min_elapsed_sec=300, min_bucket_sec=30)
    wt.update(
        36000,
        82500.0,
        (
            SensexLegSnapshot(
                OptionType.CE, 82500.0, 12000, 11900, 12100, 100000, 10, 12000, 1000, 1000
            ),
            SensexLegSnapshot(
                OptionType.PE, 82500.0, 12000, 11900, 12100, 100000, 10, 12000, 1000, 1000
            ),
        ),
        t_yr,
    )
    # Only 60s elapsed -> must NOT emit premature pin_veto (uses baseline 100k/12000p quote)
    early = wt.update(
        36060,
        82520.0,
        (
            SensexLegSnapshot(
                OptionType.CE, 82500.0, 11200, 11100, 11300, 100000, 10, 11200, 1000, 1000
            ),
            SensexLegSnapshot(
                OptionType.PE, 82500.0, 11200, 11100, 11300, 100000, 10, 11200, 1000, 1000
            ),
        ),
        t_yr,
    )
    assert not early.pin_veto

    pin = wt.update(
        36700,
        82520.0,
        (
            SensexLegSnapshot(
                OptionType.CE, 82500.0, 10600, 10500, 10700, 140000, 10, 10600, 1000, 1000
            ),
            SensexLegSnapshot(
                OptionType.PE, 82500.0, 10600, 10500, 10700, 140000, 10, 10600, 1000, 1000
            ),
        ),
        t_yr,
    )
    assert pin.has_both_sides and pin.pin_veto and not pin.unpin_squeeze

    # Zero-bid quote must veto (never fake spread_pct == 0.0!)
    zero_bid = SensexLegSnapshot(OptionType.CE, 83000.0, 6000, 0, 6050, 1000, 100, 6000, 50, 50)
    d_zb = evaluate_stage2_gate(
        spot_inr=82500.0,
        ce_leg=zero_bid,
        pe_leg=pe,
        t_years=t_yr,
        dte=0,
        qty_per_leg=20,
        costs=costs,
        sigma_2h_pred_bps=120.0,
        vix_level=13.0,
    )
    assert not d_zb.allow_trade and d_zb.reason == "VETO_NO_BID_QUOTE" and d_zb.spread_pct == 1.0


def test_broker_isolates_nse_vix_ticks() -> None:
    cfg = BrokerConfig(api_key="k", client_code="c", pin="1", totp_secret="s")
    broker = SmartAPIBroker(cfg, RiskConfig(), TokenBucketRateLimiter(8))
    tq: queue.SimpleQueue[Tick] = queue.SimpleQueue()
    vix_ticks: list[Tick] = []
    broker._handle_ws_message(
        {
            "exchange_type": 1,
            "token": "99926017",
            "last_traded_price": 1296,
            "best_five_buy_data": [],
            "best_five_sell_data": [],
        },
        tq,
        lambda: 36000,
        None,
        nse_vix_token="99926017",
        vix_callback=vix_ticks.append,
    )
    assert len(vix_ticks) == 1 and vix_ticks[0].ltp_paise == 1296
    assert tq.empty()
    assert broker._ws_last_spot_tick_ns == 0
    assert broker._ws_last_option_tick_ns == 0


def test_ml_store_appends_mode3_snapshot(tmp_path: Path) -> None:
    store = MlFeatureStore(tmp_path)
    p = store.append_mode3_snapshot(
        SensexMode3SnapshotRecord(
            ts_ist="2026-12-29T10:15:00+05:30",
            trade_date="2026-12-29",
            spot_paise=8250000,
            vix_level=12.96,
            dte=2,
            ce_symbol="SENSEXCE",
            pe_symbol="SENSEXPE",
            ce_strike_paise=8300000,
            pe_strike_paise=8200000,
            ce_bid_paise=5950,
            ce_ask_paise=6050,
            ce_ltp_paise=6000,
            ce_oi=12345,
            pe_bid_paise=5950,
            pe_ask_paise=6050,
            pe_ltp_paise=6000,
            pe_oi=23456,
            iv_ask_ce=0.145,
            iv_ask_pe=0.152,
            kappa_ce=1.12,
            kappa_pe=1.17,
            spread_pct=0.016,
            vrp_ratio=1.22,
            pin_veto=False,
            unpin_squeeze=False,
            wall_strike_inr=82500.0,
            stage1_p_move=0.61,
            stage1_sigma_2h_bps=68.5,
            stage2_allow=True,
            stage2_reason="ENTER",
        )
    )
    row = json.loads(p.read_text(encoding="utf-8").strip())
    assert row["kappa_ce"] == 1.12 and row["ce_oi"] == 12345


def test_comb50_no_r1_suppresses_r1_clip_and_fires_combined_sl() -> None:
    cfg = StrategyConfig(
        lots=1,
        sl_pct=0.90,
        trail_mode="step_ladder",
        loser_tighten_on_winner_rung=True,
        exit_profile="comb50_no_r1",
    )
    assert cfg.combined_sl_pct == 0.50 and cfg.max_hold_sec == 7200
    eng = StrangleEngine(cfg, CostConfig.for_trade_date(date(2026, 12, 29)))
    ce = OptionContract(
        symbol="SENSEXCE",
        token="1",
        expiry="2026-12-31",
        strike_paise=8300000,
        option_type=OptionType.CE,
        lot_size=20,
    )
    pe = OptionContract(
        symbol="SENSEXPE",
        token="2",
        expiry="2026-12-31",
        strike_paise=8200000,
        option_type=OptionType.PE,
        lot_size=20,
    )
    t0 = 1_000_000_000_000
    ce_t0 = Tick("1", 6000, 5950, 6050, t0, 33900)
    pe_t0 = Tick("2", 6000, 5950, 6050, t0, 33900)
    st, _ = eng.request_entry(
        StrangleState(phase=StranglePhase.IDLE, trade_date="2026-12-29", is_expiry_day=False),
        EntryQuotes(ce, pe, ce_t0, pe_t0, 8250000),
    )
    # Mark both legs OPEN at Rs 60 with exchange-side wide SL orders
    assert st.ce_leg is not None and st.pe_leg is not None
    st = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-29",
        is_expiry_day=False,
        ce_leg=st.ce_leg.__class__(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=6000,
            highest_ltp_paise=6000,
            sl_order_id="sl1",
            sl_trigger_paise=600,
            sl_limit_paise=550,
        ),
        pe_leg=st.pe_leg.__class__(
            contract=pe,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=6000,
            highest_ltp_paise=6000,
            sl_order_id="sl2",
            sl_trigger_paise=600,
            sl_limit_paise=550,
        ),
        entry_ts_ns=t0,
        trades_today=1,
    )
    # Winner jumps +30% (would trigger TRAIL_R1 + opposite tighten under leg_default!)
    st2, ints = eng.on_option_tick(st, Tick("1", 7800, 7750, 7850, t0 + 10**9, 36001))
    assert not ints
    assert st2.ce_leg is not None and not st2.ce_leg.trail_active
    assert st2.pe_leg is not None and not st2.pe_leg.loser_tighten_active

    # Combined drop to <= 50% (CE 30 + PE 28 = 58 vs 120 entry) -> COMBINED_SL exit both!
    st3, _ = eng.on_option_tick(st2, Tick("1", 3000, 3000, 3050, t0 + 2 * 10**9, 36002))
    st4, exit_ints = eng.on_option_tick(st3, Tick("2", 2800, 2800, 2850, t0 + 3 * 10**9, 36003))
    assert len(exit_ints) >= 2
    assert st4.phase is StranglePhase.EXITING
    assert st4.ce_leg is not None and st4.ce_leg.exit_reason is ExitReason.COMBINED_SL
    assert st4.pe_leg is not None and st4.pe_leg.exit_reason is ExitReason.COMBINED_SL

    # Max hold exit check (7200s elapsed)
    st_hold, hold_ints = eng.on_option_tick(
        st2, Tick("2", 6100, 6050, 6150, t0 + 7201 * 10**9, 43201)
    )
    assert len(hold_ints) >= 2
    assert st_hold.phase is StranglePhase.EXITING
    assert st_hold.ce_leg is not None and st_hold.ce_leg.exit_reason is ExitReason.MAX_HOLD_EXIT
    assert st_hold.pe_leg is not None and st_hold.pe_leg.exit_reason is ExitReason.MAX_HOLD_EXIT


def test_comb50_no_r1_validation_stale_bid_and_restart_max_hold() -> None:
    with pytest.raises(ValueError, match="catastrophic leg sl_pct"):
        StrategyConfig(lots=1, sl_pct=0.50, exit_profile="comb50_no_r1")

    cfg = StrategyConfig(
        lots=1,
        sl_pct=0.90,
        exit_profile="comb50_no_r1",
        tp_multiplier=5.0,
        tp_anchor="post_entry_low",
        close_loser_on_winner_tp=True,
        ltp_max_age_ns=5_000_000_000,
    )
    eng = StrangleEngine(cfg, CostConfig.for_trade_date(date(2026, 12, 29)))
    ce = OptionContract("CE1", "1", "2026-12-31", 8300000, OptionType.CE, 20)
    pe = OptionContract("PE1", "2", "2026-12-31", 8200000, OptionType.PE, 20)
    t0 = 1_000_000_000_000
    st, _ = eng.request_entry(
        StrangleState(phase=StranglePhase.IDLE, trade_date="2026-12-29", is_expiry_day=False),
        EntryQuotes(
            ce,
            pe,
            Tick("1", 6000, 5950, 6050, t0, 33900),
            Tick("2", 6000, 5950, 6050, t0, 33900),
            8250000,
        ),
    )
    assert st.ce_leg is not None and st.pe_leg is not None
    active = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-29",
        is_expiry_day=False,
        ce_leg=st.ce_leg.__class__(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=6000,
            highest_ltp_paise=6000,
            sl_order_id="sl1",
            sl_trigger_paise=600,
            sl_limit_paise=550,
        ),
        pe_leg=st.pe_leg.__class__(
            contract=pe,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=6000,
            highest_ltp_paise=6000,
            sl_order_id="sl2",
            sl_trigger_paise=600,
            sl_limit_paise=550,
        ),
        entry_ts_ns=0,
        entry_epoch_ms=(time.time_ns() // 1_000_000) - 7300 * 1000,
        trades_today=1,
    )
    # Stale PE vacuum bid (500p at t0) must NOT fire false COMBINED_SL at t0 + 10s!
    st_vac, _ = eng.on_option_tick(
        replace(active, entry_ts_ns=t0, entry_epoch_ms=0),
        Tick("2", 500, 500, 550, t0, 33901),
    )
    _, false_sl = eng.on_option_tick(st_vac, Tick("1", 5400, 5400, 5450, t0 + 10 * 10**9, 33911))
    assert not false_sl

    # Post-restart entry_ts_ns=0 with entry_epoch_ms 7300s ago fires MAX_HOLD_EXIT on spot tick!
    st_spot, spot_ints = eng.on_spot_tick(
        active, Tick("99919000", 8250000, 0, 0, t0 + 10**9, 41200)
    )
    assert len(spot_ints) >= 2
    assert st_spot.ce_leg is not None and st_spot.ce_leg.exit_reason is ExitReason.MAX_HOLD_EXIT

    # post_entry_low TP floor stays above entry when close_loser_on_winner_tp=True
    low_leg = active.ce_leg.__class__(
        contract=ce, qty=20, status=LegStatus.OPEN, entry_price_paise=6000, lowest_ltp_paise=1000
    )
    assert eng._tp_target_paise(low_leg) > low_leg.entry_price_paise


def test_train_live_feature_parity_and_no_cross_day_vix_leak() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    d = date(2026, 12, 29)
    ctx = IntradayDailyContext(
        rv_1d_bps=80.0,
        rv_5d_bps=75.0,
        rv_22d_bps=70.0,
        signed_ret_1d_bps=5.0,
        prev_day_vix=12.0,
        vix_20d_mean=12.5,
        tod_rv_1h_medians={560 + 5 * k: 25.0 for k in range(47)},
        tod_rng_1h_medians={560 + 5 * k: 40.0 for k in range(47)},
        ctx_as_of_date="2026-12-28",
    )
    # Build two consecutive 5m bars: 09:15-09:19 and 09:20-09:24 (flat VIX=15 on day d)
    b0 = Bar5m(datetime(2026, 12, 29, 9, 15, tzinfo=ist), 82000.0, 82100.0, 81980.0, 82050.0)
    b1 = Bar5m(datetime(2026, 12, 29, 9, 20, tzinfo=ist), 82050.0, 82120.0, 82020.0, 82090.0)
    bars = SensexIntradayBars(d)
    bars.ingest_spot_tick(82000.0, 9 * 3600 + 15 * 60 + 1)
    bars.ingest_spot_tick(82100.0, 9 * 3600 + 16 * 60)
    bars.ingest_spot_tick(81980.0, 9 * 3600 + 17 * 60)
    bars.ingest_spot_tick(82050.0, 9 * 3600 + 19 * 60 + 50)
    _, snap = bars.ingest_spot_tick(82050.0, 9 * 3600 + 20 * 60 + 1)
    assert snap is not None and snap.tod_min == 560  # bar-CLOSE minute matching training!
    live_vec = build_feature_vector(snap, d, ctx, vix_level=15.0, vix_chg_15m=0.0, vix_chg_1h=0.0)
    tr_vec = _build_bar_feature_row(
        d,
        560,
        1,
        [b0, b1],
        [6.09569],
        {555: 15.0},
        555,
        ctx,
        (82000.0, 82100.0, 81980.0, 6.09569 * 6.09569, (120.0 / 82000.0) * 10000.0),
        frozenset(),
        frozenset(),
    )
    # Check tod_sin1/cos1/sin2/cos2 and OR5 + VIX level exact parity
    for idx in (11, 14, 22, 23, 24, 25):
        assert live_vec[idx] == pytest.approx(tr_vec[idx], abs=1e-4)

    # Cross-day VIX: passing ONLY day's VIX keeps vix_chg_15m & vix_chg_1h == 0.0 when flat
    day_bars = [
        Bar5m(
            datetime(2026, 12, 29, (555 + 5 * k) // 60, (555 + 5 * k) % 60, tzinfo=ist),
            82000.0 + k,
            82020.0 + k,
            81980.0 + k,
            82005.0 + k,
        )
        for k in range(30)
    ]
    day_vix = [
        Bar5m(
            datetime(2026, 12, 29, (555 + 5 * k) // 60, (555 + 5 * k) % 60, tzinfo=ist),
            15.0,
            15.0,
            15.0,
            15.0,
        )
        for k in range(30)
    ]
    out_rows = _process_training_day(
        d,
        day_bars,
        ctx,
        day_vix,
        defaultdict(list),
        defaultdict(list),
        50.0,
        frozenset(),
        frozenset(),
    )
    assert out_rows
    for r in out_rows:
        assert r[2][15] == 0.0 and r[2][16] == 0.0  # no fake overnight jump!


def test_ewma_fixed_point_and_weighted_ridge_centering() -> None:
    # EWMA converges to true logit bias 0.50 (not 0.25!) and ignores NaN
    ew = IntradayEwmaState(bias=0.0, lam=0.05)
    for day_i in range(400):
        pred = 1.0 / (1.0 + pow(2.718281828459045, -(0.0 + ew.bias)))
        actual = 1.0 / (1.0 + pow(2.718281828459045, -0.50))
        ew = update_ewma_intercept(
            ew, pred, actual, pred * (1.0 - pred), trade_date_iso=f"d{day_i}"
        )
    assert ew.bias == pytest.approx(0.50, abs=0.02)
    ew_nan = update_ewma_intercept(ew, float("nan"), 0.2, 0.16)
    assert ew_nan.bias == ew.bias

    # Weighted Ridge centering yields zero weighted residual mean on skewed features
    xs = [[1.0], [2.0], [3.0], [4.0]]
    ys = [10.0, 12.0, 14.0, 16.0]
    ws = [4.0, 1.0, 1.0, 4.0]
    coef, intercept, _ = _fit_ridge(xs, ys, ws, alpha=1e-6)
    w_res = sum(w * (y - (intercept + coef[0] * x[0])) for x, y, w in zip(xs, ys, ws, strict=True))
    assert abs(w_res) < 1e-4


def test_bars_gap_out_of_order_flush_and_nifty_holidays() -> None:
    bars = SensexIntradayBars(date(2026, 12, 29))
    bars.ingest_spot_tick(82000.0, 9 * 3600 + 15 * 60 + 10)
    bars.ingest_spot_tick(82100.0, 9 * 3600 + 16 * 60)
    # Out-of-order earlier tick in same bucket must NOT overwrite close 82100.0
    bars.ingest_spot_tick(81950.0, 9 * 3600 + 15 * 60 + 30)
    _, s1 = bars.ingest_spot_tick(82050.0, 9 * 3600 + 32 * 60)  # skipped 09:20 & 09:25!
    assert s1 is not None and s1.bar.close == 82100.0
    _, s2 = bars.flush()
    assert s2 is not None and s2.has_gap and s2.gap_bars == 2
    # Second flush is idempotent
    assert bars.flush() == (None, None)

    assert not is_nifty_weekly_expiry_day(date(2024, 8, 15))
    assert is_nifty_weekly_expiry_day(date(2024, 8, 14))
    assert not is_nifty_weekly_expiry_day(date(2025, 5, 1))
    assert is_nifty_weekly_expiry_day(date(2025, 4, 30))


def test_broker_vix_callback_isolation_and_runner_vix_retention(tmp_path: Path) -> None:
    cfg = BrokerConfig(api_key="k", client_code="c", pin="1", totp_secret="s")
    broker = SmartAPIBroker(cfg, RiskConfig(), TokenBucketRateLimiter(8))
    tq: queue.SimpleQueue[Tick] = queue.SimpleQueue()

    def _boom(_t: Tick) -> None:
        raise RuntimeError("boom")

    broker._handle_ws_message(
        {"exchange_type": 1, "token": "99926017", "last_traded_price": 1296},
        tq,
        lambda: 36000,
        None,
        nse_vix_token="99926017",
        vix_callback=_boom,
    )
    assert tq.empty() and broker._ws_last_msg_ns == 0

    with pytest.raises(ValueError, match="requires intraday_gate_model_path"):
        SessionConfig(
            trade_date=date(2026, 12, 29),
            strategy=StrategyConfig(),
            costs=CostConfig(),
            risk=RiskConfig(),
            intraday_gate_mode="enforce",
        )

    master = SensexScripMaster({}, {}, {}, {})
    runner = TradingSessionRunner(
        SessionConfig(
            trade_date=date(2026, 12, 29),
            strategy=StrategyConfig(),
            costs=CostConfig(),
            risk=RiskConfig(),
            ml_store_dir=str(tmp_path),
        ),
        master,
        broker,
    )
    # Feed 1,200 ticks at 1s spacing (20 min) — must NOT evict 15m VIX reference!
    runner.record_vix_tick(Tick("99926017", 1200, 0, 0, 1, 33300))
    for i in range(1, 1200):
        runner.record_vix_tick(Tick("99926017", 1200 + (i // 10), 0, 0, i, 33300 + i))
    lvl, v15, _ = runner._vix_features(33300 + 1200)
    assert lvl > 12.0 and v15 > 0.0
