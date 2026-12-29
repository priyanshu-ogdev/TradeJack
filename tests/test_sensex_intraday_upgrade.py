from __future__ import annotations

import json
import queue
import time
from datetime import date
from pathlib import Path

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
from algotrader.move_gate_intraday import (
    INTRADAY_HAR_FEATURES,
    IntradayBarrierModel,
    IntradayDailyContext,
    IntradayEwmaState,
    load_intraday_model,
    save_intraday_model,
    score_feature_vector,
    score_intraday_bar,
    update_ewma_intercept,
)
from algotrader.risk_guard import TokenBucketRateLimiter
from algotrader.stage2_gate import (
    SensexLegSnapshot,
    SensexWallTracker,
    evaluate_stage2_gate,
)
from algotrader.strategy import StrangleEngine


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

    # Wall tracker pin veto (both OI grow, IV drops, spot near wall)
    wt = SensexWallTracker(window_sec=600)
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
    pin = wt.update(
        36700,
        82520.0,
        (
            SensexLegSnapshot(
                OptionType.CE, 82500.0, 11200, 11100, 11300, 140000, 10, 11200, 1000, 1000
            ),
            SensexLegSnapshot(
                OptionType.PE, 82500.0, 11200, 11100, 11300, 140000, 10, 11200, 1000, 1000
            ),
        ),
        t_yr,
    )
    assert pin.pin_veto and not pin.unpin_squeeze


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
