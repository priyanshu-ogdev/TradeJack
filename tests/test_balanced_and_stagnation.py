from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from conftest import sample_sensex_records

from algotrader.backtest import Backtester, HistoricalTickRow
from algotrader.config import (
    CostConfig,
    StrategyConfig,
    load_broker_config_from_env,
    parse_ist_time_sec,
)
from algotrader.models import (
    EntryQuotes,
    ExitReason,
    IntentType,
    OptionType,
    OrderSlot,
    OrderStatus,
    OrderUpdate,
    StranglePhase,
    Tick,
)
from algotrader.scrip_master import SensexScripMaster
from algotrader.strategy import StrangleEngine


def test_expiry_day_12pm_squareoff_vs_regular_day_310pm() -> None:
    cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="09:30:00",
        squareoff_ist="15:10:00",
        expiry_day_squareoff_ist="12:00:00",
    )
    assert cfg.expiry_day_squareoff_sec == 12 * 3600
    assert cfg.effective_squareoff_sec(is_expiry_day=True) == 12 * 3600
    assert cfg.effective_squareoff_sec(is_expiry_day=False) == 15 * 3600 + 10 * 60

    with pytest.raises(ValueError, match="expiry_day_squareoff"):
        StrategyConfig(entry_end_ist="12:30:00", expiry_day_squareoff_ist="12:00:00")

    engine = StrangleEngine(cfg, CostConfig())
    # Expiry day (e.g. Thursday 2026-12-17)
    exp_state = engine.initial_state("2026-12-17", is_expiry_day=True)
    master = SensexScripMaster.from_records(sample_sensex_records())
    ce, pe = master.select_strangle_contracts(date(2026, 12, 17), 8_000_000, "points", 500.0)
    t_entry = parse_ist_time_sec("09:21:00")
    exp_state, _ = engine.request_entry(
        exp_state,
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 10_000, 9_980, 10_020, 1_000, t_entry),
            Tick(pe.token, 10_000, 9_980, 10_020, 1_000, t_entry),
            8_000_000,
        ),
    )
    exp_state = engine.attach_order_id(exp_state, OptionType.CE, "E1", OrderSlot.ENTRY)
    exp_state = engine.attach_order_id(exp_state, OptionType.PE, "E2", OrderSlot.ENTRY)
    exp_state, _ = engine.on_order_update(
        exp_state, OrderUpdate("E1", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2_000)
    )
    exp_state, _ = engine.on_order_update(
        exp_state, OrderUpdate("E2", pe.token, OrderStatus.COMPLETE, 20, 10_000, 2_100)
    )
    exp_state = engine.attach_order_id(exp_state, OptionType.CE, "SL1", OrderSlot.SL)
    exp_state = engine.attach_order_id(exp_state, OptionType.PE, "SL2", OrderSlot.SL)

    # At 11:59:59 on expiry day -> stays open
    t_before = parse_ist_time_sec("11:59:59")
    s_before, intents_before = engine.on_option_tick(
        exp_state, Tick(ce.token, 9_800, 9_780, 9_820, 3_000, t_before)
    )
    assert s_before is exp_state and intents_before == ()

    # At 12:00:00 on expiry day -> squares off BOTH legs immediately!
    t_noon = parse_ist_time_sec("12:00:00")
    s_noon, intents_noon = engine.on_option_tick(
        exp_state, Tick(ce.token, 9_800, 9_780, 9_820, 4_000, t_noon)
    )
    assert s_noon.phase is StranglePhase.EXITING
    assert [i.intent_type for i in intents_noon] == [
        IntentType.CANCEL_ORDER,
        IntentType.EXIT_MARKET,
        IntentType.CANCEL_ORDER,
        IntentType.EXIT_MARKET,
    ]
    assert intents_noon[1].reason == ExitReason.TIME_SQUAREOFF


def test_balanced_premium_strike_selection() -> None:
    rows = list(sample_sensex_records())
    # Add 80600CE and 79400PE to give the balancer adjacent strikes to choose from
    rows.extend(
        [
            {
                "token": "806",
                "symbol": "SENSEX26D1780600CE",
                "name": "SENSEX",
                "expiry": "17DEC2026",
                "strike": "8060000.000000",
                "lotsize": "20",
                "instrumenttype": "OPTIDX",
                "exch_seg": "BFO",
                "tick_size": "5.000000",
            },
            {
                "token": "807",
                "symbol": "SENSEX26D1779400PE",
                "name": "SENSEX",
                "expiry": "17DEC2026",
                "strike": "7940000.000000",
                "lotsize": "20",
                "instrumenttype": "OPTIDX",
                "exch_seg": "BFO",
                "tick_size": "5.000000",
            },
        ]
    )
    master = SensexScripMaster.from_records(rows)
    # At spot 80,000, +500/-500 (80500CE=14000, 79500PE=7500) is skewed,
    # whereas 80600CE=8000 and 79500PE=7500 is well balanced!
    quotes = {
        "801": 45_000,  # 80000CE
        "802": 14_000,  # 80500CE
        "806": 8_000,   # 80600CE
        "803": 7_500,   # 79500PE
        "807": 4_200,   # 79400PE
        "804": 42_000,  # 80000PE
    }
    ce, pe = master.select_balanced_strangle_contracts(
        expiry=date(2026, 12, 17),
        spot_paise=8_000_000,
        offset_mode="points",
        offset_value=500.0,
        ltp_by_token=quotes,
        max_adjust_steps=2,
        max_skew_bps=2000,
    )
    assert ce.symbol == "SENSEX26D1780600CE"
    assert pe.symbol == "SENSEX26D1779500PE"


def test_early_stagnation_exit_on_stable_market() -> None:
    cfg = StrategyConfig(
        sl_pct=0.50,
        stagnation_check_sec=1800,  # 30 mins after entry
        stagnation_min_spot_move_bps=30,  # Need >= 0.30% spot move to stay in trade
        stagnation_max_loss_bps=1500,  # Exit if combined PnL >= -15%
        stagnation_max_profit_bps=1500,
    )
    engine = StrangleEngine(cfg, CostConfig())
    master = SensexScripMaster.from_records(sample_sensex_records())
    ce, pe = master.select_strangle_contracts(date(2026, 12, 17), 8_000_000, "points", 500.0)
    t_entry = parse_ist_time_sec("09:21:00")

    state = engine.initial_state("2026-12-15", is_expiry_day=False)
    state, _ = engine.request_entry(
        state,
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 10_000, 9_980, 10_020, 1_000_000_000, t_entry),
            Tick(pe.token, 10_000, 9_980, 10_020, 1_000_000_000, t_entry),
            8_000_000,
        ),
    )
    state = engine.attach_order_id(state, OptionType.CE, "E1", OrderSlot.ENTRY)
    state = engine.attach_order_id(state, OptionType.PE, "E2", OrderSlot.ENTRY)
    state, _ = engine.on_order_update(
        state, OrderUpdate("E1", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2_000_000_000)
    )
    state, _ = engine.on_order_update(
        state, OrderUpdate("E2", pe.token, OrderStatus.COMPLETE, 20, 10_000, 2_100_000_000)
    )
    state = engine.attach_order_id(state, OptionType.CE, "SL1", OrderSlot.SL)
    state = engine.attach_order_id(state, OptionType.PE, "SL2", OrderSlot.SL)

    # Market remains stable at 80,050 (+0.06% move), options decayed slightly to 9,400 each (-6%)
    t_check = t_entry + 1800
    ts_check = 1_000_000_000 + 1800 * 1_000_000_000
    state, _ = engine.on_option_tick(
        state, Tick(pe.token, 9_400, 9_380, 9_420, ts_check - 10, t_check - 1)
    )
    state, _ = engine.on_option_tick(
        state, Tick(ce.token, 9_400, 9_380, 9_420, ts_check - 5, t_check - 1)
    )

    # Spot tick past stagnation window triggers early STAGNATION_EXIT of both legs!
    state, stag_intents = engine.on_spot_tick(
        state, Tick("SENSEX_SPOT", 8_005_000, 8_005_000, 8_005_000, ts_check, t_check)
    )
    assert state.phase is StranglePhase.EXITING
    assert [i.intent_type for i in stag_intents] == [
        IntentType.CANCEL_ORDER,
        IntentType.EXIT_MARKET,
        IntentType.CANCEL_ORDER,
        IntentType.EXIT_MARKET,
    ]
    assert stag_intents[1].reason == ExitReason.STAGNATION_EXIT


def test_env_broker_config_and_backtest_expiry_day_12pm_exit(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "ANGEL_API_KEY=key123",
                "ANGEL_CLIENT_CODE=C999",
                "ANGEL_PIN=4321",
                "ANGEL_TOTP_SECRET=JBSWY3DPEHPK3PXP",
                "ANGEL_STATIC_IPV4=203.0.113.10",
            ]
        ),
        encoding="utf-8",
    )
    b_cfg, static_ip = load_broker_config_from_env(env_file=env_file)
    assert b_cfg.api_key == "key123"
    assert b_cfg.client_code == "C999"
    assert static_ip == "203.0.113.10"

    # Thursday 2026-12-17 (0 DTE expiry day) must exit at 12:00:00, NOT hold until 15:10!
    master = SensexScripMaster.from_records(sample_sensex_records())
    cfg = StrategyConfig(expiry_day_squareoff_ist="12:00:00", squareoff_ist="15:10:00")
    cost_cfg = CostConfig(slippage_bps=0, slippage_ticks=0)
    rows = [
        HistoricalTickRow("2026-12-17", "09:21:00", 8_000_000, 10_000, 10_000),
        HistoricalTickRow("2026-12-17", "12:00:00", 8_010_000, 9_500, 9_500),
        HistoricalTickRow("2026-12-17", "15:00:00", 8_000_000, 1_000, 1_000),  # Must be ignored!
    ]
    report = Backtester(cfg, cost_cfg, master).run(rows)
    assert report.total_trades == 1
    assert report.trades[0].gross_pnl_paise == -20_000  # Exited at 9,500 at noon, saved from 1,000!
