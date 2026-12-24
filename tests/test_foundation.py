from __future__ import annotations

from datetime import date

import pytest
from conftest import sample_sensex_records

from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.costs import (
    apply_slippage_paise,
    compute_order_charges_paise,
    compute_sl_limit_paise,
    round_to_tick,
)
from algotrader.models import OptionContract, Side, Tick
from algotrader.scrip_master import SensexScripMaster


def test_parse_ist_time_sec_and_config_validation() -> None:
    assert parse_ist_time_sec("09:15:00") == 9 * 3600 + 15 * 60
    assert parse_ist_time_sec("15:10:30") == 15 * 3600 + 10 * 60 + 30

    cfg = StrategyConfig(
        otm_offset_mode="points",
        otm_offset_value=500.0,
        entry_start_ist="09:20:00",
        entry_end_ist="09:30:00",
        squareoff_ist="15:10:00",
        sl_pct=0.50,
    )
    assert cfg.entry_start_sec < cfg.entry_end_sec < cfg.squareoff_sec
    assert cfg.sl_bps == 5000

    with pytest.raises(ValueError, match="sl_pct"):
        StrategyConfig(sl_pct=1.2)
    with pytest.raises(ValueError, match="squareoff"):
        StrategyConfig(entry_end_ist="15:20:00", squareoff_ist="15:10:00")
    with pytest.raises(ValueError, match="max_ops"):
        RiskConfig(max_ops=10)
    with pytest.raises(ValueError, match="trail_step_ticks"):
        StrategyConfig(trail_step_ticks=0)


def test_tick_and_contract_immutability_with_slots() -> None:
    tick = Tick("1001", 12505, 12490, 12520, 1_000_000, 34_200)
    assert tick.ltp_paise == 12505
    assert not hasattr(tick, "__dict__")
    with pytest.raises(AttributeError):
        tick.ltp_paise = 100  # ty: ignore[invalid-assignment]


def test_round_to_tick_and_sl_limit_floor() -> None:
    assert round_to_tick(10003, 5, mode="nearest") == 10005
    assert round_to_tick(10002, 5, mode="nearest") == 10000
    assert round_to_tick(10004, 5, mode="down") == 10000
    assert round_to_tick(10001, 5, mode="up") == 10005
    assert round_to_tick(0, 5, mode="down") == 5

    limit_paise = compute_sl_limit_paise(5000, buffer_bps=500, min_ticks=2, tick_size_paise=5)
    assert limit_paise == 4750
    assert compute_sl_limit_paise(10, buffer_bps=5000, min_ticks=4, tick_size_paise=5) == 5


def test_charges_and_slippage_model() -> None:
    cfg = CostConfig()
    buy_charges = compute_order_charges_paise(Side.BUY, turnover_paise=1_000_000, config=cfg)
    sell_charges = compute_order_charges_paise(Side.SELL, turnover_paise=1_000_000, config=cfg)
    assert buy_charges > 2000
    assert sell_charges > buy_charges

    assert apply_slippage_paise(10000, Side.BUY, 50, 1, 5) == 10055
    assert apply_slippage_paise(10000, Side.SELL, 50, 1, 5) == 9945


def test_scrip_master_dynamic_lot_size_and_asymmetric_strikes() -> None:
    rows = list(sample_sensex_records())
    # Asymmetric CE-only strike closer to target must not break PE selection
    rows.append(
        {
            "token": "805",
            "symbol": "SENSEX26D1779600CE",
            "name": "SENSEX",
            "expiry": "17DEC2026",
            "strike": "7960000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": None,
        }
    )
    master = SensexScripMaster.from_records(rows)
    assert master.contract_count == 7

    dec_expiry = master.select_expiry(today=date(2026, 12, 15), min_dte=0, max_dte=7)
    ce, pe = master.select_strangle_contracts(dec_expiry, 8_002_000, "points", 500.0)
    assert isinstance(ce, OptionContract)
    assert ce.symbol == "SENSEX26D1780500CE" and ce.lot_size == 20
    assert pe.symbol == "SENSEX26D1779500PE" and pe.lot_size == 20

    jan_expiry = master.select_expiry(today=date(2027, 1, 25), min_dte=0, max_dte=7)
    ce_jan, pe_jan = master.select_strangle_contracts(jan_expiry, 8_000_000, "percent", 0.6)
    assert ce_jan.lot_size == 25 and pe_jan.lot_size == 25
