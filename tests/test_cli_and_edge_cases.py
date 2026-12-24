from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_test_contracts

from algotrader import cli
from algotrader.config import CostConfig, StrategyConfig, parse_ist_time_sec
from algotrader.models import (
    EntryQuotes,
    IntentType,
    OptionType,
    OrderSlot,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    StranglePhase,
    Tick,
)
from algotrader.scrip_master import SensexScripMaster
from algotrader.strategy import StrangleEngine


def test_cli_backtest_from_csv_and_error_handling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scrip_path = tmp_path / "scrip.json"
    scrip_path.write_text(
        json.dumps(
            [
                {
                    "token": "802",
                    "symbol": "SENSEX26D1780500CE",
                    "name": "SENSEX",
                    "expiry": "17DEC2026",
                    "strike": "8050000.000000",
                    "lotsize": "20",
                    "instrumenttype": "OPTIDX",
                    "exch_seg": "BFO",
                    "tick_size": "0.05",
                },
                {
                    "token": "803",
                    "symbol": "SENSEX26D1779500PE",
                    "name": "SENSEX",
                    "expiry": "17DEC2026",
                    "strike": "7950000.000000",
                    "lotsize": "20",
                    "instrumenttype": "OPTIDX",
                    "exch_seg": "BFO",
                    "tick_size": "0.05",
                },
            ]
        ),
        encoding="utf-8",
    )
    csv_path = tmp_path / "ticks.csv"
    csv_path.write_text(
        "\n".join(
            [
                "trade_date,ist_time,spot_paise,ce_ltp_paise,pe_ltp_paise",
                "2026-12-15,09:21:00,8000000,10000,10000",
                "2026-12-15,11:00:00,8100000,32000,4500",
                "2026-12-15,15:10:00,8120000,35000,3000",
            ]
        ),
        encoding="utf-8",
    )

    rc = cli.main(
        [
            "backtest",
            "--csv",
            str(csv_path),
            "--scrip-master",
            str(scrip_path),
            "--tp-multiplier",
            "3.0",
        ]
    )
    assert rc == 0
    assert "trades=1" in capsys.readouterr().out

    sweep_rc = cli.main(
        [
            "sweep",
            "--csv",
            str(csv_path),
            "--scrip-master",
            str(scrip_path),
            "--offsets",
            "500",
            "--sl-pcts",
            "0.50",
            "--stagnation-secs",
            "0,1800",
        ]
    )
    assert sweep_rc == 0
    assert "offset=500" in capsys.readouterr().out

    master = SensexScripMaster.from_json_file(scrip_path)
    ce = master.get_by_token("802")
    assert ce is not None and ce.tick_size_paise == 5

    missing_rc = cli.main(
        ["backtest", "--csv", str(tmp_path / "missing.csv"), "--scrip-master", str(scrip_path)]
    )
    assert missing_rc == 1


def test_limit_entry_and_double_stop_whipsaw() -> None:
    ce, pe = make_test_contracts()
    cfg = StrategyConfig(entry_order_type="LIMIT", entry_limit_slippage_bps=100, sl_pct=0.50)
    engine = StrangleEngine(cfg, CostConfig())
    t0 = parse_ist_time_sec("09:22:00")
    quotes = EntryQuotes(
        ce,
        pe,
        Tick(ce.token, 10_000, 9_980, 10_020, 1_000, t0),
        Tick(pe.token, 10_000, 9_980, 10_020, 1_000, t0),
        8_000_000,
    )

    state, intents = engine.request_entry(engine.initial_state("2026-12-15"), quotes)
    assert all(
        i.order_type is OrderType.LIMIT and i.intent_type is IntentType.PLACE_ENTRY for i in intents
    )

    state = engine.attach_order_id(state, OptionType.CE, "E1", OrderSlot.ENTRY)
    state = engine.attach_order_id(state, OptionType.PE, "E2", OrderSlot.ENTRY)
    state, _ = engine.on_order_update(
        state, OrderUpdate("E1", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2_000)
    )
    state, _ = engine.on_order_update(
        state, OrderUpdate("E2", pe.token, OrderStatus.COMPLETE, 20, 10_000, 2_100)
    )
    state = engine.attach_order_id(state, OptionType.CE, "SL1", OrderSlot.SL)
    state = engine.attach_order_id(state, OptionType.PE, "SL2", OrderSlot.SL)

    state, _ = engine.on_order_update(
        state,
        OrderUpdate("SL1", ce.token, OrderStatus.COMPLETE, 20, 5_000, 3_000, OrderVariety.STOPLOSS),
    )
    assert state.phase is StranglePhase.CE_STOPPED_PE_ACTIVE
    state, _ = engine.on_order_update(
        state,
        OrderUpdate("SL2", pe.token, OrderStatus.COMPLETE, 20, 5_000, 4_000, OrderVariety.STOPLOSS),
    )
    assert state.phase is StranglePhase.CLOSED
    assert state.realized_pnl_paise == -200_000
