from __future__ import annotations

from algotrader.models import OptionContract, OptionType
from algotrader.scrip_master import SensexScripMaster


def sample_sensex_records() -> list[dict[str, object]]:
    return [
        {
            "token": "999",
            "symbol": "NIFTY26DEC24000CE",
            "name": "NIFTY",
            "expiry": "17DEC2026",
            "strike": "2400000.000000",
            "lotsize": "75",
            "instrumenttype": "OPTIDX",
            "exch_seg": "NFO",
            "tick_size": "5.000000",
        },
        {
            "token": "801",
            "symbol": "SENSEX26D1780000CE",
            "name": "SENSEX",
            "expiry": "17DEC2026",
            "strike": "8000000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
        {
            "token": "802",
            "symbol": "SENSEX26D1780500CE",
            "name": "SENSEX",
            "expiry": "17DEC2026",
            "strike": "8050000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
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
            "tick_size": "5.000000",
        },
        {
            "token": "804",
            "symbol": "SENSEX26D1780000PE",
            "name": "SENSEX",
            "expiry": "17DEC2026",
            "strike": "8000000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
        {
            "token": "901",
            "symbol": "SENSEX27JAN80500CE",
            "name": "SENSEX",
            "expiry": "28JAN2027",
            "strike": "8050000.000000",
            "lotsize": "25",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
        {
            "token": "902",
            "symbol": "SENSEX27JAN79500PE",
            "name": "SENSEX",
            "expiry": "28JAN2027",
            "strike": "7950000.000000",
            "lotsize": "25",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
    ]


def make_test_master() -> SensexScripMaster:
    return SensexScripMaster.from_records(sample_sensex_records())


def make_test_contracts() -> tuple[OptionContract, OptionContract]:
    ce = OptionContract(
        symbol="SENSEX26D1780500CE",
        token="802",
        expiry="2026-12-17",
        strike_paise=8_050_000,
        option_type=OptionType.CE,
        lot_size=20,
        tick_size_paise=5,
    )
    pe = OptionContract(
        symbol="SENSEX26D1779500PE",
        token="803",
        expiry="2026-12-17",
        strike_paise=7_950_000,
        option_type=OptionType.PE,
        lot_size=20,
        tick_size_paise=5,
    )
    return ce, pe
