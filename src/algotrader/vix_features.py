"""Pure-stdlib India VIX & Nifty weekly-expiry feature helpers (no zero-imputation)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, timedelta

from algotrader.move_gate import (
    DEFAULT_BSE_TRADING_HOLIDAYS,
    Bar5m,
    DaySample,
    _is_regular_session_bar,
)

_NIFTY_TUE_START = date(2025, 9, 1)

# NSE weekday holidays affecting Nifty weekly expiry that were absent from BSE expiry-only 2024-25.
NSE_EXTRA_HOLIDAYS_2024_2025: frozenset[date] = frozenset(
    {
        date(2024, 8, 15),  # Thu Independence Day (shifts Nifty expiry -> Wed 2024-08-14)
        date(2025, 5, 1),  # Thu Maharashtra Day (shifts Nifty expiry -> Wed 2025-04-30)
        date(2025, 10, 21),  # Tue Diwali Laxmi Pujan (shifts/cancels regular Tue session)
    }
)
DEFAULT_NSE_TRADING_HOLIDAYS: frozenset[date] = (
    DEFAULT_BSE_TRADING_HOLIDAYS | NSE_EXTRA_HOLIDAYS_2024_2025
)


def is_nifty_weekly_expiry_day(
    trade_d: date,
    *,
    holidays: frozenset[date] = DEFAULT_NSE_TRADING_HOLIDAYS,
) -> bool:
    """Return True if trade_d is NSE Nifty 50 weekly expiry (Thu pre-Sep 2025, Tue Sep 2025+)."""
    if trade_d.weekday() >= 5 or trade_d in holidays:
        return False
    monday = trade_d - timedelta(days=trade_d.weekday())
    exp_wd = 1 if monday >= _NIFTY_TUE_START else 3
    scheduled = monday + timedelta(days=exp_wd)
    while scheduled.weekday() >= 5 or scheduled in holidays:
        scheduled -= timedelta(days=1)
    return trade_d == scheduled


def build_vix_or5_log_map(vix_bars: Sequence[Bar5m]) -> dict[date, float]:
    """Map each trading date to log(India VIX 09:15-09:20 OR5 close)."""
    out: dict[date, float] = {}
    for bar in vix_bars:
        if bar.ts_ist.date().weekday() >= 5 or not _is_regular_session_bar(bar):
            continue
        if (bar.ts_ist.hour, bar.ts_ist.minute) == (9, 15) and bar.close > 0.0:
            val = math.log(max(bar.close, 1.0))
            if math.isfinite(val):
                out[bar.ts_ist.date()] = val
    return out


def enrich_samples_with_vix_and_nifty_expiry(
    samples: Sequence[DaySample],
    vix_or5_log_by_date: Mapping[date, float],
    *,
    holidays: frozenset[date] = DEFAULT_NSE_TRADING_HOLIDAYS,
) -> list[DaySample]:
    """Keep only VIX-aligned days (no zero-imputation) and append log(VIX) + is_nifty_expiry."""
    enriched: list[DaySample] = []
    for s in samples:
        log_vix = vix_or5_log_by_date.get(s.trade_date)
        if log_vix is None:
            continue
        n_exp = 1.0 if is_nifty_weekly_expiry_day(s.trade_date, holidays=holidays) else 0.0
        reg_ext = (*s.reg_features, log_vix) if s.reg_features else ()
        enriched.append(
            replace(
                s,
                features=(*s.features, log_vix, n_exp),
                reg_features=reg_ext,
            )
        )
    return enriched
