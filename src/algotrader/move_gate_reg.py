"""Pure-stdlib econometric feature builders for MoveGate continuous excursion regression."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

REG_FEATURE_NAMES: tuple[str, ...] = (
    "log_rv5m_1d",
    "log_rv5m_5d",
    "log_rv5m_22d",
    "log_pk_1d",
    "log_gk_5d",
    "log_or5_rng",
    "or5_body",
    "log_abs_gap",
    "log_or5_vs_rv5m22",
    "prev_close_edge",
    "rs_asym_1d",
    "log_ewma_10",
    "log_ewma_60",
    "is_expiry_day",
)


@dataclass(frozen=True, slots=True)
class RichDaySummary:
    """Daily OHLC + realized/range volatility estimators built strictly from completed 5m bars."""

    trade_date: date
    open: float
    high: float
    low: float
    close: float
    rv_5m_bps: float
    parkinson_bps: float
    gk_bps: float
    rs_asym: float
    ewma_10_bps: float
    ewma_60_bps: float


def compute_rich_day_summary(
    trade_d: date,
    day_bars: Sequence[tuple[float, float, float, float]],
    prev_ewma_10: float | None,
    prev_ewma_60: float | None,
) -> RichDaySummary:
    """Compute causal end-of-day RV5m, Parkinson, Garman-Klass, RS asymmetry, and EWMA."""
    o0 = day_bars[0][0]
    hi = max(b[1] for b in day_bars)
    lo = min(b[2] for b in day_bars)
    cl = day_bars[-1][3]
    rets = [math.log(day_bars[0][3] / max(o0, 1e-9))]
    for i in range(1, len(day_bars)):
        prev_c = max(day_bars[i - 1][3], 1e-9)
        cur_c = max(day_bars[i][3], 1e-9)
        rets.append(math.log(cur_c / prev_c))
    rv_var = sum(r * r for r in rets)
    rv_5m_bps = math.sqrt(max(rv_var, 0.0)) * 10_000.0
    rv_pos = sum(r * r for r in rets if r > 0.0)
    rv_neg = sum(r * r for r in rets if r < 0.0)
    rs_asym = (rv_pos - rv_neg) / max(rv_var, 1e-12)

    ln_hl = math.log(max(hi, 1e-9) / max(lo, 1e-9))
    ln_co = math.log(max(cl, 1e-9) / max(o0, 1e-9))
    pk_var = (ln_hl * ln_hl) / (4.0 * math.log(2.0))
    pk_bps = math.sqrt(max(pk_var, 0.0)) * 10_000.0
    gk_var = 0.5 * ln_hl * ln_hl - (2.0 * math.log(2.0) - 1.0) * ln_co * ln_co
    gk_bps = math.sqrt(max(gk_var, 0.0)) * 10_000.0

    a10 = 2.0 / 11.0
    a60 = 2.0 / 61.0
    ewma_10 = rv_5m_bps if prev_ewma_10 is None else (a10 * rv_5m_bps + (1.0 - a10) * prev_ewma_10)
    ewma_60 = rv_5m_bps if prev_ewma_60 is None else (a60 * rv_5m_bps + (1.0 - a60) * prev_ewma_60)
    return RichDaySummary(
        trade_date=trade_d,
        open=o0,
        high=hi,
        low=lo,
        close=cl,
        rv_5m_bps=rv_5m_bps,
        parkinson_bps=pk_bps,
        gk_bps=gk_bps,
        rs_asym=rs_asym,
        ewma_10_bps=ewma_10,
        ewma_60_bps=ewma_60,
    )


def build_f3_core_features(
    or5_open: float,
    or5_high: float,
    or5_low: float,
    or5_close: float,
    rich_hist: Sequence[RichDaySummary],
    is_expiry: bool,
) -> tuple[float, ...]:
    """Build 14-feature F3_core vector strictly from prior completed days and live OR5 bar."""
    p1 = rich_hist[-1]
    w5 = rich_hist[-5:]
    w22 = rich_hist[-22:]
    rv5m_1d = p1.rv_5m_bps
    rv5m_5d = sum(h.rv_5m_bps for h in w5) / len(w5)
    rv5m_22d = sum(h.rv_5m_bps for h in w22) / len(w22)
    gk_5d = sum(h.gk_bps for h in w5) / len(w5)
    abs_gap_bps = abs(or5_open - p1.close) / max(p1.close, 1e-9) * 10_000.0
    or5_rng = or5_high - or5_low
    or5_rng_bps = (or5_rng / max(or5_open, 1e-9)) * 10_000.0
    or5_body = abs(or5_close - or5_open) / max(or5_rng, 1e-6)
    prev_rng = max(p1.high - p1.low, 1e-6)
    prev_close_edge = abs(2.0 * ((p1.close - p1.low) / prev_rng) - 1.0)
    return (
        math.log1p(max(rv5m_1d, 0.0)),
        math.log1p(max(rv5m_5d, 0.0)),
        math.log1p(max(rv5m_22d, 0.0)),
        math.log1p(max(p1.parkinson_bps, 0.0)),
        math.log1p(max(gk_5d, 0.0)),
        math.log1p(max(or5_rng_bps, 0.0)),
        or5_body,
        math.log1p(max(abs_gap_bps, 0.0)),
        math.log1p(max(or5_rng_bps / max(rv5m_22d, 1e-6), 0.0)),
        prev_close_edge,
        p1.rs_asym,
        math.log1p(max(p1.ewma_10_bps, 0.0)),
        math.log1p(max(p1.ewma_60_bps, 0.0)),
        1.0 if is_expiry else 0.0,
    )
