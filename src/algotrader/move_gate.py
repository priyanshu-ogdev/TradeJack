from __future__ import annotations

import csv
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from algotrader.move_gate_eval import compute_lognormal_quantiles
from algotrader.move_gate_reg import (
    RichDaySummary,
    build_f3_core_features,
    compute_rich_day_summary,
)

DEFAULT_MOVE_GATE_THRESHOLD_BPS = 70
# At 70bps (n=1198 OOS, 12-feat F0-wd+prev_signed_ret), 0.50 maximizes F0.5 & accuracy.
DEFAULT_MOVE_GATE_CUTOFF = 0.50
DEFAULT_MOVE_GATE_CUTOFFS: tuple[float, ...] = (
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
)

# Dropped is_monday/is_friday (flipped sign across Fri->Tue->Thu expiry shifts); added leverage.
FEATURE_NAMES: tuple[str, ...] = (
    "abs_open_gap_bps",
    "or5_range_bps",
    "or5_body_ratio",
    "prev_range_bps",
    "prev_abs_ret_bps",
    "prev_signed_ret_bps",
    "rv_5d_bps",
    "rv_20d_bps",
    "vol_compression",
    "or5_vs_rv20",
    "prev_close_edge",
    "is_expiry_day",
)
_IDX_OR5_RANGE = FEATURE_NAMES.index("or5_range_bps")
_IDX_RV_20D = FEATURE_NAMES.index("rv_20d_bps")
_IDX_IS_EXPIRY = FEATURE_NAMES.index("is_expiry_day")


@dataclass(frozen=True, slots=True)
class Bar5m:
    ts_ist: datetime
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True, slots=True)
class DaySample:
    """Strictly causal 09:20 IST feature row paired with post-09:20 excursion targets."""

    trade_date: date
    weekday: int
    entry_spot: float
    features: tuple[float, ...]
    max_excursion_bps: float
    range_bps: float
    net_close_abs_bps: float
    reg_features: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class ThresholdMetrics:
    """Confusion matrix and precision-focused metrics at one probability cutoff."""

    cutoff: float
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    specificity: float
    fpr: float
    f1: float
    f_half: float
    trade_rate: float


@dataclass(frozen=True, slots=True)
class DayAuditRow:
    """Strictly out-of-sample per-day prediction vs realized move outcome."""

    trade_date: date
    weekday: str
    entry_spot: float
    or5_range_bps: float
    rv_20d_bps: float
    p_move: float
    pred_excursion_bps: float
    actual_excursion_bps: float
    actual_net_close_bps: float
    decision: str
    outcome: str


@dataclass(frozen=True, slots=True)
class GateEvaluation:
    """Out-of-sample walk-forward summary for one minimum move threshold (bps)."""

    threshold_bps: int
    total_oos_days: int
    base_rate: float
    roc_auc: float
    brier_model: float
    brier_base: float
    brier_or5_rule: float
    brier_skill: float
    trade_rate_at_50: float
    precision_at_50: float
    hit_rate_skipped_at_50: float
    precision_top_quartile: float
    brier_rv20_rule: float = 0.0
    roc_auc_rv20_rule: float = 0.0


@dataclass(frozen=True, slots=True)
class VarianceRegressionEval:
    """Out-of-sample Ridge regression metrics predicting expected log-excursion."""

    total_oos_days: int
    mean_actual_bps: float
    mean_pred_bps: float
    mae_bps: float
    mae_rv20_baseline_bps: float
    corr: float
    mae_unsmeared_bps: float = 0.0
    rmse_bps: float = 0.0
    r2: float = 0.0


_IST = timezone(timedelta(hours=5, minutes=30))
logger = logging.getLogger(__name__)
_EXP_MIN = -20.0
_EXP_MAX = math.log(2000.0)  # ~7.60 (BSE 20% index circuit cap: 2000 bps)
_MIN_COMPLETE_DAY_BARS = 70
_SENSEX_FRI_START = date(2023, 5, 15)
_SENSEX_TUE_START = date(2025, 1, 1)
_SENSEX_THU_START = date(2025, 9, 1)

# Verified 2024-2025 BSE expiry-shifting holidays (partial historical set; not exhaustive).
BSE_TRADING_HOLIDAYS_2024_2025: frozenset[date] = frozenset(
    {
        # 2024 (shifted Fri expiry -> Thu)
        date(2024, 1, 26),  # Republic Day
        date(2024, 3, 8),  # Mahashivratri
        date(2024, 3, 29),  # Good Friday
        date(2024, 11, 1),  # Diwali Laxmi Pujan (Muhurat only; shifts Fri expiry -> Thu 2024-10-31)
        date(2024, 11, 15),  # Guru Nanak Jayanti
        # 2025 (shifted Thu expiry -> Wed)
        date(2025, 10, 2),  # Mahatma Gandhi Jayanti / Dussehra
        date(2025, 12, 25),  # Christmas
    }
)

# Official BSE India full-day weekday trading holidays (2026 & H1 2027).
# H2 2027 has no scheduled full-day weekday holidays (Fri 2027-10-29 is Muhurat trading).
BSE_TRADING_HOLIDAYS_2026_2027: frozenset[date] = frozenset(
    {
        # 2026
        date(2026, 1, 15),  # BMC / Maharashtra Municipal Elections (shifts Thu expiry -> Wed 01-14)
        date(2026, 1, 26),  # Republic Day
        date(2026, 3, 3),  # Holi
        date(2026, 3, 26),  # Shri Ram Navami (shifts Thu expiry -> Wed 2026-03-25)
        date(2026, 3, 31),  # Shri Mahavir Jayanti
        date(2026, 4, 3),  # Good Friday
        date(2026, 4, 14),  # Dr. B.R. Ambedkar Jayanti
        date(2026, 5, 1),  # Maharashtra Day
        date(2026, 5, 28),  # Bakri Id (shifts Thu expiry -> Wed 2026-05-27)
        date(2026, 6, 26),  # Muharram
        date(2026, 9, 14),  # Ganesh Chaturthi
        date(2026, 10, 2),  # Mahatma Gandhi Jayanti
        date(2026, 10, 20),  # Dussehra
        date(2026, 11, 10),  # Diwali Balipratipada
        date(2026, 11, 24),  # Guru Nanak Jayanti
        date(2026, 12, 25),  # Christmas
        # 2027
        date(2027, 1, 26),  # Republic Day
        date(2027, 3, 10),  # Ramzan Id (Id-Ul-Fitr)
        date(2027, 3, 22),  # Holi
        date(2027, 3, 26),  # Good Friday
        date(2027, 4, 14),  # Dr. B.R. Ambedkar Jayanti
        date(2027, 4, 15),  # Shri Ram Navami (shifts Thu expiry past Wed -> Tue 2027-04-13)
        date(2027, 4, 19),  # Shri Mahavir Jayanti
        date(2027, 5, 17),  # Bakri Id
        date(2027, 6, 16),  # Muharram
    }
)

DEFAULT_BSE_TRADING_HOLIDAYS: frozenset[date] = (
    BSE_TRADING_HOLIDAYS_2024_2025 | BSE_TRADING_HOLIDAYS_2026_2027
)


def _sensex_expiry_weekday(trade_d: date) -> int | None:
    if trade_d >= _SENSEX_THU_START:
        return 3  # Thursday (Sep 2025 onward)
    if trade_d >= _SENSEX_TUE_START:
        return 1  # Tuesday (Jan - Aug 2025)
    if trade_d >= _SENSEX_FRI_START:
        return 4  # Friday (May 2023 - Dec 2024)
    return None


def is_sensex_weekly_expiry_day(
    trade_d: date,
    *,
    holidays: frozenset[date] = DEFAULT_BSE_TRADING_HOLIDAYS,
) -> bool:
    """Return True if trade_d is the BSE Sensex weekly expiry (holiday-shifted backward)."""
    if trade_d.weekday() >= 5 or trade_d in holidays:
        return False
    monday = trade_d - timedelta(days=trade_d.weekday())
    # Evaluate using the week-start regime so transition weeks (e.g. 2024-12-30..2025-01-03)
    # do not drop every day of the week across Fri->Tue or Tue->Thu weekday shifts.
    exp_wd = _sensex_expiry_weekday(monday)
    if exp_wd is None:
        exp_wd = _sensex_expiry_weekday(trade_d)
    if exp_wd is None:
        return False
    scheduled = monday + timedelta(days=exp_wd)
    while scheduled.weekday() >= 5 or scheduled in holidays:
        scheduled -= timedelta(days=1)
    return trade_d == scheduled


def compute_strangle_breakeven_metrics(
    spot_paise: int,
    ce_price_paise: int,
    pe_price_paise: int,
    expected_excursion_bps: float,
    *,
    ce_strike_paise: int = 0,
    pe_strike_paise: int = 0,
    round_trip_charges_paise: int = 0,
    qty_per_leg: int = 0,
) -> tuple[float, float]:
    """Return (required_move_bps, breakeven_to_expected_ratio) for live ML-03 tracking.

    When OTM strikes are supplied, computes the true strangle breakeven move from spot
    (including optional round-trip charges per share); otherwise falls back to ATM
    straddle premium bps.
    """
    if spot_paise <= 0 or ce_price_paise < 0 or pe_price_paise < 0:
        return 0.0, 0.0
    if round_trip_charges_paise > 0 and qty_per_leg <= 0:
        raise ValueError("qty_per_leg must be > 0 when round_trip_charges_paise > 0")
    if (ce_strike_paise > 0) != (pe_strike_paise > 0):
        raise ValueError("ce_strike_paise and pe_strike_paise must be supplied together")
    chg_per_share = (
        round_trip_charges_paise / qty_per_leg
        if (round_trip_charges_paise > 0 and qty_per_leg > 0)
        else 0.0
    )
    total_prem = ce_price_paise + pe_price_paise + chg_per_share
    if ce_strike_paise > 0 and pe_strike_paise > 0:
        up_move = max(0.0, (ce_strike_paise - spot_paise) + total_prem)
        dn_move = min(float(spot_paise), max(0.0, (spot_paise - pe_strike_paise) + total_prem))
        req_bps = (max(up_move, dn_move) * 10_000.0) / spot_paise
    else:
        req_bps = (total_prem * 10_000.0) / spot_paise
    if not math.isfinite(expected_excursion_bps) or expected_excursion_bps <= 0.0:
        return req_bps, 0.0
    return req_bps, req_bps / expected_excursion_bps


def _clamped_exp(lin: float) -> float:
    if not math.isfinite(lin):
        raise ValueError(f"Non-finite linear predictor for exp: {lin}")
    return math.exp(min(max(lin, _EXP_MIN), _EXP_MAX))


_REQUIRED_5M_COLS = ("timestamp", "open", "high", "low", "close")
_SESSION_START_MIN = 9 * 60 + 15
_SESSION_END_MIN = 15 * 60 + 30


def _parse_5m_csv_row(
    rec: dict[str | None, str | list[str] | None],
    saw_aware: bool | None,
) -> tuple[Bar5m | None, bool | None]:
    ts_val = rec.get("timestamp")
    if not isinstance(ts_val, str):
        return None, saw_aware
    ts_raw = ts_val.strip()
    if not ts_raw or ("T" not in ts_raw and " " not in ts_raw):
        return None, saw_aware
    ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
    is_aware = ts.tzinfo is not None and ts.utcoffset() is not None
    if saw_aware is not None and saw_aware != is_aware:
        raise ValueError("Mixed timezone-aware and naive timestamps in 5m CSV")
    saw_aware = is_aware
    if is_aware:
        ts = ts.astimezone(_IST)
    raw_vals = (rec.get("open"), rec.get("high"), rec.get("low"), rec.get("close"))
    if any(v is None or str(v).strip() == "" for v in raw_vals):
        return None, saw_aware
    try:
        o, h, lo, c = (float(str(v)) for v in raw_vals)
    except ValueError:
        return None, saw_aware
    if (
        all(math.isfinite(v) for v in (o, h, lo, c))
        and lo > 0
        and lo <= min(o, c)
        and h >= max(o, c)
    ):
        return Bar5m(ts, o, h, lo, c), saw_aware
    return None, saw_aware


def load_5m_bars_csv(path: str | Path) -> list[Bar5m]:
    """Load deduplicated historical Sensex 5-minute OHLC bars from CSV (BOM/TZ/finite safe)."""
    by_ts: dict[datetime, Bar5m] = {}
    saw_aware: bool | None = None
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or ())
        if not set(_REQUIRED_5M_COLS).issubset(headers):
            raise ValueError(f"5m CSV {path} missing required columns: {sorted(headers)}")
        for rec in reader:
            bar, saw_aware = _parse_5m_csv_row(rec, saw_aware)
            if bar is not None:
                by_ts[bar.ts_ist] = bar
    return [by_ts[ts] for ts in sorted(by_ts.keys())]


def _is_regular_session_bar(bar: Bar5m) -> bool:
    bar_min = bar.ts_ist.hour * 60 + bar.ts_ist.minute
    return _SESSION_START_MIN <= bar_min < _SESSION_END_MIN


def _recent_day_history(
    prior_bars: Sequence[Bar5m],
    *,
    min_bars: int = _MIN_COMPLETE_DAY_BARS,
    limit: int = 20,
) -> list[tuple[float, float, float, float, float]]:
    by_day: dict[date, list[Bar5m]] = {}
    for b in prior_bars:
        if b.ts_ist.date().weekday() >= 5 or not _is_regular_session_bar(b):
            continue
        by_day.setdefault(b.ts_ist.date(), []).append(b)
    summaries: list[tuple[float, float, float, float, float]] = []
    for d in sorted(by_day.keys()):
        day_bars = sorted(by_day[d], key=lambda b: b.ts_ist)
        if len(day_bars) < min_bars:
            continue
        summaries.append(_day_summary(day_bars))
    return summaries[-limit:]


def _day_summary(bars: list[Bar5m]) -> tuple[float, float, float, float, float]:
    d_open = bars[0].open
    d_high = max(b.high for b in bars)
    d_low = min(b.low for b in bars)
    d_close = bars[-1].close
    d_range_bps = ((d_high - d_low) / d_close) * 10_000.0
    return d_open, d_high, d_low, d_close, d_range_bps


def _recent_rich_history(
    prior_bars: Sequence[Bar5m],
    *,
    min_bars: int = _MIN_COMPLETE_DAY_BARS,
    limit: int = 22,
) -> list[RichDaySummary]:
    by_day: dict[date, list[Bar5m]] = {}
    for b in prior_bars:
        if b.ts_ist.date().weekday() >= 5 or not _is_regular_session_bar(b):
            continue
        by_day.setdefault(b.ts_ist.date(), []).append(b)
    summaries: list[RichDaySummary] = []
    prev_e10: float | None = None
    prev_e60: float | None = None
    for d in sorted(by_day.keys()):
        day_bars = sorted(by_day[d], key=lambda b: b.ts_ist)
        if len(day_bars) < min_bars:
            continue
        rich = compute_rich_day_summary(
            d,
            [(b.open, b.high, b.low, b.close) for b in day_bars],
            prev_e10,
            prev_e60,
        )
        prev_e10, prev_e60 = rich.ewma_10_bps, rich.ewma_60_bps
        summaries.append(rich)
    return summaries[-limit:]


def _build_features(
    trade_d: date,
    or5: Bar5m,
    history: list[tuple[float, float, float, float, float]],
    *,
    holidays: frozenset[date] = DEFAULT_BSE_TRADING_HOLIDAYS,
) -> tuple[float, ...]:
    _, prev_h, prev_l, prev_c, prev_rng_bps = history[-1]
    prev2_c = history[-2][3]
    rv_5d = sum(h[4] for h in history[-5:]) / 5.0
    rv_20d = sum(h[4] for h in history[-20:]) / 20.0
    abs_gap_bps = abs(or5.open - prev_c) / prev_c * 10_000.0
    or5_rng = or5.high - or5.low
    or5_rng_bps = (or5_rng / or5.open) * 10_000.0
    or5_body = abs(or5.close - or5.open) / max(or5_rng, 1e-6)
    prev_signed_ret_bps = (prev_c - prev2_c) / prev2_c * 10_000.0
    prev_abs_ret_bps = abs(prev_signed_ret_bps)
    prev_rng = max(prev_h - prev_l, 1e-6)
    prev_close_edge = abs(2.0 * ((prev_c - prev_l) / prev_rng) - 1.0)
    return (
        abs_gap_bps,
        or5_rng_bps,
        or5_body,
        prev_rng_bps,
        prev_abs_ret_bps,
        prev_signed_ret_bps,
        rv_5d,
        rv_20d,
        rv_5d / max(rv_20d, 1e-6),
        or5_rng_bps / max(rv_20d, 1e-6),
        prev_close_edge,
        1.0 if is_sensex_weekly_expiry_day(trade_d, holidays=holidays) else 0.0,
    )


def build_daily_samples(
    bars: Sequence[Bar5m],
    *,
    skip_weekdays: tuple[int, ...] = (),
    expiry_exit_hhmm: tuple[int, int] = (12, 0),
    regular_exit_hhmm: tuple[int, int] = (15, 10),
    min_history_bars: int = _MIN_COMPLETE_DAY_BARS,
    holidays: frozenset[date] = DEFAULT_BSE_TRADING_HOLIDAYS,
) -> list[DaySample]:
    """Build strictly causal 09:20 IST samples (excludes weekend/short special sessions).

    Skipped weekdays remain inside the prior-day history window so subsequent features
    accurately reflect prior gap, range, and realized volatility.
    """
    by_day: dict[date, list[Bar5m]] = {}
    for bar in bars:
        if bar.ts_ist.date().weekday() >= 5 or not _is_regular_session_bar(bar):
            continue
        by_day.setdefault(bar.ts_ist.date(), []).append(bar)

    history: list[tuple[float, float, float, float, float]] = []
    rich_history: list[RichDaySummary] = []
    prev_e10: float | None = None
    prev_e60: float | None = None
    samples: list[DaySample] = []
    for trade_d in sorted(by_day.keys()):
        day_bars = sorted(by_day[trade_d], key=lambda b: b.ts_ist)
        if len(day_bars) < min_history_bars:
            continue
        or5 = next((b for b in day_bars if (b.ts_ist.hour, b.ts_ist.minute) == (9, 15)), None)
        if or5 is not None and len(history) >= 20 and trade_d.weekday() not in skip_weekdays:
            is_exp = is_sensex_weekly_expiry_day(trade_d, holidays=holidays)
            exit_h, exit_m = expiry_exit_hhmm if is_exp else regular_exit_hhmm
            end_min = exit_h * 60 + exit_m
            # 5m bar starting at HH:MM ends 5 minutes later, so include start < end_min.
            fwd = [
                b
                for b in day_bars
                if 9 * 60 + 20 <= (b.ts_ist.hour * 60 + b.ts_ist.minute) < end_min
            ]
            last_min = fwd[-1].ts_ist.hour * 60 + fwd[-1].ts_ist.minute if fwd else -1
            if (
                fwd
                and (fwd[0].ts_ist.hour, fwd[0].ts_ist.minute) == (9, 20)
                and last_min >= (end_min - 10)
            ):
                entry = fwd[0].open
                hi = max(b.high for b in fwd)
                lo = min(b.low for b in fwd)
                ex_close = fwd[-1].close
                max_exc = max(hi - entry, entry - lo) / entry * 10_000.0
                rng_bps = ((hi - lo) / entry) * 10_000.0
                net_abs = abs(ex_close - entry) / entry * 10_000.0
                reg_feats = build_f3_core_features(
                    or5.open, or5.high, or5.low, or5.close, rich_history, is_exp
                )
                samples.append(
                    DaySample(
                        trade_date=trade_d,
                        weekday=trade_d.weekday(),
                        entry_spot=entry,
                        features=_build_features(trade_d, or5, history, holidays=holidays),
                        max_excursion_bps=max_exc,
                        range_bps=rng_bps,
                        net_close_abs_bps=net_abs,
                        reg_features=reg_feats,
                    )
                )
        history.append(_day_summary(day_bars))
        rich = compute_rich_day_summary(
            trade_d,
            [(b.open, b.high, b.low, b.close) for b in day_bars],
            prev_e10,
            prev_e60,
        )
        prev_e10, prev_e60 = rich.ewma_10_bps, rich.ewma_60_bps
        rich_history.append(rich)
    return samples


def _sigmoid(z: float) -> float:
    if not math.isfinite(z):
        raise ValueError(f"Non-finite logit in _sigmoid: {z}")
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _solve_linear(mat: list[list[float]], rhs: list[float]) -> list[float]:
    n = len(rhs)
    mat_norm = max((abs(v) for row in mat for v in row), default=1.0)
    tol = max(1e-12, 1e-12 * mat_norm)
    aug = [[*mat[i], rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if not math.isfinite(diag) or abs(diag) <= tol:
            raise ValueError(f"Singular or non-finite linear system at col {col}: diag={diag}")
        inv = 1.0 / diag
        for j in range(col, n + 1):
            aug[col][j] *= inv
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _fit_scaler(rows: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    d = len(rows[0])
    n = len(rows)
    means = [sum(r[j] for r in rows) / n for j in range(d)]
    stds: list[float] = []
    for j in range(d):
        var = sum((r[j] - means[j]) ** 2 for r in rows) / n
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    return means, stds


def _transform(
    rows: Sequence[Sequence[float]], means: Sequence[float], stds: Sequence[float]
) -> list[list[float]]:
    return [[(r[j] - means[j]) / stds[j] for j in range(len(means))] for r in rows]


def _logistic_nll(
    x_rows: Sequence[Sequence[float]],
    y_vals: Sequence[int],
    bias: float,
    weights: Sequence[float],
    l2_reg: float,
) -> float:
    d = len(weights)
    loss = 0.0
    for xi, yi in zip(x_rows, y_vals, strict=True):
        z = bias + sum(weights[j] * xi[j] for j in range(d))
        # Overflow-safe log(1 + exp(z)) - y*z
        log_term = z + math.log1p(math.exp(-z)) if z >= 0.0 else math.log1p(math.exp(z))
        loss += log_term - yi * z
    return loss + 0.5 * l2_reg * sum(w * w for w in weights)


def _backtrack_logistic_step(
    x_rows: Sequence[Sequence[float]],
    y_vals: Sequence[int],
    bias: float,
    weights: list[float],
    grad: Sequence[float],
    step: Sequence[float],
    l2_reg: float,
) -> tuple[float, list[float], float]:
    d = len(weights)
    dir_deriv = -sum(g * s for g, s in zip(grad, step, strict=True))
    cur_loss = _logistic_nll(x_rows, y_vals, bias, weights, l2_reg)
    armijo_tol = 1e-12 * max(1.0, abs(cur_loss))
    alpha = 1.0
    while alpha >= 1e-4:
        cand_b = bias - alpha * step[0]
        cand_w = [weights[j] - alpha * step[j + 1] for j in range(d)]
        cand_loss = _logistic_nll(x_rows, y_vals, cand_b, cand_w, l2_reg)
        if cand_loss <= cur_loss + 1e-4 * alpha * dir_deriv + armijo_tol:
            return cand_b, cand_w, alpha
        alpha *= 0.5
    return bias, weights, 0.0


def _logistic_grad_hess(
    x_rows: Sequence[Sequence[float]],
    y_vals: Sequence[int],
    bias: float,
    weights: Sequence[float],
    l2_reg: float,
) -> tuple[list[float], list[list[float]]]:
    d = len(weights)
    grad = [0.0] * (d + 1)
    hess = [[0.0] * (d + 1) for _ in range(d + 1)]
    for xi, yi in zip(x_rows, y_vals, strict=True):
        z = bias + sum(weights[j] * xi[j] for j in range(d))
        pi = _sigmoid(z)
        err = pi - yi
        wi = max(pi * (1.0 - pi), 1e-6)
        grad[0] += err
        hess[0][0] += wi
        for j in range(d):
            xj = xi[j]
            grad[j + 1] += err * xj
            hess[0][j + 1] += wi * xj
            hess[j + 1][0] += wi * xj
            for k in range(j, d):
                v = wi * xj * xi[k]
                hess[j + 1][k + 1] += v
                if k != j:
                    hess[k + 1][j + 1] += v
    for j in range(d):
        grad[j + 1] += l2_reg * weights[j]
        hess[j + 1][j + 1] += l2_reg
    hess[0][0] += 1e-6
    return grad, hess


def fit_logistic_l2(
    x_rows: Sequence[Sequence[float]],
    y_vals: Sequence[int],
    *,
    l2_reg: float = 10.0,
    max_iter: int = 25,
) -> tuple[float, list[float]]:
    """Fit L2-regularized Logistic Regression via Armijo-damped Newton-Raphson."""
    if not x_rows or len(x_rows) != len(y_vals) or not math.isfinite(l2_reg) or l2_reg < 0.0:
        raise ValueError("Invalid training arrays or l2_reg for fit_logistic_l2")
    d = len(x_rows[0])
    n = len(x_rows)
    p_bar = min(max(sum(y_vals) / n, 1e-4), 1.0 - 1e-4)
    bias = math.log(p_bar / (1.0 - p_bar))
    weights = [0.0] * d
    converged = False
    line_search_stopped = False

    for _ in range(max_iter):
        grad, hess = _logistic_grad_hess(x_rows, y_vals, bias, weights, l2_reg)
        step = _solve_linear(hess, grad)
        dir_deriv = -sum(g * s for g, s in zip(grad, step, strict=True))
        if max(abs(g) for g in grad) < 1e-4 or 0.5 * (-dir_deriv) < 1e-10:
            converged = True
            break
        bias, weights, alpha = _backtrack_logistic_step(
            x_rows, y_vals, bias, weights, grad, step, l2_reg
        )
        if alpha == 0.0:
            line_search_stopped = True
            break
        if max(abs(alpha * s) for s in step) < 1e-6 and max(abs(g) for g in grad) < 1e-4:
            converged = True
            break
    if not converged:
        if line_search_stopped:
            logger.warning("fit_logistic_l2 line search reached float64 floor before convergence")
        else:
            logger.warning("fit_logistic_l2 did not fully converge (max_iter=%d)", max_iter)
    return bias, weights


def fit_ridge(
    x_rows: Sequence[Sequence[float]],
    y_vals: Sequence[float],
    *,
    l2_reg: float = 20.0,
) -> tuple[float, list[float]]:
    """Fit L2-regularized linear regression (centered X, unpenalized intercept)."""
    if (
        not x_rows
        or len(x_rows) != len(y_vals)
        or not math.isfinite(l2_reg)
        or l2_reg < 0.0
        or any(not math.isfinite(y) for y in y_vals)
    ):
        raise ValueError("Invalid training arrays or l2_reg for fit_ridge")
    d = len(x_rows[0])
    n = len(x_rows)
    if d == 0 or any(len(r) != d or any(not math.isfinite(v) for v in r) for r in x_rows):
        raise ValueError("fit_ridge requires non-empty equal-width finite feature rows")
    y_mean = sum(y_vals) / n
    x_means = [sum(row[j] for row in x_rows) / n for j in range(d)]
    mat = [[0.0] * d for _ in range(d)]
    rhs = [0.0] * d
    for i in range(n):
        xi = [x_rows[i][j] - x_means[j] for j in range(d)]
        yi = y_vals[i] - y_mean
        for j in range(d):
            rhs[j] += xi[j] * yi
            for k in range(d):
                mat[j][k] += xi[j] * xi[k]
    for j in range(d):
        mat[j][j] += l2_reg
    weights = _solve_linear(mat, rhs)
    bias = y_mean - sum(weights[j] * x_means[j] for j in range(d))
    return bias, weights


def compute_roc_auc(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Exact rank-based ROC-AUC handling tied scores."""
    if len(y_true) != len(y_prob):
        raise ValueError(f"Mismatched lengths: y_true={len(y_true)}, y_prob={len(y_prob)}")
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return 0.5
    order = sorted(range(len(y_true)), key=lambda i: y_prob[i])
    rank_sum = 0.0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and y_prob[order[j + 1]] == y_prob[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for idx in range(i, j + 1):
            if y_true[order[idx]] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - pos * (pos + 1) * 0.5) / (pos * neg)


def compute_threshold_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    cutoff: float,
) -> ThresholdMetrics:
    """Compute confusion matrix, Accuracy, Precision, Recall, F1, F0.5, and FPR."""
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_prob, strict=True):
        pred = yp >= cutoff
        if pred and yt == 1:
            tp += 1
        elif pred and yt == 0:
            fp += 1
        elif not pred and yt == 0:
            tn += 1
        else:
            fn += 1
    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) else 0.0
    beta_sq = 0.25  # F0.5 weights Precision 4x more heavily than Recall (FP costs real cash)
    f_half = ((1.0 + beta_sq) * prec * rec) / (beta_sq * prec + rec) if (prec + rec) else 0.0
    return ThresholdMetrics(
        cutoff=cutoff,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=acc,
        precision=prec,
        recall=rec,
        specificity=spec,
        fpr=fpr,
        f1=f1,
        f_half=f_half,
        trade_rate=(tp + fp) / total if total else 0.0,
    )


def collect_walk_forward_predictions(
    samples: Sequence[DaySample],
    threshold_bps: int,
    *,
    min_train_days: int = 250,
    test_step_days: int = 60,
    purge_days: int = 5,
    l2_reg: float = 10.0,
) -> tuple[list[DaySample], list[int], list[float], list[float], list[float]]:
    """Return strictly out-of-sample (samples, y_true, p_model, p_base, p_or5)."""
    if isinstance(threshold_bps, bool) or threshold_bps <= 0:
        raise ValueError(f"threshold_bps must be a positive int, got {threshold_bps!r}")
    if min_train_days < 1 or test_step_days < 1 or purge_days < 0:
        raise ValueError("min_train_days>=1, test_step_days>=1, purge_days>=0 required")
    s_oos: list[DaySample] = []
    y_oos: list[int] = []
    p_oos: list[float] = []
    p_base_oos: list[float] = []
    p_or5_oos: list[float] = []

    cursor = min_train_days + purge_days
    while cursor < len(samples):
        train_end = cursor - purge_days
        test_end = min(cursor + test_step_days, len(samples))
        train = samples[:train_end]
        test = samples[cursor:test_end]
        y_tr = [1 if s.max_excursion_bps >= threshold_bps else 0 for s in train]
        y_te = [1 if s.max_excursion_bps >= threshold_bps else 0 for s in test]
        base_p = sum(y_tr) / len(y_tr)

        x_tr_raw = [s.features for s in train]
        x_te_raw = [s.features for s in test]
        means, stds = _fit_scaler(x_tr_raw)
        b_full, w_full = fit_logistic_l2(_transform(x_tr_raw, means, stds), y_tr, l2_reg=l2_reg)

        or5_tr = [[r[1]] for r in x_tr_raw]
        or5_te = [[r[1]] for r in x_te_raw]
        m1, s1 = _fit_scaler(or5_tr)
        b_or5, w_or5 = fit_logistic_l2(_transform(or5_tr, m1, s1), y_tr, l2_reg=l2_reg)

        for st, yt, xt, ot in zip(
            test,
            y_te,
            _transform(x_te_raw, means, stds),
            _transform(or5_te, m1, s1),
            strict=True,
        ):
            s_oos.append(st)
            y_oos.append(yt)
            p_oos.append(_sigmoid(b_full + sum(w_full[j] * xt[j] for j in range(len(w_full)))))
            p_base_oos.append(base_p)
            p_or5_oos.append(_sigmoid(b_or5 + w_or5[0] * ot[0]))
        cursor = test_end

    if not y_oos:
        raise ValueError(f"Not enough samples ({len(samples)}) for walk-forward evaluation")
    return s_oos, y_oos, p_oos, p_base_oos, p_or5_oos


def _pick_best_fhalf_cutoff(
    prior_y: Sequence[int],
    prior_p: Sequence[float],
    cutoffs: Sequence[float],
) -> float:
    best_cut = cutoffs[0]
    best_key: tuple[int, float, float] | None = None
    for cand in cutoffs:
        cm = compute_threshold_metrics(prior_y, prior_p, cand)
        has_trades = 1 if (cm.tp + cm.fp) > 0 else 0
        # Prefer active cutoffs; only tie-break higher cutoff when f_half > 0 or all inactive.
        key = (has_trades, cm.f_half, cand if has_trades else -cand)
        if best_key is None or key > best_key:
            best_key = key
            best_cut = cand
    return best_cut


def _validate_nested_cutoff_args(
    cutoffs: Sequence[float],
    default_cutoff: float,
    min_prior_oos: int,
) -> None:
    if not cutoffs or any((not math.isfinite(c) or not (0.0 < c < 1.0)) for c in cutoffs):
        raise ValueError("cutoffs must be non-empty finite values in (0, 1)")
    if not math.isfinite(default_cutoff) or not (0.0 < default_cutoff < 1.0):
        raise ValueError(f"default_cutoff must be finite in (0, 1), got {default_cutoff}")
    if min_prior_oos < 1:
        raise ValueError(f"min_prior_oos must be >= 1, got {min_prior_oos}")


def evaluate_nested_oos_cutoff(
    samples: Sequence[DaySample],
    threshold_bps: int,
    cutoffs: Sequence[float] = DEFAULT_MOVE_GATE_CUTOFFS,
    *,
    default_cutoff: float = DEFAULT_MOVE_GATE_CUTOFF,
    min_prior_oos: int = 60,
    min_train_days: int = 250,
    test_step_days: int = 60,
    purge_days: int = 5,
    l2_reg: float = 10.0,
) -> tuple[float, ThresholdMetrics]:
    """Select probability cutoff strictly from prior OOS folds (zero test-fold peeking)."""
    _validate_nested_cutoff_args(cutoffs, default_cutoff, min_prior_oos)
    s_oos, y_oos, p_oos, _, _ = collect_walk_forward_predictions(
        samples,
        threshold_bps,
        min_train_days=min_train_days,
        test_step_days=test_step_days,
        purge_days=purge_days,
        l2_reg=l2_reg,
    )
    prior_y: list[int] = []
    prior_p: list[float] = []
    preds: list[int] = []
    chosen_cut = default_cutoff
    idx = 0
    n = len(s_oos)
    while idx < n:
        end = min(idx + test_step_days, n)
        if prior_y and len(prior_y) >= min_prior_oos:
            chosen_cut = _pick_best_fhalf_cutoff(prior_y, prior_p, cutoffs)
        preds.extend(1 if prob >= chosen_cut else 0 for prob in p_oos[idx:end])
        prior_y.extend(y_oos[idx:end])
        prior_p.extend(p_oos[idx:end])
        idx = end
    return chosen_cut, replace(
        compute_threshold_metrics(y_oos, [float(v) for v in preds], 0.5),
        cutoff=chosen_cut,
    )


def _collect_rv20_oos_probs(
    samples: Sequence[DaySample],
    threshold_bps: int,
    *,
    min_train_days: int,
    test_step_days: int,
    purge_days: int,
    l2_reg: float,
) -> list[float]:
    p_rv20_oos: list[float] = []
    cursor = min_train_days + purge_days
    while cursor < len(samples):
        train_end = cursor - purge_days
        test_end = min(cursor + test_step_days, len(samples))
        train = samples[:train_end]
        test = samples[cursor:test_end]
        y_tr = [1 if s.max_excursion_bps >= threshold_bps else 0 for s in train]
        rv_tr = [[s.features[_IDX_RV_20D]] for s in train]
        rv_te = [[s.features[_IDX_RV_20D]] for s in test]
        means, stds = _fit_scaler(rv_tr)
        b_rv, w_rv = fit_logistic_l2(_transform(rv_tr, means, stds), y_tr, l2_reg=l2_reg)
        for rt in _transform(rv_te, means, stds):
            p_rv20_oos.append(_sigmoid(b_rv + w_rv[0] * rt[0]))
        cursor = test_end
    return p_rv20_oos


def evaluate_walk_forward_threshold(
    samples: Sequence[DaySample],
    threshold_bps: int,
    *,
    min_train_days: int = 250,
    test_step_days: int = 60,
    purge_days: int = 5,
    l2_reg: float = 10.0,
) -> GateEvaluation:
    """Purged expanding walk-forward evaluation for one binary move threshold."""
    _, y_oos, p_oos, p_base_oos, p_or5_oos = collect_walk_forward_predictions(
        samples,
        threshold_bps,
        min_train_days=min_train_days,
        test_step_days=test_step_days,
        purge_days=purge_days,
        l2_reg=l2_reg,
    )
    p_rv20_oos = _collect_rv20_oos_probs(
        samples,
        threshold_bps,
        min_train_days=min_train_days,
        test_step_days=test_step_days,
        purge_days=purge_days,
        l2_reg=l2_reg,
    )

    n = len(y_oos)
    brier_m = sum((p - y) ** 2 for p, y in zip(p_oos, y_oos, strict=True)) / n
    brier_b = sum((p - y) ** 2 for p, y in zip(p_base_oos, y_oos, strict=True)) / n
    brier_o = sum((p - y) ** 2 for p, y in zip(p_or5_oos, y_oos, strict=True)) / n
    brier_rv = sum((p - y) ** 2 for p, y in zip(p_rv20_oos, y_oos, strict=True)) / n
    picked = [y for p, y in zip(p_oos, y_oos, strict=True) if p >= 0.5]
    skipped = [y for p, y in zip(p_oos, y_oos, strict=True) if p < 0.5]
    top_k = max(1, n // 4)
    top_idx = sorted(range(n), key=lambda i: p_oos[i], reverse=True)[:top_k]

    return GateEvaluation(
        threshold_bps=threshold_bps,
        total_oos_days=n,
        base_rate=sum(y_oos) / n,
        roc_auc=compute_roc_auc(y_oos, p_oos),
        brier_model=brier_m,
        brier_base=brier_b,
        brier_or5_rule=brier_o,
        brier_skill=(1.0 - brier_m / brier_b) if brier_b > 0 else 0.0,
        trade_rate_at_50=len(picked) / n,
        precision_at_50=(sum(picked) / len(picked)) if picked else 0.0,
        hit_rate_skipped_at_50=(sum(skipped) / len(skipped)) if skipped else 0.0,
        precision_top_quartile=sum(y_oos[i] for i in top_idx) / top_k,
        brier_rv20_rule=brier_rv,
        roc_auc_rv20_rule=compute_roc_auc(y_oos, p_rv20_oos),
    )


_WEEKDAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _classify_day_outcome(
    trade: bool,
    actual_bps: float,
    net_close_bps: float,
    threshold_bps: int,
) -> str:
    hit = actual_bps >= threshold_bps
    if trade and hit:
        return "TP_WHIPSAW" if net_close_bps < threshold_bps * 0.5 else "TP_TREND"
    if trade and not hit:
        return "FP"
    if not trade and hit:
        return "FN"
    return "TN"


def audit_recent_window(
    samples: Sequence[DaySample],
    *,
    threshold_bps: int = DEFAULT_MOVE_GATE_THRESHOLD_BPS,
    cutoff: float = DEFAULT_MOVE_GATE_CUTOFF,
    window_start: date,
    purge_days: int = 5,
    l2_reg: float = 10.0,
    ridge_l2: float = 20.0,
) -> tuple[list[DayAuditRow], ThresholdMetrics]:
    """Train strictly before window_start - purge_days and score every day >= window_start."""
    if isinstance(threshold_bps, bool) or threshold_bps <= 0 or purge_days < 0:
        raise ValueError("threshold_bps must be positive and purge_days >= 0")
    if not math.isfinite(cutoff) or not (0.0 < cutoff < 1.0):
        raise ValueError(f"cutoff must be in (0, 1), got {cutoff}")
    split_idx = next((i for i, s in enumerate(samples) if s.trade_date >= window_start), None)
    if split_idx is None or split_idx <= purge_days + 50:
        raise ValueError(f"Insufficient pre-window history before {window_start}")

    train = samples[: split_idx - purge_days]
    test = samples[split_idx:]
    x_tr_raw = [s.features for s in train]
    x_te_raw = [s.features for s in test]
    y_tr = [1 if s.max_excursion_bps >= threshold_bps else 0 for s in train]
    y_tr_log = [math.log(max(s.max_excursion_bps, 1.0)) for s in train]

    means, stds = _fit_scaler(x_tr_raw)
    x_tr = _transform(x_tr_raw, means, stds)
    x_te = _transform(x_te_raw, means, stds)
    b_log, w_log = fit_logistic_l2(x_tr, y_tr, l2_reg=l2_reg)
    b_reg, w_reg = fit_ridge(x_tr, y_tr_log, l2_reg=ridge_l2)
    smear = compute_duan_smearing(x_tr, y_tr_log, b_reg, w_reg)

    rows: list[DayAuditRow] = []
    y_true: list[int] = []
    y_prob: list[float] = []
    for st, xt in zip(test, x_te, strict=True):
        prob = _sigmoid(b_log + sum(w_log[j] * xt[j] for j in range(len(w_log))))
        pred_bps = smear * _clamped_exp(b_reg + sum(w_reg[j] * xt[j] for j in range(len(w_reg))))
        trade = prob >= cutoff
        y_true.append(1 if st.max_excursion_bps >= threshold_bps else 0)
        y_prob.append(prob)
        rows.append(
            DayAuditRow(
                trade_date=st.trade_date,
                weekday=_WEEKDAY_NAMES[st.weekday],
                entry_spot=st.entry_spot,
                or5_range_bps=st.features[_IDX_OR5_RANGE],
                rv_20d_bps=st.features[_IDX_RV_20D],
                p_move=prob,
                pred_excursion_bps=pred_bps,
                actual_excursion_bps=st.max_excursion_bps,
                actual_net_close_bps=st.net_close_abs_bps,
                decision="TRADE" if trade else "SKIP",
                outcome=_classify_day_outcome(
                    trade, st.max_excursion_bps, st.net_close_abs_bps, threshold_bps
                ),
            )
        )
    return rows, compute_threshold_metrics(y_true, y_prob, cutoff)


def _compute_log_resid_std(
    x_tr: Sequence[Sequence[float]],
    y_tr_log: Sequence[float],
    bias_r: float,
    weights_r: Sequence[float],
) -> float:
    n = len(x_tr)
    if n <= 1:
        return 0.45
    ss = 0.0
    for xi, yi in zip(x_tr, y_tr_log, strict=True):
        pred = bias_r + sum(weights_r[j] * xi[j] for j in range(len(weights_r)))
        diff = yi - pred
        ss += diff * diff
    return math.sqrt(ss / max(1, n - len(weights_r) - 1))


def collect_walk_forward_variance_series(
    samples: Sequence[DaySample],
    *,
    min_train_days: int = 250,
    test_step_days: int = 60,
    purge_days: int = 5,
    l2_reg: float = 20.0,
) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
    """Return OOS (actuals, preds_smear, preds_unsm, rv20_preds, mu_logs, sigma_logs)."""
    if min_train_days < 1 or test_step_days < 1 or purge_days < 0:
        raise ValueError("min_train_days>=1, test_step_days>=1, purge_days>=0 required")
    actuals: list[float] = []
    preds: list[float] = []
    preds_unsmeared: list[float] = []
    rv20_preds: list[float] = []
    mu_logs: list[float] = []
    sigma_logs: list[float] = []
    use_reg = all(bool(s.reg_features) for s in samples)

    cursor = min_train_days + purge_days
    while cursor < len(samples):
        train_end = cursor - purge_days
        test_end = min(cursor + test_step_days, len(samples))
        train = samples[:train_end]
        test = samples[cursor:test_end]
        x_tr_raw = [s.reg_features if use_reg else s.features for s in train]
        x_te_raw = [s.reg_features if use_reg else s.features for s in test]
        y_tr = [math.log(max(s.max_excursion_bps, 1.0)) for s in train]
        means, stds = _fit_scaler(x_tr_raw)
        x_tr_scaled = _transform(x_tr_raw, means, stds)
        bias, weights = fit_ridge(x_tr_scaled, y_tr, l2_reg=l2_reg)
        smear = compute_duan_smearing(x_tr_scaled, y_tr, bias, weights)
        sigma = _compute_log_resid_std(x_tr_scaled, y_tr, bias, weights)

        rv_ratio = sum(s.max_excursion_bps for s in train) / max(
            sum(s.features[_IDX_RV_20D] for s in train), 1e-6
        )
        for st, xt in zip(test, _transform(x_te_raw, means, stds), strict=True):
            mu = bias + sum(weights[j] * xt[j] for j in range(len(weights)))
            raw_pred = _clamped_exp(mu)
            actuals.append(st.max_excursion_bps)
            preds_unsmeared.append(raw_pred)
            preds.append(smear * raw_pred)
            rv20_preds.append(st.features[_IDX_RV_20D] * rv_ratio)
            mu_logs.append(mu)
            sigma_logs.append(sigma)
        cursor = test_end
    if not actuals:
        raise ValueError("Insufficient samples for walk-forward variance evaluation")
    return actuals, preds, preds_unsmeared, rv20_preds, mu_logs, sigma_logs


def evaluate_walk_forward_variance(
    samples: Sequence[DaySample],
    *,
    min_train_days: int = 250,
    test_step_days: int = 60,
    purge_days: int = 5,
    l2_reg: float = 20.0,
) -> VarianceRegressionEval:
    """Purged expanding walk-forward Ridge regression on log(max_excursion_bps)."""
    actuals, preds, preds_unsmeared, rv20_preds, _, _ = collect_walk_forward_variance_series(
        samples,
        min_train_days=min_train_days,
        test_step_days=test_step_days,
        purge_days=purge_days,
        l2_reg=l2_reg,
    )
    n = len(actuals)
    mean_a = sum(actuals) / n
    mean_p = sum(preds) / n
    mae = sum(abs(a - p) for a, p in zip(actuals, preds, strict=True)) / n
    mae_unsm = sum(abs(a - p) for a, p in zip(actuals, preds_unsmeared, strict=True)) / n
    mae_rv = sum(abs(a - p) for a, p in zip(actuals, rv20_preds, strict=True)) / n
    mse = sum((a - p) ** 2 for a, p in zip(actuals, preds, strict=True)) / n
    var_a = sum((a - mean_a) ** 2 for a in actuals) / n
    cov = sum((a - mean_a) * (p - mean_p) for a, p in zip(actuals, preds, strict=True))
    den_a = math.sqrt(sum((a - mean_a) ** 2 for a in actuals))
    den_p = math.sqrt(sum((p - mean_p) ** 2 for p in preds))
    corr = cov / (den_a * den_p) if den_a > 0 and den_p > 0 else 0.0
    return VarianceRegressionEval(
        total_oos_days=n,
        mean_actual_bps=mean_a,
        mean_pred_bps=mean_p,
        mae_bps=mae,
        mae_rv20_baseline_bps=mae_rv,
        corr=corr,
        mae_unsmeared_bps=mae_unsm,
        rmse_bps=math.sqrt(mse),
        r2=(1.0 - mse / var_a) if var_a > 0.0 else 0.0,
    )


@dataclass(frozen=True, slots=True)
class LiveGateDecision:
    """Real-time causal move-gate decision computed at 09:20 IST from live OR5 bar."""

    trade_date: date
    threshold_bps: int
    cutoff: float
    p_move: float
    expected_excursion_bps: float
    allow_trade: bool
    train_days: int
    reason: str
    q50_excursion_bps: float = 0.0
    q90_excursion_bps: float = 0.0


def compute_duan_smearing(
    x_tr: Sequence[Sequence[float]],
    y_tr_log: Sequence[float],
    bias_r: float,
    weights_r: Sequence[float],
) -> float:
    """Compute Duan's smearing factor on training residuals to correct Jensen's inequality bias."""
    if not x_tr:
        return 1.0
    total = 0.0
    for xi, yi in zip(x_tr, y_tr_log, strict=True):
        pred_log = bias_r + sum(weights_r[j] * xi[j] for j in range(len(weights_r)))
        total += math.exp(min(max(yi - pred_log, -10.0), 10.0))
    return total / len(x_tr)


@dataclass(frozen=True, slots=True)
class PreparedMoveGate:
    """Pre-fitted pre-market move-gate artifacts enabling <0.1ms live 09:20 scoring."""

    trade_date: date
    threshold_bps: int
    cutoff: float
    skip_weekdays: tuple[int, ...]
    train_days: int
    means: tuple[float, ...]
    stds: tuple[float, ...]
    bias_c: float
    weights_c: tuple[float, ...]
    bias_r: float
    weights_r: tuple[float, ...]
    day_hist: tuple[tuple[float, float, float, float, float], ...]
    smear_factor: float = 1.0
    holidays: frozenset[date] = DEFAULT_BSE_TRADING_HOLIDAYS
    sigma_log_resid: float = 0.0
    reg_means: tuple[float, ...] = ()
    reg_stds: tuple[float, ...] = ()
    reg_bias_r: float = 0.0
    reg_weights_r: tuple[float, ...] = ()
    rich_hist: tuple[RichDaySummary, ...] = ()


def _last_complete_weekday_date(bars: Sequence[Bar5m]) -> date | None:
    counts: dict[date, int] = {}
    for b in bars:
        d = b.ts_ist.date()
        if d.weekday() >= 5 or not _is_regular_session_bar(b):
            continue
        counts[d] = counts.get(d, 0) + 1
    complete = [d for d, n in counts.items() if n >= _MIN_COMPLETE_DAY_BARS]
    return max(complete) if complete else None


def _count_missing_trading_days(
    last_d: date,
    trade_d: date,
    holidays: frozenset[date],
) -> int:
    missing = 0
    cur = last_d + timedelta(days=1)
    while cur < trade_d:
        if cur.weekday() < 5 and cur not in holidays:
            missing += 1
        cur += timedelta(days=1)
    return missing


def _check_history_freshness(
    prior_bars: Sequence[Bar5m],
    trade_d: date,
    *,
    max_history_age_days: int | None,
    max_missing_trading_days: int | None,
    holidays: frozenset[date],
) -> bool:
    if max_history_age_days is None and max_missing_trading_days is None:
        return True
    last_d = _last_complete_weekday_date(prior_bars)
    if last_d is None:
        return False
    if max_history_age_days is not None and (trade_d - last_d).days > max_history_age_days:
        raise ValueError(f"Move-gate history CSV stale: last bar {last_d} vs trade date {trade_d}")
    if max_missing_trading_days is not None:
        missing = _count_missing_trading_days(last_d, trade_d, holidays)
        if missing > max_missing_trading_days:
            raise ValueError(
                f"Move-gate history CSV stale: missing {missing} trading day(s) "
                f"between {last_d} and {trade_d}"
            )
    return True


def prepare_live_move_gate(
    history_bars: Sequence[Bar5m],
    trade_d: date,
    *,
    threshold_bps: int = DEFAULT_MOVE_GATE_THRESHOLD_BPS,
    cutoff: float = DEFAULT_MOVE_GATE_CUTOFF,
    skip_weekdays: tuple[int, ...] = (),
    min_train_days: int = 250,
    l2_reg: float = 10.0,
    ridge_l2: float = 20.0,
    max_history_age_days: int | None = None,
    max_missing_trading_days: int | None = None,
    expiry_exit_hhmm: tuple[int, int] = (12, 0),
    regular_exit_hhmm: tuple[int, int] = (15, 10),
    holidays: frozenset[date] = DEFAULT_BSE_TRADING_HOLIDAYS,
) -> PreparedMoveGate | None:
    """Fit logistic/ridge move-gate once pre-market strictly on completed days < trade_d."""
    if isinstance(threshold_bps, bool) or threshold_bps <= 0 or min_train_days < 1:
        raise ValueError("threshold_bps and min_train_days must be positive ints")
    if not math.isfinite(cutoff) or not (0.0 < cutoff < 1.0):
        raise ValueError(f"cutoff must be in (0, 1), got {cutoff}")
    if max_missing_trading_days is not None and max_missing_trading_days < 0:
        raise ValueError(f"max_missing_trading_days must be >= 0, got {max_missing_trading_days}")
    if trade_d.weekday() in skip_weekdays:
        return None
    prior_bars = [b for b in history_bars if b.ts_ist.date() < trade_d]
    if not prior_bars:
        return None
    if not _check_history_freshness(
        prior_bars,
        trade_d,
        max_history_age_days=max_history_age_days,
        max_missing_trading_days=max_missing_trading_days,
        holidays=holidays,
    ):
        return None
    samples = build_daily_samples(
        prior_bars,
        skip_weekdays=skip_weekdays,
        expiry_exit_hhmm=expiry_exit_hhmm,
        regular_exit_hhmm=regular_exit_hhmm,
        holidays=holidays,
    )
    if len(samples) < min_train_days:
        return None
    day_hist = _recent_day_history(prior_bars, min_bars=_MIN_COMPLETE_DAY_BARS, limit=20)
    rich_hist = _recent_rich_history(prior_bars, min_bars=_MIN_COMPLETE_DAY_BARS, limit=22)
    if len(day_hist) < 20 or len(rich_hist) < 22:
        return None
    x_tr_raw = [s.features for s in samples]
    r_tr_raw = [s.reg_features for s in samples]
    y_cls = [1 if s.max_excursion_bps >= threshold_bps else 0 for s in samples]
    y_reg = [math.log(max(s.max_excursion_bps, 1.0)) for s in samples]
    means, stds = _fit_scaler(x_tr_raw)
    x_tr = _transform(x_tr_raw, means, stds)
    bias_c, w_c = fit_logistic_l2(x_tr, y_cls, l2_reg=l2_reg)
    r_means, r_stds = _fit_scaler(r_tr_raw)
    r_tr = _transform(r_tr_raw, r_means, r_stds)
    bias_r, w_r = fit_ridge(r_tr, y_reg, l2_reg=ridge_l2)
    smear = compute_duan_smearing(r_tr, y_reg, bias_r, w_r)
    sigma_r = _compute_log_resid_std(r_tr, y_reg, bias_r, w_r)
    return PreparedMoveGate(
        trade_date=trade_d,
        threshold_bps=threshold_bps,
        cutoff=cutoff,
        skip_weekdays=skip_weekdays,
        train_days=len(samples),
        means=tuple(means),
        stds=tuple(stds),
        bias_c=bias_c,
        weights_c=tuple(w_c),
        bias_r=bias_r,
        weights_r=tuple(w_r),
        day_hist=tuple(day_hist),
        smear_factor=smear,
        holidays=holidays,
        sigma_log_resid=sigma_r,
        reg_means=tuple(r_means),
        reg_stds=tuple(r_stds),
        reg_bias_r=bias_r,
        reg_weights_r=tuple(w_r),
        rich_hist=tuple(rich_hist),
    )


def score_prepared_gate(prepared: PreparedMoveGate, or5_bar: Bar5m) -> LiveGateDecision:
    """Score today's live 09:15-09:20 OR5 bar in O(d) (<0.1ms) using pre-fitted weights."""
    ohlc = (or5_bar.open, or5_bar.high, or5_bar.low, or5_bar.close)
    if (
        not all(math.isfinite(v) for v in ohlc)
        or or5_bar.low <= 0
        or or5_bar.low > min(or5_bar.open, or5_bar.close)
        or or5_bar.high < max(or5_bar.open, or5_bar.close)
    ):
        raise ValueError("OR5 bar contains invalid, non-finite, or out-of-order OHLC prices")
    feat_today = _build_features(
        prepared.trade_date, or5_bar, list(prepared.day_hist), holidays=prepared.holidays
    )
    if not all(math.isfinite(v) for v in feat_today):
        raise ValueError("Computed non-finite live move-gate feature vector")
    x_te = _transform([feat_today], prepared.means, prepared.stds)[0]
    p_move = _sigmoid(
        prepared.bias_c + sum(prepared.weights_c[j] * x_te[j] for j in range(len(x_te)))
    )
    if prepared.reg_weights_r and prepared.rich_hist:
        is_exp = feat_today[_IDX_IS_EXPIRY] >= 0.5
        r_raw = build_f3_core_features(
            or5_bar.open, or5_bar.high, or5_bar.low, or5_bar.close, prepared.rich_hist, is_exp
        )
        r_te = _transform([r_raw], prepared.reg_means, prepared.reg_stds)[0]
        mu_log = prepared.reg_bias_r + sum(
            prepared.reg_weights_r[j] * r_te[j] for j in range(len(r_te))
        )
    else:
        mu_log = prepared.bias_r + sum(prepared.weights_r[j] * x_te[j] for j in range(len(x_te)))
    exp_bps = prepared.smear_factor * _clamped_exp(mu_log)
    q50_bps, _, q90_bps = compute_lognormal_quantiles(mu_log, prepared.sigma_log_resid)
    if not math.isfinite(p_move) or not math.isfinite(exp_bps):
        raise ValueError("Non-finite move-gate prediction")
    allow = p_move >= prepared.cutoff
    return LiveGateDecision(
        trade_date=prepared.trade_date,
        threshold_bps=prepared.threshold_bps,
        cutoff=prepared.cutoff,
        p_move=p_move,
        expected_excursion_bps=exp_bps,
        allow_trade=allow,
        train_days=prepared.train_days,
        reason="GATE_PASS" if allow else "GATE_BELOW_CUTOFF",
        q50_excursion_bps=q50_bps,
        q90_excursion_bps=q90_bps,
    )


def score_live_day(
    history_bars: Sequence[Bar5m],
    trade_d: date,
    or5_bar: Bar5m,
    *,
    threshold_bps: int = DEFAULT_MOVE_GATE_THRESHOLD_BPS,
    cutoff: float = DEFAULT_MOVE_GATE_CUTOFF,
    skip_weekdays: tuple[int, ...] = (),
    min_train_days: int = 250,
    l2_reg: float = 10.0,
    ridge_l2: float = 20.0,
    max_history_age_days: int | None = None,
    max_missing_trading_days: int | None = None,
    holidays: frozenset[date] = DEFAULT_BSE_TRADING_HOLIDAYS,
) -> LiveGateDecision:
    """Score today's 09:15-09:20 OR5 bar strictly against completed prior days."""
    if trade_d.weekday() in skip_weekdays:
        return LiveGateDecision(
            trade_date=trade_d,
            threshold_bps=threshold_bps,
            cutoff=cutoff,
            p_move=0.0,
            expected_excursion_bps=0.0,
            allow_trade=False,
            train_days=0,
            reason="SKIPPED_WEEKDAY",
        )
    prepared = prepare_live_move_gate(
        history_bars,
        trade_d,
        threshold_bps=threshold_bps,
        cutoff=cutoff,
        skip_weekdays=skip_weekdays,
        min_train_days=min_train_days,
        l2_reg=l2_reg,
        ridge_l2=ridge_l2,
        max_history_age_days=max_history_age_days,
        max_missing_trading_days=max_missing_trading_days,
        holidays=holidays,
    )
    if prepared is None:
        return LiveGateDecision(
            trade_date=trade_d,
            threshold_bps=threshold_bps,
            cutoff=cutoff,
            p_move=0.0,
            expected_excursion_bps=0.0,
            allow_trade=False,
            train_days=0,
            reason="INSUFFICIENT_HISTORY",
        )
    return score_prepared_gate(prepared, or5_bar)
