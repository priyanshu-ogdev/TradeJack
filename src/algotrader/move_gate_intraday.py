"""Pure-stdlib Sensex Tier-0 anytime-2h model: HAR_compact + BarrierPrior + EWMA.

Zero external dependencies (fits pyproject.toml pure-stdlib runtime contract):
- Weighted-centered Ridge regression predicts log(forward_2h_rv_bps) -> sigma_2h_bps.
- 1-param reflection-principle BarrierPrior: P0 = 2 * Phi(-kappa * thr / sigma_2h_bps).
- Uniqueness-weighted (w_i = 1 / c_i) L2 clipped residual logit in [-0.5, +0.5].
- Causal day-end EWMA logit-intercept (lambda=0.02, slopes frozen between refits).
"""

from __future__ import annotations

import bisect
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from algotrader.intraday_bars import IntradayFeatureSnapshot
from algotrader.move_gate import (
    DEFAULT_BSE_TRADING_HOLIDAYS,
    Bar5m,
    is_sensex_weekly_expiry_day,
    load_5m_bars_csv,
)
from algotrader.vix_features import DEFAULT_NSE_TRADING_HOLIDAYS, is_nifty_weekly_expiry_day

DEFAULT_INTRADAY_THRESHOLD_BPS = 50.0
DEFAULT_INTRADAY_CUTOFF = 0.50
DEFAULT_EWMA_LAMBDA = 0.02
_RESIDUAL_CLIP = 0.5
_MIN_TOD_MIN = 560  # 09:20 IST (bar-CLOSE decision minute)
_MAX_TOD_MIN = 790  # 13:10 IST (2h horizon ends <= 15:05 IST)
_LOG_RV_MIN = 0.0
_LOG_RV_MAX = 8.0
_VIX_MIN = 1.0
_SQRT2 = math.sqrt(2.0)

INTRADAY_HAR_FEATURES: tuple[str, ...] = (
    "log_rv_15m",
    "log_rv_30m",
    "log_rv_1h",
    "log_rv_2h",
    "log_prev_1h_range_bps",
    "log_rv_1d",
    "log_rv_5d",
    "log_rv_22d",
    "log_rv_tod_so_far",
    "log_dist_from_day_open_abs",
    "log_cum_day_range",
    "log_or5_range_bps",
    "log_rv_ratio_1h_vs_tod_median",
    "log_range_ratio_1h_vs_tod_median",
    "log_vix",
    "vix_chg_15m",
    "vix_chg_1h",
    "vix_chg_1d",
    "vix_vs_20d",
    "signed_ret_1d",
    "signed_ret_15m",
    "signed_ret_1h",
    "tod_sin1",
    "tod_cos1",
    "tod_sin2",
    "tod_cos2",
    "is_sensex_exp",
    "is_nifty_exp",
)


@dataclass(frozen=True, slots=True)
class IntradayEwmaState:
    """Causal day-end EWMA logit-intercept state (slopes remain frozen)."""

    bias: float = 0.0
    lam: float = DEFAULT_EWMA_LAMBDA
    days_updated: int = 0
    last_updated_date: str = ""


@dataclass(frozen=True, slots=True)
class IntradayDailyContext:
    """Strictly prior-day Sensex RV & India VIX reference levels for live scoring."""

    rv_1d_bps: float
    rv_5d_bps: float
    rv_22d_bps: float
    signed_ret_1d_bps: float
    prev_day_vix: float
    vix_20d_mean: float
    tod_rv_1h_medians: Mapping[int, float]
    tod_rng_1h_medians: Mapping[int, float]
    ctx_as_of_date: str = ""


@dataclass(frozen=True, slots=True)
class IntradayBarrierModel:
    """JSON-serializable pure-stdlib Sensex anytime-2h BarrierPrior model."""

    feature_names: tuple[str, ...]
    medians: tuple[float, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    ridge_coef: tuple[float, ...]
    ridge_intercept: float
    ridge_res_var: float
    barrier_kappa: float
    res_coef: tuple[float, ...]
    res_intercept: float
    threshold_bps: float
    cutoff: float
    train_end_date: str
    train_rows: int
    train_days: int
    base_rate: float
    daily_ctx: IntradayDailyContext | None = None
    schema_version: int = 2


@dataclass(frozen=True, slots=True)
class IntradayGateDecision:
    """Real-time anytime-2h prediction emitted on completed 5m Sensex bars."""

    allow_trade: bool
    p_move: float
    p_barrier_prior: float
    sigma_2h_pred_bps: float
    threshold_bps: float
    cutoff: float
    ewma_bias: float
    reason: str


@dataclass(frozen=True, slots=True)
class IntradayEvalSummary:
    """Out-of-sample evaluation metrics for CLI tradejack move-gate-2h."""

    test_rows: int
    test_days: int
    pos_rate: float
    mean_pred: float
    mean_pred_ewma: float
    auc: float
    auc_barrier_only: float
    auc_ewma: float
    logloss: float
    brier: float
    logloss_barrier_only: float
    brier_barrier_only: float
    logloss_ewma: float
    brier_ewma: float
    barrier_kappa: float
    reversal_rate: float
    ctx_as_of_date: str


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / _SQRT2)


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _logit(p: float) -> float:
    pc = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def _log1p_pos(val: float) -> float:
    return math.log1p(val if val > 0.0 else 0.0)


def _clamp_log_rv(val: float) -> float:
    return max(_LOG_RV_MIN, min(_LOG_RV_MAX, val))


def update_ewma_intercept(
    state: IntradayEwmaState,
    day_mean_pred: float,
    day_mean_actual: float,
    day_mean_var: float,
    *,
    trade_date_iso: str = "",
) -> IntradayEwmaState:
    """Advance causal day-end EWMA logit intercept via damped Newton step (no zero-shrink)."""
    if not all(
        math.isfinite(v)
        for v in (state.bias, state.lam, day_mean_pred, day_mean_actual, day_mean_var)
    ):
        return state
    if trade_date_iso and trade_date_iso == state.last_updated_date:
        return state
    denom = max(day_mean_var, 0.05)
    err = day_mean_actual - day_mean_pred
    new_bias = state.bias + state.lam * (err / denom)
    clamped = max(-2.0, min(2.0, new_bias))
    return IntradayEwmaState(
        bias=clamped,
        lam=state.lam,
        days_updated=state.days_updated + 1,
        last_updated_date=trade_date_iso or state.last_updated_date,
    )


def save_ewma_state(state: IntradayEwmaState, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "bias": state.bias,
        "lam": state.lam,
        "days_updated": state.days_updated,
        "last_updated_date": state.last_updated_date,
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def load_ewma_state(
    path: str | Path, default_lam: float = DEFAULT_EWMA_LAMBDA
) -> IntradayEwmaState:
    target = Path(path)
    if not target.exists():
        return IntradayEwmaState(lam=default_lam)
    raw = json.loads(target.read_text(encoding="utf-8"))
    bias = float(raw.get("bias", 0.0))
    lam = float(raw.get("lam", default_lam))
    if not (math.isfinite(bias) and math.isfinite(lam) and 0.0 < lam <= 0.5):
        return IntradayEwmaState(lam=default_lam)
    return IntradayEwmaState(
        bias=max(-2.0, min(2.0, bias)),
        lam=lam,
        days_updated=int(raw.get("days_updated", 0)),
        last_updated_date=str(raw.get("last_updated_date", "")),
    )


def build_feature_vector(
    snap: IntradayFeatureSnapshot,
    trade_date: date,
    ctx: IntradayDailyContext,
    *,
    vix_level: float,
    vix_chg_15m: float = 0.0,
    vix_chg_1h: float = 0.0,
    holidays: frozenset[date] = DEFAULT_BSE_TRADING_HOLIDAYS,
    nse_holidays: frozenset[date] = DEFAULT_NSE_TRADING_HOLIDAYS,
) -> tuple[float, ...]:
    """Assemble exact 28-feature HAR_compact vector (snap.tod_min = bar-CLOSE minute)."""
    if snap.tod_min not in ctx.tod_rv_1h_medians or snap.tod_min not in ctx.tod_rng_1h_medians:
        raise ValueError(f"tod_min={snap.tod_min} outside trained intraday window [560, 790]")
    med_rv = max(ctx.tod_rv_1h_medians[snap.tod_min], 1e-3)
    med_rng = max(ctx.tod_rng_1h_medians[snap.tod_min], 1e-3)
    v = max(vix_level if vix_level >= _VIX_MIN else ctx.prev_day_vix, _VIX_MIN)
    v_prev = max(ctx.prev_day_vix, _VIX_MIN)
    v_20 = max(ctx.vix_20d_mean, _VIX_MIN)
    phase = 2.0 * math.pi * ((snap.tod_min - 555.0) / 375.0)
    return (
        _log1p_pos(snap.rv_15m_bps),
        _log1p_pos(snap.rv_30m_bps),
        _log1p_pos(snap.rv_1h_bps),
        _log1p_pos(snap.rv_2h_bps),
        _log1p_pos(snap.prev_1h_range_bps),
        _log1p_pos(ctx.rv_1d_bps),
        _log1p_pos(ctx.rv_5d_bps),
        _log1p_pos(ctx.rv_22d_bps),
        _log1p_pos(snap.rv_tod_so_far_bps),
        _log1p_pos(snap.dist_from_day_open_abs_bps),
        _log1p_pos(snap.cum_day_range_bps),
        _log1p_pos(snap.or5_range_bps),
        _log1p_pos(snap.rv_1h_bps / med_rv),
        _log1p_pos(snap.prev_1h_range_bps / med_rng),
        math.log(v),
        vix_chg_15m,
        vix_chg_1h,
        math.log(v / v_prev) * 100.0,
        math.log(v / v_20),
        ctx.signed_ret_1d_bps,
        snap.signed_ret_15m_bps,
        snap.signed_ret_1h_bps,
        math.sin(phase),
        math.cos(phase),
        math.sin(2.0 * phase),
        math.cos(2.0 * phase),
        1.0 if is_sensex_weekly_expiry_day(trade_date, holidays=holidays) else 0.0,
        1.0 if is_nifty_weekly_expiry_day(trade_date, holidays=nse_holidays) else 0.0,
    )


def score_feature_vector(
    model: IntradayBarrierModel,
    raw_features: Sequence[float],
    ewma_state: IntradayEwmaState | None = None,
    *,
    threshold_bps: float | None = None,
    cutoff: float | None = None,
) -> IntradayGateDecision:
    """Pure-stdlib <0.2ms BarrierPrior + clipped residual scoring."""
    if len(raw_features) != len(model.feature_names):
        raise ValueError(f"Expected {len(model.feature_names)} features, got {len(raw_features)}")
    thr = model.threshold_bps if threshold_bps is None else threshold_bps
    if thr <= 0.0 or not math.isfinite(thr):
        raise ValueError(f"threshold_bps must be finite > 0, got {thr}")
    cut = model.cutoff if cutoff is None else cutoff
    if not (math.isfinite(cut) and 0.0 < cut < 1.0):
        raise ValueError(f"cutoff must be finite in (0, 1), got {cut}")
    bias = ewma_state.bias if (ewma_state is not None and math.isfinite(ewma_state.bias)) else 0.0
    xs = [
        ((raw_features[i] if math.isfinite(raw_features[i]) else model.medians[i]) - model.means[i])
        / (model.stds[i] if model.stds[i] > 1e-9 else 1.0)
        for i in range(len(model.feature_names))
    ]
    log_rv = _clamp_log_rv(
        model.ridge_intercept + sum(c * x for c, x in zip(model.ridge_coef, xs, strict=True))
    )
    sigma_2h = math.exp(log_rv + 0.5 * max(0.0, model.ridge_res_var))
    k_t = thr / max(sigma_2h, 1.0)
    p0 = min(max(2.0 * _norm_cdf(-model.barrier_kappa * k_t), 1e-6), 1.0 - 1e-6)
    res_raw = model.res_intercept + sum(c * x for c, x in zip(model.res_coef, xs, strict=True))
    res = max(-_RESIDUAL_CLIP, min(_RESIDUAL_CLIP, res_raw))
    p_final = _sigmoid(_logit(p0) + res + bias)
    allow = p_final >= cut
    reason = f"PASS(p={p_final:.3f}>={cut:.2f})" if allow else f"SKIP(p={p_final:.3f}<{cut:.2f})"
    return IntradayGateDecision(
        allow_trade=allow,
        p_move=p_final,
        p_barrier_prior=p0,
        sigma_2h_pred_bps=sigma_2h,
        threshold_bps=thr,
        cutoff=cut,
        ewma_bias=bias,
        reason=reason,
    )


def score_intraday_bar(
    model: IntradayBarrierModel,
    snap: IntradayFeatureSnapshot,
    trade_date: date,
    *,
    vix_level: float,
    vix_chg_15m: float = 0.0,
    vix_chg_1h: float = 0.0,
    ewma_state: IntradayEwmaState | None = None,
    daily_ctx: IntradayDailyContext | None = None,
    threshold_bps: float | None = None,
    cutoff: float | None = None,
    holidays: frozenset[date] = DEFAULT_BSE_TRADING_HOLIDAYS,
    nse_holidays: frozenset[date] = DEFAULT_NSE_TRADING_HOLIDAYS,
) -> IntradayGateDecision:
    ctx = daily_ctx if daily_ctx is not None else model.daily_ctx
    if ctx is None:
        raise ValueError("IntradayBarrierModel missing daily_ctx for live feature scoring")
    vec = build_feature_vector(
        snap,
        trade_date,
        ctx,
        vix_level=vix_level,
        vix_chg_15m=vix_chg_15m,
        vix_chg_1h=vix_chg_1h,
        holidays=holidays,
        nse_holidays=nse_holidays,
    )
    return score_feature_vector(
        model, vec, ewma_state=ewma_state, threshold_bps=threshold_bps, cutoff=cutoff
    )


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        if abs(diag) < 1e-12:
            raise ValueError(f"Singular linear system at column {col} (diag={diag})")
        inv = 1.0 / diag
        for j in range(col, n + 1):
            mat[col][j] *= inv
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _fit_ridge(
    x_rows: list[list[float]], y: list[float], weights: list[float], alpha: float
) -> tuple[list[float], float, float]:
    p = len(x_rows[0])
    w_sum = max(sum(weights), 1e-12)
    y_mean = sum(w * yi for w, yi in zip(weights, y, strict=True)) / w_sum
    # Weighted X-centering avoids edge-of-day uniqueness bias on intercept.
    x_mean_w = [
        sum(w * r[j] for w, r in zip(weights, x_rows, strict=True)) / w_sum for j in range(p)
    ]
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, yi, wi in zip(x_rows, y, weights, strict=True):
        yc = yi - y_mean
        xc = [row[j] - x_mean_w[j] for j in range(p)]
        for j in range(p):
            rj = wi * xc[j]
            xty[j] += rj * yc
            row_j = xtx[j]
            for k in range(j, p):
                row_j[k] += rj * xc[k]
    for j in range(p):
        xtx[j][j] += alpha
        for k in range(j):
            xtx[j][k] = xtx[k][j]
    coef = _solve_linear_system(xtx, xty)
    intercept = y_mean - sum(c * xm for c, xm in zip(coef, x_mean_w, strict=True))
    ss_res = 0.0
    for row, yi, wi in zip(x_rows, y, weights, strict=True):
        pred = _clamp_log_rv(intercept + sum(c * xv for c, xv in zip(coef, row, strict=True)))
        diff = yi - pred
        ss_res += wi * diff * diff
    res_var = ss_res / w_sum if w_sum > p else 0.0
    return coef, intercept, res_var


def _fit_kappa(k_vals: list[float], y: list[int], weights: list[float]) -> float:
    w_sum = max(sum(weights), 1e-12)

    def _loss(log_k: float) -> float:
        kap = math.exp(log_k)
        tot = 0.0
        for kv, yi, wi in zip(k_vals, y, weights, strict=True):
            p = min(max(2.0 * _norm_cdf(-kap * kv), 1e-6), 1.0 - 1e-6)
            tot -= wi * (math.log(p) if yi else math.log(1.0 - p))
        return tot / w_sum

    lo, hi = math.log(0.2), math.log(3.0)
    phi = (math.sqrt(5.0) - 1.0) * 0.5
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = _loss(c), _loss(d)
    for _ in range(32):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _loss(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _loss(d)
    return math.exp(0.5 * (lo + hi))


def _fit_clipped_residual_logistic(
    x_rows: list[list[float]],
    l0: list[float],
    y: list[int],
    weights: list[float],
    l2_lambda: float = 5.0,
    steps: int = 100,
) -> tuple[list[float], float]:
    p = len(x_rows[0])
    w = [0.0] * p
    b = 0.0
    w_sum = max(sum(weights), 1e-12)
    scale = l2_lambda / w_sum
    lr = 0.25
    for _ in range(steps):
        gw = [0.0] * p
        gb = 0.0
        for row, base_l, yi, wi in zip(x_rows, l0, y, weights, strict=True):
            raw = b + sum(cj * xj for cj, xj in zip(w, row, strict=True))
            if raw > _RESIDUAL_CLIP or raw < -_RESIDUAL_CLIP:
                continue
            err = wi * (_sigmoid(base_l + raw) - yi)
            gb += err
            for j in range(p):
                gw[j] += err * row[j]
        step_b = lr * (gb / w_sum)
        b -= step_b
        max_upd = abs(step_b)
        for j in range(p):
            step_j = lr * (gw[j] / w_sum + scale * w[j])
            w[j] -= step_j
            if abs(step_j) > max_upd:
                max_upd = abs(step_j)
        if max_upd < 1e-5:
            break
    return w, b


def _standardize(
    rows: list[list[float]],
) -> tuple[list[float], list[float], list[float], list[list[float]]]:
    n = len(rows)
    p = len(rows[0])
    medians = [sorted(r[j] for r in rows)[n // 2] for j in range(p)]
    filled = [[r[j] if math.isfinite(r[j]) else medians[j] for j in range(p)] for r in rows]
    means = [sum(r[j] for r in filled) / n for j in range(p)]
    stds = []
    for j in range(p):
        var = sum((r[j] - means[j]) ** 2 for r in filled) / max(n, 1)
        s = math.sqrt(var)
        stds.append(s if s > 1e-9 else 1.0)
    scaled = [[(r[j] - means[j]) / stds[j] for j in range(p)] for r in filled]
    return medians, means, stds, scaled


def _load_grouped_bars(
    bars_csv: str | Path, vix_csv: str | Path
) -> tuple[
    dict[date, list[Bar5m]],
    list[date],
    dict[date, list[Bar5m]],
    dict[date, float],
    dict[date, list[float]],
]:
    by_day: dict[date, list[Bar5m]] = defaultdict(list)
    for b in load_5m_bars_csv(bars_csv):
        hm = b.ts_ist.hour * 60 + b.ts_ist.minute
        if b.ts_ist.weekday() < 5 and 555 <= hm <= 925:
            by_day[b.ts_ist.date()].append(b)
    for d in by_day:
        by_day[d].sort(key=lambda x: x.ts_ist)
    valid_days = sorted(d for d, bs in by_day.items() if len(bs) >= 70)

    vix_by_day: dict[date, list[Bar5m]] = defaultdict(list)
    vix_last: dict[date, float] = {}
    vix_means: dict[date, list[float]] = defaultdict(list)
    for vb in load_5m_bars_csv(vix_csv):
        hm = vb.ts_ist.hour * 60 + vb.ts_ist.minute
        if vb.ts_ist.weekday() < 5 and 555 <= hm <= 925 and vb.close > 0.0:
            vd = vb.ts_ist.date()
            vix_by_day[vd].append(vb)
            vix_means[vd].append(vb.close)
    for vd, vbs in vix_by_day.items():
        vbs.sort(key=lambda x: x.ts_ist)
        vix_last[vd] = vbs[-1].close
    return by_day, valid_days, vix_by_day, vix_last, vix_means


def _compute_daily_rv_close(
    by_day: Mapping[date, list[Bar5m]], valid_days: Sequence[date]
) -> tuple[dict[date, float], dict[date, float]]:
    daily_rv: dict[date, float] = {}
    daily_close: dict[date, float] = {}
    for d in valid_days:
        bs = by_day[d]
        r_sq = 0.0
        for i, bar in enumerate(bs):
            prev = bs[i - 1].close if i > 0 else bar.open
            r = math.log(max(bar.close, 1e-6) / max(prev, 1e-6)) * 10_000.0
            r_sq += r * r
        daily_rv[d] = math.sqrt(r_sq)
        daily_close[d] = bs[-1].close
    return daily_rv, daily_close


def _sorted_median(sorted_vals: Sequence[float]) -> float:
    return sorted_vals[len(sorted_vals) // 2]


def _make_daily_context(
    valid_days: Sequence[date],
    end_excl_pos: int,
    daily_rv: Mapping[date, float],
    daily_close: Mapping[date, float],
    vix_last: Mapping[date, float],
    vix_means: Mapping[date, list[float]],
    tod_rv_sorted: Mapping[int, list[float]],
    tod_rng_sorted: Mapping[int, list[float]],
) -> IntradayDailyContext | None:
    if end_excl_pos < 22:
        return None
    prev_d = valid_days[end_excl_pos - 1]
    if prev_d not in vix_last:
        return None
    prev_days = valid_days[end_excl_pos - 22 : end_excl_pos]
    pv_last = vix_last[prev_d]
    vm = [sum(vix_means[x]) / len(vix_means[x]) for x in prev_days[-20:] if vix_means.get(x)]
    return IntradayDailyContext(
        rv_1d_bps=daily_rv[prev_d],
        rv_5d_bps=sum(daily_rv[x] for x in valid_days[end_excl_pos - 5 : end_excl_pos]) / 5.0,
        rv_22d_bps=sum(daily_rv[x] for x in prev_days) / 22.0,
        signed_ret_1d_bps=math.log(
            max(daily_close[prev_d], 1e-6) / max(daily_close[valid_days[end_excl_pos - 2]], 1e-6)
        )
        * 10_000.0,
        prev_day_vix=pv_last,
        vix_20d_mean=(sum(vm) / len(vm)) if vm else pv_last,
        tod_rv_1h_medians={t: _sorted_median(v) for t, v in tod_rv_sorted.items() if len(v) >= 20},
        tod_rng_1h_medians={
            t: _sorted_median(v) for t, v in tod_rng_sorted.items() if len(v) >= 20
        },
        ctx_as_of_date=prev_d.isoformat(),
    )


def _build_bar_feature_row(
    d: date,
    hm: int,
    i: int,
    bs: Sequence[Bar5m],
    rets: Sequence[float],
    vix_by_min: Mapping[int, float],
    vix_cur_min: int,
    ctx: IntradayDailyContext,
    day_stats: tuple[float, float, float, float, float],
    holidays: frozenset[date],
    nse_holidays: frozenset[date],
) -> list[float]:
    day_open, cum_hi, cum_lo, cum_rsq, or5_rng = day_stats
    win12 = bs[max(0, i - 12) : i]
    prev_c = max(bs[i - 1].close, 1e-6)
    rv1h = math.sqrt(sum(r * r for r in rets[-12:]))
    rng1h = ((max(x.high for x in win12) - min(x.low for x in win12)) / prev_c) * 10_000.0
    vl = max(vix_by_min[vix_cur_min], _VIX_MIN)
    v15_ref = vix_by_min.get(vix_cur_min - 15)
    v1h_ref = vix_by_min.get(vix_cur_min - 60)
    v15 = math.log(vl / max(v15_ref, _VIX_MIN)) * 100.0 if v15_ref is not None else 0.0
    v1h = math.log(vl / max(v1h_ref, _VIX_MIN)) * 100.0 if v1h_ref is not None else 0.0
    phase = 2.0 * math.pi * ((hm - 555.0) / 375.0)
    return [
        _log1p_pos(math.sqrt(sum(r * r for r in rets[-3:]))),
        _log1p_pos(math.sqrt(sum(r * r for r in rets[-6:]))),
        _log1p_pos(rv1h),
        _log1p_pos(math.sqrt(sum(r * r for r in rets[-24:]))),
        _log1p_pos(rng1h),
        _log1p_pos(ctx.rv_1d_bps),
        _log1p_pos(ctx.rv_5d_bps),
        _log1p_pos(ctx.rv_22d_bps),
        _log1p_pos(math.sqrt((cum_rsq / max(i, 1)) * 12.0)),
        _log1p_pos(abs(bs[i - 1].close - day_open) / max(day_open, 1e-6) * 10_000.0),
        _log1p_pos((cum_hi - cum_lo) / max(day_open, 1e-6) * 10_000.0),
        _log1p_pos(or5_rng),
        _log1p_pos(rv1h / max(ctx.tod_rv_1h_medians[hm], 1e-3)),
        _log1p_pos(rng1h / max(ctx.tod_rng_1h_medians[hm], 1e-3)),
        math.log(vl),
        v15,
        v1h,
        math.log(vl / max(ctx.prev_day_vix, _VIX_MIN)) * 100.0,
        math.log(vl / max(ctx.vix_20d_mean, _VIX_MIN)),
        ctx.signed_ret_1d_bps,
        sum(rets[-3:]) if len(rets) >= 3 else 0.0,
        sum(rets[-12:]) if len(rets) >= 12 else 0.0,
        math.sin(phase),
        math.cos(phase),
        math.sin(2.0 * phase),
        math.cos(2.0 * phase),
        1.0 if is_sensex_weekly_expiry_day(d, holidays=holidays) else 0.0,
        1.0 if is_nifty_weekly_expiry_day(d, holidays=nse_holidays) else 0.0,
    ]


def _build_future_label(
    bs: Sequence[Bar5m], i: int, threshold_bps: float
) -> tuple[float, int, int]:
    f_win = bs[i : i + 24]
    fut_rsq = 0.0
    for j, fb in enumerate(f_win):
        fp = bs[i + j - 1].close if (i + j) > 0 else fb.open
        fr = math.log(max(fb.close, 1e-6) / max(fp, 1e-6)) * 10_000.0
        fut_rsq += fr * fr
    p0 = max(bs[i].open, 1e-6)
    exc = max(max(x.high for x in f_win) - bs[i].open, bs[i].open - min(x.low for x in f_win))
    net = abs(f_win[-1].close - bs[i].open) / p0 * 10_000.0
    y_hit = 1 if (exc / p0 * 10_000.0) >= threshold_bps else 0
    return (
        math.log(max(math.sqrt(max(fut_rsq, 1.0)), 1.0)),
        y_hit,
        int(y_hit and net < threshold_bps),
    )


def _process_training_day(
    d: date,
    bs: Sequence[Bar5m],
    ctx: IntradayDailyContext | None,
    day_vix: Sequence[Bar5m],
    tod_rv_sorted: dict[int, list[float]],
    tod_rng_sorted: dict[int, list[float]],
    threshold_bps: float,
    holidays: frozenset[date],
    nse_holidays: frozenset[date],
) -> list[tuple[date, int, list[float], float, int, int]]:
    rows: list[tuple[date, int, list[float], float, int, int]] = []
    rets: list[float] = []
    vix_by_min: dict[int, float] = {}
    vix_cur_min = -1
    v_idx = 0
    day_open = cum_hi = cum_lo = bs[0].open
    cum_rsq = or5_rng = 0.0
    for i, bar in enumerate(bs):
        while v_idx < len(day_vix) and day_vix[v_idx].ts_ist < bar.ts_ist:
            v_hm = day_vix[v_idx].ts_ist.hour * 60 + day_vix[v_idx].ts_ist.minute
            vix_by_min[v_hm] = day_vix[v_idx].close
            vix_cur_min = v_hm
            v_idx += 1
        hm = bar.ts_ist.hour * 60 + bar.ts_ist.minute
        if hm == 555 and bar.open > 0:
            or5_rng = ((bar.high - bar.low) / bar.open) * 10_000.0
        in_window = (
            ctx is not None
            and _MIN_TOD_MIN <= hm <= _MAX_TOD_MIN
            and i + 23 < len(bs)
            and vix_cur_min >= 0
            and hm in ctx.tod_rv_1h_medians
            and hm in ctx.tod_rng_1h_medians
            and (bs[i + 23].ts_ist.hour * 60 + bs[i + 23].ts_ist.minute - hm) == 115
        )
        if in_window and ctx is not None:
            vec = _build_bar_feature_row(
                d,
                hm,
                i,
                bs,
                rets,
                vix_by_min,
                vix_cur_min,
                ctx,
                (day_open, cum_hi, cum_lo, cum_rsq, or5_rng),
                holidays,
                nse_holidays,
            )
            log_rv, y_hit, y_rev = _build_future_label(bs, i, threshold_bps)
            rows.append((d, hm, vec, log_rv, y_hit, y_rev))
        if _MIN_TOD_MIN <= hm <= _MAX_TOD_MIN and i >= 1:
            w12 = bs[max(0, i - 12) : i]
            bisect.insort(tod_rv_sorted[hm], math.sqrt(sum(r * r for r in rets[-12:])))
            bisect.insort(
                tod_rng_sorted[hm],
                ((max(x.high for x in w12) - min(x.low for x in w12)) / max(bs[i - 1].close, 1e-6))
                * 10_000.0,
            )
        prev_c = bs[i - 1].close if i > 0 else bar.open
        r_cur = math.log(max(bar.close, 1e-6) / max(prev_c, 1e-6)) * 10_000.0
        rets.append(r_cur)
        cum_rsq += r_cur * r_cur
        cum_hi = max(cum_hi, bar.high)
        cum_lo = min(cum_lo, bar.low)
    return rows


def _build_training_rows(
    bars_csv: str | Path,
    vix_csv: str | Path,
    threshold_bps: float,
    holidays: frozenset[date],
    nse_holidays: frozenset[date] = DEFAULT_NSE_TRADING_HOLIDAYS,
    train_cutoff: date | None = None,
) -> tuple[
    list[tuple[date, int, list[float], float, int, int]],
    IntradayDailyContext | None,
]:
    by_day, valid_days, vix_by_day, vix_last, vix_means = _load_grouped_bars(bars_csv, vix_csv)
    daily_rv, daily_close = _compute_daily_rv_close(by_day, valid_days)
    tod_rv_sorted: dict[int, list[float]] = defaultdict(list)
    tod_rng_sorted: dict[int, list[float]] = defaultdict(list)
    out: list[tuple[date, int, list[float], float, int, int]] = []
    train_ctx: IntradayDailyContext | None = None

    for d_pos, d in enumerate(valid_days):
        ctx = _make_daily_context(
            valid_days,
            d_pos,
            daily_rv,
            daily_close,
            vix_last,
            vix_means,
            tod_rv_sorted,
            tod_rng_sorted,
        )
        day_rows = _process_training_day(
            d,
            by_day[d],
            ctx,
            vix_by_day.get(d, ()),
            tod_rv_sorted,
            tod_rng_sorted,
            threshold_bps,
            holidays,
            nse_holidays,
        )
        out.extend(day_rows)
        if train_cutoff is None or d < train_cutoff:
            post_ctx = _make_daily_context(
                valid_days,
                d_pos + 1,
                daily_rv,
                daily_close,
                vix_last,
                vix_means,
                tod_rv_sorted,
                tod_rng_sorted,
            )
            if post_ctx is not None:
                train_ctx = post_ctx
    return out, train_ctx


def compute_latest_daily_context(
    bars_csv: str | Path,
    vix_csv: str | Path,
    *,
    as_of_date: date | None = None,
) -> IntradayDailyContext:
    """Compute strictly `< as_of_date` daily RV, VIX, and ToD median context for live scoring."""
    by_day, valid_days, vix_by_day, vix_last, vix_means = _load_grouped_bars(bars_csv, vix_csv)
    eligible = [d for d in valid_days if (as_of_date is None or d < as_of_date)]
    if len(eligible) < 22:
        raise ValueError("Insufficient completed days (<22) to compute live IntradayDailyContext")
    daily_rv, daily_close = _compute_daily_rv_close(by_day, eligible)
    tod_rv_sorted: dict[int, list[float]] = defaultdict(list)
    tod_rng_sorted: dict[int, list[float]] = defaultdict(list)
    for d in eligible:
        bs = by_day[d]
        rets: list[float] = []
        for i, bar in enumerate(bs):
            hm = bar.ts_ist.hour * 60 + bar.ts_ist.minute
            if _MIN_TOD_MIN <= hm <= _MAX_TOD_MIN and i >= 1:
                w12 = bs[max(0, i - 12) : i]
                bisect.insort(tod_rv_sorted[hm], math.sqrt(sum(r * r for r in rets[-12:])))
                bisect.insort(
                    tod_rng_sorted[hm],
                    (
                        (max(x.high for x in w12) - min(x.low for x in w12))
                        / max(bs[i - 1].close, 1e-6)
                    )
                    * 10_000.0,
                )
            prev_c = bs[i - 1].close if i > 0 else bar.open
            rets.append(math.log(max(bar.close, 1e-6) / max(prev_c, 1e-6)) * 10_000.0)
    ctx = _make_daily_context(
        eligible,
        len(eligible),
        daily_rv,
        daily_close,
        vix_last,
        vix_means,
        tod_rv_sorted,
        tod_rng_sorted,
    )
    if ctx is None:
        raise ValueError("Latest completed trading day missing India VIX bars")
    _ = vix_by_day
    return ctx


def _uniqueness_weights(
    rows: Sequence[tuple[date, int, list[float], float, int, int]],
) -> list[float]:
    by_day: dict[date, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_day[r[0]].append(idx)
    weights = [1.0] * len(rows)
    for idxs in by_day.values():
        tods = sorted(rows[i][1] for i in idxs)
        for i in idxs:
            t = rows[i][1]
            # Overlap: u <= t + 115 and u >= t - 115
            lo = bisect.bisect_left(tods, t - 115)
            hi = bisect.bisect_right(tods, t + 115)
            weights[i] = 1.0 / max(hi - lo, 1)
    return weights


def _auc(y: Sequence[int], p: Sequence[float]) -> float:
    pairs = sorted(zip(p, y, strict=True), key=lambda kv: kv[0])
    n1 = sum(y)
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        mid_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += mid_rank
        i = j
    return (rank_sum - n1 * (n1 + 1) * 0.5) / (n1 * n0)


def _logloss(y: Sequence[int], p: Sequence[float]) -> float:
    return -sum(
        math.log(max(pi, 1e-6)) if yi else math.log(max(1.0 - pi, 1e-6))
        for yi, pi in zip(y, p, strict=True)
    ) / max(len(y), 1)


def _brier(y: Sequence[int], p: Sequence[float]) -> float:
    return sum((yi - pi) ** 2 for yi, pi in zip(y, p, strict=True)) / max(len(y), 1)


def fit_and_eval_intraday_model(
    bars_csv: str | Path,
    vix_csv: str | Path,
    *,
    threshold_bps: float = DEFAULT_INTRADAY_THRESHOLD_BPS,
    cutoff: float = DEFAULT_INTRADAY_CUTOFF,
    test_start: date = date(2025, 7, 1),
    ridge_alpha: float = 50.0,
    holidays: frozenset[date] = DEFAULT_BSE_TRADING_HOLIDAYS,
    nse_holidays: frozenset[date] = DEFAULT_NSE_TRADING_HOLIDAYS,
) -> tuple[IntradayBarrierModel, IntradayEvalSummary]:
    """Fit Sensex Tier-0 BarrierPrior model on pre-test_start rows (zero test leak)."""
    train_cutoff = test_start - timedelta(days=7)
    rows, train_ctx = _build_training_rows(
        bars_csv, vix_csv, threshold_bps, holidays, nse_holidays, train_cutoff=train_cutoff
    )
    tr = [r for r in rows if r[0] < train_cutoff]
    te = [r for r in rows if r[0] >= test_start]
    if len(tr) < 200 or len(te) < 50:
        raise ValueError(f"Insufficient split sizes: train={len(tr)}, test={len(te)}")

    w_tr = _uniqueness_weights(tr)
    med, mu, sd, x_tr = _standardize([r[2] for r in tr])
    y_log_rv = [r[3] for r in tr]
    y_tr = [r[4] for r in tr]
    r_coef, r_int, r_var = _fit_ridge(x_tr, y_log_rv, w_tr, ridge_alpha)

    k_tr = [
        threshold_bps
        / max(
            math.exp(
                _clamp_log_rv(r_int + sum(c * x for c, x in zip(r_coef, row, strict=True)))
                + 0.5 * r_var
            ),
            1.0,
        )
        for row in x_tr
    ]
    kap = _fit_kappa(k_tr, y_tr, w_tr)
    l0_tr = [_logit(2.0 * _norm_cdf(-kap * kv)) for kv in k_tr]
    res_coef, res_int = _fit_clipped_residual_logistic(x_tr, l0_tr, y_tr, w_tr)

    model = IntradayBarrierModel(
        feature_names=INTRADAY_HAR_FEATURES,
        medians=tuple(med),
        means=tuple(mu),
        stds=tuple(sd),
        ridge_coef=tuple(r_coef),
        ridge_intercept=r_int,
        ridge_res_var=r_var,
        barrier_kappa=kap,
        res_coef=tuple(res_coef),
        res_intercept=res_int,
        threshold_bps=threshold_bps,
        cutoff=cutoff,
        train_end_date=max(r[0] for r in tr).isoformat(),
        train_rows=len(tr),
        train_days=len({r[0] for r in tr}),
        base_rate=sum(y_tr) / len(y_tr),
        daily_ctx=train_ctx,
    )

    te_y = [r[4] for r in te]
    te_rev = [r[5] for r in te]
    decs = [score_feature_vector(model, r[2], ewma_state=None) for r in te]
    te_p = [d.p_move for d in decs]
    te_p0 = [d.p_barrier_prior for d in decs]

    ewma = IntradayEwmaState()
    te_pe: list[float] = []
    te_by_day: dict[date, list[tuple[list[float], int]]] = defaultdict(list)
    for d, _hm, vec, _rv, yh, _yr in te:
        te_by_day[d].append((vec, yh))
    for d in sorted(te_by_day):
        preds_d: list[float] = []
        ys_d: list[int] = []
        for vec, yh in te_by_day[d]:
            dec = score_feature_vector(model, vec, ewma_state=ewma)
            preds_d.append(dec.p_move)
            ys_d.append(yh)
            te_pe.append(dec.p_move)
        ewma = update_ewma_intercept(
            ewma,
            sum(preds_d) / len(preds_d),
            sum(ys_d) / len(ys_d),
            sum(p * (1.0 - p) for p in preds_d) / len(preds_d),
            trade_date_iso=d.isoformat(),
        )

    hits = sum(te_y)
    summary = IntradayEvalSummary(
        test_rows=len(te_y),
        test_days=len(te_by_day),
        pos_rate=hits / len(te_y),
        mean_pred=sum(te_p) / len(te_y),
        mean_pred_ewma=sum(te_pe) / len(te_y),
        auc=_auc(te_y, te_p),
        auc_barrier_only=_auc(te_y, te_p0),
        auc_ewma=_auc(te_y, te_pe),
        logloss=_logloss(te_y, te_p),
        brier=_brier(te_y, te_p),
        logloss_barrier_only=_logloss(te_y, te_p0),
        brier_barrier_only=_brier(te_y, te_p0),
        logloss_ewma=_logloss(te_y, te_pe),
        brier_ewma=_brier(te_y, te_pe),
        barrier_kappa=kap,
        reversal_rate=(sum(te_rev) / hits) if hits else 0.0,
        ctx_as_of_date=train_ctx.ctx_as_of_date if train_ctx is not None else "",
    )
    return model, summary


def save_intraday_model(model: IntradayBarrierModel, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ctx = model.daily_ctx
    payload = {
        "schema_version": model.schema_version,
        "feature_names": list(model.feature_names),
        "medians": list(model.medians),
        "means": list(model.means),
        "stds": list(model.stds),
        "ridge_coef": list(model.ridge_coef),
        "ridge_intercept": model.ridge_intercept,
        "ridge_res_var": model.ridge_res_var,
        "barrier_kappa": model.barrier_kappa,
        "res_coef": list(model.res_coef),
        "res_intercept": model.res_intercept,
        "threshold_bps": model.threshold_bps,
        "cutoff": model.cutoff,
        "train_end_date": model.train_end_date,
        "train_rows": model.train_rows,
        "train_days": model.train_days,
        "base_rate": model.base_rate,
        "daily_ctx": (
            {
                "ctx_as_of_date": ctx.ctx_as_of_date,
                "rv_1d_bps": ctx.rv_1d_bps,
                "rv_5d_bps": ctx.rv_5d_bps,
                "rv_22d_bps": ctx.rv_22d_bps,
                "signed_ret_1d_bps": ctx.signed_ret_1d_bps,
                "prev_day_vix": ctx.prev_day_vix,
                "vix_20d_mean": ctx.vix_20d_mean,
                "tod_rv_1h_medians": {str(k): v for k, v in ctx.tod_rv_1h_medians.items()},
                "tod_rng_1h_medians": {str(k): v for k, v in ctx.tod_rng_1h_medians.items()},
            }
            if ctx is not None
            else None
        ),
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def load_intraday_model(path: str | Path) -> IntradayBarrierModel:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rc = raw.get("daily_ctx")
    ctx = (
        IntradayDailyContext(
            rv_1d_bps=float(rc["rv_1d_bps"]),
            rv_5d_bps=float(rc["rv_5d_bps"]),
            rv_22d_bps=float(rc["rv_22d_bps"]),
            signed_ret_1d_bps=float(rc["signed_ret_1d_bps"]),
            prev_day_vix=float(rc["prev_day_vix"]),
            vix_20d_mean=float(rc["vix_20d_mean"]),
            tod_rv_1h_medians={int(k): float(v) for k, v in rc["tod_rv_1h_medians"].items()},
            tod_rng_1h_medians={int(k): float(v) for k, v in rc["tod_rng_1h_medians"].items()},
            ctx_as_of_date=str(rc.get("ctx_as_of_date", "")),
        )
        if isinstance(rc, Mapping)
        else None
    )
    return IntradayBarrierModel(
        feature_names=tuple(str(x) for x in raw["feature_names"]),
        medians=tuple(float(x) for x in raw["medians"]),
        means=tuple(float(x) for x in raw["means"]),
        stds=tuple(float(x) for x in raw["stds"]),
        ridge_coef=tuple(float(x) for x in raw["ridge_coef"]),
        ridge_intercept=float(raw["ridge_intercept"]),
        ridge_res_var=float(raw["ridge_res_var"]),
        barrier_kappa=float(raw["barrier_kappa"]),
        res_coef=tuple(float(x) for x in raw["res_coef"]),
        res_intercept=float(raw["res_intercept"]),
        threshold_bps=float(raw["threshold_bps"]),
        cutoff=float(raw["cutoff"]),
        train_end_date=str(raw["train_end_date"]),
        train_rows=int(raw["train_rows"]),
        train_days=int(raw["train_days"]),
        base_rate=float(raw["base_rate"]),
        daily_ctx=ctx,
        schema_version=int(raw.get("schema_version", 1)),
    )
