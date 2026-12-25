from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

FEATURE_NAMES: tuple[str, ...] = (
    "abs_open_gap_bps",
    "or5_range_bps",
    "or5_body_ratio",
    "prev_range_bps",
    "prev_abs_ret_bps",
    "rv_5d_bps",
    "rv_20d_bps",
    "vol_compression",
    "or5_vs_rv20",
    "prev_close_edge",
    "is_expiry_day",
    "is_monday",
    "is_friday",
)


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


@dataclass(frozen=True, slots=True)
class VarianceRegressionEval:
    """Out-of-sample Ridge regression metrics predicting expected log-excursion."""

    total_oos_days: int
    mean_actual_bps: float
    mean_pred_bps: float
    mae_bps: float
    mae_rv20_baseline_bps: float
    corr: float


def load_5m_bars_csv(path: str | Path) -> list[Bar5m]:
    """Load deduplicated historical Sensex 5-minute OHLC bars from CSV."""
    bars: list[Bar5m] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for rec in csv.DictReader(handle):
            ts = datetime.fromisoformat(rec["timestamp"].strip())
            o = float(rec["open"])
            h = float(rec["high"])
            lo = float(rec["low"])
            c = float(rec["close"])
            if o > 0 and h >= lo > 0 and c > 0:
                bars.append(Bar5m(ts, o, h, lo, c))
    bars.sort(key=lambda b: b.ts_ist)
    return bars


def _day_summary(bars: list[Bar5m]) -> tuple[float, float, float, float, float]:
    d_open = bars[0].open
    d_high = max(b.high for b in bars)
    d_low = min(b.low for b in bars)
    d_close = bars[-1].close
    d_range_bps = ((d_high - d_low) / d_close) * 10_000.0
    return d_open, d_high, d_low, d_close, d_range_bps


def _build_features(
    trade_d: date,
    or5: Bar5m,
    history: list[tuple[float, float, float, float, float]],
) -> tuple[float, ...]:
    _, prev_h, prev_l, prev_c, prev_rng_bps = history[-1]
    prev2_c = history[-2][3]
    rv_5d = sum(h[4] for h in history[-5:]) / 5.0
    rv_20d = sum(h[4] for h in history[-20:]) / 20.0
    abs_gap_bps = abs(or5.open - prev_c) / prev_c * 10_000.0
    or5_rng = or5.high - or5.low
    or5_rng_bps = (or5_rng / or5.open) * 10_000.0
    or5_body = abs(or5.close - or5.open) / max(or5_rng, 1e-6)
    prev_abs_ret_bps = abs(prev_c - prev2_c) / prev2_c * 10_000.0
    prev_rng = max(prev_h - prev_l, 1e-6)
    prev_close_edge = abs(2.0 * ((prev_c - prev_l) / prev_rng) - 1.0)
    return (
        abs_gap_bps,
        or5_rng_bps,
        or5_body,
        prev_rng_bps,
        prev_abs_ret_bps,
        rv_5d,
        rv_20d,
        rv_5d / max(rv_20d, 1e-6),
        or5_rng_bps / max(rv_20d, 1e-6),
        prev_close_edge,
        1.0 if trade_d.weekday() == 3 else 0.0,
        1.0 if trade_d.weekday() == 0 else 0.0,
        1.0 if trade_d.weekday() == 4 else 0.0,
    )


def build_daily_samples(
    bars: Sequence[Bar5m],
    *,
    skip_weekdays: tuple[int, ...] = (4,),
    expiry_exit_hhmm: tuple[int, int] = (12, 0),
    regular_exit_hhmm: tuple[int, int] = (15, 10),
) -> list[DaySample]:
    """Build strictly causal 09:20 IST samples (default skips Friday cycle-open day).

    Skipped weekdays remain inside the prior-day history window so Monday features
    accurately reflect Friday's gap, range, and realized volatility.
    """
    by_day: dict[date, list[Bar5m]] = {}
    for bar in bars:
        by_day.setdefault(bar.ts_ist.date(), []).append(bar)

    history: list[tuple[float, float, float, float, float]] = []
    samples: list[DaySample] = []
    for trade_d in sorted(by_day.keys()):
        day_bars = sorted(by_day[trade_d], key=lambda b: b.ts_ist)
        if len(day_bars) < 10:
            continue
        or5 = next((b for b in day_bars if (b.ts_ist.hour, b.ts_ist.minute) == (9, 15)), None)
        if or5 is not None and len(history) >= 20 and trade_d.weekday() not in skip_weekdays:
            exit_h, exit_m = expiry_exit_hhmm if trade_d.weekday() == 3 else regular_exit_hhmm
            end_min = exit_h * 60 + exit_m
            # 5m bar starting at HH:MM ends 5 minutes later, so include start < end_min.
            fwd = [
                b
                for b in day_bars
                if 9 * 60 + 20 <= (b.ts_ist.hour * 60 + b.ts_ist.minute) < end_min
            ]
            if fwd:
                entry = fwd[0].open
                hi = max(b.high for b in fwd)
                lo = min(b.low for b in fwd)
                ex_close = fwd[-1].close
                max_exc = max(hi - entry, entry - lo) / entry * 10_000.0
                rng_bps = ((hi - lo) / entry) * 10_000.0
                net_abs = abs(ex_close - entry) / entry * 10_000.0
                samples.append(
                    DaySample(
                        trade_date=trade_d,
                        weekday=trade_d.weekday(),
                        entry_spot=entry,
                        features=_build_features(trade_d, or5, history),
                        max_excursion_bps=max_exc,
                        range_bps=rng_bps,
                        net_close_abs_bps=net_abs,
                    )
                )
        history.append(_day_summary(day_bars))
    return samples


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _solve_linear(mat: list[list[float]], rhs: list[float]) -> list[float]:
    n = len(rhs)
    aug = [[*mat[i], rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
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


def fit_logistic_l2(
    x_rows: Sequence[Sequence[float]],
    y_vals: Sequence[int],
    *,
    l2_reg: float = 10.0,
    max_iter: int = 25,
) -> tuple[float, list[float]]:
    """Fit unweighted L2-regularized Logistic Regression via damped Newton-Raphson."""
    d = len(x_rows[0])
    n = len(x_rows)
    p_bar = min(max(sum(y_vals) / n, 1e-4), 1.0 - 1e-4)
    bias = math.log(p_bar / (1.0 - p_bar))
    weights = [0.0] * d

    for _ in range(max_iter):
        grad = [0.0] * (d + 1)
        hess = [[0.0] * (d + 1) for _ in range(d + 1)]
        for i in range(n):
            xi = x_rows[i]
            z = bias + sum(weights[j] * xi[j] for j in range(d))
            pi = _sigmoid(z)
            err = pi - y_vals[i]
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
        step = _solve_linear(hess, grad)
        bias -= step[0]
        for j in range(d):
            weights[j] -= step[j + 1]
        if max(abs(s) for s in step) < 1e-6:
            break
    return bias, weights


def fit_ridge(
    x_rows: Sequence[Sequence[float]],
    y_vals: Sequence[float],
    *,
    l2_reg: float = 20.0,
) -> tuple[float, list[float]]:
    """Fit L2-regularized linear regression (unpenalized intercept)."""
    d = len(x_rows[0])
    n = len(x_rows)
    y_mean = sum(y_vals) / n
    mat = [[0.0] * d for _ in range(d)]
    rhs = [0.0] * d
    for i in range(n):
        xi = x_rows[i]
        yi = y_vals[i] - y_mean
        for j in range(d):
            rhs[j] += xi[j] * yi
            for k in range(d):
                mat[j][k] += xi[j] * xi[k]
    for j in range(d):
        mat[j][j] += l2_reg
    weights = _solve_linear(mat, rhs)
    return y_mean, weights


def compute_roc_auc(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Exact rank-based ROC-AUC handling tied scores."""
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

    n = len(y_oos)
    brier_m = sum((p - y) ** 2 for p, y in zip(p_oos, y_oos, strict=True)) / n
    brier_b = sum((p - y) ** 2 for p, y in zip(p_base_oos, y_oos, strict=True)) / n
    brier_o = sum((p - y) ** 2 for p, y in zip(p_or5_oos, y_oos, strict=True)) / n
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
    threshold_bps: int = 50,
    cutoff: float = 0.55,
    window_start: date,
    purge_days: int = 5,
    l2_reg: float = 10.0,
    ridge_l2: float = 20.0,
) -> tuple[list[DayAuditRow], ThresholdMetrics]:
    """Train strictly before window_start - purge_days and score every day >= window_start."""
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

    rows: list[DayAuditRow] = []
    y_true: list[int] = []
    y_prob: list[float] = []
    for st, xt in zip(test, x_te, strict=True):
        prob = _sigmoid(b_log + sum(w_log[j] * xt[j] for j in range(len(w_log))))
        pred_bps = math.exp(b_reg + sum(w_reg[j] * xt[j] for j in range(len(w_reg))))
        trade = prob >= cutoff
        y_true.append(1 if st.max_excursion_bps >= threshold_bps else 0)
        y_prob.append(prob)
        rows.append(
            DayAuditRow(
                trade_date=st.trade_date,
                weekday=_WEEKDAY_NAMES[st.weekday],
                entry_spot=st.entry_spot,
                or5_range_bps=st.features[1],
                rv_20d_bps=st.features[6],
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


def evaluate_walk_forward_variance(
    samples: Sequence[DaySample],
    *,
    min_train_days: int = 250,
    test_step_days: int = 60,
    purge_days: int = 5,
    l2_reg: float = 20.0,
) -> VarianceRegressionEval:
    """Purged expanding walk-forward Ridge regression on log(max_excursion_bps)."""
    actuals: list[float] = []
    preds: list[float] = []
    rv20_preds: list[float] = []

    cursor = min_train_days + purge_days
    while cursor < len(samples):
        train_end = cursor - purge_days
        test_end = min(cursor + test_step_days, len(samples))
        train = samples[:train_end]
        test = samples[cursor:test_end]
        x_tr_raw = [s.features for s in train]
        x_te_raw = [s.features for s in test]
        y_tr = [math.log(max(s.max_excursion_bps, 1.0)) for s in train]
        means, stds = _fit_scaler(x_tr_raw)
        bias, weights = fit_ridge(_transform(x_tr_raw, means, stds), y_tr, l2_reg=l2_reg)

        # Calibrate simple scalar factor from rv_20d -> mean(max_excursion) strictly on train
        rv_ratio = sum(s.max_excursion_bps for s in train) / max(
            sum(s.features[6] for s in train), 1e-6
        )
        for st, xt in zip(test, _transform(x_te_raw, means, stds), strict=True):
            actuals.append(st.max_excursion_bps)
            preds.append(math.exp(bias + sum(weights[j] * xt[j] for j in range(len(weights)))))
            rv20_preds.append(st.features[6] * rv_ratio)
        cursor = test_end

    n = len(actuals)
    mean_a = sum(actuals) / n
    mean_p = sum(preds) / n
    mae = sum(abs(a - p) for a, p in zip(actuals, preds, strict=True)) / n
    mae_rv = sum(abs(a - p) for a, p in zip(actuals, rv20_preds, strict=True)) / n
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


def score_live_day(
    history_bars: Sequence[Bar5m],
    trade_d: date,
    or5_bar: Bar5m,
    *,
    threshold_bps: int = 50,
    cutoff: float = 0.60,
    skip_weekdays: tuple[int, ...] = (),
    min_train_days: int = 250,
    l2_reg: float = 10.0,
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
    prior_bars = [b for b in history_bars if b.ts_ist.date() < trade_d]
    samples = build_daily_samples(prior_bars, skip_weekdays=skip_weekdays)
    if len(samples) < min_train_days:
        return LiveGateDecision(
            trade_date=trade_d,
            threshold_bps=threshold_bps,
            cutoff=cutoff,
            p_move=0.0,
            expected_excursion_bps=0.0,
            allow_trade=False,
            train_days=len(samples),
            reason="INSUFFICIENT_HISTORY",
        )
    by_day: dict[date, list[Bar5m]] = {}
    for b in prior_bars:
        by_day.setdefault(b.ts_ist.date(), []).append(b)
    sorted_days = sorted(by_day.keys())
    if len(sorted_days) < 20:
        return LiveGateDecision(
            trade_date=trade_d,
            threshold_bps=threshold_bps,
            cutoff=cutoff,
            p_move=0.0,
            expected_excursion_bps=0.0,
            allow_trade=False,
            train_days=len(samples),
            reason="INSUFFICIENT_RECENT_DAYS",
        )
    day_hist = [_day_summary(by_day[d]) for d in sorted_days[-20:]]
    feat_today = _build_features(trade_d, or5_bar, day_hist)

    x_tr_raw = [s.features for s in samples]
    y_cls = [1 if s.max_excursion_bps >= threshold_bps else 0 for s in samples]
    y_reg = [math.log(max(s.max_excursion_bps, 1.0)) for s in samples]
    means, stds = _fit_scaler(x_tr_raw)
    x_tr = _transform(x_tr_raw, means, stds)
    x_te = _transform([feat_today], means, stds)[0]

    bias_c, w_c = fit_logistic_l2(x_tr, y_cls, l2_reg=l2_reg)
    p_move = _sigmoid(bias_c + sum(w_c[j] * x_te[j] for j in range(len(w_c))))
    bias_r, w_r = fit_ridge(x_tr, y_reg, l2_reg=20.0)
    exp_bps = math.exp(bias_r + sum(w_r[j] * x_te[j] for j in range(len(w_r))))
    allow = p_move >= cutoff
    return LiveGateDecision(
        trade_date=trade_d,
        threshold_bps=threshold_bps,
        cutoff=cutoff,
        p_move=p_move,
        expected_excursion_bps=exp_bps,
        allow_trade=allow,
        train_days=len(samples),
        reason="GATE_PASS" if allow else "GATE_BELOW_CUTOFF",
    )
