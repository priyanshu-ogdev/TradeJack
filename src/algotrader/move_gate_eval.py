"""Pure-stdlib calibration, Adaptive Conformal Inference (ACI), and sliced eval helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

_Z_80 = 1.2815515655446004
_Z_90 = 1.6448536269514722


@dataclass(frozen=True, slots=True)
class CalibrationDiagnostics:
    """Proper scoring rules and reliability diagnostics for binary probabilities."""

    log_loss: float
    brier_model: float
    brier_climatology: float
    brier_skill_climatology: float
    ece: float
    mce: float


@dataclass(frozen=True, slots=True)
class ConformalIntervalStats:
    """Causal online Adaptive Conformal Inference (ACI) summary in bps."""

    target_coverage: float
    coverage: float
    mean_width_bps: float
    final_alpha: float
    recent_coverage: float


@dataclass(frozen=True, slots=True)
class SliceEval:
    """Out-of-sample classification quality for one regime slice (e.g. expiry vs regular)."""

    label: str
    count: int
    base_rate: float
    roc_auc: float
    brier_model: float
    brier_climatology: float
    brier_skill_climatology: float
    trade_rate: float
    precision: float
    tp: int
    fp: int


def compute_calibration_diagnostics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    n_bins: int = 10,
) -> CalibrationDiagnostics:
    """Compute Log-Loss, Brier vs ex-post climatology, and binned ECE/MCE."""
    n = len(y_true)
    if n == 0 or n != len(y_prob) or n_bins < 2:
        raise ValueError("y_true/y_prob must be non-empty equal lengths and n_bins >= 2")
    eps = 1e-12
    ll = 0.0
    brier_m = 0.0
    y_bar = sum(y_true) / n
    brier_c = y_bar * (1.0 - y_bar)
    bin_counts = [0] * n_bins
    bin_p_sum = [0.0] * n_bins
    bin_y_sum = [0.0] * n_bins
    for yt, yp_raw in zip(y_true, y_prob, strict=True):
        yp = min(max(yp_raw, eps), 1.0 - eps)
        ll += -(yt * math.log(yp) + (1 - yt) * math.log(1.0 - yp))
        brier_m += (yp_raw - yt) ** 2
        idx = min(n_bins - 1, max(0, int(yp_raw * n_bins)))
        bin_counts[idx] += 1
        bin_p_sum[idx] += yp_raw
        bin_y_sum[idx] += yt
    brier_m /= n
    ece = 0.0
    mce = 0.0
    for cnt, p_sum, y_sum in zip(bin_counts, bin_p_sum, bin_y_sum, strict=True):
        if cnt == 0:
            continue
        gap = abs((p_sum / cnt) - (y_sum / cnt))
        ece += (cnt / n) * gap
        if gap > mce:
            mce = gap
    return CalibrationDiagnostics(
        log_loss=ll / n,
        brier_model=brier_m,
        brier_climatology=brier_c,
        brier_skill_climatology=(1.0 - brier_m / brier_c) if brier_c > 0.0 else 0.0,
        ece=ece,
        mce=mce,
    )


def _quantile_sorted(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    qc = min(max(q, 0.0), 1.0)
    pos = qc * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(vals) - 1, lo + 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def evaluate_lognormal_aci_intervals(
    actual_bps: Sequence[float],
    pred_mu_log: Sequence[float],
    pred_sigma_log: Sequence[float],
    *,
    alpha: float = 0.10,
    gamma: float = 0.05,
    window: int = 250,
    recent_tail: int = 250,
) -> ConformalIntervalStats:
    """Evaluate causal online ACI multiplicative intervals around parametric LogNormal forecasts."""
    n = len(actual_bps)
    if n == 0 or n != len(pred_mu_log) or n != len(pred_sigma_log):
        raise ValueError("actual_bps, pred_mu_log, pred_sigma_log must have equal non-empty length")
    if not (0.0 < alpha < 1.0) or not (0.0 < gamma <= 0.5) or window < 10:
        raise ValueError("Invalid ACI parameters")
    scores: list[float] = []
    alpha_t = alpha
    covered_flags: list[int] = []
    widths: list[float] = []
    z_ref = _Z_90 if alpha <= 0.12 else _Z_80
    for act, mu, sig in zip(actual_bps, pred_mu_log, pred_sigma_log, strict=True):
        safe_sig = max(sig, 1e-3)
        if len(scores) >= 20:
            hist = sorted(scores[-window:])
            q_scale = _quantile_sorted(hist, 1.0 - alpha_t)
        else:
            q_scale = z_ref
        lo = math.exp(min(max(mu - q_scale * safe_sig, -20.0), math.log(2000.0)))
        hi = math.exp(min(max(mu + q_scale * safe_sig, -20.0), math.log(2000.0)))
        hit = 1 if (lo <= act <= hi) else 0
        covered_flags.append(hit)
        widths.append(hi - lo)
        err = 1 - hit
        alpha_t = min(max(alpha_t + gamma * (alpha - err), 0.005), 0.50)
        y_log = math.log(max(act, 1.0))
        scores.append(abs(y_log - mu) / safe_sig)
    tail = covered_flags[-recent_tail:] if len(covered_flags) > recent_tail else covered_flags
    return ConformalIntervalStats(
        target_coverage=1.0 - alpha,
        coverage=sum(covered_flags) / n,
        mean_width_bps=sum(widths) / n,
        final_alpha=alpha_t,
        recent_coverage=sum(tail) / len(tail),
    )


def compute_lognormal_quantiles(mu_log: float, sigma_log: float) -> tuple[float, float, float]:
    """Return (q50_bps, q80_bps, q90_bps) under log-normal residual variance."""
    safe_sig = max(sigma_log, 0.0)
    cap = math.log(2000.0)
    q50 = math.exp(min(max(mu_log, -20.0), cap))
    q80 = math.exp(min(max(mu_log + 0.8416212335729143 * safe_sig, -20.0), cap))
    q90 = math.exp(min(max(mu_log + _Z_80 * safe_sig, -20.0), cap))
    return q50, q80, q90


def compute_slice_eval(
    label: str,
    y_true: Sequence[int],
    y_prob: Sequence[float],
    cutoff: float,
    roc_auc_fn: Callable[[Sequence[int], Sequence[float]], float],
) -> SliceEval:
    """Compute OOS summary metrics for a subset of predictions."""
    n = len(y_true)
    if n == 0:
        return SliceEval(label, 0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
    y_bar = sum(y_true) / n
    brier_c = y_bar * (1.0 - y_bar)
    brier_m = sum((p - y) ** 2 for p, y in zip(y_prob, y_true, strict=True)) / n
    tp = sum(1 for p, y in zip(y_prob, y_true, strict=True) if p >= cutoff and y == 1)
    fp = sum(1 for p, y in zip(y_prob, y_true, strict=True) if p >= cutoff and y == 0)
    trades = tp + fp
    return SliceEval(
        label=label,
        count=n,
        base_rate=y_bar,
        roc_auc=roc_auc_fn(y_true, y_prob),
        brier_model=brier_m,
        brier_climatology=brier_c,
        brier_skill_climatology=(1.0 - brier_m / brier_c) if brier_c > 0.0 else 0.0,
        trade_rate=trades / n,
        precision=(tp / trades) if trades else 0.0,
        tp=tp,
        fp=fp,
    )
