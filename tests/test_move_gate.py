from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from algotrader.move_gate import (
    Bar5m,
    build_daily_samples,
    evaluate_walk_forward_threshold,
    evaluate_walk_forward_variance,
)

_IST = timezone(timedelta(hours=5, minutes=30))


def _make_day_bars(
    d: date,
    base: float,
    or5_move: float,
    fwd_move: float,
    afternoon_spike: float = 0.0,
) -> list[Bar5m]:
    bars: list[Bar5m] = []
    for idx in range(75):
        total_min = 9 * 60 + 15 + idx * 5
        h, m = divmod(total_min, 60)
        ts = datetime(d.year, d.month, d.day, h, m, tzinfo=_IST)
        if idx == 0:
            bars.append(Bar5m(ts, base, base + or5_move, base - or5_move * 0.5, base + or5_move))
        elif h >= 13 and afternoon_spike > 0:
            bars.append(Bar5m(ts, base, base + afternoon_spike, base - 5.0, base))
        else:
            bars.append(Bar5m(ts, base, base + fwd_move, base - fwd_move * 0.4, base + 1.0))
    return bars


def test_skip_friday_preserves_monday_features_and_thursday_noon_cutoff() -> None:
    bars: list[Bar5m] = []
    start = date(2026, 1, 5)  # Monday
    for offset in range(40):
        d = start + timedelta(days=offset)
        if d.weekday() >= 5:
            continue
        # Thursday has a huge 13:00 afternoon spike -> MUST NOT leak into <=12:00 label!
        spike = 2000.0 if d.weekday() == 3 else 0.0
        bars.extend(
            _make_day_bars(d, base=80_000.0, or5_move=50.0, fwd_move=100.0, afternoon_spike=spike)
        )

    samples = build_daily_samples(bars, skip_weekdays=(4,))
    assert samples
    assert all(s.weekday != 4 for s in samples)
    thu = [s for s in samples if s.weekday == 3]
    assert thu and all(s.max_excursion_bps < 50.0 for s in thu)


def test_walk_forward_logistic_and_ridge_separate_regimes() -> None:
    bars: list[Bar5m] = []
    start = date(2025, 1, 6)
    day_idx = 0
    for offset in range(260):
        d = start + timedelta(days=offset)
        if d.weekday() >= 5:
            continue
        # Alternating quiet vs volatile days with strong causal opening-range signal
        volatile = (day_idx % 2) == 0
        or5 = 250.0 if volatile else 25.0
        fwd = 650.0 if volatile else 90.0
        bars.extend(_make_day_bars(d, base=80_000.0, or5_move=or5, fwd_move=fwd))
        day_idx += 1

    samples = build_daily_samples(bars, skip_weekdays=(4,))
    ev = evaluate_walk_forward_threshold(
        samples, threshold_bps=50, min_train_days=60, test_step_days=20, purge_days=2
    )
    assert ev.roc_auc > 0.90
    assert ev.brier_model < ev.brier_base

    vr = evaluate_walk_forward_variance(samples, min_train_days=60, test_step_days=20, purge_days=2)
    assert vr.corr > 0.80
    assert vr.mae_bps < vr.mae_rv20_baseline_bps
