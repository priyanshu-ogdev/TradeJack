from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone

import pytest
from conftest import make_test_master

from algotrader import cli
from algotrader.move_gate import (
    BSE_TRADING_HOLIDAYS_2026_2027,
    DaySample,
    compute_strangle_breakeven_metrics,
    evaluate_nested_oos_cutoff,
    is_sensex_weekly_expiry_day,
)

_IST = timezone(timedelta(hours=5, minutes=30))


def test_bse_holiday_shifted_weekly_expiries() -> None:
    # 2026-03-26 Thu (Ram Navami) shifts expiry to Wed 2026-03-25
    assert date(2026, 3, 26) in BSE_TRADING_HOLIDAYS_2026_2027
    assert is_sensex_weekly_expiry_day(date(2026, 3, 26)) is False
    assert is_sensex_weekly_expiry_day(date(2026, 3, 25)) is True

    # 2026-05-28 Thu (Bakri Id) shifts expiry to Wed 2026-05-27
    assert is_sensex_weekly_expiry_day(date(2026, 5, 28)) is False
    assert is_sensex_weekly_expiry_day(date(2026, 5, 27)) is True

    # 2027-04-14 Wed (Ambedkar Jayanti) + 2027-04-15 Thu (Ram Navami) -> Tue 2027-04-13
    assert is_sensex_weekly_expiry_day(date(2027, 4, 15)) is False
    assert is_sensex_weekly_expiry_day(date(2027, 4, 14)) is False
    assert is_sensex_weekly_expiry_day(date(2027, 4, 13)) is True

    # Regular Thursday before Diwali Laxmi Pujan (Fri 2027-10-29 Muhurat) stays Thu
    assert is_sensex_weekly_expiry_day(date(2027, 10, 28)) is True

    # Sanity: every holiday in set falls on a weekday
    assert all(d.weekday() < 5 for d in BSE_TRADING_HOLIDAYS_2026_2027)


def test_compute_strangle_breakeven_metrics() -> None:
    # ATM straddle fallback when strikes omitted: 400 / 80000 = 50.0 bps
    prem_bps, ratio = compute_strangle_breakeven_metrics(8_000_000, 20_000, 20_000, 80.0)
    assert math.isclose(prem_bps, 50.0, rel_tol=1e-9)
    assert math.isclose(ratio, 0.625, rel_tol=1e-9)

    # Full OTM strangle breakeven includes strike offset + round-trip charges per share
    # 500 + 400 + (10000 / 20 / 100 = 5.0) = 905 pts -> 113.125 bps on 80,000 spot
    sbe_bps, sbe_ratio = compute_strangle_breakeven_metrics(
        8_000_000,
        20_000,
        20_000,
        80.0,
        ce_strike_paise=8_050_000,
        pe_strike_paise=7_950_000,
        round_trip_charges_paise=10_000,
        qty_per_leg=20,
    )
    assert math.isclose(sbe_bps, 113.125, rel_tol=1e-6)
    assert math.isclose(sbe_ratio, 113.125 / 80.0, rel_tol=1e-6)

    assert compute_strangle_breakeven_metrics(0, 20_000, 20_000, 80.0) == (0.0, 0.0)
    prem_only, ratio_zero = compute_strangle_breakeven_metrics(8_000_000, 20_000, 20_000, 0.0)
    assert math.isclose(prem_only, 50.0, rel_tol=1e-9)
    assert ratio_zero == 0.0


def test_balanced_strangle_spread_filter_skips_wide_nudge() -> None:
    master = make_test_master()
    expiry = date(2026, 12, 17)
    spot = 8_000_000
    base_ce, base_pe = master.select_strangle_contracts(expiry, spot, "points", 500.0)
    # Build LTP map where base pair is skewed (CE=100, PE=50) and adjacent CE nudge is equal
    # (50, 50), so without spread filter it would nudge CE outward; make that nudge wide-spread!
    near_tokens = master.tokens_near_spot(expiry, spot, band_paise=150_000)
    ltp_map = dict.fromkeys(near_tokens, 5_000)
    ltp_map[base_ce.token] = 10_000
    ltp_map[base_pe.token] = 5_000

    # All non-base CE strikes have a huge 4000 bps spread
    ba_map: dict[str, tuple[int, int]] = {
        base_ce.token: (9_950, 10_050),
        base_pe.token: (4_950, 5_050),
    }
    for tok in near_tokens:
        if tok not in ba_map:
            ba_map[tok] = (4_000, 6_000)

    sel_ce, sel_pe = master.select_balanced_strangle_contracts(
        expiry,
        spot,
        "points",
        500.0,
        ltp_map,
        max_adjust_steps=2,
        max_skew_bps=2_000,
        bid_ask_by_token=ba_map,
        max_spread_bps=500,
    )
    assert sel_ce.token == base_ce.token
    assert sel_pe.token == base_pe.token


def test_cli_separate_default_ledgers_and_nested_oos_cutoff() -> None:
    parser = cli.build_parser()
    paper_args = parser.parse_args(["paper-live"])
    live_args = parser.parse_args(["trade", "--mode", "live"])
    tax_args = parser.parse_args(["tax-report"])
    assert paper_args.ledger is None
    assert live_args.ledger is None
    assert tax_args.ledger == "data/tradejack_ledger.jsonl"

    # Nested OOS cutoff selection produces valid confusion counts without lookahead error
    samples: list[DaySample] = []
    start = date(2025, 1, 2)
    for i in range(420):
        d = start + timedelta(days=i)
        strong = (i % 2) == 0
        feats = tuple([1.0 if strong else -1.0] * 13)
        samples.append(
            DaySample(
                trade_date=d,
                weekday=d.weekday(),
                entry_spot=80_000.0,
                features=feats,
                max_excursion_bps=90.0 if strong else 20.0,
                range_bps=100.0 if strong else 30.0,
                net_close_abs_bps=70.0 if strong else 10.0,
            )
        )
    cut, metrics = evaluate_nested_oos_cutoff(
        samples, 50, cutoffs=(0.45, 0.55, 0.65), min_train_days=120, test_step_days=60
    )
    assert cut in (0.45, 0.55, 0.65)
    assert metrics.tp + metrics.fp + metrics.tn + metrics.fn > 0
    assert metrics.precision >= 0.90

    with pytest.raises(ValueError, match="cutoffs must be non-empty"):
        evaluate_nested_oos_cutoff(samples, 50, cutoffs=())

    # Transition week 2024-12-30..2025-01-03 (Fri->Tue regime shift) must not drop expiry day
    assert is_sensex_weekly_expiry_day(date(2025, 1, 3)) is True

    # Guard unused import note: ensure aware IST date helper matches
    assert datetime(2026, 3, 25, 9, 15, tzinfo=_IST).date() == date(2026, 3, 25)
