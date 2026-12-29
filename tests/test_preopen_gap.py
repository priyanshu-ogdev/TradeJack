from __future__ import annotations

import pytest

from algotrader.preopen import (
    PreOpenSample,
    extract_bse_feed_time,
    format_paise,
    format_preopen_report,
    parse_bse_market_snapshot,
    summarize_preopen_samples,
)


def _sample(
    sec: int,
    ltp_paise: int,
    prev_close_paise: int = 8_251_908,
    *,
    open_paise: int = 8_219_813,
    high_paise: int = 8_257_064,
    low_paise: int = 8_186_440,
    net_change_paise: int = 0,
) -> PreOpenSample:
    return PreOpenSample(
        ist_sec_of_day=sec,
        ltp_paise=ltp_paise,
        open_paise=open_paise,
        high_paise=high_paise,
        low_paise=low_paise,
        prev_close_paise=prev_close_paise,
        net_change_paise=net_change_paise,
    )


def test_empty_samples_returns_insufficient_defaults() -> None:
    report = summarize_preopen_samples([])
    assert report.sample_count == 0
    assert report.prev_close_paise == 0
    assert report.first_ltp_paise == 0
    assert report.last_ltp_paise == 0
    assert report.high_paise == 0
    assert report.low_paise == 0
    assert report.gap_paise == 0
    assert report.gap_bps == 0
    assert report.range_bps == 0
    assert report.drift_from_first_bps == 0
    assert report.direction == "FLAT"
    assert report.stability == "INSUFFICIENT"
    assert report.recommended_ws_band_pts == 2500
    assert report.strike_center_paise == 0
    assert report.wait_before_entry_sec == 60


def test_non_positive_ltp_samples_ignored() -> None:
    report = summarize_preopen_samples([_sample(32_400, 0), _sample(32_402, -100)])
    assert report.sample_count == 0
    assert report.stability == "INSUFFICIENT"


def test_single_valid_sample_is_insufficient_but_computes_gap() -> None:
    report = summarize_preopen_samples([_sample(32_449, 8_324_961, 8_251_908)])
    assert report.sample_count == 1
    assert report.gap_paise == 73_053
    assert report.gap_bps == 88
    assert report.range_bps == 0
    assert report.drift_from_first_bps == 0
    assert report.direction == "GAP_UP"
    assert report.stability == "INSUFFICIENT"
    assert report.strike_center_paise == 8_320_000
    assert report.recommended_ws_band_pts == 3000
    assert report.wait_before_entry_sec == 60


def test_gap_up_settled_uses_sampled_ltps_not_stale_ohlc() -> None:
    # Live 2026-12-29 observation: API open/high/low are stale previous-day values.
    samples = [
        _sample(32_449, 8_324_961, 8_251_908, net_change_paise=73_053),
        _sample(32_455, 8_326_015, 8_251_908, net_change_paise=74_107),
        _sample(32_460, 8_325_500, 8_251_908, net_change_paise=73_592),
    ]
    report = summarize_preopen_samples(samples)
    assert report.sample_count == 3
    assert report.first_ltp_paise == 8_324_961
    assert report.last_ltp_paise == 8_325_500
    # Must match sampled LTP range, NOT stale high=8_257_064 / low=8_186_440.
    assert report.high_paise == 8_326_015
    assert report.low_paise == 8_324_961
    assert report.gap_paise == 73_592
    assert report.gap_bps == 89
    assert report.range_bps == 1
    assert report.drift_from_first_bps == 0
    assert report.direction == "GAP_UP"
    assert report.stability == "SETTLED"
    assert report.strike_center_paise == 8_330_000
    assert report.recommended_ws_band_pts == 3000
    assert report.wait_before_entry_sec == 0


def test_gap_down_choppy() -> None:
    # Prev close 80,000.00; swings from 79,500.00 to 78,900.00 (600 pts = 75 bps range)
    samples = [
        _sample(32_400, 7_950_000, 8_000_000),
        _sample(32_410, 7_890_000, 8_000_000),
        _sample(32_420, 7_920_000, 8_000_000),
    ]
    report = summarize_preopen_samples(samples)
    assert report.gap_paise == -80_000
    assert report.gap_bps == -100
    assert report.range_bps == 75
    assert report.drift_from_first_bps == -37
    assert report.direction == "GAP_DOWN"
    assert report.stability == "CHOPPY"
    assert report.recommended_ws_band_pts == 3000
    assert report.strike_center_paise == 7_920_000
    assert report.wait_before_entry_sec == 30


def test_flat_and_zero_prev_close_and_exact_thresholds() -> None:
    flat_samples = [_sample(32_400, 8_008_000, 8_000_000), _sample(32_405, 8_012_000, 8_000_000)]
    flat_report = summarize_preopen_samples(flat_samples)
    assert flat_report.gap_bps == 15
    assert flat_report.direction == "FLAT"
    assert flat_report.stability == "SETTLED"

    zero_gap = summarize_preopen_samples(
        [_sample(32_400, 8_000_000, 8_000_000), _sample(32_405, 8_000_000, 8_000_000)],
        gap_threshold_bps=0,
    )
    assert zero_gap.direction == "FLAT"

    no_prev = summarize_preopen_samples(
        [_sample(32_400, 8_000_000, 0), _sample(32_405, 8_040_000, 0)]
    )
    assert no_prev.prev_close_paise == 0
    assert no_prev.gap_paise == 0
    assert no_prev.gap_bps == 0
    assert no_prev.range_bps == 50
    assert no_prev.direction == "FLAT"
    assert no_prev.stability == "CHOPPY"

    # Exact +20 bps and -20 bps boundaries trigger GAP_UP / GAP_DOWN
    up = summarize_preopen_samples(
        [_sample(1, 8_016_000, 8_000_000), _sample(2, 8_016_000, 8_000_000)]
    )
    down = summarize_preopen_samples(
        [_sample(1, 7_984_000, 8_000_000), _sample(2, 7_984_000, 8_000_000)]
    )
    assert up.direction == "GAP_UP"
    assert down.direction == "GAP_DOWN"


@pytest.mark.parametrize(
    ("gap_paise", "expected_band"),
    [
        (0, 2500),
        (50_000, 2500),
        (50_001, 3000),
        (80_000, 3000),
        (-80_000, 3000),
        (-120_000, 3500),
        (160_000, 4000),
    ],
)
def test_recommended_ws_band_expands_on_large_gaps(gap_paise: int, expected_band: int) -> None:
    prev = 8_000_000
    ltp = prev + gap_paise
    report = summarize_preopen_samples([_sample(1, ltp, prev), _sample(2, ltp, prev)])
    assert report.recommended_ws_band_pts == expected_band


def test_prev_close_carried_over_when_later_sample_lacks_close() -> None:
    samples = [
        _sample(1, 8_080_000, 8_000_000),
        _sample(2, 8_082_000, 0),
    ]
    report = summarize_preopen_samples(samples)
    assert report.prev_close_paise == 8_000_000
    assert report.gap_paise == 82_000
    assert report.direction == "GAP_UP"


def test_invalid_thresholds_raise() -> None:
    with pytest.raises(ValueError, match="gap_threshold_bps"):
        summarize_preopen_samples([], gap_threshold_bps=-1)
    with pytest.raises(ValueError, match="choppy_range_bps"):
        summarize_preopen_samples([], choppy_range_bps=-1)


def test_parse_bse_market_snapshot_valid_and_decimal_precision() -> None:
    resp: dict[str, object] = {
        "status": True,
        "message": "SUCCESS",
        "data": {
            "fetched": [
                {
                    "exchange": "BSE",
                    "symbolToken": "99999999",
                    "ltp": 1234.56,
                },
                {
                    "exchange": "BSE",
                    "symbolToken": "99919000",
                    "ltp": 83249.61,
                    "open": "82,198.13",
                    "high": 82570.64,
                    "low": 81864.4,
                    "close": "82519.08",
                    "netChange": -730.535,
                    "exchFeedTime": "29-Dec-2026 09:00:49",
                },
            ],
            "unfetched": [],
        },
    }
    sample = parse_bse_market_snapshot(resp, 32_449)
    assert sample is not None
    assert sample.ist_sec_of_day == 32_449
    assert sample.ltp_paise == 8_324_961
    assert sample.open_paise == 8_219_813
    assert sample.high_paise == 8_257_064
    assert sample.low_paise == 8_186_440
    assert sample.prev_close_paise == 8_251_908
    # Decimal half-up rounding on -730.535 -> -73054 paise
    assert sample.net_change_paise == -73_054
    assert extract_bse_feed_time(resp) == "29-Dec-2026 09:00:49"


@pytest.mark.parametrize(
    "bad_resp",
    [
        {},
        {"status": False, "data": {"fetched": [{"symbolToken": "99919000", "ltp": 83000}]}},
        {"status": True, "data": None},
        {"status": True, "data": {"fetched": "bad"}},
        {"status": True, "data": {"fetched": []}},
        {"status": True, "data": {"fetched": [{"symbolToken": "12345", "ltp": 83000}]}},
        {"status": True, "data": {"fetched": [{"symbolToken": "99919000", "ltp": 0}]}},
        {"status": True, "data": {"fetched": [{"symbolToken": "99919000", "ltp": -10.5}]}},
        {"status": True, "data": {"fetched": [{"symbolToken": "99919000", "ltp": "NaN"}]}},
        {"status": True, "data": {"fetched": [{"symbolToken": "99919000", "ltp": True}]}},
    ],
)
def test_parse_bse_market_snapshot_rejects_malformed(bad_resp: dict[str, object]) -> None:
    assert parse_bse_market_snapshot(bad_resp, 32_400) is None
    if bad_resp.get("status") is not True or not isinstance(bad_resp.get("data"), dict):
        assert extract_bse_feed_time(bad_resp) == ""


def test_format_paise_and_format_preopen_report() -> None:
    assert format_paise(0) == "0.00"
    assert format_paise(73_053, signed=True) == "+730.53"
    assert format_paise(-73_053, signed=True) == "-730.53"

    report = summarize_preopen_samples(
        [
            _sample(32_449, 8_324_961, 8_251_908),
            _sample(32_455, 8_325_500, 8_251_908),
        ]
    )
    text = format_preopen_report(report)
    assert text == "\n".join(
        [
            "samples=2",
            "prev_close_inr=82519.08",
            "first_ltp_inr=83249.61",
            "last_ltp_inr=83255.00",
            "high_inr=83255.00",
            "low_inr=83249.61",
            "gap_pts=+735.92",
            "gap_bps=+89",
            "range_bps=0",
            "drift_from_first_bps=+0",
            "direction=GAP_UP",
            "stability=SETTLED",
            "strike_center=83300",
            "recommended_ws_band_pts=3000",
            "wait_before_entry_sec=0",
        ]
    )
