from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Literal

SENSEX_SPOT_TOKEN = "99919000"  # noqa: S105

GapDirection = Literal["GAP_UP", "GAP_DOWN", "FLAT"]
GapStability = Literal["SETTLED", "CHOPPY", "INSUFFICIENT"]

_PAISE_PER_POINT = 100
_BPS_SCALE = 10_000
_STRIKE_STEP_PAISE = 10_000  # 100 Sensex index points
_MIN_WS_BAND_PTS = 2500
_WS_BAND_BUFFER_PTS = 2000
_WS_BAND_STEP_PTS = 500
_WAIT_SETTLED_SEC = 0
_WAIT_CHOPPY_SEC = 30
_WAIT_INSUFFICIENT_SEC = 60


@dataclass(frozen=True, slots=True)
class PreOpenSample:
    """Single BSE Sensex pre-open snapshot in integer paise.

    Note: During 09:00-09:08 IST SmartAPI's ``open``/``high``/``low`` fields carry
    the previous session's stale values; only ``ltp_paise`` (indicative open),
    ``prev_close_paise`` (``close``), and ``net_change_paise`` reflect today's auction.
    """

    ist_sec_of_day: int
    ltp_paise: int
    open_paise: int = 0
    high_paise: int = 0
    low_paise: int = 0
    prev_close_paise: int = 0
    net_change_paise: int = 0


@dataclass(frozen=True, slots=True)
class PreOpenGapReport:
    """Summary metrics derived strictly from sampled pre-open indicative LTP ticks."""

    sample_count: int
    prev_close_paise: int
    first_ltp_paise: int
    last_ltp_paise: int
    high_paise: int
    low_paise: int
    gap_paise: int
    gap_bps: int
    range_bps: int
    drift_from_first_bps: int
    direction: GapDirection
    stability: GapStability
    recommended_ws_band_pts: int
    strike_center_paise: int
    wait_before_entry_sec: int


def _rupee_to_paise(raw_val: object, *, allow_negative: bool = False) -> int | None:
    """Convert a SmartAPI rupee float/int/string to integer paise via Decimal half-up."""
    if raw_val is None or isinstance(raw_val, bool):
        return None
    text = str(raw_val).strip().replace(",", "")
    if not text:
        return None
    try:
        dec = Decimal(text)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    if not allow_negative and dec < 0:
        return None
    try:
        scaled = (dec * Decimal(_PAISE_PER_POINT)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        return int(scaled)
    except (InvalidOperation, OverflowError, ValueError):
        return None


def _signed_bps(delta_paise: int, base_paise: int) -> int:
    """Compute symmetric integer basis points (truncated toward zero)."""
    if base_paise <= 0 or delta_paise == 0:
        return 0
    magnitude = (abs(delta_paise) * _BPS_SCALE) // base_paise
    return -magnitude if delta_paise < 0 else magnitude


def _compute_ws_band_pts(gap_paise: int) -> int:
    """Expand WebSocket strike subscription half-band to cover pre-open gaps."""
    abs_gap_pts_ceil = (abs(gap_paise) + _PAISE_PER_POINT - 1) // _PAISE_PER_POINT
    raw_band = max(_MIN_WS_BAND_PTS, abs_gap_pts_ceil + _WS_BAND_BUFFER_PTS)
    return ((raw_band + _WS_BAND_STEP_PTS - 1) // _WS_BAND_STEP_PTS) * _WS_BAND_STEP_PTS


def _classify_direction(gap_bps: int, prev_close_paise: int, threshold_bps: int) -> GapDirection:
    if prev_close_paise <= 0 or gap_bps == 0:
        return "FLAT"
    if gap_bps >= threshold_bps:
        return "GAP_UP"
    if gap_bps <= -threshold_bps:
        return "GAP_DOWN"
    return "FLAT"


def _classify_stability(sample_count: int, range_bps: int, choppy_range_bps: int) -> GapStability:
    if sample_count < 2:
        return "INSUFFICIENT"
    return "CHOPPY" if range_bps >= choppy_range_bps else "SETTLED"


def _wait_seconds_for(stability: GapStability) -> int:
    if stability == "SETTLED":
        return _WAIT_SETTLED_SEC
    if stability == "CHOPPY":
        return _WAIT_CHOPPY_SEC
    return _WAIT_INSUFFICIENT_SEC


def _round_strike_center_paise(ltp_paise: int) -> int:
    if ltp_paise <= 0:
        return 0
    return ((ltp_paise + _STRIKE_STEP_PAISE // 2) // _STRIKE_STEP_PAISE) * _STRIKE_STEP_PAISE


def _extract_fetched_row(
    resp: Mapping[str, object],
    *,
    token: str = SENSEX_SPOT_TOKEN,
) -> Mapping[str, object] | None:
    if not isinstance(resp, Mapping) or resp.get("status") is not True:
        return None
    data = resp.get("data")
    if not isinstance(data, Mapping):
        return None
    fetched = data.get("fetched")
    if not isinstance(fetched, list) or not fetched:
        return None
    fallback: Mapping[str, object] | None = None
    for item in fetched:
        if not isinstance(item, Mapping):
            continue
        row_token = str(item.get("symbolToken") or "").strip()
        if row_token == token:
            return item
        if not row_token and fallback is None:
            fallback = item
    return fallback


def parse_bse_market_snapshot(
    resp: Mapping[str, object],
    ist_sec_of_day: int,
    *,
    token: str = SENSEX_SPOT_TOKEN,
) -> PreOpenSample | None:
    """Parse SmartAPI ``getMarketData('FULL', {'BSE': ['99919000']})`` safely.

    Returns ``None`` on malformed payloads or missing/non-positive ``ltp``.
    """
    row = _extract_fetched_row(resp, token=token)
    if row is None:
        return None
    ltp_paise = _rupee_to_paise(row.get("ltp"))
    if ltp_paise is None or ltp_paise <= 0:
        return None
    return PreOpenSample(
        ist_sec_of_day=ist_sec_of_day,
        ltp_paise=ltp_paise,
        open_paise=_rupee_to_paise(row.get("open")) or 0,
        high_paise=_rupee_to_paise(row.get("high")) or 0,
        low_paise=_rupee_to_paise(row.get("low")) or 0,
        prev_close_paise=_rupee_to_paise(row.get("close")) or 0,
        net_change_paise=_rupee_to_paise(row.get("netChange"), allow_negative=True) or 0,
    )


def extract_bse_feed_time(
    resp: Mapping[str, object],
    *,
    token: str = SENSEX_SPOT_TOKEN,
) -> str:
    """Return ``exchFeedTime`` string from a valid market-data snapshot, else ``''``."""
    row = _extract_fetched_row(resp, token=token)
    if row is None:
        return ""
    raw_time = row.get("exchFeedTime")
    return str(raw_time).strip() if raw_time is not None else ""


def summarize_preopen_samples(
    samples: Sequence[PreOpenSample],
    *,
    gap_threshold_bps: int = 20,
    choppy_range_bps: int = 50,
) -> PreOpenGapReport:
    """Summarize pre-open indicative LTP ticks without using stale OHLC fields."""
    if gap_threshold_bps < 0:
        raise ValueError(f"gap_threshold_bps must be >= 0, got {gap_threshold_bps}")
    if choppy_range_bps < 0:
        raise ValueError(f"choppy_range_bps must be >= 0, got {choppy_range_bps}")

    valid = [s for s in samples if s.ltp_paise > 0]
    if not valid:
        return PreOpenGapReport(
            sample_count=0,
            prev_close_paise=0,
            first_ltp_paise=0,
            last_ltp_paise=0,
            high_paise=0,
            low_paise=0,
            gap_paise=0,
            gap_bps=0,
            range_bps=0,
            drift_from_first_bps=0,
            direction="FLAT",
            stability="INSUFFICIENT",
            recommended_ws_band_pts=_MIN_WS_BAND_PTS,
            strike_center_paise=0,
            wait_before_entry_sec=_WAIT_INSUFFICIENT_SEC,
        )

    first_ltp = valid[0].ltp_paise
    last_ltp = valid[-1].ltp_paise
    # High/low must come strictly from sampled indicative LTPs (API OHLC is stale pre-09:15).
    high_ltp = max(s.ltp_paise for s in valid)
    low_ltp = min(s.ltp_paise for s in valid)
    prev_close = next((s.prev_close_paise for s in reversed(valid) if s.prev_close_paise > 0), 0)

    gap_paise = last_ltp - prev_close if prev_close > 0 else 0
    gap_bps = _signed_bps(gap_paise, prev_close)
    range_base = prev_close if prev_close > 0 else first_ltp
    range_bps = ((high_ltp - low_ltp) * _BPS_SCALE) // range_base if range_base > 0 else 0
    drift_from_first_bps = _signed_bps(last_ltp - first_ltp, first_ltp)

    direction = _classify_direction(gap_bps, prev_close, gap_threshold_bps)
    stability = _classify_stability(len(valid), range_bps, choppy_range_bps)

    return PreOpenGapReport(
        sample_count=len(valid),
        prev_close_paise=prev_close,
        first_ltp_paise=first_ltp,
        last_ltp_paise=last_ltp,
        high_paise=high_ltp,
        low_paise=low_ltp,
        gap_paise=gap_paise,
        gap_bps=gap_bps,
        range_bps=range_bps,
        drift_from_first_bps=drift_from_first_bps,
        direction=direction,
        stability=stability,
        recommended_ws_band_pts=_compute_ws_band_pts(gap_paise),
        strike_center_paise=_round_strike_center_paise(last_ltp),
        wait_before_entry_sec=_wait_seconds_for(stability),
    )


def format_paise(paise: int, *, signed: bool = False) -> str:
    """Format integer paise as exact rupees/points with 2 decimal places."""
    whole, frac = divmod(abs(paise), _PAISE_PER_POINT)
    if paise < 0:
        sign = "-"
    elif signed and paise > 0:
        sign = "+"
    else:
        sign = ""
    return f"{sign}{whole}.{frac:02d}"


def format_preopen_report(report: PreOpenGapReport) -> str:
    """Format a ``PreOpenGapReport`` as concise ``key=value`` lines."""
    strike_center_pts = report.strike_center_paise // _PAISE_PER_POINT
    lines = [
        f"samples={report.sample_count}",
        f"prev_close_inr={format_paise(report.prev_close_paise)}",
        f"first_ltp_inr={format_paise(report.first_ltp_paise)}",
        f"last_ltp_inr={format_paise(report.last_ltp_paise)}",
        f"high_inr={format_paise(report.high_paise)}",
        f"low_inr={format_paise(report.low_paise)}",
        f"gap_pts={format_paise(report.gap_paise, signed=True)}",
        f"gap_bps={report.gap_bps:+d}",
        f"range_bps={report.range_bps}",
        f"drift_from_first_bps={report.drift_from_first_bps:+d}",
        f"direction={report.direction}",
        f"stability={report.stability}",
        f"strike_center={strike_center_pts}",
        f"recommended_ws_band_pts={report.recommended_ws_band_pts}",
        f"wait_before_entry_sec={report.wait_before_entry_sec}",
    ]
    return "\n".join(lines)
