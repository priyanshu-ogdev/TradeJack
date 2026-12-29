from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from algotrader.broker import SmartAPIBroker  # noqa: E402
from algotrader.broker_errors import (  # noqa: E402
    classify_smartapi_response,
    redact_secret_text,
)
from algotrader.config import (  # noqa: E402
    RiskConfig,
    load_broker_config_from_env,
    parse_ist_time_sec,
)
from algotrader.preopen import (  # noqa: E402
    SENSEX_SPOT_TOKEN,
    PreOpenSample,
    extract_bse_feed_time,
    format_paise,
    format_preopen_report,
    parse_bse_market_snapshot,
    summarize_preopen_samples,
)
from algotrader.risk_guard import TokenBucketRateLimiter  # noqa: E402

_IST = timezone(timedelta(hours=5, minutes=30))
_BPS_SCALE = 10_000


def _now_ist_sec() -> tuple[str, int]:
    now = datetime.now(_IST)
    sec_of_day = now.hour * 3600 + now.minute * 60 + now.second
    return now.strftime("%H:%M:%S"), sec_of_day


def _poll_sensex_sample(
    broker: SmartAPIBroker,
    ist_sec: int,
) -> tuple[PreOpenSample | None, str, str]:
    """Fetch a read-only BSE Sensex snapshot via getMarketData with LTP fallback."""
    try:
        broker._acquire_read()
        client = broker._client
        get_market_data = getattr(client, "getMarketData", None) if client is not None else None
        resp: object = (
            get_market_data("FULL", {"BSE": [SENSEX_SPOT_TOKEN]})
            if callable(get_market_data)
            else None
        )
        if isinstance(resp, Mapping):
            if resp.get("status") is False:
                err = classify_smartapi_response(resp, "getMarketData(SENSEX)")
                print(f"  WARNING: poll failed ({redact_secret_text(str(err))})", flush=True)
                return None, "", "ERROR"
            sample = parse_bse_market_snapshot(resp, ist_sec)
            if sample is not None:
                return sample, extract_bse_feed_time(resp), "FULL"
        ltp_paise = broker.fetch_ltp_paise("BSE", "SENSEX", SENSEX_SPOT_TOKEN)
        return PreOpenSample(ist_sec_of_day=ist_sec, ltp_paise=ltp_paise), "", "LTP_FALLBACK"
    except Exception as exc:  # noqa: BLE001 — keep polling across transient read blips
        print(f"  WARNING: poll failed ({redact_secret_text(str(exc))})", flush=True)
        return None, "", "ERROR"


def _format_tick_line(
    ist_label: str,
    sample: PreOpenSample,
    prev_close_paise: int,
    feed_time: str,
    source: str,
) -> str:
    if prev_close_paise > 0:
        gap_paise = sample.ltp_paise - prev_close_paise
        mag = (abs(gap_paise) * _BPS_SCALE) // prev_close_paise
        gap_bps = -mag if gap_paise < 0 else mag
        gap_text = f"{format_paise(gap_paise, signed=True)} ({gap_bps:+d}bps)"
    else:
        gap_text = "n/a"
    net_text = format_paise(sample.net_change_paise, signed=True) if source == "FULL" else "n/a"
    feed_text = feed_time or "n/a"
    return (
        f"{ist_label} IST  ltp={format_paise(sample.ltp_paise)}  gap={gap_text}  "
        f"netChange={net_text}  feed={feed_text}  src={source}"
    )


def _should_stop(
    sample_count: int,
    max_samples: int,
    deadline_mono: float | None,
    ist_sec: int,
    until_sec: int,
) -> bool:
    if max_samples > 0 and sample_count >= max_samples:
        return True
    if deadline_mono is not None:
        return time.monotonic() >= deadline_mono
    return ist_sec >= until_sec


def _capture_loop(
    broker: SmartAPIBroker,
    *,
    interval_sec: float,
    duration_sec: float,
    until_sec: int,
    max_samples: int,
) -> list[PreOpenSample]:
    samples: list[PreOpenSample] = []
    last_prev_close = 0
    deadline_mono = time.monotonic() + duration_sec if duration_sec > 0 else None

    try:
        while True:
            ist_label, ist_sec = _now_ist_sec()
            if _should_stop(len(samples), max_samples, deadline_mono, ist_sec, until_sec):
                break
            sample, feed_time, source = _poll_sensex_sample(broker, ist_sec)
            if sample is not None:
                if sample.prev_close_paise > 0:
                    last_prev_close = sample.prev_close_paise
                samples.append(sample)
                line = _format_tick_line(ist_label, sample, last_prev_close, feed_time, source)
                print(line, flush=True)
            if max_samples > 0 and len(samples) >= max_samples:
                break
            time.sleep(interval_sec)
    except KeyboardInterrupt:
        print("\nInterrupted; summarizing captured samples.", flush=True)
    return samples


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only BSE Sensex pre-open call auction gap capture & analyzer"
    )
    parser.add_argument("--env-file", default=".env", help="Path to .env credentials file")
    parser.add_argument(
        "--interval-sec",
        type=float,
        default=2.0,
        help="Polling interval in seconds (> 0)",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=0.0,
        help="Capture duration in seconds (0 = stop at --until-ist)",
    )
    parser.add_argument(
        "--until-ist",
        default="09:14:45",
        help="Stop wall-clock time in HH:MM:SS IST when --duration-sec is 0",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Maximum valid samples to collect (0 = unlimited)",
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> int:
    if not math.isfinite(args.interval_sec) or not (0.0 < args.interval_sec <= 300.0):
        raise ValueError(f"--interval-sec must be in (0, 300], got {args.interval_sec}")
    if not math.isfinite(args.duration_sec) or args.duration_sec < 0.0:
        raise ValueError(f"--duration-sec must be finite and >= 0, got {args.duration_sec}")
    if args.max_samples < 0:
        raise ValueError(f"--max-samples must be >= 0, got {args.max_samples}")
    return parse_ist_time_sec(args.until_ist)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    until_sec = _validate_args(args)
    b_cfg, _ = load_broker_config_from_env(args.env_file)
    broker = SmartAPIBroker(
        b_cfg,
        RiskConfig(require_static_ip_for_live=False),
        TokenBucketRateLimiter(8),
    )
    try:
        broker.connect()
        samples = _capture_loop(
            broker,
            interval_sec=args.interval_sec,
            duration_sec=args.duration_sec,
            until_sec=until_sec,
            max_samples=args.max_samples,
        )
    finally:
        broker.disconnect()

    report = summarize_preopen_samples(samples)
    print()
    print(format_preopen_report(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
