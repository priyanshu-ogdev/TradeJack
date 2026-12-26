from __future__ import annotations

import argparse
import contextlib
import csv
import importlib
import math
import os
import re
import sys
import tempfile
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from algotrader.broker import SmartAPIBroker, _harden_logzero  # noqa: E402
from algotrader.broker_errors import redact_secret_text  # noqa: E402
from algotrader.config import load_broker_config_from_env  # noqa: E402

_IST = timezone(timedelta(hours=5, minutes=30))
_SENSEX_TOKEN = "99919000"  # noqa: S105
_CHUNK_DAYS_BY_INTERVAL = {
    "ONE_MINUTE": 28,
    "THREE_MINUTE": 55,
    "FIVE_MINUTE": 90,
    "TEN_MINUTE": 90,
    "FIFTEEN_MINUTE": 150,
    "THIRTY_MINUTE": 180,
    "ONE_HOUR": 365,
    "ONE_DAY": 1000,
}


class _CandleClient(Protocol):
    def getCandleData(self, payload: dict[str, str], /) -> object: ...


_HTTP_429_RE = re.compile(r"\b429\b")


def _is_rate_error(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in ("rate", "throttl", "too many")) or bool(_HTTP_429_RE.search(low))


def _fetch_chunk(
    client: _CandleClient,
    start_d: date,
    end_d: date,
    interval: str,
    sleep_sec: float,
) -> list[list[object]]:
    payload = {
        "exchange": "BSE",
        "symboltoken": _SENSEX_TOKEN,
        "interval": interval,
        "fromdate": f"{start_d.isoformat()} 09:15",
        "todate": f"{end_d.isoformat()} 15:30",
    }
    backoff = max(sleep_sec, 1.0)
    for attempt in range(4):
        time.sleep(sleep_sec if attempt == 0 else backoff)
        try:
            resp = client.getCandleData(payload)
        except Exception as exc:  # noqa: BLE001 — SmartAPI raises custom DataException on 403
            if _is_rate_error(str(exc)) and attempt < 3:
                print(f"  rate-limited on {start_d}..{end_d}, backing off {backoff:.1f}s")
                backoff *= 2.0
                continue
            raise RuntimeError(redact_secret_text(str(exc))) from None
        if isinstance(resp, dict) and resp.get("status") is True:
            data = resp.get("data")
            if data is None:
                return []
            if isinstance(data, list):
                return list(data)
        raw_msg = resp.get("message", "") if isinstance(resp, dict) else str(resp)
        msg = redact_secret_text(str(raw_msg))
        code = resp.get("errorcode", "") if isinstance(resp, dict) else ""
        if _is_rate_error(msg) and attempt < 3:
            backoff *= 2.0
            continue
        if isinstance(resp, dict) and (resp.get("status") is False or code):
            raise RuntimeError(f"SmartAPI candle error {code} on {start_d}..{end_d}: {msg}")
        raise RuntimeError(f"Malformed candle response on {start_d}..{end_d}: {msg}")
    raise RuntimeError(f"Rate-limit retries exhausted for {start_d}..{end_d}")


_REQUIRED_CSV_COLS = ("timestamp", "open", "high", "low", "close", "volume")


def _validate_candle_row(
    ts: object,
    o_raw: object,
    h_raw: object,
    lo_raw: object,
    c_raw: object,
    v_raw: object,
) -> tuple[str, float, float, float, float, float] | None:
    ts_str = str(ts).strip()
    if not ts_str or ("T" not in ts_str and " " not in ts_str):
        return None
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        if dt.tzinfo is None or dt.utcoffset() is None:
            return None
        ts_canon = dt.astimezone(_IST).isoformat()
        o, h, lo, c, v = (
            float(str(o_raw)),
            float(str(h_raw)),
            float(str(lo_raw)),
            float(str(c_raw)),
            float(str(v_raw)),
        )
    except ValueError:
        return None
    if not all(math.isfinite(x) for x in (o, h, lo, c, v)):
        return None
    if lo <= 0 or v < 0 or lo > min(o, c) or h < max(o, c):
        return None
    return ts_canon, o, h, lo, c, v


def _load_existing_rows(
    out_path: Path,
) -> dict[str, tuple[object, object, object, object, object]]:
    rows_by_ts: dict[str, tuple[object, object, object, object, object]] = {}
    if not out_path.exists():
        return rows_by_ts
    skipped = 0
    with out_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or ())
        if not set(_REQUIRED_CSV_COLS).issubset(headers):
            raise ValueError(f"Existing CSV {out_path} missing required columns: {headers}")
        for rec in reader:
            valid = _validate_candle_row(
                rec["timestamp"],
                rec["open"],
                rec["high"],
                rec["low"],
                rec["close"],
                rec["volume"],
            )
            if valid is None:
                skipped += 1
                continue
            rows_by_ts[valid[0]] = valid[1:]
    if skipped:
        print(f"  WARNING: skipped {skipped} invalid existing rows in {out_path}")
    return rows_by_ts


def _write_history_csv_atomic(
    out_path: Path,
    rows_by_ts: dict[str, tuple[object, object, object, object, object]],
) -> None:
    if not rows_by_ts and out_path.exists() and out_path.stat().st_size > 0:
        raise RuntimeError(f"Refusing to overwrite non-empty {out_path} with 0 rows")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
            for ts in sorted(rows_by_ts.keys()):
                o, h, lo, c, v = rows_by_ts[ts]
                writer.writerow([ts, o, h, lo, c, v])
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(3):
            try:
                os.replace(tmp_path, out_path)
                break
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.05)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _has_weekday(start_d: date, end_d: date) -> bool:
    return any(
        (start_d + timedelta(days=k)).weekday() < 5 for k in range((end_d - start_d).days + 1)
    )


def _login_candle_client(env_file: str) -> tuple[Any, str]:
    b_cfg, _ = load_broker_config_from_env(env_file)
    root_url = (
        "https://apiconnect-v2.angelone.in"
        if b_cfg.use_ipv6_endpoint
        else "https://apiconnect.angelone.in"
    )
    smart_mod = importlib.import_module("SmartApi")
    pyotp_mod = importlib.import_module("pyotp")
    _harden_logzero()
    SmartAPIBroker.reject_proxy_or_custom_ca_env()
    client = smart_mod.SmartConnect(api_key=b_cfg.api_key, root=root_url)
    SmartAPIBroker._disable_client_env_proxies(client)
    _harden_logzero()
    totp = pyotp_mod.TOTP(b_cfg.totp_secret).now()
    try:
        auth = client.generateSession(b_cfg.client_code, b_cfg.pin, totp)
    except Exception as exc:  # noqa: BLE001 — scrub secrets before re-raising
        raise RuntimeError(f"SmartAPI login error: {redact_secret_text(str(exc))}") from None
    if not auth or not auth.get("status"):
        raise RuntimeError("SmartAPI login failed while fetching Sensex history")
    return client, b_cfg.client_code


def fetch_sensex_history(
    start_date: date,
    end_date: date,
    out_path: Path,
    *,
    env_file: str = ".env",
    interval: str = "FIVE_MINUTE",
    sleep_sec: float = 1.0,
    merge: bool = False,
) -> int:
    """Download BSE Sensex spot OHLC candles safely into a deduplicated CSV."""
    if start_date > end_date:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")
    norm_interval = interval.strip().upper()
    if norm_interval not in _CHUNK_DAYS_BY_INTERVAL:
        raise ValueError(
            f"Unsupported interval {interval!r}; expected one of {sorted(_CHUNK_DAYS_BY_INTERVAL)}"
        )
    chunk_days = _CHUNK_DAYS_BY_INTERVAL[norm_interval]
    client, client_code = _login_candle_client(env_file)

    rows_by_ts = _load_existing_rows(out_path) if merge else {}
    try:
        cur = start_date
        while cur <= end_date:
            chunk_end = min(end_date, cur + timedelta(days=chunk_days - 1))
            batch = _fetch_chunk(client, cur, chunk_end, norm_interval, sleep_sec)
            if not batch and _has_weekday(cur, chunk_end):
                print(f"  WARNING: empty weekday chunk {cur}..{chunk_end}")
            skipped = 0
            for rec in batch:
                if not isinstance(rec, list) or len(rec) < 6:
                    skipped += 1
                    continue
                valid = _validate_candle_row(rec[0], rec[1], rec[2], rec[3], rec[4], rec[5])
                if valid is None:
                    skipped += 1
                    continue
                rows_by_ts[valid[0]] = valid[1:]
            if skipped:
                print(f"  WARNING: skipped {skipped} invalid API rows in {cur}..{chunk_end}")
            print(f"fetched {cur}..{chunk_end}: {len(batch)} rows (unique={len(rows_by_ts)})")
            cur = chunk_end + timedelta(days=1)
    finally:
        with contextlib.suppress(Exception):
            client.terminateSession(client_code)

    _write_history_csv_atomic(out_path, rows_by_ts)
    return len(rows_by_ts)


def main() -> int:
    now_ist = datetime.now(_IST)
    default_end = (
        now_ist.date()
        if (now_ist.hour, now_ist.minute) >= (15, 35)
        else now_ist.date() - timedelta(days=1)
    )
    parser = argparse.ArgumentParser(description="Fetch BSE Sensex historical spot candles")
    parser.add_argument(
        "--start",
        default=None,
        help="Start YYYY-MM-DD (default: latest CSV bar - 2d with --merge, else 2021-01-01)",
    )
    parser.add_argument("--end", default=default_end.isoformat(), help="End YYYY-MM-DD")
    parser.add_argument("--interval", default="FIVE_MINUTE")
    parser.add_argument("--out", default="data/history/sensex_5m.csv")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--sleep-sec", type=float, default=1.0)
    parser.add_argument("--merge", action="store_true", help="Merge into existing output CSV")
    args = parser.parse_args()

    if not math.isfinite(args.sleep_sec) or args.sleep_sec < 0.0:
        raise ValueError(f"--sleep-sec must be finite >= 0, got {args.sleep_sec}")
    if args.sleep_sec < 0.5:
        print("  WARNING: clamping --sleep-sec below 0.5s up to 0.5s to respect SmartAPI limits")
    out_path = Path(args.out)
    if args.start is not None:
        start_d = date.fromisoformat(args.start)
    elif args.merge and out_path.exists():
        existing = _load_existing_rows(out_path)
        start_d = (
            datetime.fromisoformat(max(existing.keys())).date() - timedelta(days=2)
            if existing
            else date(2021, 1, 1)
        )
    else:
        start_d = date(2021, 1, 1)
    count = fetch_sensex_history(
        start_d,
        date.fromisoformat(args.end),
        out_path,
        env_file=args.env_file,
        interval=args.interval,
        sleep_sec=max(0.5, args.sleep_sec),
        merge=args.merge,
    )
    print(f"saved {count} unique bars -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
