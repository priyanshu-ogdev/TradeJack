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
from algotrader.config import load_broker_config_from_env, load_static_ips_from_env  # noqa: E402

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
_INTERVAL_MINUTES = {
    "ONE_MINUTE": 1,
    "THREE_MINUTE": 3,
    "FIVE_MINUTE": 5,
    "TEN_MINUTE": 10,
    "FIFTEEN_MINUTE": 15,
    "THIRTY_MINUTE": 30,
    "ONE_HOUR": 60,
    "ONE_DAY": 1440,
}
_INTERVAL_TAG_BY_NAME = {
    "ONE_MINUTE": "1m",
    "THREE_MINUTE": "3m",
    "FIVE_MINUTE": "5m",
    "TEN_MINUTE": "10m",
    "FIFTEEN_MINUTE": "15m",
    "THIRTY_MINUTE": "30m",
    "ONE_HOUR": "1h",
    "ONE_DAY": "1d",
}
_DEFAULT_OUT_BY_INTERVAL = {
    k: f"data/history/sensex_{tag}.csv" for k, tag in _INTERVAL_TAG_BY_NAME.items()
}


class _CandleClient(Protocol):
    def getCandleData(self, payload: dict[str, str], /) -> object: ...


_HTTP_429_RE = re.compile(r"\b429\b")


def _is_rate_error(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in ("rate", "throttl", "too many")) or bool(_HTTP_429_RE.search(low))


def _effective_fromdate(start_d: date, end_d: date, today_ist: date | None = None) -> date:
    """Pull fromdate back 1 day when start_d == today to bypass SmartAPI v2 false rate limits."""
    ref_today = today_ist if today_ist is not None else datetime.now(_IST).date()
    if start_d == ref_today and end_d == ref_today:
        return start_d - timedelta(days=1)
    return start_d


def _check_merge_interval_match(
    rows_by_ts: dict[str, tuple[object, object, object, object, object]],
    norm_interval: str,
) -> None:
    if len(rows_by_ts) < 2:
        return
    expected_min = _INTERVAL_MINUTES[norm_interval]
    parsed = sorted(datetime.fromisoformat(ts) for ts in rows_by_ts)
    min_delta: int | None = None
    for prev, cur in zip(parsed, parsed[1:], strict=False):
        if expected_min < 1440 and prev.date() != cur.date():
            continue
        diff_min = round((cur - prev).total_seconds() / 60.0)
        if diff_min > 0 and (min_delta is None or diff_min < min_delta):
            min_delta = diff_min
    if min_delta is not None and min_delta != expected_min:
        raise ValueError(
            f"Refusing to merge {norm_interval} ({expected_min}m) into CSV with "
            f"detected {min_delta}m bar spacing; pass a separate --out path"
        )


def _fetch_chunk(
    client: _CandleClient,
    start_d: date,
    end_d: date,
    interval: str,
    sleep_sec: float,
    *,
    today_ist: date | None = None,
    exchange: str = "BSE",
    symboltoken: str = _SENSEX_TOKEN,
) -> list[list[object]]:
    eff_start = _effective_fromdate(start_d, end_d, today_ist)
    payload = {
        "exchange": exchange,
        "symboltoken": symboltoken,
        "interval": interval,
        "fromdate": f"{eff_start.isoformat()} 09:15",
        "todate": f"{end_d.isoformat()} 15:30",
    }
    backoff = max(sleep_sec, 1.5)
    max_attempts = 6
    for attempt in range(max_attempts):
        wait_s = sleep_sec if attempt == 0 else backoff
        time.sleep(wait_s)
        try:
            resp = client.getCandleData(payload)
        except Exception as exc:  # noqa: BLE001 — SmartAPI raises custom DataException on 403
            if _is_rate_error(str(exc)) and attempt < (max_attempts - 1):
                backoff = min(backoff * 2.0, 30.0)
                print(f"  rate-limited on {eff_start}..{end_d}, backing off {backoff:.1f}s")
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
        if _is_rate_error(msg) and attempt < (max_attempts - 1):
            backoff = min(backoff * 2.0, 30.0)
            print(f"  rate-limited ({code}) on {eff_start}..{end_d}, backing off {backoff:.1f}s")
            continue
        if isinstance(resp, dict) and (resp.get("status") is False or code):
            raise RuntimeError(f"SmartAPI candle error {code} on {eff_start}..{end_d}: {msg}")
        raise RuntimeError(f"Malformed candle response on {eff_start}..{end_d}: {msg}")
    raise RuntimeError(f"Rate-limit retries exhausted for {eff_start}..{end_d}")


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
    static_v4, static_v6 = load_static_ips_from_env(env_file)
    expected_ip = static_v6 if b_cfg.use_ipv6_endpoint else static_v4
    if expected_ip:
        client.clientPublicIp = expected_ip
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


def _ingest_chunk_rows(
    batch: list[list[object]],
    rows_by_ts: dict[str, tuple[object, object, object, object, object]],
    min_keep_date: date,
) -> int:
    skipped = 0
    for rec in batch:
        if not isinstance(rec, list) or len(rec) < 6:
            skipped += 1
            continue
        valid = _validate_candle_row(rec[0], rec[1], rec[2], rec[3], rec[4], rec[5])
        if valid is None:
            skipped += 1
            continue
        if datetime.fromisoformat(valid[0]).date() < min_keep_date:
            continue
        rows_by_ts[valid[0]] = valid[1:]
    return skipped


def fetch_sensex_history(
    start_date: date,
    end_date: date,
    out_path: Path,
    *,
    env_file: str = ".env",
    interval: str = "FIVE_MINUTE",
    sleep_sec: float = 1.0,
    merge: bool = False,
    allow_partial_today: bool = False,
    initial_rows: dict[str, tuple[object, object, object, object, object]] | None = None,
    now_ist: datetime | None = None,
    exchange: str = "BSE",
    symboltoken: str = _SENSEX_TOKEN,
) -> int:
    """Download SmartAPI historical OHLC candles safely into a deduplicated CSV."""
    if start_date > end_date:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")
    norm_interval = interval.strip().upper()
    if norm_interval not in _CHUNK_DAYS_BY_INTERVAL:
        raise ValueError(
            f"Unsupported interval {interval!r}; expected one of {sorted(_CHUNK_DAYS_BY_INTERVAL)}"
        )
    ref_now = now_ist if now_ist is not None else datetime.now(_IST)
    if (
        end_date == ref_now.date()
        and (ref_now.hour, ref_now.minute) < (15, 35)
        and not allow_partial_today
    ):
        raise ValueError(
            "Refusing to fetch incomplete today bars before 15:35 IST; "
            "pass --allow-partial-today to override"
        )
    rows_by_ts = (
        dict(initial_rows)
        if (merge and initial_rows is not None)
        else (_load_existing_rows(out_path) if merge else {})
    )
    if merge:
        _check_merge_interval_match(rows_by_ts, norm_interval)
    chunk_days = _CHUNK_DAYS_BY_INTERVAL[norm_interval]
    client, client_code = _login_candle_client(env_file)

    try:
        cur = start_date
        while cur <= end_date:
            chunk_end = min(end_date, cur + timedelta(days=chunk_days - 1))
            batch = _fetch_chunk(
                client,
                cur,
                chunk_end,
                norm_interval,
                sleep_sec,
                today_ist=ref_now.date(),
                exchange=exchange,
                symboltoken=symboltoken,
            )
            if not batch and _has_weekday(cur, chunk_end):
                print(f"  WARNING: empty weekday chunk {cur}..{chunk_end}")
            skipped = _ingest_chunk_rows(batch, rows_by_ts, cur)
            if skipped:
                print(f"  WARNING: skipped {skipped} invalid API rows in {cur}..{chunk_end}")
            print(f"fetched {cur}..{chunk_end}: {len(batch)} rows (unique={len(rows_by_ts)})")
            if rows_by_ts:
                _write_history_csv_atomic(out_path, rows_by_ts)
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
    parser.add_argument("--exchange", default="BSE", help="SmartAPI exchange (e.g. BSE, NSE, BFO)")
    parser.add_argument("--token", default=_SENSEX_TOKEN, help="SmartAPI symboltoken")
    parser.add_argument(
        "--symbol",
        default="sensex",
        help="Short lowercase label for default output path (default: sensex)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path (default: data/history/<symbol>_<tf>.csv)",
    )
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--sleep-sec", type=float, default=1.0)
    parser.add_argument("--merge", action="store_true", help="Merge into existing output CSV")
    parser.add_argument(
        "--allow-partial-today",
        action="store_true",
        help="Allow fetching incomplete intraday bars for today before 15:35 IST",
    )
    args = parser.parse_args()

    if not math.isfinite(args.sleep_sec) or args.sleep_sec < 0.0:
        raise ValueError(f"--sleep-sec must be finite >= 0, got {args.sleep_sec}")
    if args.sleep_sec < 0.5:
        print("  WARNING: clamping --sleep-sec below 0.5s up to 0.5s to respect SmartAPI limits")
    norm_interval = args.interval.strip().upper()
    if norm_interval not in _DEFAULT_OUT_BY_INTERVAL:
        raise ValueError(
            f"Unsupported interval {args.interval!r}; "
            f"expected one of {sorted(_CHUNK_DAYS_BY_INTERVAL)}"
        )
    sym_label = re.sub(r"[^a-z0-9_]+", "_", args.symbol.strip().lower()).strip("_") or "sensex"
    default_out = f"data/history/{sym_label}_{_INTERVAL_TAG_BY_NAME[norm_interval]}.csv"
    out_path = Path(args.out or default_out)
    existing = _load_existing_rows(out_path) if (args.merge and out_path.exists()) else None
    if args.start is not None:
        start_d = date.fromisoformat(args.start)
    elif existing:
        start_d = datetime.fromisoformat(max(existing.keys())).date() - timedelta(days=2)
    else:
        start_d = date(2021, 1, 1)
    count = fetch_sensex_history(
        start_d,
        date.fromisoformat(args.end),
        out_path,
        env_file=args.env_file,
        interval=norm_interval,
        sleep_sec=max(0.5, args.sleep_sec),
        merge=args.merge,
        allow_partial_today=args.allow_partial_today,
        initial_rows=existing,
        now_ist=now_ist,
        exchange=args.exchange.strip().upper(),
        symboltoken=args.token.strip(),
    )
    print(f"saved {count} unique bars -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
