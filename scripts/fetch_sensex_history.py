from __future__ import annotations

import argparse
import contextlib
import csv
import importlib
import os
import tempfile
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

from algotrader.broker import _harden_logzero
from algotrader.config import load_broker_config_from_env

_IST = timezone(timedelta(hours=5, minutes=30))
_SENSEX_TOKEN = "99919000"  # noqa: S105
_CHUNK_DAYS = 90


class _CandleClient(Protocol):
    def getCandleData(self, payload: dict[str, str], /) -> object: ...


def _is_rate_error(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in ("rate", "429", "throttl", "too many"))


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
            raise
        if (
            isinstance(resp, dict)
            and resp.get("status") is True
            and isinstance(resp.get("data"), list)
        ):
            return list(resp["data"])
        msg = resp.get("message", "") if isinstance(resp, dict) else str(resp)
        code = resp.get("errorcode", "") if isinstance(resp, dict) else ""
        if _is_rate_error(str(msg)) and attempt < 3:
            backoff *= 2.0
            continue
        if isinstance(resp, dict) and (resp.get("status") is False or code):
            raise RuntimeError(f"SmartAPI candle error {code} on {start_d}..{end_d}: {msg}")
        raise RuntimeError(f"Malformed candle response on {start_d}..{end_d}: {msg}")
    raise RuntimeError(f"Rate-limit retries exhausted for {start_d}..{end_d}")


def fetch_sensex_history(
    start_date: date,
    end_date: date,
    out_path: Path,
    *,
    env_file: str = ".env",
    interval: str = "FIVE_MINUTE",
    sleep_sec: float = 1.0,
) -> int:
    """Download BSE Sensex spot OHLC candles safely into a deduplicated CSV."""
    if start_date > end_date:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")
    b_cfg, _ = load_broker_config_from_env(env_file)
    root_url = (
        "https://apiconnect-v2.angelone.in"
        if b_cfg.use_ipv6_endpoint
        else "https://apiconnect.angelone.in"
    )
    smart_mod = importlib.import_module("SmartApi")
    pyotp_mod = importlib.import_module("pyotp")
    _harden_logzero()
    client = smart_mod.SmartConnect(api_key=b_cfg.api_key, root=root_url)
    _harden_logzero()
    totp = pyotp_mod.TOTP(b_cfg.totp_secret).now()
    auth = client.generateSession(b_cfg.client_code, b_cfg.pin, totp)
    if not auth or not auth.get("status"):
        raise RuntimeError("SmartAPI login failed while fetching Sensex history")

    rows_by_ts: dict[str, tuple[object, object, object, object, object]] = {}
    try:
        cur = start_date
        while cur <= end_date:
            chunk_end = min(end_date, cur + timedelta(days=_CHUNK_DAYS - 1))
            batch = _fetch_chunk(client, cur, chunk_end, interval, sleep_sec)
            for rec in batch:
                if isinstance(rec, list) and len(rec) >= 6:
                    rows_by_ts[str(rec[0])] = (rec[1], rec[2], rec[3], rec[4], rec[5])
            print(f"fetched {cur}..{chunk_end}: {len(batch)} rows (unique={len(rows_by_ts)})")
            cur = chunk_end + timedelta(days=1)
    finally:
        with contextlib.suppress(Exception):
            client.terminateSession(b_cfg.client_code)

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
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return len(rows_by_ts)


def main() -> int:
    today = datetime.now(_IST).date()
    parser = argparse.ArgumentParser(description="Fetch BSE Sensex historical spot candles")
    parser.add_argument("--start", default="2021-01-01", help="Start YYYY-MM-DD")
    parser.add_argument("--end", default=today.isoformat(), help="End YYYY-MM-DD")
    parser.add_argument("--interval", default="FIVE_MINUTE")
    parser.add_argument("--out", default="data/history/sensex_5m.csv")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--sleep-sec", type=float, default=1.0)
    args = parser.parse_args()

    count = fetch_sensex_history(
        date.fromisoformat(args.start),
        date.fromisoformat(args.end),
        Path(args.out),
        env_file=args.env_file,
        interval=args.interval,
        sleep_sec=max(0.5, args.sleep_sec),
    )
    print(f"saved {count} unique bars -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
