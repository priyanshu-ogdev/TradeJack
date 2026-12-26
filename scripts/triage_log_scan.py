#!/usr/bin/env python3
"""Read-only redacting scanner for structured alert tags inside TradeJack logs."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from algotrader.broker_errors import redact_secret_text

_ALERT_TAGS = (
    "AMBIGUOUS_ORDER",
    "AMBIGUOUS_PAIR_ORDER",
    "DOUBLE_FILL_DETECTED",
    "EXIT_ORDER_RETRIES_EXHAUSTED",
    "DAILY_LOSS_BREACHED_KILL_SWITCH",
    "MTM_STALE_QUOTE",
    "MOVE_GATE_LOAD_FAILED",
    "MOVE_GATE_NO_OR5_DATA",
    "MOVE_GATE_DEGRADED_OR5_DATA",
    "MOVE_GATE_SCORE_FAILED",
    "LEDGER_WRITE_FAILED",
    "BrokerStaticIpError",
    "HALTED:",
)
_TAG_RE = re.compile("|".join(re.escape(t) for t in _ALERT_TAGS))
_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})")


def scan_log_alerts(path: Path, *, max_recent: int = 20) -> tuple[Counter[str], list[str]]:
    counts: Counter[str] = Counter()
    recent: list[str] = []
    if not path.exists():
        return counts, recent
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            m = _TAG_RE.search(line)
            if not m:
                continue
            tag = m.group(0)
            counts[tag] += 1
            ts_m = _TS_RE.match(line)
            ts = ts_m.group(1) if ts_m else "unknown_ts"
            safe_line = redact_secret_text(line.strip())[:180]
            recent.append(f"{ts} [{tag}] {safe_line}")
    return counts, recent[-max_recent:]


def main() -> int:
    p = argparse.ArgumentParser(description="Scan TradeJack log for structured alerts (redacted)")
    p.add_argument("--log-file", default="logs/tradejack.log")
    p.add_argument("--max-recent", type=int, default=20)
    args = p.parse_args()
    counts, recent = scan_log_alerts(Path(args.log_file), max_recent=args.max_recent)
    if not counts:
        print("alerts=0")
        return 0
    for tag, cnt in sorted(counts.items()):
        print(f"count tag={tag} n={cnt}")
    print("--- recent ---")
    for row in recent:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
