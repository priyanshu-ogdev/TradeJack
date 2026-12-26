#!/usr/bin/env python3
"""Read-only redacting scanner for structured alert tags inside TradeJack logs."""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from algotrader.broker_errors import redact_secret_text  # noqa: E402

_CRITICAL_TAGS = frozenset(
    {
        "DOUBLE_FILL_DETECTED",
        "EXIT_ORDER_RETRIES_EXHAUSTED",
        "DAILY_LOSS_BREACHED_KILL_SWITCH",
        "HALTED:",
    }
)
_ALERT_TAGS = (
    "ALERT ",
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
    "STATE_SAVE_FAILED",
    "ABORTED_ENTRY_STATE_SAVE_FAILED",
    "ABORTED_DYNAMIC_ENTRY_STATE_SAVE_FAILED",
    "GATE_RESTORE_FAILED",
    "GATE_SAVE_FAILED",
    "PAIR_RESTORE_FAILED",
    "PAIR_SAVE_FAILED",
    "STATIC_IP_BLOCKED",
    "ORDER_REJECTED",
    "STUCK_CANCEL",
    "DRAIN_ERROR",
    "BrokerStaticIpError",
    "HALTED:",
)
_TAG_RE = re.compile("|".join(re.escape(t) for t in _ALERT_TAGS))
_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})")


def _iter_log_files(path: Path) -> list[Path]:
    files = [
        path.with_name(f"{path.name}.{idx}")
        for idx in range(5, 0, -1)
        if path.with_name(f"{path.name}.{idx}").exists()
    ]
    if path.exists():
        files.append(path)
    return files


def scan_log_alerts(path: Path, *, max_recent: int = 20) -> tuple[Counter[str], list[str]]:
    if max_recent < 0:
        raise ValueError(f"max_recent must be >= 0, got {max_recent}")
    counts: Counter[str] = Counter()
    recent: list[str] = []
    for log_file in _iter_log_files(path):
        with log_file.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                matches = [m.group(0).strip() for m in _TAG_RE.finditer(line)]
                if not matches:
                    continue
                for tag in set(matches):
                    if tag != "ALERT":
                        counts[tag] += 1
                if not counts and "ALERT" in matches:
                    counts["ALERT"] += 1
                ts_m = _TS_RE.match(line)
                ts = ts_m.group(1) if ts_m else "unknown_ts"
                safe_line = redact_secret_text(line.strip())[:180]
                recent.append(f"{ts} [{','.join(sorted(set(matches)))}] {safe_line}")
    return counts, (recent[-max_recent:] if max_recent > 0 else [])


def main() -> int:
    p = argparse.ArgumentParser(description="Scan TradeJack log for structured alerts (redacted)")
    p.add_argument("--log-file", default="logs/tradejack.log")
    p.add_argument("--max-recent", type=int, default=20)
    p.add_argument("--allow-missing", action="store_true")
    args = p.parse_args()
    if args.max_recent < 0:
        raise ValueError(f"--max-recent must be >= 0, got {args.max_recent}")
    target = Path(args.log_file)
    if not _iter_log_files(target):
        if args.allow_missing:
            print("alerts=0 (log missing)")
            return 0
        print(f"error=LOG_FILE_MISSING path={target}", file=sys.stderr)
        return 2
    counts, recent = scan_log_alerts(target, max_recent=args.max_recent)
    if not counts:
        print("alerts=0")
        return 0
    for tag, cnt in sorted(counts.items()):
        print(f"count tag={tag} n={cnt}")
    if recent:
        print("--- recent ---")
        for row in recent:
            print(row)
    return 1 if any(t in _CRITICAL_TAGS for t in counts) else 0


if __name__ == "__main__":
    raise SystemExit(main())
