#!/usr/bin/env python3
"""Summarize entry_iv_vs_gate records from TradeJack logs for ML-03 calibration."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_IV_RE = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2}).*?entry_iv_vs_gate\s+"
    r"combined_prem_bps=(?P<prem>\d+(?:\.\d+)?)\s+"
    r"(?:strangle_be_bps=(?P<sbe>\d+(?:\.\d+)?)\s+)?"
    r"exp_exc_bps=(?P<exp>\d+(?:\.\d+)?)"
    r"(?:\s+be_ratio=(?P<be>\d+(?:\.\d+)?))?\s+"
    r"p_move=(?P<pm>\d+(?:\.\d+)?)"
)


def _iter_log_files(path: Path) -> list[Path]:
    files = [
        path.with_name(f"{path.name}.{idx}")
        for idx in range(5, 0, -1)
        if path.with_name(f"{path.name}.{idx}").exists()
    ]
    if path.exists():
        files.append(path)
    return files


def parse_iv_gate_records(path: Path) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for log_file in _iter_log_files(path):
        with log_file.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                m = _IV_RE.search(line)
                if m is None:
                    continue
                prem = float(m.group("prem"))
                exp = float(m.group("exp"))
                p_move = float(m.group("pm"))
                if m.group("be") is not None and exp > 0.0:
                    be_s = f"{float(m.group('be')):.2f}"
                elif exp > 0.0:
                    be_s = f"{prem / exp:.2f}"
                else:
                    be_s = "n/a"
                sbe_s = f"{float(m.group('sbe')):.1f}" if m.group("sbe") is not None else "n/a"
                out.append(
                    {
                        "date": m.group("date"),
                        "prem_bps": f"{prem:.1f}",
                        "strangle_be_bps": sbe_s,
                        "exp_exc_bps": f"{exp:.1f}",
                        "be_ratio": be_s,
                        "p_move": f"{p_move:.3f}",
                    }
                )
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Extract entry_iv_vs_gate lines for ML-03 review")
    p.add_argument("--log-file", default="logs/tradejack.log")
    p.add_argument("--allow-missing", action="store_true")
    args = p.parse_args()
    target = Path(args.log_file)
    if not _iter_log_files(target):
        if args.allow_missing:
            print("records=0 (log missing)")
            return 0
        print(f"error=LOG_FILE_MISSING path={target}", file=sys.stderr)
        return 2
    rows = parse_iv_gate_records(target)
    print(f"records={len(rows)}")
    for r in rows:
        print(
            f"{r['date']} prem_bps={r['prem_bps']} strangle_be_bps={r['strangle_be_bps']} "
            f"exp_exc_bps={r['exp_exc_bps']} be_ratio={r['be_ratio']} p_move={r['p_move']}"
        )
    valid_be = [float(r["be_ratio"]) for r in rows if r["be_ratio"] != "n/a"]
    if valid_be:
        print(
            f"summary be_ratio_n={len(valid_be)} "
            f"mean={sum(valid_be) / len(valid_be):.2f} "
            f"min={min(valid_be):.2f} max={max(valid_be):.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
