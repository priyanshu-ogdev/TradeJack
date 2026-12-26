#!/usr/bin/env python3
"""Summarize entry_iv_vs_gate records from TradeJack logs for ML-03 calibration."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

_IV_RE = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2}).*?entry_iv_vs_gate\s+"
    r"combined_prem_bps=(?P<prem>[0-9.]+)\s+"
    r"exp_exc_bps=(?P<exp>[0-9.]+)"
    r"(?:\s+be_ratio=(?P<be>[0-9.]+))?\s+"
    r"p_move=(?P<pm>[0-9.]+)"
)


def parse_iv_gate_records(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    out: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            m = _IV_RE.search(line)
            if m is None:
                continue
            prem = float(m.group("prem"))
            exp = float(m.group("exp"))
            be = float(m.group("be")) if m.group("be") else (prem / exp if exp > 0 else 0.0)
            out.append(
                {
                    "date": m.group("date"),
                    "prem_bps": f"{prem:.1f}",
                    "exp_exc_bps": f"{exp:.1f}",
                    "be_ratio": f"{be:.2f}",
                    "p_move": m.group("pm"),
                }
            )
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Extract entry_iv_vs_gate lines for ML-03 review")
    p.add_argument("--log-file", default="logs/tradejack.log")
    args = p.parse_args()
    rows = parse_iv_gate_records(Path(args.log_file))
    print(f"records={len(rows)}")
    for r in rows:
        print(
            f"{r['date']} prem_bps={r['prem_bps']} exp_exc_bps={r['exp_exc_bps']} "
            f"be_ratio={r['be_ratio']} p_move={r['p_move']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
