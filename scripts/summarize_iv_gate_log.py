#!/usr/bin/env python3
"""Summarize entry_iv_vs_gate records from TradeJack logs for ML-03 calibration."""

from __future__ import annotations

import argparse
import math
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
    r"(?:\s+thr_bps=(?P<thr>\d+))?"
    r"(?:\s+cut=(?P<cut>\d+(?:\.\d+)?))?"
    r"(?:\s+reason=(?P<reason>[A-Z_]+))?"
)


def _iter_log_files(path: Path) -> list[Path]:
    prefix = f"{path.name}."
    rotated: list[tuple[int, Path]] = []
    if path.parent.is_dir():
        for cand in path.parent.iterdir():
            if not cand.name.startswith(prefix) or not cand.is_file():
                continue
            suffix = cand.name[len(prefix) :]
            if suffix.isdigit():
                rotated.append((int(suffix), cand))
    files = [cand for _, cand in sorted(rotated, key=lambda item: item[0], reverse=True)]
    if path.exists():
        files.append(path)
    return files


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * pct
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _parse_iv_gate_line(line: str) -> dict[str, str] | None:
    m = _IV_RE.search(line)
    if m is None:
        return None
    prem = float(m.group("prem"))
    exp = float(m.group("exp"))
    p_move = float(m.group("pm"))
    sbe_raw = m.group("sbe")
    sbe_val = float(sbe_raw) if sbe_raw is not None else None
    be_raw = m.group("be")
    if not (math.isfinite(prem) and math.isfinite(exp) and math.isfinite(p_move)):
        return None
    if sbe_val is not None and not math.isfinite(sbe_val):
        return None
    be_val: float | None = None
    be_kind = "none"
    if be_raw is not None and exp > 0.0:
        cand = float(be_raw)
        if not math.isfinite(cand):
            return None
        be_val = cand
        be_kind = "strangle" if sbe_val is not None else "legacy"
    elif sbe_val is not None and exp > 0.0:
        be_val = sbe_val / exp
        be_kind = "strangle"
    elif exp > 0.0:
        be_val = prem / exp
        be_kind = "legacy"
    if be_val is not None and not math.isfinite(be_val):
        return None
    return {
        "date": m.group("date"),
        "prem_bps": f"{prem:.1f}",
        "strangle_be_bps": f"{sbe_val:.1f}" if sbe_val is not None else "n/a",
        "exp_exc_bps": f"{exp:.1f}",
        "be_ratio": f"{be_val:.2f}" if be_val is not None else "n/a",
        "be_ratio_raw": repr(be_val) if be_val is not None else "",
        "be_kind": be_kind,
        "p_move": f"{p_move:.3f}",
        "thr_bps": m.group("thr") or "n/a",
        "cut": m.group("cut") or "n/a",
        "reason": m.group("reason") or "n/a",
    }


def _parse_iv_gate_with_stats(path: Path) -> tuple[list[dict[str, str]], int]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    skipped = 0
    for log_file in _iter_log_files(path):
        with log_file.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if "entry_iv_vs_gate" not in line:
                    continue
                norm = line.strip()
                if norm in seen:
                    continue
                seen.add(norm)
                rec = _parse_iv_gate_line(line)
                if rec is None:
                    skipped += 1
                else:
                    out.append(rec)
    return out, skipped


def parse_iv_gate_records(path: Path) -> list[dict[str, str]]:
    """Parse entry_iv_vs_gate calibration records across rotated log files."""
    rows, _ = _parse_iv_gate_with_stats(path)
    return rows


def _print_ratio_summary(label: str, vals: list[float]) -> None:
    if not vals:
        return
    sv = sorted(vals)
    print(
        f"summary {label}_n={len(sv)} "
        f"mean={sum(sv) / len(sv):.2f} median={_percentile(sv, 0.50):.2f} "
        f"p25={_percentile(sv, 0.25):.2f} p75={_percentile(sv, 0.75):.2f} "
        f"p90={_percentile(sv, 0.90):.2f} min={sv[0]:.2f} max={sv[-1]:.2f}"
    )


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
    rows, skipped = _parse_iv_gate_with_stats(target)
    print(f"records={len(rows)} skipped={skipped}")
    for r in rows:
        extra = ""
        if r["thr_bps"] != "n/a" or r["cut"] != "n/a" or r["reason"] != "n/a":
            extra = f" thr_bps={r['thr_bps']} cut={r['cut']} reason={r['reason']}"
        print(
            f"{r['date']} prem_bps={r['prem_bps']} strangle_be_bps={r['strangle_be_bps']} "
            f"exp_exc_bps={r['exp_exc_bps']} be_ratio={r['be_ratio']} p_move={r['p_move']}{extra}"
        )
    strangle_be = [
        float(r["be_ratio_raw"]) for r in rows if r["be_kind"] == "strangle" and r["be_ratio_raw"]
    ]
    legacy_be = [
        float(r["be_ratio_raw"]) for r in rows if r["be_kind"] == "legacy" and r["be_ratio_raw"]
    ]
    if strangle_be:
        _print_ratio_summary("be_ratio", strangle_be)
    if legacy_be:
        _print_ratio_summary("legacy_prem_ratio", legacy_be)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
