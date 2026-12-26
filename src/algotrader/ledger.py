from __future__ import annotations

import csv
import json
import logging
import os
import tempfile
import time
from dataclasses import asdict, dataclass, fields
from datetime import date
from pathlib import Path
from typing import Literal

from algotrader.config import CostConfig
from algotrader.costs import compute_order_charges_breakdown
from algotrader.models import LegPosition, LegStatus, Side, StrangleState

logger = logging.getLogger(__name__)
LedgerMode = Literal["LIVE", "PAPER", "BACKTEST"]
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def _sanitize_csv_value(value: object) -> object:
    if not isinstance(value, str):
        return value
    cleaned = value.lstrip(" \t\r\n\ufeff\u200b\u200c\u200d\u200e\u200f")
    if value.startswith(_CSV_FORMULA_PREFIXES) or cleaned.startswith(_CSV_FORMULA_PREFIXES):
        return "'" + value
    return value


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Invalid non-finite JSON constant in ledger: {token}")


def _entry_dedup_key(entry: LedgerEntry) -> tuple[str, str, str, str, str, str]:
    return (
        entry.trade_date,
        entry.mode,
        entry.entry_order_id,
        entry.exit_order_id,
        entry.symbol,
        entry.option_type,
    )


def indian_financial_year(iso_date: str) -> str:
    """Return Indian Financial Year tag (Apr 1 - Mar 31), e.g. 'FY2026-27'."""
    parsed = date.fromisoformat(iso_date)
    start_year = parsed.year if parsed.month >= 4 else parsed.year - 1
    end_yy = (start_year + 1) % 100
    return f"FY{start_year}-{end_yy:02d}"


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """Immutable per-leg execution record with itemized charges for CA/tax audit."""

    trade_date: str
    financial_year: str
    mode: LedgerMode
    strategy_tag: str
    symbol: str
    exchange: str
    option_type: str
    qty: int
    entry_order_id: str
    exit_order_id: str
    entry_price_paise: int
    exit_price_paise: int
    exit_reason: str
    gross_pnl_paise: int
    brokerage_paise: int
    stt_paise: int
    exchange_fee_paise: int
    sebi_fee_paise: int
    stamp_duty_paise: int
    gst_paise: int
    total_charges_paise: int
    net_pnl_paise: int
    abs_pnl_turnover_paise: int
    option_sell_premium_paise: int


@dataclass(frozen=True, slots=True)
class TaxSummary:
    """Aggregated FY summary matching ICAI F&O audit & P&L reporting fields."""

    financial_year: str
    total_legs: int
    gross_pnl_paise: int
    brokerage_paise: int
    stt_paise: int
    exchange_fee_paise: int
    sebi_fee_paise: int
    stamp_duty_paise: int
    gst_paise: int
    total_charges_paise: int
    net_pnl_paise: int
    abs_pnl_turnover_paise: int
    option_sell_premium_paise: int


def _leg_to_entry(
    trade_date: str,
    leg: LegPosition,
    costs: CostConfig,
    mode: LedgerMode,
    strategy_tag: str,
) -> LedgerEntry:
    buy_turnover = (
        leg.entry_filled_value_paise
        if leg.entry_filled_value_paise > 0
        else leg.qty * leg.entry_price_paise
    )
    sell_turnover = (
        leg.closed_exit_value_paise
        if leg.closed_exit_value_paise > 0
        else leg.qty * leg.exit_price_paise
    )
    buy_bd = compute_order_charges_breakdown(Side.BUY, buy_turnover, costs)
    sell_bd = compute_order_charges_breakdown(Side.SELL, sell_turnover, costs)
    buy_cnt = leg.buy_order_count if leg.buy_order_count > 0 else (1 if buy_turnover > 0 else 0)
    sell_cnt = leg.sell_order_count if leg.sell_order_count > 0 else (1 if sell_turnover > 0 else 0)
    base_buy_ord = 1 if buy_turnover > 0 else 0
    base_sell_ord = 1 if sell_turnover > 0 else 0
    extra_orders = max(0, buy_cnt - base_buy_ord) + max(0, sell_cnt - base_sell_ord)
    extra_brok = extra_orders * costs.brokerage_per_order_paise

    brokerage = buy_bd.brokerage_paise + sell_bd.brokerage_paise + extra_brok
    stt = buy_bd.stt_paise + sell_bd.stt_paise
    exch = buy_bd.exchange_fee_paise + sell_bd.exchange_fee_paise
    sebi = buy_bd.sebi_fee_paise + sell_bd.sebi_fee_paise
    stamp = buy_bd.stamp_duty_paise + sell_bd.stamp_duty_paise
    # Compute GST once on the combined taxable fee base to avoid split-order floor drift.
    gst = ((brokerage + exch + sebi) * costs.gst_bps) // 10_000
    total_charges = brokerage + stt + exch + sebi + stamp + gst
    gross_pnl = sell_turnover - buy_turnover

    return LedgerEntry(
        trade_date=trade_date,
        financial_year=indian_financial_year(trade_date),
        mode=mode,
        strategy_tag=strategy_tag,
        symbol=leg.contract.symbol,
        exchange=leg.contract.exchange,
        option_type=leg.contract.option_type.value,
        qty=leg.qty,
        entry_order_id=leg.entry_order_id or "",
        exit_order_id=leg.exit_order_id or leg.sl_order_id or "",
        entry_price_paise=leg.entry_price_paise,
        exit_price_paise=leg.exit_price_paise,
        exit_reason=leg.exit_reason.value if leg.exit_reason else "",
        gross_pnl_paise=gross_pnl,
        brokerage_paise=brokerage,
        stt_paise=stt,
        exchange_fee_paise=exch,
        sebi_fee_paise=sebi,
        stamp_duty_paise=stamp,
        gst_paise=gst,
        total_charges_paise=total_charges,
        net_pnl_paise=gross_pnl - total_charges,
        abs_pnl_turnover_paise=abs(gross_pnl),
        option_sell_premium_paise=sell_turnover,
    )


_VALID_MODES = frozenset({"LIVE", "PAPER", "BACKTEST"})
_ENTRY_STR_FIELDS = (
    "trade_date",
    "financial_year",
    "mode",
    "strategy_tag",
    "symbol",
    "exchange",
    "option_type",
    "entry_order_id",
    "exit_order_id",
    "exit_reason",
)
_ENTRY_INT_FIELDS = (
    "qty",
    "entry_price_paise",
    "exit_price_paise",
    "gross_pnl_paise",
    "brokerage_paise",
    "stt_paise",
    "exchange_fee_paise",
    "sebi_fee_paise",
    "stamp_duty_paise",
    "gst_paise",
    "total_charges_paise",
    "net_pnl_paise",
    "abs_pnl_turnover_paise",
    "option_sell_premium_paise",
)


def _validate_and_build_entry(data: object) -> LedgerEntry:
    if not isinstance(data, dict):
        raise ValueError("Ledger row must be a JSON object")
    for key in _ENTRY_STR_FIELDS:
        if not isinstance(data.get(key), str):
            raise TypeError(f"Ledger field {key!r} must be str")
    if data["mode"] not in _VALID_MODES:
        raise ValueError(f"Invalid ledger mode: {data['mode']!r}")
    for key in _ENTRY_INT_FIELDS:
        val = data.get(key)
        if not isinstance(val, int) or isinstance(val, bool):
            raise TypeError(f"Ledger field {key!r} must be int")
    if data["qty"] <= 0 or data["entry_price_paise"] < 0 or data["exit_price_paise"] < 0:
        raise ValueError("Ledger qty must be > 0 and prices must be >= 0")
    charge_sum = (
        data["brokerage_paise"]
        + data["stt_paise"]
        + data["exchange_fee_paise"]
        + data["sebi_fee_paise"]
        + data["stamp_duty_paise"]
        + data["gst_paise"]
    )
    if charge_sum != data["total_charges_paise"]:
        raise ValueError("Ledger total_charges_paise does not match component sum")
    if data["net_pnl_paise"] != data["gross_pnl_paise"] - data["total_charges_paise"]:
        raise ValueError("Ledger net_pnl_paise does not match gross_pnl_paise - total_charges")
    return LedgerEntry(**data)


class TradeLedger:
    """Append-only JSONL audit & tax ledger for TradeJack."""

    def __init__(self, path: str | Path = "data/tradejack_ledger.jsonl") -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def append(self, entry: LedgerEntry) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(entry), separators=(",", ":")) + "\n"
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def record_strangle_state(
        self,
        state: StrangleState,
        costs: CostConfig,
        *,
        mode: LedgerMode = "PAPER",
        strategy_tag: str = "TRADEJACK_SENSEX_STRANGLE",
    ) -> list[LedgerEntry]:
        """Persist closed filled legs from a StrangleState idempotently into the ledger."""
        existing_keys = {
            _entry_dedup_key(item)
            for item in self.load_entries(mode=mode)
            if item.trade_date == state.trade_date
        }
        recorded: list[LedgerEntry] = []
        for leg in (state.ce_leg, state.pe_leg):
            if (
                leg is None
                or leg.status is not LegStatus.CLOSED
                or leg.qty <= 0
                or leg.entry_price_paise <= 0
                or leg.exit_price_paise <= 0
            ):
                continue
            entry = _leg_to_entry(state.trade_date, leg, costs, mode, strategy_tag)
            key = _entry_dedup_key(entry)
            if key in existing_keys:
                continue
            self.append(entry)
            existing_keys.add(key)
            recorded.append(entry)
        return recorded

    def count_corrupt_lines(self) -> int:
        """Return number of unparseable JSONL lines in the ledger file."""
        if not self._path.exists():
            return 0
        corrupt = 0
        for raw_line in self._path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            try:
                data = json.loads(raw_line, parse_constant=_reject_json_constant)
                _validate_and_build_entry(data)
            except (json.JSONDecodeError, TypeError, ValueError):
                corrupt += 1
        return corrupt

    def load_entries(
        self,
        *,
        fy: str | None = None,
        mode: LedgerMode | None = None,
    ) -> list[LedgerEntry]:
        if not self._path.exists():
            return []
        entries: list[LedgerEntry] = []
        for line_no, raw_line in enumerate(
            self._path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not raw_line.strip():
                continue
            try:
                data = json.loads(raw_line, parse_constant=_reject_json_constant)
                entry = _validate_and_build_entry(data)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning(
                    "Skipping corrupt ledger line %d in %s: %s", line_no, self._path, exc
                )
                continue
            if fy is not None and entry.financial_year != fy:
                continue
            if mode is not None and entry.mode != mode:
                continue
            entries.append(entry)
        return entries

    def summarize_fy(
        self,
        fy: str,
        *,
        mode: LedgerMode | None = None,
        strict: bool = False,
    ) -> TaxSummary:
        """Aggregate FY P&L & ICAI turnover (charges use per-leg floor paise approximation)."""
        if strict and self.count_corrupt_lines() > 0:
            raise ValueError(f"Ledger {self._path} contains corrupt lines")
        entries = self.load_entries(fy=fy, mode=mode)
        if mode is None:
            modes = sorted({e.mode for e in entries})
            if len(modes) > 1:
                logger.warning("Mixing multiple ledger modes %s in %s summary", modes, fy)
        return TaxSummary(
            financial_year=fy,
            total_legs=len(entries),
            gross_pnl_paise=sum(e.gross_pnl_paise for e in entries),
            brokerage_paise=sum(e.brokerage_paise for e in entries),
            stt_paise=sum(e.stt_paise for e in entries),
            exchange_fee_paise=sum(e.exchange_fee_paise for e in entries),
            sebi_fee_paise=sum(e.sebi_fee_paise for e in entries),
            stamp_duty_paise=sum(e.stamp_duty_paise for e in entries),
            gst_paise=sum(e.gst_paise for e in entries),
            total_charges_paise=sum(e.total_charges_paise for e in entries),
            net_pnl_paise=sum(e.net_pnl_paise for e in entries),
            abs_pnl_turnover_paise=sum(e.abs_pnl_turnover_paise for e in entries),
            option_sell_premium_paise=sum(e.option_sell_premium_paise for e in entries),
        )

    def export_csv(
        self,
        dest_path: str | Path,
        *,
        fy: str | None = None,
        mode: LedgerMode | None = None,
        strict: bool = False,
    ) -> Path:
        if strict and self.count_corrupt_lines() > 0:
            raise ValueError(f"Ledger {self._path} contains corrupt lines")
        entries = self.load_entries(fy=fy, mode=mode)
        if mode is None:
            modes = sorted({e.mode for e in entries})
            if len(modes) > 1:
                logger.warning("Mixing multiple ledger modes %s in CSV export %s", modes, dest_path)
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        col_names = [f.name for f in fields(LedgerEntry)]
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=col_names)
                writer.writeheader()
                for entry in entries:
                    row = {k: _sanitize_csv_value(v) for k, v in asdict(entry).items()}
                    writer.writerow(row)
                handle.flush()
                os.fsync(handle.fileno())
            for attempt in range(3):
                try:
                    os.replace(tmp_path, target)
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.05)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return target
