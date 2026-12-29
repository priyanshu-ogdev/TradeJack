"""Append-only pure-stdlib JSONL store for public ML market features and outcomes.

Stores zero secrets, credentials, tokens, or account PII. Separate from trade ledgers.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class MarketDailyRecord:
    """Daily 09:20 IST feature & move-gate decision row (recorded on BOTH pass and SKIP)."""

    trade_date: str
    session_id: str
    or5_open: float
    or5_high: float
    or5_low: float
    or5_close: float
    or5_ws_count: int
    or5_rest_count: int
    or5_max_gap_sec: int
    threshold_bps: int
    cutoff: float
    p_move: float
    expected_excursion_bps: float
    q50_excursion_bps: float
    q90_excursion_bps: float
    allow_trade: bool
    reason: str
    india_vix: float = 0.0
    nifty_gap_bps: float = 0.0
    banknifty_gap_bps: float = 0.0
    sensex_fut_basis_bps: float = 0.0
    local_pcr_oi: float = 0.0
    atm_iv: float = 0.0
    schema_version: int = _SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class OptionSnapshotRecord:
    """Scheduled ATM-ring option snapshot row (includes dropped mode=3 OI/volume/VWAP)."""

    ts_ist: str
    trade_date: str
    snapshot_tag: str
    symbol: str
    token: str
    expiry: str
    strike_paise: int
    option_type: str
    spot_paise: int
    ltp_paise: int
    bid_paise: int
    ask_paise: int
    open_interest: int
    volume: int
    vwap_paise: int
    total_buy_qty: int
    total_sell_qty: int
    schema_version: int = _SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class TradeOutcomeRecord:
    """Post-session outcome row joined to market_daily_features by trade_date + session_id."""

    trade_date: str
    session_id: str
    mode: str
    entered: bool
    skip_reason: str
    ce_symbol: str = ""
    pe_symbol: str = ""
    qty_per_leg: int = 0
    intended_ce_px_paise: int = 0
    intended_pe_px_paise: int = 0
    actual_ce_px_paise: int = 0
    actual_pe_px_paise: int = 0
    exit_reason: str = ""
    gross_pnl_paise: int = 0
    charges_paise: int = 0
    net_pnl_paise: int = 0
    ce_mfe_paise: int = 0
    ce_mae_paise: int = 0
    pe_mfe_paise: int = 0
    pe_mae_paise: int = 0
    eod_or5_diff_bps: float = 0.0
    schema_version: int = _SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class SensexMode3SnapshotRecord:
    """1-minute Sensex BFO mode=3 snapshot for real kappa & Stage-2 calibration (public only)."""

    ts_ist: str
    trade_date: str
    spot_paise: int
    vix_level: float
    dte: int
    ce_symbol: str
    pe_symbol: str
    ce_strike_paise: int
    pe_strike_paise: int
    ce_bid_paise: int
    ce_ask_paise: int
    ce_ltp_paise: int
    ce_oi: int
    pe_bid_paise: int
    pe_ask_paise: int
    pe_ltp_paise: int
    pe_oi: int
    iv_ask_ce: float
    iv_ask_pe: float
    kappa_ce: float
    kappa_pe: float
    spread_pct: float
    vrp_ratio: float
    pin_veto: bool
    unpin_squeeze: bool
    wall_strike_inr: float
    stage1_p_move: float
    stage1_sigma_2h_bps: float
    stage2_allow: bool
    stage2_reason: str
    tod_min: int = 0
    stage1_p_barrier_prior: float = 0.0
    ewma_bias: float = 0.0
    live_cost_paise: int = 0
    shadow_er_15m: float = 0.0
    shadow_vr_5m: float = 1.0
    shadow_bpv_30m_bps: float = 0.0
    schema_version: int = _SCHEMA_VERSION


class MlFeatureStore:
    """Thread-safe append-only JSONL writer under data/ml_store/ (public market data only)."""

    def __init__(self, root_dir: str | Path = "data/ml_store") -> None:
        self._root = Path(root_dir)
        self._lock = threading.Lock()

    @property
    def root_dir(self) -> Path:
        return self._root

    def _append(
        self,
        filename: str,
        record: (
            MarketDailyRecord
            | OptionSnapshotRecord
            | TradeOutcomeRecord
            | SensexMode3SnapshotRecord
        ),
        *,
        fsync: bool = True,
    ) -> Path:
        target = self._root / filename
        line = json.dumps(asdict(record), separators=(",", ":"), allow_nan=False) + "\n"
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)
                handle.flush()
                if fsync:
                    os.fsync(handle.fileno())
        return target

    def append_daily_features(self, record: MarketDailyRecord) -> Path:
        return self._append("market_daily_features.jsonl", record)

    def append_option_snapshot(self, record: OptionSnapshotRecord) -> Path:
        return self._append("option_chain_snapshots.jsonl", record)

    def append_trade_outcome(self, record: TradeOutcomeRecord) -> Path:
        return self._append("trade_outcomes.jsonl", record)

    def append_mode3_snapshot(self, record: SensexMode3SnapshotRecord) -> Path:
        return self._append(f"sensex_mode3_{record.trade_date}.jsonl", record, fsync=False)
