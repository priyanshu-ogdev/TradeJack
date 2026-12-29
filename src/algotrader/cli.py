from __future__ import annotations

import argparse
import ipaddress
import logging
import math
import re
import secrets
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from logging.handlers import RotatingFileHandler
from pathlib import Path

from algotrader.backtest import Backtester, BacktestReport, load_historical_csv
from algotrader.broker import (
    PaperBroker,
    SmartAPIBroker,
    _attach_redactor,
    _harden_logzero,
    _redact_text,
    download_scrip_master,
)
from algotrader.broker_errors import BrokerStaticIpError
from algotrader.config import (
    CostConfig,
    RiskConfig,
    StrategyConfig,
    load_broker_config_from_env,
    load_static_ips_from_env,
    parse_ist_time_sec,
)
from algotrader.decision_math import default_sensex_lot_size
from algotrader.dynamic_entry import DynamicEntryConfig
from algotrader.dynamic_pair import DynamicPairConfig
from algotrader.ledger import LedgerMode, TradeLedger, indian_financial_year
from algotrader.models import (
    ExitReason,
    LegStatus,
    OptionContract,
    OptionType,
    StranglePhase,
    Tick,
)
from algotrader.move_gate import (
    DEFAULT_MOVE_GATE_CUTOFF,
    DEFAULT_MOVE_GATE_CUTOFFS,
    DEFAULT_MOVE_GATE_THRESHOLD_BPS,
    audit_recent_window,
    build_daily_samples,
    collect_walk_forward_predictions,
    collect_walk_forward_variance_series,
    compute_roc_auc,
    compute_threshold_metrics,
    evaluate_nested_oos_cutoff,
    evaluate_walk_forward_threshold,
    evaluate_walk_forward_variance,
    is_sensex_weekly_expiry_day,
    load_5m_bars_csv,
)
from algotrader.move_gate_eval import (
    compute_calibration_diagnostics,
    compute_slice_eval,
    evaluate_lognormal_aci_intervals,
)
from algotrader.move_gate_intraday import (
    DEFAULT_INTRADAY_THRESHOLD_BPS,
    fit_and_eval_intraday_model,
    save_intraday_model,
)
from algotrader.paper_sim import PaperSimConfig
from algotrader.premium_roll import TargetPremiumRollConfig
from algotrader.risk_guard import (
    TokenBucketRateLimiter,
    fetch_public_ipv4,
    fetch_public_ipv6,
)
from algotrader.runner import (
    CapitalSizingConfig,
    MoveGateConfig,
    SessionConfig,
    TradingSessionRunner,
)
from algotrader.runtime import (
    install_signal_handlers,
    now_ist_datetime,
    now_ist_sec,
    prevent_windows_sleep,
)
from algotrader.scrip_master import SensexScripMaster
from algotrader.sizing import allocate_strangle_lots
from algotrader.state_store import JsonStateStore
from algotrader.vix_features import (
    build_vix_or5_log_map,
    enrich_samples_with_vix_and_nifty_expiry,
)

_SENSEX_BSE_CM_TOKEN = "99919000"  # noqa: S105
_INDIA_VIX_NSE_TOKEN = "99926017"  # noqa: S105
_LIVE_CONFIRM_TOKEN = "I_UNDERSTAND_LIVE_ORDERS"  # noqa: S105
_REPO_ROOT = Path(__file__).resolve().parents[2]
_MARKET_PREOPEN_CONNECT_SEC = 9 * 3600 + 14 * 60 + 30
_FY_PATTERN = re.compile(r"^FY(\d{4})-(\d{2})$")
_EXIT_PENDING_GRACE_SEC = 5.0
logger = logging.getLogger(__name__)


def _now_ist_sec() -> int:
    return now_ist_sec()


def _mask_client_code(code: str) -> str:
    if not code:
        return "UNSET"
    if len(code) <= 3:
        return "***"
    return f"{code[:2]}***{code[-2:]}"


def _configure_session_logging(log_path: str | Path) -> None:
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        fh = RotatingFileHandler(target, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(fh)
    _attach_redactor(root)
    _harden_logzero()


def _add_session_args(cmd: argparse.ArgumentParser, *, include_mode: bool) -> None:
    _add_strategy_args(cmd)
    if include_mode:
        cmd.add_argument("--mode", choices=("paper", "live"), default="paper")
        cmd.add_argument(
            "--confirm-live",
            default="",
            help=f"Required verbatim value for --mode live: {_LIVE_CONFIRM_TOKEN}",
        )
    cmd.add_argument("--env-file", default=".env", help="Path to .env with ANGEL_* credentials")
    cmd.add_argument("--refresh-scrip-master", action="store_true")
    cmd.add_argument(
        "--ledger",
        default=None,
        help="JSONL ledger path (defaults: data/paper_ledger.jsonl or data/tradejack_ledger.jsonl)",
    )
    cmd.add_argument(
        "--state-path",
        default=None,
        help="State file path (defaults: data/paper_state.json or data/live_state.json)",
    )
    cmd.add_argument(
        "--kill-switch-file",
        default=str(_REPO_ROOT / "KILL_SWITCH"),
        help="Absolute path to KILL_SWITCH sentinel file",
    )
    cmd.add_argument(
        "--log-file",
        default=str(_REPO_ROOT / "logs" / "tradejack.log"),
        help="Rotating session log file path",
    )
    cmd.add_argument(
        "--ws-band-pts",
        type=int,
        default=3000,
        help="WebSocket strike band around spot in index points (default 3000)",
    )
    cmd.add_argument("--duration-sec", type=int, default=0, help="0 runs until auto-exit/Ctrl+C")
    cmd.add_argument(
        "--auto-exit-ist",
        default="15:32:00",
        help="Auto-exit after post-close reconcile at HH:MM:SS IST (default 15:32:00)",
    )
    cmd.add_argument("--export-eod-csv", default=None, help="Optional EOD CA-ready CSV path")
    cmd.add_argument(
        "--squareoff-on-exit",
        action="store_true",
        help="Square off open legs on Ctrl+C/SIGTERM (default leaves exchange SL intact)",
    )
    cmd.add_argument(
        "--max-combined-premium-inr",
        type=float,
        default=20_000.0,
        help="Hard cap on combined CE+PE entry premium in INR (default 20000)",
    )
    cmd.add_argument(
        "--capital-inr",
        type=float,
        default=0.0,
        help="Optional fixed 50/50 capital sizing budget in INR (0 uses --lots)",
    )
    cmd.add_argument(
        "--use-rms-cash",
        action="store_true",
        help="Use live Angel One available cash for 50/50 lot sizing",
    )
    cmd.add_argument(
        "--max-order-qty",
        type=int,
        default=1000,
        help="Single-order qty ceiling (default 1000; 50 lots@20 Dec / 40 lots@25 Jan 2027)",
    )
    cmd.add_argument(
        "--safety-buffer-bps",
        type=int,
        default=200,
        help="Cash buffer bps for capital/RMS lot sizing (default 200)",
    )
    cmd.add_argument(
        "--allow-unequal-lots",
        action="store_true",
        help="Allow independent 50/50 leg lot counts during capital/RMS sizing",
    )
    cmd.add_argument("--min-dte", type=int, default=0, help="Min days to expiry (default 0)")
    cmd.add_argument("--max-dte", type=int, default=7, help="Max days to expiry (default 7)")
    cmd.add_argument(
        "--max-bid-ask-spread-bps",
        type=int,
        default=1000,
        help="Max acceptable bid-ask spread in bps (default 1000)",
    )
    cmd.add_argument(
        "--move-gate-csv",
        default=None,
        help="Optional 5m Sensex CSV enabling real-time 09:20 OR5 move-gate filter",
    )
    cmd.add_argument(
        "--ml-store-dir",
        default=None,
        help="Optional append-only public ML feature store dir (e.g. data/ml_store)",
    )
    _add_intraday_and_stage2_args(cmd)
    cmd.add_argument(
        "--move-gate-threshold-bps",
        type=int,
        default=None,
        help=f"Move-gate bps threshold (default {DEFAULT_MOVE_GATE_THRESHOLD_BPS})",
    )
    cmd.add_argument(
        "--move-gate-cutoff",
        type=float,
        default=None,
        help=f"Move-gate probability cutoff (default {DEFAULT_MOVE_GATE_CUTOFF:.2f})",
    )
    cmd.add_argument("--move-gate-skip-friday", action="store_true")
    cmd.add_argument("--move-gate-fail-open", action="store_true")
    cmd.add_argument("--allow-reentry", action="store_true")
    cmd.add_argument(
        "--reentry-cooldown-sec",
        type=int,
        default=300,
        help="Cooldown seconds between closed trade and next re-entry (default 300)",
    )
    cmd.add_argument(
        "--entry-order-type",
        choices=("MARKET", "LIMIT"),
        default="MARKET",
        help="Entry order type (use LIMIT with --entry-limit-slippage-bps for BFO safety)",
    )
    cmd.add_argument(
        "--entry-limit-slippage-bps",
        type=int,
        default=100,
        help="Marketable LIMIT buy buffer above ask in bps (default 100)",
    )
    cmd.add_argument(
        "--exit-order-type",
        choices=("MARKET", "LIMIT"),
        default="MARKET",
        help="Non-urgent exit order type (TP/stagnation; urgent exits still escalate)",
    )
    cmd.add_argument(
        "--exit-limit-slippage-bps",
        type=int,
        default=200,
        help="Marketable LIMIT sell buffer below bid in bps (default 200)",
    )
    cmd.add_argument(
        "--bfo-safe-limits",
        action="store_true",
        help="Enforce BFO-14 marketable LIMIT ladder on ALL orders including urgent exits",
    )
    cmd.add_argument(
        "--sim-reject-market",
        action="store_true",
        help="Paper mode: reject raw MARKET orders like BSE 'Market Order Out Of Range'",
    )
    cmd.add_argument(
        "--entry-mode",
        choices=("immediate", "dynamic_buy_stop", "target_premium_roll"),
        default="immediate",
        help="Entry execution mode (immediate, dynamic_buy_stop, or target_premium_roll)",
    )
    cmd.add_argument("--dyn-rebound-bps", type=int, default=500)
    cmd.add_argument("--dyn-buy-limit-buffer-bps", type=int, default=200)
    cmd.add_argument("--dyn-max-entry-price-inr", type=float, default=0.0)
    cmd.add_argument("--dyn-min-entry-price-inr", type=float, default=5.0)
    cmd.add_argument("--dyn-step-ticks", type=int, default=2)
    cmd.add_argument("--dyn-pair-fill-timeout-sec", type=int, default=120)
    _add_roll_args(cmd)


def _add_roll_args(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument("--target-premium-inr", type=float, default=40.0)
    cmd.add_argument("--target-min-inr", type=float, default=35.0)
    cmd.add_argument("--entry-limit-cap-inr", type=float, default=50.0)
    cmd.add_argument("--roll-trigger-inr", type=float, default=60.0)
    cmd.add_argument("--roll-max-limit-inr", type=float, default=58.0)
    cmd.add_argument("--roll-buffer-bps", type=int, default=200)
    cmd.add_argument("--roll-max-attempts", type=int, default=3)
    cmd.add_argument("--roll-max-skew-pts", type=int, default=300)
    cmd.add_argument(
        "--roll-limit-mode",
        choices=("capped", "step_down", "pct_discount", "fixed_passive"),
        default="capped",
    )
    cmd.add_argument("--roll-fixed-buy-limit-inr", type=float, default=0.0)
    cmd.add_argument("--roll-passive-step-inr", type=float, default=5.0)
    cmd.add_argument("--roll-passive-discount-bps", type=int, default=1000)
    cmd.add_argument(
        "--roll-trigger-mode",
        choices=("abs", "pct", "either"),
        default="abs",
    )
    cmd.add_argument("--roll-spike-pct-bps", type=int, default=2000)
    cmd.add_argument("--roll-max-match-skew-inr", type=float, default=5.0)
    cmd.add_argument("--roll-pair-fill-timeout-sec", type=int, default=120)
    cmd.add_argument("--roll-chase-after-sec", type=int, default=0)
    cmd.add_argument("--roll-cancel-timeout-sec", type=int, default=5)
    cmd.add_argument("--roll-modify-cooldown-ms", type=int, default=500)
    cmd.add_argument("--roll-max-combined-inr", type=float, default=0.0)
    cmd.add_argument("--roll-max-spot-drift-bps", type=int, default=0)
    cmd.add_argument("--roll-max-leg-ratio-bps", type=int, default=0)
    cmd.add_argument(
        "--roll-joint-dip-mode",
        choices=("off", "rebound"),
        default="off",
    )
    cmd.add_argument("--roll-joint-rebound-bps", type=int, default=300)
    cmd.add_argument("--roll-joint-confirm-ticks", type=int, default=2)
    cmd.add_argument("--roll-dip-deadline-reserve-sec", type=int, default=60)
    cmd.add_argument("--roll-reanchor-down-bps", type=int, default=0)
    cmd.add_argument("--roll-max-reanchor-attempts", type=int, default=2)
    cmd.add_argument("--roll-max-match-attempts", type=int, default=2)
    cmd.add_argument("--roll-max-chase-steps", type=int, default=3)
    cmd.add_argument("--roll-max-transient-retries", type=int, default=3)
    cmd.add_argument(
        "--roll-match-direction",
        choices=("cheaper_or_equal", "symmetric_legacy"),
        default="cheaper_or_equal",
    )
    cmd.add_argument("--roll-match-in-capped", action="store_true")
    cmd.add_argument("--roll-max-rolling-wait-sec", type=int, default=15)
    cmd.add_argument("--roll-spike-confirm-ticks", type=int, default=1)
    cmd.add_argument("--roll-max-chase-over-fill-inr", type=float, default=0.0)
    cmd.add_argument(
        "--roll-pair-handoff-policy",
        choices=("per_leg_immediate", "pair_complete_only"),
        default="per_leg_immediate",
    )
    cmd.add_argument(
        "--latency-ms",
        type=int,
        default=350,
        help="Simulated order RTT latency in ms (paper mode default 350)",
    )
    cmd.add_argument(
        "--ideal-paper",
        action="store_true",
        help="Disable latency/depth/impact simulation (legacy zero-latency paper mode)",
    )
    cmd.add_argument(
        "--require-bid-ask",
        action="store_true",
        help="Require live bid/ask quotes before paper entry (always forced in live mode)",
    )
    cmd.add_argument(
        "--max-trades",
        type=int,
        default=1,
        help="Max trades per day (default 1; prevents immediate re-entry loops)",
    )
    cmd.add_argument(
        "--max-daily-loss-inr",
        type=float,
        default=5000.0,
        help="Daily MTM loss kill-switch threshold in INR (default 5000)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for TradeJack."""
    parser = argparse.ArgumentParser(
        prog="tradejack",
        description="TradeJack — BSE Sensex Long Strangle engine, tax ledger & SmartAPI toolkit",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    st = sub.add_parser("status", help="Check .env, IPv4/IPv6, margin, positions & holdings")
    st.add_argument("--env-file", default=".env", help="Path to .env with ANGEL_* credentials")

    tx = sub.add_parser("tax-report", help="Summarize FY P&L, charges & ICAI F&O turnover")
    tx.add_argument("--ledger", default="data/tradejack_ledger.jsonl", help="Path to JSONL ledger")
    tx.add_argument("--fy", default=None, help="Indian FY tag (e.g. FY2026-27)")
    tx.add_argument(
        "--mode",
        choices=("LIVE", "PAPER", "BACKTEST", "ALL"),
        default=None,
    )
    tx.add_argument("--export-csv", default=None, help="Optional CA-ready CSV output path")

    bt = sub.add_parser("backtest", help="Run historical CSV backtest")
    _add_strategy_args(bt)
    bt.add_argument("--csv", required=True, help="Path to historical tick/bar CSV")
    bt.add_argument("--scrip-master", required=True, help="Path to Angel One ScripMaster JSON")
    bt.add_argument("--allow-reentry", action="store_true")

    sw = sub.add_parser("sweep", help="Sweep strike offsets, SL, and stagnation rules")
    sw.add_argument("--csv", required=True, help="Path to historical tick/bar CSV")
    sw.add_argument("--scrip-master", required=True, help="Path to Angel One ScripMaster JSON")
    sw.add_argument("--offsets", default="300,500,700", help="Comma-separated point offsets")
    sw.add_argument("--sl-pcts", default="0.35,0.50", help="Comma-separated SL fractions")
    sw.add_argument("--stagnation-secs", default="0,1800,2700", help="0 disables stagnation exit")

    tr = sub.add_parser("trade", help="Run full 09:00-15:30 IST resilient session (paper or live)")
    _add_session_args(tr, include_mode=True)

    pl = sub.add_parser("paper-live", help="Alias for `trade --mode paper` (live ticks -> paper)")
    _add_session_args(pl, include_mode=False)

    pa = sub.add_parser(
        "plan-allocation",
        help="Calculate 50/50 CE/PE lots, BFO freeze_qty slices, fees & buffer",
    )
    pa.add_argument("--capital-inr", type=float, required=True, help="Total capital in INR")
    pa.add_argument("--ce-price", type=float, required=True, help="CE max/entry price in INR")
    pa.add_argument("--pe-price", type=float, required=True, help="PE max/entry price in INR")
    pa.add_argument(
        "--lot-size",
        type=int,
        default=None,
        help="Default: auto by --trade-date (20 Dec 2026 / 25 Jan 2027+)",
    )
    pa.add_argument("--freeze-qty", type=int, default=1000, help="BFO freeze qty per order")
    pa.add_argument("--target-lots", type=int, default=None, help="Optional max desired lots/leg")
    pa.add_argument(
        "--buffer-bps", type=int, default=200, help="Safety buffer in bps (default 200)"
    )
    pa.add_argument(
        "--max-combined-premium-inr",
        type=float,
        default=20_000.0,
        help="Hard combined CE+PE premium cap matching live RiskConfig (default 20000)",
    )
    pa.add_argument(
        "--max-order-qty",
        type=int,
        default=1000,
        help="Single-order qty ceiling matching live StrategyConfig (default 1000)",
    )
    eq_grp = pa.add_mutually_exclusive_group()
    eq_grp.add_argument(
        "--equal-lots",
        action="store_true",
        help="Force equal CE & PE lot count (default)",
    )
    eq_grp.add_argument(
        "--allow-unequal-lots",
        action="store_true",
        help="Allow independent 50/50 leg budgets yielding unequal lot counts",
    )
    pa.add_argument(
        "--trade-date",
        default=None,
        help="Optional YYYY-MM-DD trade date for fee schedule (default: today IST)",
    )
    pa.add_argument(
        "--expiry-date",
        default=None,
        help="Optional YYYY-MM-DD option expiry date (20->25 lot flip on 2027-01-07)",
    )

    _add_move_gate_subparser(sub)
    _add_move_gate_2h_subparser(sub)
    return parser


def _add_intraday_and_stage2_args(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--intraday-gate-model",
        default=None,
        help="Optional JSON model exported by tradejack move-gate-2h",
    )
    cmd.add_argument(
        "--intraday-gate-mode",
        choices=("off", "shadow", "enforce"),
        default="off",
        help="Sensex anytime-2h BarrierPrior gate mode (default off)",
    )
    cmd.add_argument("--intraday-gate-cutoff", type=float, default=None)
    cmd.add_argument(
        "--intraday-history-csv",
        default=None,
        help="Optional 5m Sensex CSV for refreshing live daily_ctx (< trade_date)",
    )
    cmd.add_argument(
        "--intraday-vix-csv",
        default=None,
        help="Optional 5m India VIX CSV for refreshing live daily_ctx (< trade_date)",
    )
    cmd.add_argument(
        "--stage2-gate-mode",
        choices=("off", "shadow", "enforce"),
        default="off",
        help="Sensex mode=3 VRP/GEX physics gate mode (default off)",
    )
    cmd.add_argument("--stage2-max-dte", type=int, default=1)
    cmd.add_argument("--stage2-min-vrp-ratio", type=float, default=1.15)
    cmd.add_argument("--stage2-max-spread-pct", type=float, default=0.025)
    cmd.add_argument(
        "--enable-live-vix",
        action="store_true",
        help="Subscribe isolated NSE INDIA VIX (99926017) for Sensex kappa/VRP parity",
    )


def _add_move_gate_2h_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    mg2 = sub.add_parser(
        "move-gate-2h",
        help="Train/evaluate pure-stdlib Sensex anytime-2h BarrierPrior + EWMA model",
    )
    mg2.add_argument("--csv", default="data/history/sensex_5m.csv", help="5m Sensex CSV path")
    mg2.add_argument(
        "--vix-csv", default="data/history/india_vix_5m.csv", help="5m India VIX CSV path"
    )
    mg2.add_argument("--threshold-bps", type=float, default=DEFAULT_INTRADAY_THRESHOLD_BPS)
    mg2.add_argument("--cutoff", type=float, default=0.50)
    mg2.add_argument("--test-start", default="2025-07-01", help="OOS test start YYYY-MM-DD")
    mg2.add_argument("--out", default=None, help="Optional JSON path to save fitted model")


def _run_move_gate_2h(args: argparse.Namespace) -> int:
    model, summary = fit_and_eval_intraday_model(
        args.csv,
        args.vix_csv,
        threshold_bps=args.threshold_bps,
        cutoff=args.cutoff,
        test_start=date.fromisoformat(args.test_start),
    )
    print(
        f"sensex_2h_barrier train_days={model.train_days} train_rows={model.train_rows} "
        f"train_end={model.train_end_date} ctx_as_of={summary.ctx_as_of_date} "
        f"kappa={summary.barrier_kappa:.3f} test_days={summary.test_days} "
        f"test_rows={summary.test_rows} pos={summary.pos_rate:.2%} "
        f"mean_p={summary.mean_pred:.4f} mean_p_ewma={summary.mean_pred_ewma:.4f} "
        f"auc={summary.auc:.4f} auc_p0={summary.auc_barrier_only:.4f} "
        f"auc_ewma={summary.auc_ewma:.4f} ll={summary.logloss:.4f} br={summary.brier:.4f} "
        f"ll_p0={summary.logloss_barrier_only:.4f} br_p0={summary.brier_barrier_only:.4f} "
        f"ll_ewma={summary.logloss_ewma:.4f} br_ewma={summary.brier_ewma:.4f} "
        f"rev={summary.reversal_rate:.2%}"
    )
    if args.out:
        saved = save_intraday_model(model, args.out)
        print(f"saved_model={saved}")
    return 0


def _add_move_gate_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    mg = sub.add_parser(
        "move-gate",
        help="Evaluate causal Mon-Fri volatility gate & expected move on 5m CSV",
    )
    mg.add_argument("--csv", default="data/history/sensex_5m.csv", help="5m Sensex CSV path")
    mg.add_argument(
        "--thresholds-bps",
        default="30,50,70,100",
        help="Comma-separated bps thresholds (30=0.3%%, 50=0.5%%, 70=0.7%%, 100=1.0%%)",
    )
    fri_grp = mg.add_mutually_exclusive_group()
    fri_grp.add_argument(
        "--include-friday",
        action="store_true",
        default=True,
        help="Include Friday cycle-open day inside the gate (default on)",
    )
    fri_grp.add_argument("--skip-friday", action="store_true", help="Exclude Friday completely")
    mg.add_argument(
        "--cutoffs",
        default=",".join(f"{c:.2f}" for c in DEFAULT_MOVE_GATE_CUTOFFS),
        help="Probability cutoffs to sweep for TP/FP/F1/F0.5",
    )
    mg.add_argument("--audit-since", default=None, help="Audit every day since YYYY-MM-DD")
    mg.add_argument(
        "--vix-csv",
        default=None,
        help="Optional 5m India VIX CSV (NSE:99926017) adding log(VIX)+NiftyExp",
    )
    mg.add_argument(
        "--audit-threshold-bps",
        "--threshold-bps",
        type=int,
        default=DEFAULT_MOVE_GATE_THRESHOLD_BPS,
    )
    mg.add_argument(
        "--audit-cutoff",
        "--cutoff",
        type=float,
        default=DEFAULT_MOVE_GATE_CUTOFF,
    )


def _add_strategy_args(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument("--lots", type=int, default=1)
    cmd.add_argument("--offset-mode", choices=("points", "percent"), default="points")
    cmd.add_argument("--offset-value", type=float, default=500.0)
    cmd.add_argument("--sl-pct", type=float, default=0.50)
    cmd.add_argument("--sl-limit-buffer-bps", type=int, default=500)
    cmd.add_argument("--tp-multiplier", type=float, default=None)
    cmd.add_argument("--tp-anchor", choices=("entry", "post_entry_low"), default="entry")
    cmd.add_argument("--tp-near-bps", type=int, default=0)
    cmd.add_argument("--tp-confirm-on-bid", action="store_true")
    cmd.add_argument("--close-loser-on-winner-tp", action="store_true")
    cmd.add_argument("--trail-mode", choices=("continuous", "step_ladder"), default="continuous")
    cmd.add_argument(
        "--exit-profile",
        choices=("leg_default", "comb50_no_r1"),
        default="leg_default",
        help="Exit profile: leg_default (current) or comb50_no_r1 (-50% comb SL, no R1 clip)",
    )
    cmd.add_argument("--combined-sl-pct", type=float, default=None)
    cmd.add_argument("--max-hold-sec", type=int, default=None)
    cmd.add_argument("--trail-activate-pct", type=float, default=None)
    cmd.add_argument("--trail-activation-mode", choices=("pct", "net_breakeven"), default="pct")
    cmd.add_argument("--min-net-profit-inr", type=float, default=0.0)
    cmd.add_argument("--trail-distance-pct", type=float, default=None)
    cmd.add_argument("--trail-step-ticks", type=int, default=4)
    cmd.add_argument("--trail-modify-cooldown-ms", type=int, default=500)
    cmd.add_argument("--loser-tighten-on-winner-rung", action="store_true")
    cmd.add_argument("--loser-tighten-drop-bps", type=int, default=1000)
    cmd.add_argument("--sl-trigger-basis", choices=("ltp", "bid"), default="ltp")
    cmd.add_argument(
        "--move-to-cost-mode", choices=("leg_entry", "net_breakeven"), default="leg_entry"
    )
    cmd.add_argument("--entry-start", default="09:20:00")
    cmd.add_argument("--entry-end", default="09:30:00")
    cmd.add_argument("--expiry-squareoff", default="12:00:00")
    cmd.add_argument("--squareoff", default="15:10:00")
    cmd.add_argument("--stagnation-sec", type=int, default=None)
    cmd.add_argument("--balance-premium-max-steps", type=int, default=0)
    cmd.add_argument("--balance-premium-max-skew-bps", type=int, default=2500)


def run_parameter_sweep(
    csv_path: str | Path,
    scrip_path: str | Path,
    offsets: Sequence[float],
    sl_pcts: Sequence[float],
    stagnation_secs: Sequence[int],
) -> list[tuple[float, float, int, BacktestReport]]:
    """Evaluate grid combinations of strike offsets, SL %, and stagnation windows."""
    master = SensexScripMaster.from_json_file(scrip_path)
    rows = load_historical_csv(csv_path)
    costs = CostConfig()
    results: list[tuple[float, float, int, BacktestReport]] = []
    for off in offsets:
        for sl in sl_pcts:
            for stag in stagnation_secs:
                cfg = StrategyConfig(
                    otm_offset_mode="points",
                    otm_offset_value=off,
                    sl_pct=sl,
                    stagnation_check_sec=stag if stag > 0 else None,
                )
                rep = Backtester(cfg, costs, master).run(rows)
                results.append((off, sl, stag, rep))
    results.sort(key=lambda item: item[3].net_pnl_paise, reverse=True)
    return results


def _canonical_ip_match(expected: str | None, actual: str | None, *, ipv6: bool) -> bool:
    if not expected or not actual:
        return False
    try:
        if ipv6:
            return ipaddress.IPv6Address(expected.strip()) == ipaddress.IPv6Address(actual.strip())
        return ipaddress.IPv4Address(expected.strip()) == ipaddress.IPv4Address(actual.strip())
    except ipaddress.AddressValueError:
        return False


def _connect_with_retry(
    broker: SmartAPIBroker,
    stop_event: threading.Event,
    *,
    max_attempts: int = 8,
) -> None:
    backoff = 1.0
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        if stop_event.is_set():
            raise RuntimeError("Interrupted before broker connect completed")
        try:
            broker.connect()
            return
        except Exception as exc:  # noqa: BLE001 — retry transient login/network blips
            last_exc = exc
            logger.warning("Connect attempt %d/%d failed: %s", attempt, max_attempts, exc)
            if attempt == max_attempts:
                break
            stop_event.wait(backoff)
            backoff = min(30.0, backoff * 2.0)
    raise RuntimeError(f"Broker connect failed after {max_attempts} attempts: {last_exc}")


def _append_unique_tokens(tokens: list[str], candidates: list[str]) -> None:
    for tok in candidates:
        if tok and tok not in tokens:
            tokens.append(tok)


def _build_ws_token_list(
    master: SensexScripMaster,
    expiry: date,
    spot_paise: int,
    args: argparse.Namespace,
    runner: TradingSessionRunner,
) -> list[str]:
    band_paise = max(50_000, args.ws_band_pts * 100)
    tokens = master.tokens_near_spot(expiry, spot_paise, band_paise=band_paise)
    ce, pe = master.select_balanced_strangle_contracts(
        expiry,
        spot_paise,
        args.offset_mode,
        args.offset_value,
        ltp_by_token={},
    )
    extra = [ce.token, pe.token]
    # Always re-subscribe any restored open/pending legs even if spot drifted outside ws_band_pts.
    extra.extend(
        leg.contract.token
        for leg in (runner.state.ce_leg, runner.state.pe_leg)
        if leg is not None and leg.status is not LegStatus.CLOSED
    )
    if runner._roll_state is not None:
        extra.extend(
            w.contract.token for w in (runner._roll_state.ce_watch, runner._roll_state.pe_watch)
        )
    if runner._pair_state is not None:
        extra.extend(
            w.contract.token for w in (runner._pair_state.ce_watch, runner._pair_state.pe_watch)
        )
    _append_unique_tokens(tokens, extra)
    return tokens


def _wait_pre_open(stop_event: threading.Event, runner: TradingSessionRunner) -> None:
    while not stop_event.is_set():
        now_s = _now_ist_sec()
        if now_s >= _MARKET_PREOPEN_CONNECT_SEC:
            return
        if runner.state.phase is StranglePhase.HALTED or runner._risk.is_kill_switch_active(
            force=True
        ):
            return
        stop_event.wait(1.0)


def _fetch_ltp_with_retry(
    live_feed: SmartAPIBroker,
    exch: str,
    symbol: str,
    token: str,
    stop_event: threading.Event,
    *,
    max_attempts: int = 5,
) -> int:
    backoff = 1.0
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        if stop_event.is_set():
            raise RuntimeError("Interrupted before spot LTP fetch completed")
        try:
            return live_feed.fetch_ltp_paise(exch, symbol, token)
        except Exception as exc:  # noqa: BLE001 — retry transient auth/network blips
            if isinstance(exc, BrokerStaticIpError):
                raise
            last_exc = exc
            logger.warning("Spot LTP attempt %d/%d failed: %s", attempt, max_attempts, exc)
            if "auth" in type(exc).__name__.lower():
                try:
                    live_feed.refresh_session()
                except Exception as ref_exc:  # noqa: BLE001 — keep retrying transient refresh
                    logger.warning("Spot LTP auth refresh failed: %s", ref_exc)
            if attempt == max_attempts:
                break
            stop_event.wait(backoff)
            backoff = min(10.0, backoff * 2.0)
    raise RuntimeError(f"Spot LTP fetch failed after {max_attempts} attempts: {last_exc}")


def _download_scrip_with_fallback(
    scrip_path: Path,
    *,
    force_refresh: bool,
    max_age_hours: float = 24.0,
) -> None:
    exists = scrip_path.exists()
    age_hours = (time.time() - scrip_path.stat().st_mtime) / 3600.0 if exists else 9999.0
    if not force_refresh and exists and age_hours <= max_age_hours:
        return
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            download_scrip_master(scrip_path)
            return
        except Exception as exc:  # noqa: BLE001 — fall back to stale cache if present
            last_exc = exc
            logger.warning("ScripMaster download attempt %d/3 failed: %s", attempt, exc)
            if attempt < 3:
                time.sleep(float(attempt))
    if exists:
        logger.warning(
            "Using stale ScripMaster cache (%.1fh old) after download failure: %s",
            age_hours,
            last_exc,
        )
        return
    raise RuntimeError(f"ScripMaster download failed and no cache exists: {last_exc}")


def _validate_fy_tag(fy: str) -> str:
    match = _FY_PATTERN.fullmatch(fy)
    if match is None:
        raise ValueError(f"Invalid --fy tag '{fy}'; expected FYyyyy-yy (e.g. FY2026-27)")
    start_year = int(match.group(1))
    end_yy = int(match.group(2))
    if (start_year + 1) % 100 != end_yy:
        raise ValueError(f"Invalid --fy tag '{fy}'; end year must follow start year")
    return fy


def _validate_fixed_passive_cli_args(args: argparse.Namespace) -> None:
    val = args.roll_fixed_buy_limit_inr
    if val < 0:
        raise ValueError(f"--roll-fixed-buy-limit-inr must be >= 0, got {val}")
    is_fp = args.entry_mode == "target_premium_roll" and args.roll_limit_mode == "fixed_passive"
    if val != 0 and not is_fp:
        raise ValueError(
            "--roll-fixed-buy-limit-inr requires --entry-mode target_premium_roll "
            "and --roll-limit-mode fixed_passive"
        )
    if is_fp and round(val * 100) < 500:
        raise ValueError(
            f"--roll-fixed-buy-limit-inr must be >= Rs 5.00 (min option premium), got {val}"
        )


def _validate_trail_cli_args(args: argparse.Namespace) -> None:
    if args.min_net_profit_inr < 0:
        raise ValueError("--min-net-profit-inr must be >= 0")
    if args.trail_step_ticks < 1:
        raise ValueError("--trail-step-ticks must be >= 1")
    if args.trail_modify_cooldown_ms < 0:
        raise ValueError("--trail-modify-cooldown-ms must be >= 0")
    if not (0 <= args.tp_near_bps < 5_000):
        raise ValueError("--tp-near-bps must be in [0, 5000)")
    if not (1 <= args.loser_tighten_drop_bps < 10_000):
        raise ValueError("--loser-tighten-drop-bps must be in [1, 10000)")
    if (
        args.trail_distance_pct is not None
        and args.trail_activate_pct is None
        and args.trail_activation_mode != "net_breakeven"
        and args.trail_mode != "step_ladder"
    ):
        raise ValueError(
            "--trail-distance-pct requires --trail-activate-pct, "
            "--trail-activation-mode net_breakeven, or --trail-mode step_ladder"
        )


def _validate_session_numeric_args(args: argparse.Namespace) -> None:
    for label, val in (
        ("--capital-inr", args.capital_inr),
        ("--max-daily-loss-inr", args.max_daily_loss_inr),
        ("--max-combined-premium-inr", args.max_combined_premium_inr),
        ("--dyn-max-entry-price-inr", args.dyn_max_entry_price_inr),
        ("--dyn-min-entry-price-inr", args.dyn_min_entry_price_inr),
        ("--target-premium-inr", args.target_premium_inr),
        ("--target-min-inr", args.target_min_inr),
        ("--entry-limit-cap-inr", args.entry_limit_cap_inr),
        ("--roll-trigger-inr", args.roll_trigger_inr),
        ("--roll-max-limit-inr", args.roll_max_limit_inr),
        ("--roll-fixed-buy-limit-inr", args.roll_fixed_buy_limit_inr),
        ("--roll-passive-step-inr", args.roll_passive_step_inr),
        ("--roll-max-match-skew-inr", args.roll_max_match_skew_inr),
        ("--roll-max-combined-inr", args.roll_max_combined_inr),
        ("--roll-max-chase-over-fill-inr", args.roll_max_chase_over_fill_inr),
        ("--min-net-profit-inr", args.min_net_profit_inr),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{label} must be finite, got {val}")
    if args.max_combined_premium_inr <= 0:
        raise ValueError("--max-combined-premium-inr must be > 0")
    if args.capital_inr < 0:
        raise ValueError("--capital-inr must be >= 0")
    if args.use_rms_cash and args.capital_inr > 0:
        raise ValueError("--use-rms-cash and --capital-inr are mutually exclusive")
    if args.duration_sec < 0:
        raise ValueError("--duration-sec must be >= 0")
    _validate_trail_cli_args(args)
    _validate_fixed_passive_cli_args(args)
    if args.ledger is not None and not args.ledger.strip():
        raise ValueError("--ledger cannot be empty or whitespace")
    if args.state_path is not None and not args.state_path.strip():
        raise ValueError("--state-path cannot be empty or whitespace")


def _validate_intraday_cli_args(args: argparse.Namespace) -> None:
    if args.intraday_gate_mode == "off" and args.intraday_gate_model is not None:
        raise ValueError("--intraday-gate-model requires --intraday-gate-mode shadow or enforce")
    if args.intraday_gate_mode != "off" and not (
        args.intraday_gate_model and args.intraday_gate_model.strip()
    ):
        raise ValueError(
            f"--intraday-gate-mode {args.intraday_gate_mode} requires --intraday-gate-model"
        )
    hist_csv = args.intraday_history_csv.strip() if args.intraday_history_csv is not None else None
    vix_csv = args.intraday_vix_csv.strip() if args.intraday_vix_csv is not None else None
    if bool(hist_csv) != bool(vix_csv) or (
        (args.intraday_history_csv is not None and not hist_csv)
        or (args.intraday_vix_csv is not None and not vix_csv)
    ):
        raise ValueError(
            "--intraday-history-csv and --intraday-vix-csv must both be non-empty paths"
        )
    if (
        args.stage2_gate_mode != "off" or args.intraday_gate_mode != "off"
    ) and not args.enable_live_vix:
        logger.warning(
            "Running intraday/stage2 gate without --enable-live-vix; "
            "live kappa & VIX deltas will be 0.0"
        )


def _build_session_configs(
    args: argparse.Namespace,
    *,
    is_live: bool,
    static_v4: str | None,
    static_v6: str | None,
) -> tuple[StrategyConfig, RiskConfig, CapitalSizingConfig | None, MoveGateConfig | None]:
    if args.allow_reentry and args.max_trades < 2:
        raise ValueError("--allow-reentry requires --max-trades >= 2")
    _validate_session_numeric_args(args)
    mg_csv = args.move_gate_csv.strip() if args.move_gate_csv is not None else None
    if args.move_gate_csv is not None and not mg_csv:
        raise ValueError("--move-gate-csv cannot be empty or whitespace")
    has_mg_override = (
        args.move_gate_threshold_bps is not None
        or args.move_gate_cutoff is not None
        or args.move_gate_skip_friday
        or args.move_gate_fail_open
    )
    if mg_csv is None and has_mg_override:
        raise ValueError("--move-gate-* flags require --move-gate-csv to be set")
    _validate_intraday_cli_args(args)
    if args.roll_modify_cooldown_ms < 0:
        raise ValueError(
            f"--roll-modify-cooldown-ms must be >= 0, got {args.roll_modify_cooldown_ms}"
        )
    prem_roll = (
        TargetPremiumRollConfig(
            target_premium_paise=round(args.target_premium_inr * 100),
            target_min_paise=round(args.target_min_inr * 100),
            entry_limit_cap_paise=round(args.entry_limit_cap_inr * 100),
            roll_trigger_paise=round(args.roll_trigger_inr * 100),
            roll_max_buy_limit_paise=round(args.roll_max_limit_inr * 100),
            roll_buffer_bps=args.roll_buffer_bps,
            max_rolls_per_leg=args.roll_max_attempts,
            max_distance_skew_paise=args.roll_max_skew_pts * 100,
            limit_mode=args.roll_limit_mode,
            fixed_buy_limit_paise=round(args.roll_fixed_buy_limit_inr * 100),
            passive_step_paise=round(args.roll_passive_step_inr * 100),
            passive_discount_bps=args.roll_passive_discount_bps,
            roll_trigger_mode=args.roll_trigger_mode,
            roll_spike_pct_bps=args.roll_spike_pct_bps,
            max_match_skew_paise=round(args.roll_max_match_skew_inr * 100),
            pair_fill_timeout_sec=args.roll_pair_fill_timeout_sec,
            chase_after_sec=args.roll_chase_after_sec,
            cancel_confirm_timeout_sec=args.roll_cancel_timeout_sec,
            modify_cooldown_ns=args.roll_modify_cooldown_ms * 1_000_000,
            max_combined_per_share_paise=round(args.roll_max_combined_inr * 100),
            max_spot_drift_bps=args.roll_max_spot_drift_bps,
            max_leg_price_ratio_bps=args.roll_max_leg_ratio_bps,
            joint_dip_mode=args.roll_joint_dip_mode,
            joint_rebound_bps=args.roll_joint_rebound_bps,
            joint_min_confirm_ticks=args.roll_joint_confirm_ticks,
            dip_deadline_reserve_sec=args.roll_dip_deadline_reserve_sec,
            reanchor_down_bps=args.roll_reanchor_down_bps,
            max_reanchor_attempts=args.roll_max_reanchor_attempts,
            max_match_attempts=args.roll_max_match_attempts,
            max_chase_steps=args.roll_max_chase_steps,
            max_transient_retries=args.roll_max_transient_retries,
            match_direction=args.roll_match_direction,
            match_in_capped_mode=args.roll_match_in_capped,
            max_rolling_wait_sec=args.roll_max_rolling_wait_sec,
            spike_confirm_ticks=args.roll_spike_confirm_ticks,
            max_chase_over_fill_paise=round(args.roll_max_chase_over_fill_inr * 100),
            pair_handoff_policy=args.roll_pair_handoff_policy,
        )
        if args.entry_mode == "target_premium_roll"
        else None
    )
    if args.ws_band_pts <= 0:
        raise ValueError(f"--ws-band-pts must be > 0, got {args.ws_band_pts}")
    if args.max_order_qty <= 0:
        raise ValueError(f"--max-order-qty must be > 0, got {args.max_order_qty}")
    if args.capital_inr > 0 and args.capital_inr > args.max_combined_premium_inr:
        logger.warning(
            "--capital-inr %.2f exceeds --max-combined-premium-inr %.2f; entries cap at %.2f",
            args.capital_inr,
            args.max_combined_premium_inr,
            args.max_combined_premium_inr,
        )
    allow_raw_mkt = False if is_live else (not args.bfo_safe_limits)
    entry_type = (
        "LIMIT"
        if (is_live or args.bfo_safe_limits or args.entry_mode == "target_premium_roll")
        else args.entry_order_type
    )
    exit_type = "LIMIT" if (is_live or args.bfo_safe_limits) else args.exit_order_type
    dyn_pair = (
        DynamicPairConfig(
            entry=DynamicEntryConfig(
                rebound_bps=args.dyn_rebound_bps,
                buy_limit_buffer_bps=args.dyn_buy_limit_buffer_bps,
                max_entry_price_paise=round(args.dyn_max_entry_price_inr * 100),
                min_entry_price_paise=round(args.dyn_min_entry_price_inr * 100),
                step_ticks=args.dyn_step_ticks,
            ),
            pair_fill_timeout_sec=args.dyn_pair_fill_timeout_sec,
            require_bid_ask_quotes=True if is_live else args.require_bid_ask,
        )
        if args.entry_mode == "dynamic_buy_stop"
        else None
    )
    s_cfg = StrategyConfig(
        lots=args.lots,
        otm_offset_mode=args.offset_mode,
        otm_offset_value=args.offset_value,
        min_dte=args.min_dte,
        max_dte=args.max_dte,
        balance_premium_max_steps=args.balance_premium_max_steps,
        balance_premium_max_skew_bps=args.balance_premium_max_skew_bps,
        max_order_qty=args.max_order_qty,
        max_bid_ask_spread_bps=args.max_bid_ask_spread_bps,
        sl_pct=args.sl_pct,
        sl_limit_buffer_bps=args.sl_limit_buffer_bps,
        tp_multiplier=args.tp_multiplier,
        tp_anchor=args.tp_anchor,
        tp_near_bps=args.tp_near_bps,
        tp_confirm_on_bid=args.tp_confirm_on_bid,
        close_loser_on_winner_tp=args.close_loser_on_winner_tp,
        trail_mode=args.trail_mode,
        exit_profile=args.exit_profile,
        combined_sl_pct=args.combined_sl_pct,
        max_hold_sec=args.max_hold_sec,
        trail_activate_pct=args.trail_activate_pct,
        trail_activation_mode=args.trail_activation_mode,
        min_net_profit_paise=round(args.min_net_profit_inr * 100),
        trail_distance_pct=(0.25 if args.trail_distance_pct is None else args.trail_distance_pct),
        trail_step_ticks=args.trail_step_ticks,
        trail_modify_cooldown_ns=args.trail_modify_cooldown_ms * 1_000_000,
        loser_tighten_on_winner_rung=args.loser_tighten_on_winner_rung,
        loser_tighten_drop_bps=args.loser_tighten_drop_bps,
        sl_trigger_basis=args.sl_trigger_basis,
        move_to_cost_mode=args.move_to_cost_mode,
        entry_start_ist=args.entry_start,
        entry_end_ist=args.entry_end,
        expiry_day_squareoff_ist=args.expiry_squareoff,
        squareoff_ist=args.squareoff,
        stagnation_check_sec=args.stagnation_sec,
        allow_reentry=args.allow_reentry,
        reentry_cooldown_sec=args.reentry_cooldown_sec,
        entry_order_type=entry_type,
        entry_limit_slippage_bps=args.entry_limit_slippage_bps,
        exit_order_type=exit_type,
        exit_limit_slippage_bps=args.exit_limit_slippage_bps,
        allow_raw_market_orders=allow_raw_mkt,
        entry_mode=args.entry_mode,
        dynamic_pair=dyn_pair,
        premium_roll=prem_roll,
        require_bid_ask_quotes=True if is_live else args.require_bid_ask,
    )
    risk_cfg = RiskConfig(
        expected_static_ipv4=static_v4,
        expected_static_ipv6=static_v6,
        require_static_ip_for_live=is_live,
        max_trades_per_day=args.max_trades,
        max_daily_loss_paise=round(args.max_daily_loss_inr * 100),
        max_combined_premium_paise=round(args.max_combined_premium_inr * 100),
        kill_switch_file=args.kill_switch_file,
    )
    sizing_cfg: CapitalSizingConfig | None = None
    if args.use_rms_cash:
        sizing_cfg = CapitalSizingConfig(
            mode="rms",
            safety_buffer_bps=args.safety_buffer_bps,
            require_equal_lots=not args.allow_unequal_lots,
        )
    elif args.capital_inr > 0:
        sizing_cfg = CapitalSizingConfig(
            mode="capital",
            capital_paise=round(args.capital_inr * 100),
            safety_buffer_bps=args.safety_buffer_bps,
            require_equal_lots=not args.allow_unequal_lots,
        )
    mg_cfg = (
        MoveGateConfig(
            history_csv=mg_csv,
            threshold_bps=(
                args.move_gate_threshold_bps
                if args.move_gate_threshold_bps is not None
                else DEFAULT_MOVE_GATE_THRESHOLD_BPS
            ),
            cutoff=(
                args.move_gate_cutoff
                if args.move_gate_cutoff is not None
                else DEFAULT_MOVE_GATE_CUTOFF
            ),
            skip_weekdays=(4,) if args.move_gate_skip_friday else (),
            fail_open=args.move_gate_fail_open,
        )
        if mg_csv is not None
        else None
    )
    _validate_auto_exit_ist(args, s_cfg)
    return s_cfg, risk_cfg, sizing_cfg, mg_cfg


def _validate_auto_exit_ist(args: argparse.Namespace, s_cfg: StrategyConfig) -> None:
    auto_exit_raw = getattr(args, "auto_exit_ist", None)
    if not auto_exit_raw:
        return
    if parse_ist_time_sec(auto_exit_raw) <= s_cfg.squareoff_sec:
        raise ValueError(
            f"--auto-exit-ist ({auto_exit_raw}) must be after squareoff ({s_cfg.squareoff_ist})"
        )


def _has_exit_pending(runner: TradingSessionRunner) -> bool:
    return any(
        leg is not None and leg.status is LegStatus.EXIT_PENDING
        for leg in (runner.state.ce_leg, runner.state.pe_leg)
    )


def _advance_paper_grace_ticks(runner: TradingSessionRunner, now_s: int) -> None:
    if not isinstance(runner._broker, PaperBroker):
        return
    prev_state = runner.state
    now_ns = time.monotonic_ns()
    for leg in (runner.state.ce_leg, runner.state.pe_leg):
        if leg is None or leg.status is not LegStatus.EXIT_PENDING:
            continue
        q = runner._quotes.get(leg.contract.token)
        if q is None or q.ltp_paise <= 0:
            continue
        refreshed = Tick(
            token=q.token,
            ltp_paise=q.ltp_paise,
            bid_paise=q.bid_paise,
            ask_paise=q.ask_paise,
            ts_ns=now_ns,
            ist_sec_of_day=now_s,
            bids=q.bids,
            asks=q.asks,
            is_rest_fallback=q.is_rest_fallback,
        )
        for upd in runner._broker.on_tick(refreshed):
            runner._apply_order_update(upd)
    runner._persist_structural_change(prev_state)


def _drain_exit_pending_grace(runner: TradingSessionRunner, stop_event: threading.Event) -> None:
    del stop_event
    if not _has_exit_pending(runner):
        return
    grace_end = time.monotonic() + _EXIT_PENDING_GRACE_SEC
    while _has_exit_pending(runner) and time.monotonic() < grace_end:
        now_s = _now_ist_sec()
        _advance_paper_grace_ticks(runner, now_s)
        _drain_safe(runner, now_s)
        time.sleep(0.2)


def _handle_startup_kill_switch(
    runner: TradingSessionRunner,
    stop_event: threading.Event,
) -> bool:
    if not runner._risk.is_kill_switch_active(force=True):
        return False
    logger.warning("KILL_SWITCH active at startup; unwinding and aborting session start")
    if runner._reconcile_needed:
        runner.health.record_alert("STARTUP_KILL_SWITCH_RECONCILE_NEEDED")
        logger.error("Startup reconcile incomplete; refusing blind squareoff while ambiguous")
        return True
    now_ns = time.monotonic_ns()
    runner._squareoff_preserving_roll_entries(ExitReason.KILL_SWITCH, now_ns)
    _drain_exit_pending_grace(runner, stop_event)
    return True


def _drain_safe(runner: TradingSessionRunner, now_s: int) -> None:
    try:
        runner.drain_queue(now_ist_sec=now_s)
    except Exception as exc:
        runner.health.broker_errors += 1
        runner.health.record_alert(f"DRAIN_ERROR: {exc}")
        logger.exception("Unhandled error in drain_queue; continuing loop")


def _run_session_loop(
    args: argparse.Namespace,
    live_feed: SmartAPIBroker,
    master: SensexScripMaster,
    exp: date,
    runner: TradingSessionRunner,
    stop_event: threading.Event,
    *,
    is_live: bool,
    auto_exit_sec: int,
) -> None:
    _connect_with_retry(live_feed, stop_event)
    if is_live:
        runner.run_reconcile()
        if _handle_startup_kill_switch(runner, stop_event):
            return
    if args.duration_sec <= 0 and _now_ist_sec() < _MARKET_PREOPEN_CONNECT_SEC:
        logger.info("Waiting until 09:14:30 IST pre-open connect...")
        _wait_pre_open(stop_event, runner)
    if stop_event.is_set():
        return
    spot_paise = _fetch_ltp_with_retry(live_feed, "BSE", "SENSEX", _SENSEX_BSE_CM_TOKEN, stop_event)
    bfo_tokens = _build_ws_token_list(master, exp, spot_paise, args, runner)
    # Depth travels inside Tick for race-free consumer-thread paper matching.
    if args.enable_live_vix:
        live_feed.start_websocket(
            bfo_tokens,
            runner.tick_queue,
            _now_ist_sec,
            _SENSEX_BSE_CM_TOKEN,
            nse_vix_token=_INDIA_VIX_NSE_TOKEN,
            vix_callback=runner.record_vix_tick,
        )
    else:
        live_feed.start_websocket(bfo_tokens, runner.tick_queue, _now_ist_sec, _SENSEX_BSE_CM_TOKEN)
    deadline = time.monotonic() + args.duration_sec if args.duration_sec > 0 else None
    while not stop_event.is_set() and (deadline is None or time.monotonic() < deadline):
        now_s = _now_ist_sec()
        _drain_safe(runner, now_s)
        if args.duration_sec <= 0 and now_s >= auto_exit_sec:
            logger.info("Reached auto-exit %s IST; running EOD finalize", args.auto_exit_ist)
            break
        stop_event.wait(0.05)
    _drain_exit_pending_grace(runner, stop_event)
    if (
        args.squareoff_on_exit
        and runner.state.phase is not StranglePhase.HALTED
        and not runner._reconcile_needed
        and not runner._risk.is_kill_switch_active(force=True)
    ):
        runner._squareoff_preserving_roll_entries(ExitReason.MANUAL, time.monotonic_ns())
        _drain_exit_pending_grace(runner, stop_event)
    if is_live:
        runner.run_reconcile()


def _print_session_summary(
    ledger_mode: str,
    runner: TradingSessionRunner,
    paper: PaperBroker | None,
) -> None:
    net_inr = (runner.state.realized_pnl_paise - runner.state.charges_paise) / 100
    h = runner.health
    print(
        f"mode={ledger_mode} phase={runner.state.phase} net_inr={net_inr:.2f} "
        f"ticks={h.ticks_processed} ws={h.ws_ticks} rest={h.rest_ticks} "
        f"stale_drop={h.stale_ticks_dropped} q_hwm={h.queue_high_watermark} "
        f"max_lag_ms={h.max_tick_lag_ms:.1f} peak_ops_1s={h.peak_ops_1s} "
        f"rl_waits={h.rate_limit_waits} rl_rej={h.rate_limit_rejects} "
        f"ws_reconnects={h.ws_reconnects} rest_polls={h.rest_fallback_polls} "
        f"reconciles={h.reconciles} "
        f"retries={h.pending_retries_enqueued}/{h.pending_retries_succeeded} "
        f"errors={h.broker_errors} gap_esc={h.gap_escalations}"
    )
    if paper is not None:
        st = paper.stats
        print(
            f"paper_realism orders={st.orders_submitted} fills={st.fills} "
            f"partials={st.partial_fills} cancel_races_lost={st.cancel_races_lost} "
            f"gap_skips={st.gap_skips} avg_lat_ms={st.avg_latency_ms:.1f} "
            f"avg_impact_bps={st.avg_impact_bps:.1f} "
            f"slippage_inr={st.total_slippage_paise / 100:.2f}"
        )


def _build_exec_broker(
    args: argparse.Namespace,
    *,
    is_live: bool,
    live_feed: SmartAPIBroker,
    costs: CostConfig,
) -> tuple[PaperBroker | SmartAPIBroker, PaperBroker | None, LedgerMode]:
    if is_live:
        return live_feed, None, "LIVE"
    run_tag = f"{now_ist_datetime().strftime('S%H%M%S_')}{secrets.token_hex(2)}_"
    sim_cfg = (
        PaperSimConfig(id_prefix=run_tag, reject_market_orders=args.sim_reject_market)
        if args.ideal_paper
        else PaperSimConfig.realistic_live(latency_ms=args.latency_ms, id_prefix=run_tag)
    )
    if args.sim_reject_market and not args.ideal_paper:
        sim_cfg = replace(sim_cfg, reject_market_orders=True)
    paper = PaperBroker(costs, sim_config=sim_cfg)
    return paper, paper, "PAPER"


def _run_session(args: argparse.Namespace, *, mode: str) -> int:
    is_live = mode == "live"
    if is_live and args.confirm_live != _LIVE_CONFIRM_TOKEN:
        print(
            f"Refusing live mode: pass --confirm-live {_LIVE_CONFIRM_TOKEN} explicitly.",
            file=sys.stderr,
        )
        return 2

    _configure_session_logging(args.log_file)
    b_cfg, _ = load_broker_config_from_env(args.env_file)
    static_v4, static_v6 = load_static_ips_from_env(args.env_file)
    today = now_ist_datetime().date()
    costs = CostConfig.for_trade_date(today)
    s_cfg, risk_cfg, sizing_cfg, mg_cfg = _build_session_configs(
        args, is_live=is_live, static_v4=static_v4, static_v6=static_v6
    )
    scrip_path = Path(b_cfg.scrip_master_cache_path)
    _download_scrip_with_fallback(scrip_path, force_refresh=args.refresh_scrip_master)
    master = SensexScripMaster.from_json_file(scrip_path)
    exp = master.select_expiry(today, min_dte=s_cfg.min_dte, max_dte=s_cfg.max_dte)
    auto_exit_sec = parse_ist_time_sec(args.auto_exit_ist)
    default_state = "data/live_state.json" if is_live else "data/paper_state.json"
    env_state = (
        b_cfg.state_db_path
        if is_live and b_cfg.state_db_path != "data/algotrader_state.json"
        else default_state
    )
    state_path = args.state_path or env_state

    live_feed = SmartAPIBroker(b_cfg, risk_cfg, TokenBucketRateLimiter(risk_cfg.max_ops))
    exec_broker, paper, ledger_mode = _build_exec_broker(
        args, is_live=is_live, live_feed=live_feed, costs=costs
    )

    stop_event = threading.Event()
    restore_signals = install_signal_handlers(stop_event)
    default_ledger = "data/tradejack_ledger.jsonl" if is_live else "data/paper_ledger.jsonl"
    ledger = TradeLedger(args.ledger or default_ledger)
    runner = TradingSessionRunner(
        SessionConfig(
            today,
            s_cfg,
            costs,
            risk_cfg,
            spot_token=_SENSEX_BSE_CM_TOKEN,
            rest_fallback_after_sec=b_cfg.rest_fallback_after_sec,
            product_type=b_cfg.product_type,
            ledger_mode=ledger_mode,
            sizing=sizing_cfg,
            move_gate=mg_cfg,
            market_data_client=live_feed,
            ml_store_dir=args.ml_store_dir,
            intraday_gate_model_path=args.intraday_gate_model,
            intraday_gate_mode=args.intraday_gate_mode,
            intraday_gate_cutoff=args.intraday_gate_cutoff,
            intraday_history_csv=args.intraday_history_csv,
            intraday_vix_csv=args.intraday_vix_csv,
            stage2_gate_mode=args.stage2_gate_mode,
            stage2_max_dte=args.stage2_max_dte,
            stage2_min_vrp_ratio=args.stage2_min_vrp_ratio,
            stage2_max_spread_pct=args.stage2_max_spread_pct,
            enable_live_vix=args.enable_live_vix,
        ),
        master,
        exec_broker,
        JsonStateStore(state_path),
        ledger=ledger,
    )

    try:
        with prevent_windows_sleep():
            _run_session_loop(
                args,
                live_feed,
                master,
                exp,
                runner,
                stop_event,
                is_live=is_live,
                auto_exit_sec=auto_exit_sec,
            )
    finally:
        restore_signals()
        try:
            live_feed.disconnect()
        except Exception as exc:  # noqa: BLE001 — never skip EOD ledger/CSV export on disconnect
            logger.error("Error disconnecting live feed during shutdown: %s", exc)
        runner._save_state(runner.state)
        try:
            ledger.record_strangle_state(runner.state, costs, mode=ledger_mode)
        except OSError as exc:
            logger.error("Failed recording EOD strangle state to ledger: %s", exc)
        if args.export_eod_csv:
            try:
                ledger.export_csv(args.export_eod_csv, mode=ledger_mode)
            except OSError as exc:
                logger.error("Failed exporting EOD CSV: %s", exc)

    has_open = any(
        leg is not None and leg.status is not LegStatus.CLOSED
        for leg in (runner.state.ce_leg, runner.state.pe_leg)
    )
    _print_session_summary(ledger_mode, runner, paper)
    return 2 if (is_live and (has_open or runner.state.phase is StranglePhase.HALTED)) else 0


def _run_paper_live(args: argparse.Namespace) -> int:
    return _run_session(args, mode="paper")


def _run_status(args: argparse.Namespace) -> int:
    b_cfg, _ = load_broker_config_from_env(args.env_file)
    static_v4, static_v6 = load_static_ips_from_env(args.env_file)
    current_v4: str | None = None
    try:
        current_v4 = fetch_public_ipv4()
    except (ConnectionError, OSError):
        current_v4 = None
    current_v6 = fetch_public_ipv6()
    missing = [
        name
        for name, val in (
            ("ANGEL_API_KEY", b_cfg.api_key),
            ("ANGEL_CLIENT_CODE", b_cfg.client_code),
            ("ANGEL_PIN", b_cfg.pin),
            ("ANGEL_TOTP_SECRET", b_cfg.totp_secret),
        )
        if not val
    ]
    endpoint = "v2(IPv6)" if b_cfg.use_ipv6_endpoint else "v1(IPv4)"
    print(f"brand=TradeJack client={_mask_client_code(b_cfg.client_code)} endpoint={endpoint}")
    v4_match = _canonical_ip_match(static_v4, current_v4, ipv6=False)
    v6_match = _canonical_ip_match(static_v6, current_v6, ipv6=True)
    print(f"ipv4={current_v4 or 'NONE'} cfg={static_v4 or 'UNSET'} match={v4_match}")
    print(f"ipv6={current_v6 or 'NONE'} cfg={static_v6 or 'UNSET'} match={v6_match}")
    if missing:
        print(f"status=INCOMPLETE missing={','.join(missing)}")
        return 1

    active_configured = bool(static_v6) if b_cfg.use_ipv6_endpoint else bool(static_v4)
    active_match = v6_match if b_cfg.use_ipv6_endpoint else v4_match

    risk_cfg = RiskConfig(
        expected_static_ipv4=static_v4,
        expected_static_ipv6=static_v6,
        require_static_ip_for_live=False,
    )
    broker = SmartAPIBroker(b_cfg, risk_cfg, TokenBucketRateLimiter(risk_cfg.max_ops))
    broker.connect()
    try:
        funds = broker.fetch_funds()
        positions = broker.fetch_positions()
        holdings = broker.fetch_holdings()
        orders = broker.fetch_order_book()
    finally:
        broker.disconnect()
    print(
        f"status=CONNECTED net_inr={funds.net_available_paise / 100:.2f} "
        f"cash_inr={funds.available_cash_paise / 100:.2f} "
        f"utilized_inr={funds.utilized_margin_paise / 100:.2f} "
        f"positions={len(positions)} holdings={len(holdings)} orders={len(orders)}"
    )
    if active_configured and not active_match:
        print("warning=ACTIVE_ENDPOINT_STATIC_IP_MISMATCH", file=sys.stderr)
        return 2
    return 0


def _run_plan_allocation(args: argparse.Namespace) -> int:
    trade_d = date.fromisoformat(args.trade_date) if args.trade_date else now_ist_datetime().date()
    expiry_d = date.fromisoformat(args.expiry_date) if args.expiry_date else None
    lot_size = (
        args.lot_size
        if args.lot_size is not None
        else default_sensex_lot_size(trade_d, expiry_date=expiry_d)
    )
    ce = OptionContract(
        symbol="SENSEX_CE",
        token="CE",  # noqa: S106
        expiry=trade_d.isoformat(),
        strike_paise=8000000,
        option_type=OptionType.CE,
        lot_size=lot_size,
        freeze_qty=args.freeze_qty,
    )
    pe = OptionContract(
        symbol="SENSEX_PE",
        token="PE",  # noqa: S106
        expiry=trade_d.isoformat(),
        strike_paise=7900000,
        option_type=OptionType.PE,
        lot_size=lot_size,
        freeze_qty=args.freeze_qty,
    )
    if args.max_order_qty < lot_size or args.freeze_qty < lot_size:
        raise ValueError(
            f"max_order_qty ({args.max_order_qty}) and freeze_qty ({args.freeze_qty}) "
            f"must each be >= lot_size ({lot_size})"
        )
    max_lots_cap = min(args.max_order_qty, args.freeze_qty) // lot_size
    eff_target_lots = (
        min(args.target_lots, max_lots_cap)
        if args.target_lots is not None
        else (max_lots_cap if max_lots_cap > 0 else None)
    )
    res = allocate_strangle_lots(
        round(args.capital_inr * 100),
        ce,
        pe,
        round(args.ce_price * 100),
        round(args.pe_price * 100),
        CostConfig.for_trade_date(trade_d),
        target_lots=eff_target_lots,
        safety_buffer_bps=args.buffer_bps,
        max_combined_premium_paise=round(args.max_combined_premium_inr * 100),
        require_equal_lots=not args.allow_unequal_lots,
    )
    print(
        f"can_enter={res.can_enter} reason={res.reason} "
        f"usable_inr={res.usable_capital_paise / 100:.2f} "
        f"per_leg_inr={res.per_leg_budget_paise / 100:.2f}"
    )
    print(
        f"ce_lots={res.ce_lots} ce_qty={res.ce_qty} ce_slices={list(res.ce_slices)} "
        f"ce_prem_inr={res.ce_premium_paise / 100:.2f} "
        f"ce_buy_chg_inr={res.ce_buy_charges_paise / 100:.2f}"
    )
    print(
        f"pe_lots={res.pe_lots} pe_qty={res.pe_qty} pe_slices={list(res.pe_slices)} "
        f"pe_prem_inr={res.pe_premium_paise / 100:.2f} "
        f"pe_buy_chg_inr={res.pe_buy_charges_paise / 100:.2f}"
    )
    print(
        f"total_est_inr={res.total_estimated_cost_paise / 100:.2f} "
        f"remaining_inr={res.remaining_cash_paise / 100:.2f}"
    )
    return 0 if res.can_enter else 2


def _run_move_gate(args: argparse.Namespace) -> int:
    thr_list = [int(raw_b.strip()) for raw_b in args.thresholds_bps.split(",")]
    cut_list = [float(raw_c.strip()) for raw_c in args.cutoffs.split(",")]
    if any(b <= 0 for b in thr_list) or args.audit_threshold_bps <= 0:
        raise ValueError("move-gate thresholds in bps must be positive integers")
    if any((not math.isfinite(c) or not (0.0 < c < 1.0)) for c in cut_list):
        raise ValueError("--cutoffs values must be finite numbers in (0, 1)")
    if not math.isfinite(args.audit_cutoff) or not (0.0 < args.audit_cutoff < 1.0):
        raise ValueError(f"--audit-cutoff must be finite in (0, 1), got {args.audit_cutoff}")
    bars = load_5m_bars_csv(args.csv)
    skip = (4,) if args.skip_friday else ()
    samples = build_daily_samples(bars, skip_weekdays=skip)
    if args.vix_csv:
        vix_map = build_vix_or5_log_map(load_5m_bars_csv(args.vix_csv))
        samples = enrich_samples_with_vix_and_nifty_expiry(samples, vix_map)
        print(f"vix_enriched=True csv={args.vix_csv} aligned_samples={len(samples)}")
    print(f"bars={len(bars)} trade_samples={len(samples)} skip_weekdays={list(skip)}")
    for bps in thr_list:
        ev = evaluate_walk_forward_threshold(samples, bps)
        print(
            f"thr={bps}bps({bps / 100:.2f}%) n={ev.total_oos_days} "
            f"base={ev.base_rate:.1%} auc={ev.roc_auc:.3f} "
            f"brier={ev.brier_model:.4f}(base={ev.brier_base:.4f},"
            f"or5={ev.brier_or5_rule:.4f},rv20={ev.brier_rv20_rule:.4f},"
            f"auc_rv20={ev.roc_auc_rv20_rule:.3f}) "
            f"skill={ev.brier_skill:+.3f} topQ={ev.precision_top_quartile:.1%}"
        )
    vr = evaluate_walk_forward_variance(samples)
    acts, _, _, _, mu_logs, sig_logs = collect_walk_forward_variance_series(samples)
    aci80 = evaluate_lognormal_aci_intervals(acts, mu_logs, sig_logs, alpha=0.20)
    aci90 = evaluate_lognormal_aci_intervals(acts, mu_logs, sig_logs, alpha=0.10)
    print(
        f"ridge_excursion n={vr.total_oos_days} actual_mean={vr.mean_actual_bps:.1f}bps "
        f"pred_mean={vr.mean_pred_bps:.1f}bps mae={vr.mae_bps:.1f}bps "
        f"mae_unsmeared={vr.mae_unsmeared_bps:.1f}bps rmse={vr.rmse_bps:.1f}bps "
        f"r2={vr.r2:+.3f} rv20_mae={vr.mae_rv20_baseline_bps:.1f}bps corr={vr.corr:.3f}"
    )
    print(
        f"aci_intervals "
        f"80%=(cov={aci80.coverage:.1%},recent={aci80.recent_coverage:.1%},"
        f"w={aci80.mean_width_bps:.1f}bps) "
        f"90%=(cov={aci90.coverage:.1%},recent={aci90.recent_coverage:.1%},"
        f"w={aci90.mean_width_bps:.1f}bps)"
    )

    s_oos, y_oos, p_oos, _, _ = collect_walk_forward_predictions(samples, args.audit_threshold_bps)
    cal = compute_calibration_diagnostics(y_oos, p_oos)
    print(
        f"calibration@{args.audit_threshold_bps}bps "
        f"ll={cal.log_loss:.4f} brier={cal.brier_model:.4f} "
        f"clim={cal.brier_climatology:.4f} skill_clim={cal.brier_skill_climatology:+.3f} "
        f"ece={cal.ece:.4f} mce={cal.mce:.4f}"
    )
    for label, flag in (("expiry", True), ("regular", False)):
        idxs = [
            i for i, st in enumerate(s_oos) if is_sensex_weekly_expiry_day(st.trade_date) is flag
        ]
        sl = compute_slice_eval(
            label,
            [y_oos[i] for i in idxs],
            [p_oos[i] for i in idxs],
            args.audit_cutoff,
            compute_roc_auc,
        )
        print(
            f"slice={sl.label:7s} n={sl.count} base={sl.base_rate:.1%} auc={sl.roc_auc:.3f} "
            f"skill_clim={sl.brier_skill_climatology:+.3f} "
            f"cut={args.audit_cutoff:.2f} tr={sl.trade_rate:.1%} "
            f"TP={sl.tp} FP={sl.fp} prec={sl.precision:.1%}"
        )
    print(
        f"--- cutoff sweep @ {args.audit_threshold_bps}bps "
        f"({args.audit_threshold_bps / 100:.2f}%) ---"
    )
    for c in cut_list:
        m = compute_threshold_metrics(y_oos, p_oos, c)
        print(
            f"cut={c:.2f} trade={m.trade_rate:.1%} TP={m.tp} FP={m.fp} TN={m.tn} FN={m.fn} "
            f"acc={m.accuracy:.1%} prec={m.precision:.1%} rec={m.recall:.1%} "
            f"fpr={m.fpr:.1%} f1={m.f1:.3f} f0.5={m.f_half:.3f}"
        )
    nested_cut, nm = evaluate_nested_oos_cutoff(
        samples,
        args.audit_threshold_bps,
        cutoffs=cut_list,
        default_cutoff=args.audit_cutoff,
    )
    print(
        f"nested_oos_cutoff last_cut={nested_cut:.2f} trade={nm.trade_rate:.1%} "
        f"TP={nm.tp} FP={nm.fp} TN={nm.tn} FN={nm.fn} acc={nm.accuracy:.1%} "
        f"prec={nm.precision:.1%} rec={nm.recall:.1%} f1={nm.f1:.3f} f0.5={nm.f_half:.3f}"
    )

    if args.audit_since:
        rows, rm = audit_recent_window(
            samples,
            threshold_bps=args.audit_threshold_bps,
            cutoff=args.audit_cutoff,
            window_start=date.fromisoformat(args.audit_since),
        )
        trends = sum(1 for r in rows if r.outcome == "TP_TREND")
        whipsaws = sum(1 for r in rows if r.outcome == "TP_WHIPSAW")
        print(
            f"--- daily audit since {args.audit_since} "
            f"(thr={args.audit_threshold_bps}bps cut={args.audit_cutoff:.2f}) ---"
        )
        for r in rows:
            print(
                f"{r.trade_date} {r.weekday} or5={r.or5_range_bps:4.1f} rv20={r.rv_20d_bps:5.1f} "
                f"p={r.p_move:.3f} pred={r.pred_excursion_bps:4.1f} "
                f"act={r.actual_excursion_bps:5.1f} net={r.actual_net_close_bps:5.1f} "
                f"{r.decision:5s} {r.outcome}"
            )
        print(
            f"window_summary n={len(rows)} TP={rm.tp}(trend={trends},whipsaw={whipsaws}) "
            f"FP={rm.fp} TN={rm.tn} FN={rm.fn} "
            f"acc={rm.accuracy:.1%} prec={rm.precision:.1%} rec={rm.recall:.1%} "
            f"fpr={rm.fpr:.1%} f1={rm.f1:.3f} f0.5={rm.f_half:.3f}"
        )
    return 0


def _run_tax_report(args: argparse.Namespace) -> int:
    fy = (
        _validate_fy_tag(args.fy)
        if args.fy
        else indian_financial_year(now_ist_datetime().date().isoformat())
    )
    ledger = TradeLedger(args.ledger)
    eff_mode: LedgerMode | None = None if args.mode in (None, "ALL") else args.mode
    corrupt = ledger.count_corrupt_lines()
    mixed_modes: list[str] = []
    if args.mode is None:
        mixed_modes = sorted({e.mode for e in ledger.load_entries(fy=fy)})
        if len(mixed_modes) > 1:
            print(
                f"warning=MIXED_LEDGER_MODES modes={','.join(mixed_modes)} fy={fy}",
                file=sys.stderr,
            )
    summary = ledger.summarize_fy(fy, mode=eff_mode)
    has_non_live = any(m != "LIVE" for m in mixed_modes)
    refused_mixed_export = bool(args.export_csv and args.mode is None and has_non_live)
    if args.export_csv and corrupt == 0 and not refused_mixed_export:
        ledger.export_csv(args.export_csv, fy=fy, mode=eff_mode)
    print(
        f"fy={summary.financial_year} legs={summary.total_legs} "
        f"gross_inr={summary.gross_pnl_paise / 100:.2f} "
        f"charges_inr={summary.total_charges_paise / 100:.2f} "
        f"net_inr={summary.net_pnl_paise / 100:.2f} "
        f"turnover_abs_inr={summary.abs_pnl_turnover_paise / 100:.2f} "
        f"sell_prem_inr={summary.option_sell_premium_paise / 100:.2f}"
    )
    if refused_mixed_export:
        reason = (
            "MIXED_LEDGER_MODES_EXPORT_REFUSED"
            if len(mixed_modes) > 1
            else "NON_LIVE_LEDGER_EXPORT_REFUSED"
        )
        print(f"error={reason} pass --mode LIVE, PAPER, or ALL", file=sys.stderr)
        return 2
    if corrupt > 0:
        print(f"error=CORRUPT_LEDGER_LINES count={corrupt}", file=sys.stderr)
        return 2
    return 0


def _run_backtest_cmd(args: argparse.Namespace) -> int:
    master = SensexScripMaster.from_json_file(args.scrip_master)
    rows = load_historical_csv(args.csv)
    cfg = StrategyConfig(
        lots=args.lots,
        otm_offset_mode=args.offset_mode,
        otm_offset_value=args.offset_value,
        balance_premium_max_steps=args.balance_premium_max_steps,
        balance_premium_max_skew_bps=args.balance_premium_max_skew_bps,
        sl_pct=args.sl_pct,
        sl_limit_buffer_bps=args.sl_limit_buffer_bps,
        tp_multiplier=args.tp_multiplier,
        tp_anchor=args.tp_anchor,
        tp_near_bps=args.tp_near_bps,
        tp_confirm_on_bid=args.tp_confirm_on_bid,
        close_loser_on_winner_tp=args.close_loser_on_winner_tp,
        trail_mode=args.trail_mode,
        exit_profile=args.exit_profile,
        combined_sl_pct=args.combined_sl_pct,
        max_hold_sec=args.max_hold_sec,
        trail_activate_pct=args.trail_activate_pct,
        trail_activation_mode=args.trail_activation_mode,
        min_net_profit_paise=round(args.min_net_profit_inr * 100),
        trail_distance_pct=(0.25 if args.trail_distance_pct is None else args.trail_distance_pct),
        trail_step_ticks=args.trail_step_ticks,
        trail_modify_cooldown_ns=args.trail_modify_cooldown_ms * 1_000_000,
        loser_tighten_on_winner_rung=args.loser_tighten_on_winner_rung,
        loser_tighten_drop_bps=args.loser_tighten_drop_bps,
        sl_trigger_basis=args.sl_trigger_basis,
        move_to_cost_mode=args.move_to_cost_mode,
        entry_start_ist=args.entry_start,
        entry_end_ist=args.entry_end,
        expiry_day_squareoff_ist=args.expiry_squareoff,
        squareoff_ist=args.squareoff,
        stagnation_check_sec=args.stagnation_sec,
        allow_reentry=args.allow_reentry,
    )
    ref_d = date.fromisoformat(rows[0].trade_date) if rows else now_ist_datetime().date()
    report = Backtester(cfg, CostConfig.for_trade_date(ref_d), master).run(rows)
    print(
        f"trades={report.total_trades} win_rate={report.win_rate:.1%} "
        f"net_inr={report.net_pnl_paise / 100:.2f} "
        f"charges_inr={report.total_charges_paise / 100:.2f} "
        f"max_dd_inr={report.max_drawdown_paise / 100:.2f}"
    )
    return 0


def _run_sweep_cmd(args: argparse.Namespace) -> int:
    offsets = [float(x) for x in args.offsets.split(",")]
    sls = [float(x) for x in args.sl_pcts.split(",")]
    stags = [int(x) for x in args.stagnation_secs.split(",")]
    if any(st < 0 for st in stags):
        raise ValueError("--stagnation-secs values must be >= 0 (0 disables stagnation exit)")
    for off, sl, stag, rep in run_parameter_sweep(args.csv, args.scrip_master, offsets, sls, stags):
        print(
            f"offset={off:g} sl={sl:.2f} stag_s={stag} | "
            f"net_inr={rep.net_pnl_paise / 100:.2f} win={rep.win_rate:.1%} "
            f"max_dd_inr={rep.max_drawdown_paise / 100:.2f}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for TradeJack commands."""
    args = build_parser().parse_args(argv)
    handlers = {
        "status": _run_status,
        "plan-allocation": _run_plan_allocation,
        "move-gate": _run_move_gate,
        "move-gate-2h": _run_move_gate_2h,
        "tax-report": _run_tax_report,
        "backtest": _run_backtest_cmd,
        "sweep": _run_sweep_cmd,
        "paper-live": _run_paper_live,
    }
    try:
        if args.command == "trade":
            return _run_session(args, mode=args.mode)
        fn = handlers.get(args.command)
        if fn is not None:
            return fn(args)
    except (OSError, ValueError, KeyError, LookupError, RuntimeError, OverflowError) as exc:
        print(f"Error: {_redact_text(str(exc))}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
