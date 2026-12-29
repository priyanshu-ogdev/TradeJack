from __future__ import annotations

import logging
import math
import queue
import secrets
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from typing import Any, Literal, cast

from algotrader.broker import BrokerAdapter, dispatch_intents_safe
from algotrader.broker_errors import (
    BrokerAmbiguousOrderError,
    BrokerAuthError,
    BrokerRateLimitError,
    BrokerRejectedError,
    BrokerStaticIpError,
    BrokerTransientError,
)
from algotrader.config import CostConfig, RiskConfig, StrategyConfig
from algotrader.costs import compute_order_charges_paise, round_to_tick
from algotrader.dynamic_entry import WatchStatus, compute_buy_stop_prices
from algotrader.dynamic_pair import (
    DynamicPairCoordinator,
    DynamicPairState,
    PairStatus,
    _derive_status,
)
from algotrader.intraday_bars import (
    IntradayFeatureSnapshot,
    IntradayGateState,
    IntradayGateStateMachine,
    SensexIntradayBars,
)
from algotrader.ledger import LedgerMode, TradeLedger
from algotrader.limit_ladder import resolve_reference_price_paise, select_ladder_price_paise
from algotrader.ml_store import (
    MarketDailyRecord,
    MlFeatureStore,
    SensexMode3SnapshotRecord,
    TradeOutcomeRecord,
)
from algotrader.models import (
    EntryQuotes,
    ExitReason,
    IntentType,
    LegPosition,
    LegStatus,
    OptionContract,
    OptionType,
    OrderIntent,
    OrderSlot,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.move_gate import (
    DEFAULT_BSE_TRADING_HOLIDAYS,
    DEFAULT_MOVE_GATE_CUTOFF,
    DEFAULT_MOVE_GATE_THRESHOLD_BPS,
    Bar5m,
    LiveGateDecision,
    PreparedMoveGate,
    compute_strangle_breakeven_metrics,
    is_sensex_weekly_expiry_day,
    load_5m_bars_csv,
    prepare_live_move_gate,
    score_prepared_gate,
)
from algotrader.move_gate_intraday import (
    IntradayBarrierModel,
    IntradayDailyContext,
    IntradayEwmaState,
    IntradayGateDecision,
    compute_latest_daily_context,
    load_ewma_state,
    load_intraday_model,
    score_intraday_bar,
)
from algotrader.premium_roll import (
    JointDipState,
    compute_passive_buy_limit_paise,
    update_joint_dip,
)
from algotrader.premium_roll_pair import (
    PremiumRollPairCoordinator,
    RollCancelIntent,
    RollLegWatch,
    RollMarketCtx,
    RollPairState,
    RollPairStatus,
    RollWatchStatus,
    _derive_pair_status,
)
from algotrader.reconcile import reconcile_full_broker_snapshot
from algotrader.risk_guard import DailyRiskGuard
from algotrader.roll_pair_policy import compute_roll_order_limit
from algotrader.runtime import (
    LegCooldownGate,
    LiveTelemetry,
    PendingIntentQueue,
    SessionHealthStats,
    build_order_tag,
    intent_priority,
    is_market_hours_ist,
)
from algotrader.scrip_master import SensexScripMaster
from algotrader.sizing import (
    allocate_strangle_lots,
    compute_total_buy_cost_paise,
    compute_total_sell_cost_paise,
)
from algotrader.stage2_gate import (
    SensexChainWallState,
    SensexLegSnapshot,
    SensexWallTracker,
    Stage2GateDecision,
    compute_tod_2h_var_share,
    evaluate_stage2_gate,
)
from algotrader.state_store import JsonStateStore, reconcile_with_broker_snapshot
from algotrader.strategy import _BLOCKING_EXIT_REASONS, StrangleEngine, _compute_phase

logger = logging.getLogger(__name__)
_OR5_START_SEC = 9 * 3600 + 15 * 60
_OR5_END_SEC = 9 * 3600 + 20 * 60
_OR5_LATE_START_SEC = 9 * 3600 + 15 * 60 + 5
_ONE_SEC_NS = 1_000_000_000
_CANCEL_ALERT_NS = 5_000_000_000
_HEARTBEAT_INTERVAL_NS = 10_000_000_000
_TICK_LAG_ALERT_MS = 500.0
_MAX_DRAIN_TICKS_PER_CYCLE = 256
_MAX_DRAIN_BUDGET_NS = 25_000_000
_FUNDS_CACHE_TTL_NS = 5_000_000_000
_MTM_ALERT_COOLDOWN_NS = 60_000_000_000
_MIN_EPOCH_MS_2020 = 1_577_836_800_000
_IST_TZ = timezone(timedelta(hours=5, minutes=30))
_PERSISTABLE_GATE_REASONS = frozenset({"GATE_PASS", "GATE_BELOW_CUTOFF", "SKIPPED_WEEKDAY"})
_TRANSIENT_GATE_REASONS = frozenset(
    {
        "NO_HISTORY_DATA",
        "NO_OR5_DATA",
        "INSUFFICIENT_HISTORY",
        "SCORE_FAILED",
        "DEGRADED_OR5_DATA",
        "HISTORY_STALE",
    }
)
_B36_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"


def _parse_hhmm(time_str: str) -> tuple[int, int]:
    parts = time_str.strip().split(":")
    return int(parts[0]), int(parts[1])


def _make_boot_nonce() -> str:
    return "".join(secrets.choice(_B36_ALPHABET) for _ in range(4))


def _safe_book_int(raw: object) -> int:
    if raw is None or raw == "" or isinstance(raw, bool):
        return 0
    val = float(str(raw))
    return round(val) if math.isfinite(val) else 0


@dataclass(frozen=True, slots=True)
class CapitalSizingConfig:
    """Optional dynamic 50/50 whole-lot sizing using fixed cash or live RMS funds."""

    mode: Literal["fixed", "capital", "rms"] = "fixed"
    capital_paise: int = 0
    safety_buffer_bps: int = 200
    require_equal_lots: bool = True


@dataclass(frozen=True, slots=True)
class MoveGateConfig:
    """Optional real-time causal volatility gate evaluated on the live 09:15-09:20 OR5 bar."""

    history_csv: str
    threshold_bps: int = DEFAULT_MOVE_GATE_THRESHOLD_BPS
    cutoff: float = DEFAULT_MOVE_GATE_CUTOFF
    skip_weekdays: tuple[int, ...] = ()
    fail_open: bool = False
    or5_max_tick_gap_sec: int = 30

    def __post_init__(self) -> None:
        if not isinstance(self.history_csv, str) or not self.history_csv.strip():
            raise ValueError("MoveGateConfig history_csv must be a non-empty path")
        if not math.isfinite(self.cutoff) or not (0.0 < self.cutoff < 1.0):
            raise ValueError(f"MoveGateConfig cutoff must be in (0, 1), got {self.cutoff}")
        if isinstance(self.threshold_bps, bool) or self.threshold_bps <= 0:
            raise ValueError(f"MoveGateConfig threshold_bps must be > 0, got {self.threshold_bps}")
        if isinstance(self.or5_max_tick_gap_sec, bool) or self.or5_max_tick_gap_sec < 0:
            raise ValueError(
                f"MoveGateConfig or5_max_tick_gap_sec must be >= 0, got {self.or5_max_tick_gap_sec}"
            )
        for wd in self.skip_weekdays:
            if isinstance(wd, bool) or not isinstance(wd, int) or not (0 <= wd <= 6):
                raise ValueError(f"MoveGateConfig skip_weekdays must be ints in 0..6, got {wd!r}")


@dataclass(frozen=True, slots=True)
class SessionConfig:
    trade_date: date
    strategy: StrategyConfig
    costs: CostConfig
    risk: RiskConfig
    spot_token: str = "99919000"  # noqa: S105
    order_poll_interval_sec: float = 1.5
    reconcile_interval_sec: float = 60.0
    rest_fallback_interval_sec: float = 2.0
    rest_fallback_after_sec: float = 5.0
    product_type: str = "INTRADAY"
    ledger_mode: LedgerMode = "PAPER"
    enforce_market_hours: bool = True
    sizing: CapitalSizingConfig | None = None
    move_gate: MoveGateConfig | None = None
    market_data_client: object | None = None
    ml_store_dir: str | None = None
    intraday_gate_model_path: str | None = None
    intraday_gate_mode: Literal["off", "shadow", "enforce"] = "off"
    intraday_gate_cutoff: float | None = None
    intraday_history_csv: str | None = None
    intraday_vix_csv: str | None = None
    stage2_gate_mode: Literal["off", "shadow", "enforce"] = "off"
    stage2_max_dte: int = 1
    stage2_min_vrp_ratio: float = 1.15
    stage2_max_spread_pct: float = 0.025
    enable_live_vix: bool = False

    def __post_init__(self) -> None:
        if self.intraday_gate_mode not in ("off", "shadow", "enforce"):
            raise ValueError(f"Invalid intraday_gate_mode: {self.intraday_gate_mode}")
        if self.stage2_gate_mode not in ("off", "shadow", "enforce"):
            raise ValueError(f"Invalid stage2_gate_mode: {self.stage2_gate_mode}")
        if self.intraday_gate_mode != "off" and not (
            self.intraday_gate_model_path and self.intraday_gate_model_path.strip()
        ):
            raise ValueError(
                f"intraday_gate_mode='{self.intraday_gate_mode}' requires intraday_gate_model_path"
            )
        if self.intraday_gate_cutoff is not None and not (
            math.isfinite(self.intraday_gate_cutoff) and 0.0 < self.intraday_gate_cutoff < 1.0
        ):
            raise ValueError(
                f"intraday_gate_cutoff must be finite in (0, 1), got {self.intraday_gate_cutoff}"
            )
        if isinstance(self.stage2_max_dte, bool) or self.stage2_max_dte < 0:
            raise ValueError(f"stage2_max_dte must be >= 0, got {self.stage2_max_dte!r}")
        if not (math.isfinite(self.stage2_min_vrp_ratio) and self.stage2_min_vrp_ratio >= 0.0):
            raise ValueError(
                f"stage2_min_vrp_ratio must be finite >= 0, got {self.stage2_min_vrp_ratio}"
            )
        if not (
            math.isfinite(self.stage2_max_spread_pct) and 0.0 < self.stage2_max_spread_pct <= 1.0
        ):
            raise ValueError(
                f"stage2_max_spread_pct must be finite in (0, 1], got {self.stage2_max_spread_pct}"
            )


class TradingSessionRunner:
    """Resilient 09:00-15:30 IST runner: Tick -> Engine -> Risk -> Error-Isolated Broker."""

    def __init__(
        self,
        session_config: SessionConfig,
        scrip_master: SensexScripMaster,
        broker: BrokerAdapter,
        state_store: JsonStateStore | None = None,
        ledger: TradeLedger | None = None,
    ) -> None:
        self._trade_date = session_config.trade_date
        self._cfg = session_config.strategy
        effective_costs = session_config.costs.for_date(session_config.trade_date)
        self._costs = effective_costs
        self._risk_cfg = session_config.risk
        self._spot_token = session_config.spot_token
        self._product_type = session_config.product_type
        self._enforce_market_hours = session_config.enforce_market_hours
        self._order_poll_interval_ns = round(
            max(0.1, session_config.order_poll_interval_sec) * _ONE_SEC_NS
        )
        self._reconcile_interval_ns = round(
            max(5.0, session_config.reconcile_interval_sec) * _ONE_SEC_NS
        )
        self._rest_fallback_interval_ns = round(
            max(1.0, session_config.rest_fallback_interval_sec) * _ONE_SEC_NS
        )
        self._rest_fallback_after_ns = round(
            max(1.0, session_config.rest_fallback_after_sec) * _ONE_SEC_NS
        )
        self._ledger_mode = session_config.ledger_mode
        self._sizing = session_config.sizing
        self._move_gate_cfg = session_config.move_gate
        self._master = scrip_master
        self._broker = broker
        self._md_client = session_config.market_data_client or broker
        self._store = state_store
        self._ledger = ledger
        self._ml_store = (
            MlFeatureStore(session_config.ml_store_dir) if session_config.ml_store_dir else None
        )
        self._init_intraday_components(session_config)
        self._risk = DailyRiskGuard(session_config.risk)
        self._engine = StrangleEngine(session_config.strategy, effective_costs)
        self._queue: queue.SimpleQueue[Tick] = queue.SimpleQueue()
        self._quotes: dict[str, Tick] = {}
        self._pending = PendingIntentQueue()
        self._health = SessionHealthStats()
        self._telemetry = LiveTelemetry()
        self._cooldown = LegCooldownGate()
        self._last_poll_ns = 0
        self._last_reconcile_ns = 0
        self._last_stuck_cancel_reconcile_ns: dict[OptionType, int] = {}
        self._last_rest_poll_ns = 0
        self._last_spot_tick_ns = 0
        self._last_mtm_alert_ns: dict[str, int] = {}
        self._last_depth_by_token: dict[str, tuple[tuple[object, ...], tuple[object, ...]]] = {}
        self._last_funds_ns = 0
        self._cached_funds_cash_paise = 0
        self._joint_dip = JointDipState()
        self._last_ist_sec = -1
        self._reconcile_needed = False
        self._boot_nonce = _make_boot_nonce()
        self._tag_seq: dict[tuple[OptionType, OrderSlot], int] = {}
        self._bootstrap_coordinators(session_config)

    def _bootstrap_coordinators(self, session_config: SessionConfig) -> None:
        self._pair_coord = (
            DynamicPairCoordinator(session_config.strategy.dynamic_pair)
            if session_config.strategy.entry_mode == "dynamic_buy_stop"
            and session_config.strategy.dynamic_pair is not None
            else None
        )
        self._pair_state: DynamicPairState | None = None
        self._pair_corrupt_halt = False
        self._roll_coord = (
            PremiumRollPairCoordinator(session_config.strategy.premium_roll)
            if session_config.strategy.entry_mode == "target_premium_roll"
            and session_config.strategy.premium_roll is not None
            else None
        )
        self._roll_state: RollPairState | None = None
        self._roll_corrupt_halt = False
        self._bootstrap_move_gate(session_config)
        self._preload_dynamic_pair()
        self._preload_roll_pair()
        self._state = self._restore_and_reconcile()
        self._seed_intraday_sm_from_state()
        self._enforce_corrupt_sidecar_halt()

    def _bootstrap_move_gate(self, session_config: SessionConfig) -> None:
        self._or5_samples: list[tuple[int, int, float]] = []
        self._or5_ws_count = 0
        self._or5_rest_count = 0
        self._or5_first_sec = -1
        self._gate_decision: LiveGateDecision | None = None
        self._gate_history_loaded = False
        self._prepared_gate: PreparedMoveGate | None = None
        self._gate_load_reason: str | None = None
        if self._move_gate_cfg is not None and session_config.strategy.entry_end_sec < _OR5_END_SEC:
            raise ValueError("entry_end_sec must be >= 09:20:00 IST when move_gate is enabled")
        self._restore_gate_decision()
        if self._gate_decision is None:
            self._init_move_gate()

    def _is_gate_decision_compatible(self, loaded: LiveGateDecision) -> bool:
        cfg = self._move_gate_cfg
        if cfg is None:
            return False
        if loaded.reason in _TRANSIENT_GATE_REASONS:
            return False
        if loaded.threshold_bps != cfg.threshold_bps or not math.isclose(
            loaded.cutoff, cfg.cutoff, abs_tol=1e-9
        ):
            return False
        want_skip = self._trade_date.weekday() in cfg.skip_weekdays
        if (loaded.reason == "SKIPPED_WEEKDAY") != want_skip:
            return False
        return not (loaded.allow_trade and loaded.reason not in ("GATE_PASS",))

    def _restore_gate_decision(self) -> None:
        if self._move_gate_cfg is None or self._store is None:
            return
        try:
            loaded = self._store.load_gate_decision(self._trade_date)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._health.record_alert(f"GATE_RESTORE_FAILED: {exc}")
            logger.warning("Failed loading persisted gate decision: %s", exc)
            return
        if loaded is not None and self._is_gate_decision_compatible(loaded):
            self._gate_decision = loaded

    def _sync_pair_order_ids_from_state(self, *, allow_repairs: bool = True) -> None:
        pair = self._pair_state
        if self._pair_coord is None or pair is None:
            return
        ce_leg, pe_leg = self._state.ce_leg, self._state.pe_leg
        if (
            ce_leg is not None
            and pe_leg is not None
            and ce_leg.status is not LegStatus.ENTRY_PENDING
            and pe_leg.status is not LegStatus.ENTRY_PENDING
        ):
            self._pair_state = None
            self._save_pair_state()
            return
        ce_w, ce_h, ce_c = self._sync_watch_with_leg(pair.ce_watch, ce_leg, pair.ce_handed_off)
        pe_w, pe_h, pe_c = self._sync_watch_with_leg(pair.pe_watch, pe_leg, pair.pe_handed_off)
        if not (ce_c or pe_c):
            return
        now_ns = time.monotonic_ns()
        pending_cancels = (
            self._collect_pair_cancels_on_attach(pair, ce_w, pe_w, ce_leg, pe_leg, now_ns)
            if allow_repairs
            else ()
        )
        first_ist = pair.first_fill_ist_sec
        first_ns = pair.first_fill_ts_ns
        if (
            ce_w.status is WatchStatus.FILLED
            or pe_w.status is WatchStatus.FILLED
            or ce_w.filled_qty > 0
            or pe_w.filled_qty > 0
        ):
            if first_ist < 0 and self._last_ist_sec >= 0:
                first_ist = self._last_ist_sec
            if first_ns < 0:
                first_ns = now_ns
        new_status, new_reason = _derive_status(
            pair.status,
            ce_w.status,
            pe_w.status,
            pair.abort_reason,
            ce_filled_qty=ce_w.filled_qty,
            pe_filled_qty=pe_w.filled_qty,
            ce_target_qty=ce_w.qty,
            pe_target_qty=pe_w.qty,
        )
        self._pair_state = replace(
            pair,
            status=new_status,
            ce_watch=ce_w,
            pe_watch=pe_w,
            ce_handed_off=ce_h,
            pe_handed_off=pe_h,
            first_fill_ist_sec=first_ist,
            first_fill_ts_ns=first_ns,
            abort_reason=new_reason,
        )
        if allow_repairs:
            if pending_cancels:
                self._dispatch_pair_intents(pending_cancels, now_ns, prev_pair=pair)
            self._maybe_unwind_pair_orphan(now_ns)
            self._finalize_terminal_pair()
        self._save_pair_state()

    def _collect_pair_cancels_on_attach(
        self,
        pair: DynamicPairState,
        ce_w: Any,
        pe_w: Any,
        ce_leg: LegPosition | None,
        pe_leg: LegPosition | None,
        now_ns: int,
    ) -> tuple[OrderIntent, ...]:
        cancels: list[OrderIntent] = []
        for side, prev_w, cur_w, leg in (
            (OptionType.CE, pair.ce_watch, ce_w, ce_leg),
            (OptionType.PE, pair.pe_watch, pe_w, pe_leg),
        ):
            if (
                prev_w.status is WatchStatus.CANCEL_PENDING
                and prev_w.order_id is None
                and cur_w.order_id is not None
                and leg is not None
            ):
                upd_leg = replace(
                    leg, pending_cancel_order_id=cur_w.order_id, pending_cancel_sent_ns=now_ns
                )
                self._state = (
                    replace(self._state, ce_leg=upd_leg)
                    if side is OptionType.CE
                    else replace(self._state, pe_leg=upd_leg)
                )
                cancels.append(
                    OrderIntent(
                        intent_type=IntentType.CANCEL_ORDER,
                        leg_side=side,
                        contract=cur_w.contract,
                        transaction_type=Side.BUY,
                        variety=OrderVariety.STOPLOSS,
                        order_type=OrderType.STOPLOSS_LIMIT,
                        qty=cur_w.qty,
                        order_id=cur_w.order_id,
                        reason=cur_w.pending_cancel_reason or "ABORT_CANCEL",
                    )
                )
        return tuple(cancels)

    @staticmethod
    def _sync_watch_with_leg(
        w: Any,
        leg: LegPosition | None,
        handed_off: bool,
    ) -> tuple[Any, bool, bool]:
        if leg is None:
            return w, handed_off, False
        if leg.status is LegStatus.ENTRY_PENDING:
            if w.order_id is None and leg.entry_order_id is not None:
                next_status = (
                    WatchStatus.CANCEL_PENDING
                    if w.status is WatchStatus.CANCEL_PENDING
                    else WatchStatus.ORDER_RESTING
                )
                return (
                    replace(
                        w,
                        status=next_status,
                        order_id=leg.entry_order_id,
                        pending_place_tag="",
                        ambiguous_place=False,
                    ),
                    handed_off,
                    True,
                )
            return w, handed_off, False
        if leg.status is LegStatus.CLOSED and leg.qty == 0:
            if w.status not in (WatchStatus.CANCELLED, WatchStatus.EXPIRED) and w.filled_qty == 0:
                return (
                    replace(w, status=WatchStatus.CANCELLED, order_id=None),
                    handed_off,
                    True,
                )
            return w, handed_off, False
        if leg.status is LegStatus.CLOSED and leg.qty > 0:
            if w.status not in (WatchStatus.CANCELLED, WatchStatus.EXPIRED, WatchStatus.FILLED):
                return (
                    replace(w, status=WatchStatus.CANCELLED, order_id=None),
                    handed_off,
                    True,
                )
            return w, handed_off, False
        if w.status is not WatchStatus.FILLED or not handed_off:
            avg = leg.entry_price_paise or w.avg_fill_paise
            if avg <= 0:
                return w, handed_off, False
            return (
                replace(
                    w,
                    status=WatchStatus.FILLED,
                    filled_qty=max(w.filled_qty, leg.entry_filled_qty or leg.qty),
                    avg_fill_paise=avg,
                    pending_cancel_reason="",
                ),
                True,
                True,
            )
        return w, handed_off, False

    def _preload_dynamic_pair(self) -> None:
        if self._pair_coord is None or self._store is None:
            return
        try:
            loaded_pair = self._store.load_dynamic_pair()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._pair_corrupt_halt = True
            self._health.record_alert(f"PAIR_RESTORE_FAILED: {exc}")
            logger.error("Failed loading persisted dynamic pair state: %s", exc)
            return
        if loaded_pair is None:
            return
        if loaded_pair.trade_date and loaded_pair.trade_date != self._trade_date.isoformat():
            self._pair_state = None
            self._save_pair_state()
            return
        self._pair_state = self._pair_coord.reset_monotonic_timers(loaded_pair)

    def _save_pair_state(self) -> bool:
        if self._store is None:
            return True
        try:
            self._store.save_dynamic_pair(self._pair_state)
            return True
        except OSError as exc:
            self._health.record_alert(f"PAIR_SAVE_FAILED: {exc}")
            logger.error("Failed persisting dynamic pair state: %s", exc)
            return False

    def _skip_cancel_orphan_sides(
        self, state: StrangleState | None = None
    ) -> frozenset[OptionType]:
        if self._risk.is_kill_switch_active(force=True):
            return frozenset()
        cur = self._state if state is None else state
        raw: frozenset[OptionType] = frozenset()
        if self._roll_coord is not None and self._roll_state is not None:
            raw = self._roll_coord.rolling_sides(self._roll_state)
        elif self._pair_coord is not None and self._pair_state is not None:
            raw = self._pair_coord.skip_orphan_sides(self._pair_state)
        if not raw:
            return raw
        # Never shield a rolling/watching side when the sibling leg is already CLOSED.
        out: set[OptionType] = set()
        for side in raw:
            sib = cur.pe_leg if side is OptionType.CE else cur.ce_leg
            if sib is not None and sib.status is LegStatus.CLOSED:
                continue
            out.add(side)
        return frozenset(out)

    def _preload_roll_pair(self) -> None:
        if self._roll_coord is None or self._store is None:
            return
        try:
            loaded = self._store.load_roll_pair()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._roll_corrupt_halt = True
            self._health.record_alert(f"ROLL_PAIR_RESTORE_FAILED: {exc}")
            logger.error("Failed loading persisted roll pair state: %s", exc)
            return
        if loaded is None:
            return
        if loaded.trade_date != self._trade_date.isoformat():
            self._roll_state = None
            self._save_roll_pair_state()
            return
        self._roll_state = self._roll_coord.reset_monotonic_timers(loaded)

    def _enforce_corrupt_sidecar_halt(self) -> None:
        corrupt_reason = (
            "ROLL_PAIR_RESTORE_FAILED"
            if self._roll_corrupt_halt
            else ("PAIR_RESTORE_FAILED" if self._pair_corrupt_halt else "")
        )
        if not corrupt_reason:
            return
        has_pending = any(
            leg is not None and leg.status is LegStatus.ENTRY_PENDING
            for leg in (self._state.ce_leg, self._state.pe_leg)
        )
        if has_pending and self._state.phase is not StranglePhase.HALTED:
            self._state = replace(
                self._state,
                phase=StranglePhase.HALTED,
                halt_reason=corrupt_reason,
            )
            self._save_state(self._state)

    def _save_roll_pair_state(self) -> bool:
        if self._store is None:
            return True
        try:
            self._store.save_roll_pair(self._roll_state)
            return True
        except OSError as exc:
            self._health.record_alert(f"ROLL_PAIR_SAVE_FAILED: {exc}")
            logger.error("Failed persisting roll pair state: %s", exc)
            return False

    def _roll_market_ctx(self, now_ns: int, now_ist_sec: int) -> RollMarketCtx | None:
        spot_q = self._quotes.get(self._spot_token)
        spot_px = spot_q.ltp_paise if spot_q is not None else self._state.spot_at_entry_paise
        if spot_px <= 0 or now_ist_sec < 0:
            return None
        try:
            expiry = self._master.select_expiry(
                self._trade_date, self._cfg.min_dte, self._cfg.max_dte
            )
        except LookupError:
            return None
        return RollMarketCtx(
            master=self._master,
            expiry=expiry,
            spot_paise=spot_px,
            quotes_by_token=self._quotes,
            now_ist_sec=now_ist_sec,
            now_ns=now_ns,
            max_age_ns=self._cfg.ltp_max_age_ns,
            min_option_premium_paise=self._cfg.min_option_premium_paise,
            max_spread_bps=self._cfg.max_bid_ask_spread_bps,
            entry_end_sec=self._cfg.entry_end_sec,
            require_bid_ask_quotes=self._cfg.require_bid_ask_quotes,
            limit_ladder=self._cfg.limit_ladder,
        )

    def _sync_pending_roll_entry_watch(
        self,
        pair: RollPairState,
        side: OptionType,
        w: RollLegWatch,
        leg: LegPosition,
        orders_by_id: Mapping[str, Mapping[str, object]],
        now_ns: int,
        *,
        allow_repairs: bool = True,
        allow_cancel_on_kill: bool = False,
    ) -> tuple[RollPairState, bool, str, tuple[OrderIntent, ...], tuple[OptionType, ...]]:
        assert self._roll_coord is not None  # noqa: S101
        if (
            leg.entry_order_id is not None
            and w.active_order_id is None
            and leg.entry_order_id not in w.retired_order_ids
        ):
            pair = self._roll_coord.attach_order_id(
                pair,
                side,
                leg.entry_order_id,
                now_ist_sec=self._last_ist_sec,
                now_ns=now_ns,
            )
            cancels: tuple[OrderIntent, ...] = ()
            if (allow_repairs or allow_cancel_on_kill) and (
                w.status is RollWatchStatus.CANCEL_PENDING
            ):
                upd_leg = replace(
                    leg,
                    pending_cancel_order_id=leg.entry_order_id,
                    pending_cancel_sent_ns=now_ns,
                )
                self._state = (
                    replace(self._state, ce_leg=upd_leg)
                    if side is OptionType.CE
                    else replace(self._state, pe_leg=upd_leg)
                )
                cancels = (
                    OrderIntent(
                        intent_type=IntentType.CANCEL_ORDER,
                        leg_side=side,
                        contract=w.contract,
                        transaction_type=Side.BUY,
                        variety=OrderVariety.NORMAL,
                        order_type=OrderType.LIMIT,
                        qty=w.qty,
                        order_id=leg.entry_order_id,
                        reason=w.cancel_reason or "ABORT_CANCEL",
                    ),
                )
            return pair, True, "", cancels, ()
        if w.active_order_id is None or w.active_order_id not in orders_by_id:
            return pair, False, "", (), ()
        row = orders_by_id[w.active_order_id]
        st_str = str(row.get("status") or "").strip().lower()
        if st_str not in ("cancelled", "rejected") or _safe_book_int(row.get("filledshares")) != 0:
            return pair, False, "", (), ()
        upd = OrderUpdate(
            order_id=w.active_order_id,
            token=w.contract.token,
            status=OrderStatus.CANCELLED if st_str == "cancelled" else OrderStatus.REJECTED,
            filled_qty=0,
            avg_price_paise=0,
            ts_ns=now_ns,
            variety=OrderVariety.NORMAL,
        )
        nxt, intents, newly, halt = self._roll_coord.on_order_update(
            pair, upd, self._last_ist_sec, now_ns
        )
        if halt:
            return pair, False, halt, (), ()
        if nxt != pair:
            if allow_repairs:
                self._clear_leg_entry_for_roll(side)
            return nxt, True, "", (intents if allow_repairs else ()), newly
        return pair, False, "", (), ()

    @staticmethod
    def _sync_closed_roll_watch(
        pair: RollPairState,
        side: OptionType,
        w: RollLegWatch,
        leg: LegPosition,
    ) -> tuple[RollPairState, bool]:
        changed = False
        cur = pair
        if (
            leg.qty == 0
            and w.status
            not in (
                RollWatchStatus.CANCELLED,
                RollWatchStatus.EXPIRED,
            )
            and w.filled_qty == 0
        ):
            retired = w.retired_order_ids
            if w.active_order_id and w.active_order_id not in retired:
                retired = (*retired, w.active_order_id)
            upd_w = replace(
                w,
                status=RollWatchStatus.CANCELLED,
                active_order_id=None,
                roll_pending_oid=None,
                needs_retry=False,
                retired_order_ids=retired,
            )
            cur = (
                replace(cur, ce_watch=upd_w)
                if side is OptionType.CE
                else replace(cur, pe_watch=upd_w)
            )
            changed = True
        other_side = OptionType.PE if side is OptionType.CE else OptionType.CE
        other_w = cur.ce_watch if other_side is OptionType.CE else cur.pe_watch
        if (
            other_w.status in (RollWatchStatus.WATCHING, RollWatchStatus.ROLLING)
            and not other_w.ambiguous_place
            and not other_w.pending_place_tag
        ):
            cancelled = replace(
                other_w,
                status=RollWatchStatus.CANCELLED,
                active_order_id=None,
                needs_retry=False,
            )
            cur = (
                replace(cur, ce_watch=cancelled)
                if other_side is OptionType.CE
                else replace(cur, pe_watch=cancelled)
            )
            changed = True
        elif (
            other_w.status is RollWatchStatus.CANCEL_PENDING
            and other_w.cancel_intent is not RollCancelIntent.ABORT_CANCEL
            and other_w.cancel_intent is not RollCancelIntent.PARTIAL_STOP_REMAINDER
        ):
            upgraded = replace(
                other_w,
                cancel_intent=RollCancelIntent.ABORT_CANCEL,
                cancel_reason=other_w.cancel_reason or "SIBLING_CLOSED",
            )
            cur = (
                replace(cur, ce_watch=upgraded)
                if other_side is OptionType.CE
                else replace(cur, pe_watch=upgraded)
            )
            changed = True
        return cur, changed

    def _sync_roll_watch_with_leg(
        self,
        pair: RollPairState,
        side: OptionType,
        leg: LegPosition | None,
        orders_by_id: Mapping[str, Mapping[str, object]],
        now_ns: int,
        *,
        allow_repairs: bool = True,
        allow_cancel_on_kill: bool = False,
    ) -> tuple[RollPairState, bool, str, tuple[OrderIntent, ...], tuple[OptionType, ...]]:
        if leg is None:
            return pair, False, "", (), ()
        w = pair.ce_watch if side is OptionType.CE else pair.pe_watch
        if leg.status is LegStatus.ENTRY_PENDING:
            return self._sync_pending_roll_entry_watch(
                pair,
                side,
                w,
                leg,
                orders_by_id,
                now_ns,
                allow_repairs=allow_repairs,
                allow_cancel_on_kill=allow_cancel_on_kill,
            )
        if leg.status is LegStatus.CLOSED:
            nxt, chg = self._sync_closed_roll_watch(pair, side, w, leg)
            cancels: tuple[OrderIntent, ...] = ()
            if (allow_repairs or allow_cancel_on_kill) and self._roll_coord is not None:
                other_side = OptionType.PE if side is OptionType.CE else OptionType.CE
                other_w = nxt.ce_watch if other_side is OptionType.CE else nxt.pe_watch
                if other_w.status in (
                    RollWatchStatus.ORDER_RESTING,
                    RollWatchStatus.PARTIAL_FILL,
                ):
                    if leg.qty > 0 and w.status is not RollWatchStatus.FILLED:
                        # Closed filled leg: cancel sibling only (do not cancel filled leg).
                        upd_other, cancels = self._roll_coord._begin_cancel(
                            other_w,
                            RollCancelIntent.ABORT_CANCEL,
                            "SIBLING_CLOSED",
                            expired=False,
                            now_ns=now_ns,
                            now_ist_sec=self._last_ist_sec,
                        )
                        nxt = (
                            replace(nxt, ce_watch=upd_other)
                            if other_side is OptionType.CE
                            else replace(nxt, pe_watch=upd_other)
                        )
                    else:
                        nxt, cancels = self._roll_coord.force_cancel_pair(
                            nxt,
                            reason="SIBLING_CLOSED",
                            now_ns=now_ns,
                            now_ist_sec=self._last_ist_sec,
                        )
                    chg = True
            return nxt, chg, "", cancels, ()
        handed = pair.ce_handed_off if side is OptionType.CE else pair.pe_handed_off
        if w.status is RollWatchStatus.FILLED and handed:
            return pair, False, "", (), ()
        fq = max(w.filled_qty, leg.entry_filled_qty or leg.qty)
        avg = leg.entry_price_paise or w.avg_fill_paise
        if fq <= 0 or avg <= 0:
            return pair, False, "", (), ()
        upd_w = replace(
            w,
            status=RollWatchStatus.FILLED,
            filled_qty=fq,
            avg_fill_paise=avg,
            filled_value_paise=fq * avg,
            active_order_id=leg.entry_order_id or w.active_order_id,
            roll_pending_oid=None,
            cancel_reason="",
        )
        nxt = (
            replace(pair, ce_watch=upd_w, ce_handed_off=True)
            if side is OptionType.CE
            else replace(pair, pe_watch=upd_w, pe_handed_off=True)
        )
        return nxt, True, "", (), ()

    def _finalize_synced_roll_pair(
        self,
        cur: RollPairState,
        now_ns: int,
        *,
        allow_repairs: bool = True,
    ) -> None:
        first_ist = cur.first_fill_ist_sec
        first_ns = cur.first_fill_ts_ns
        if (
            cur.ce_watch.status is RollWatchStatus.FILLED
            or cur.pe_watch.status is RollWatchStatus.FILLED
            or cur.ce_watch.filled_qty > 0
            or cur.pe_watch.filled_qty > 0
        ):
            if first_ist < 0 and self._last_ist_sec >= 0:
                first_ist = self._last_ist_sec
            if first_ns < 0:
                first_ns = now_ns
        matched_ref = cur.matched_ref_paise
        locked_qty = cur.locked_qty
        if matched_ref <= 0 or locked_qty <= 0:
            for w in (cur.ce_watch, cur.pe_watch):
                if w.status is RollWatchStatus.FILLED and w.avg_fill_paise > 0:
                    if matched_ref <= 0:
                        matched_ref = w.avg_fill_paise
                    if locked_qty <= 0 and w.filled_qty > 0:
                        locked_qty = w.filled_qty
                    break
        roll_cfg = self._cfg.premium_roll
        rem_budget = (
            max(0, roll_cfg.max_combined_per_share_paise - matched_ref)
            if (
                roll_cfg is not None
                and roll_cfg.max_combined_per_share_paise > 0
                and matched_ref > 0
            )
            else cur.rem_budget_paise
        )
        st, reason = _derive_pair_status(cur.status, cur.ce_watch, cur.pe_watch, cur.abort_reason)
        self._roll_state = replace(
            cur,
            status=st,
            abort_reason=reason,
            first_fill_ist_sec=first_ist,
            first_fill_ts_ns=first_ns,
            matched_ref_paise=matched_ref,
            rem_budget_paise=rem_budget,
            locked_qty=locked_qty,
        )
        if allow_repairs:
            self._maybe_unwind_roll_orphan(now_ns)
            self._finalize_terminal_roll_pair()
        self._save_roll_pair_state()

    def _has_retired_order_fill(
        self,
        pair: RollPairState,
        orders_by_id: Mapping[str, Mapping[str, object]],
    ) -> bool:
        for w in (pair.ce_watch, pair.pe_watch):
            for ret_oid in w.retired_order_ids:
                ret_row = orders_by_id.get(ret_oid)
                if ret_row is not None and _safe_book_int(ret_row.get("filledshares")) > 0:
                    return True
        return False

    def _sync_roll_pair_with_state(
        self,
        orders: Sequence[Mapping[str, object]] = (),
        *,
        allow_repairs: bool = True,
    ) -> None:
        pair = self._roll_state
        if self._roll_coord is None or pair is None:
            return
        orders_by_id = {
            str(r["orderid"]): r for r in orders if isinstance(r, Mapping) and r.get("orderid")
        }
        now_ns = time.monotonic_ns()
        if self._has_retired_order_fill(pair, orders_by_id):
            self._health.record_alert("HALTED: STALE_RETIRED_ORDER_FILL")
            self._state = replace(
                self._state,
                phase=StranglePhase.HALTED,
                halt_reason="STALE_RETIRED_ORDER_FILL",
            )
            self._save_state(self._state)
            return
        ce_leg, pe_leg = self._state.ce_leg, self._state.pe_leg
        if (
            ce_leg is not None
            and pe_leg is not None
            and ce_leg.status is not LegStatus.ENTRY_PENDING
            and pe_leg.status is not LegStatus.ENTRY_PENDING
        ):
            self._roll_state = None
            self._save_roll_pair_state()
            return
        kill_active = self._risk.is_kill_switch_active(force=True)
        cur, ce_chg, ce_halt, ce_ints, _ = self._sync_roll_watch_with_leg(
            pair,
            OptionType.CE,
            ce_leg,
            orders_by_id,
            now_ns,
            allow_repairs=allow_repairs,
            allow_cancel_on_kill=kill_active,
        )
        cur, pe_chg, pe_halt, pe_ints, _ = self._sync_roll_watch_with_leg(
            cur,
            OptionType.PE,
            pe_leg,
            orders_by_id,
            now_ns,
            allow_repairs=allow_repairs,
            allow_cancel_on_kill=kill_active,
        )
        halt = ce_halt or pe_halt
        if halt:
            self._health.record_alert(f"HALTED: {halt}")
            self._state = replace(self._state, phase=StranglePhase.HALTED, halt_reason=halt)
            self._save_state(self._state)
            return
        if ce_chg or pe_chg:
            self._finalize_synced_roll_pair(cur, now_ns, allow_repairs=allow_repairs)
            react_ints = (
                self._maybe_react_sibling_after_sync(pair, now_ns)
                if (allow_repairs or kill_active)
                else ()
            )
            pending_ints = ce_ints + pe_ints + react_ints
            if (allow_repairs or kill_active) and pending_ints:
                self._dispatch_roll_intents(pending_ints, now_ns)
        elif (
            allow_repairs
            and self._roll_state is not None
            and self._roll_state.status is RollPairStatus.BOTH_FILLED
            and (
                (
                    self._roll_state.ce_watch.status is RollWatchStatus.FILLED
                    and not self._roll_state.ce_handed_off
                )
                or (
                    self._roll_state.pe_watch.status is RollWatchStatus.FILLED
                    and not self._roll_state.pe_handed_off
                )
            )
        ):
            self._handoff_filled_roll_legs(self._roll_state, (), now_ns)
            self._finalize_terminal_roll_pair()
            self._save_roll_pair_state()

    def _maybe_react_sibling_after_sync(
        self,
        prev_pair: RollPairState,
        now_ns: int,
    ) -> tuple[OrderIntent, ...]:
        coord = self._roll_coord
        cur = self._roll_state
        if coord is None or cur is None:
            return ()
        extra: list[OrderIntent] = []
        changed = False
        for side, other_side in (
            (OptionType.CE, OptionType.PE),
            (OptionType.PE, OptionType.CE),
        ):
            prev_w = prev_pair.ce_watch if side is OptionType.CE else prev_pair.pe_watch
            cur_w = cur.ce_watch if side is OptionType.CE else cur.pe_watch
            other_w = cur.ce_watch if other_side is OptionType.CE else cur.pe_watch
            if (
                prev_w.status is RollWatchStatus.FILLED
                or cur_w.status is not RollWatchStatus.FILLED
                or other_w.status
                not in (RollWatchStatus.ORDER_RESTING, RollWatchStatus.PARTIAL_FILL)
            ):
                continue
            upd_other, r_ints, r_reason = coord._react_sibling_after_update(  # noqa: SLF001
                cur,
                cur_w,
                other_w,
                cur.matched_ref_paise,
                cur.rem_budget_paise,
                self._last_ist_sec,
                now_ns,
                min_option_premium_paise=self._cfg.min_option_premium_paise,
                entry_end_sec=self._cfg.entry_end_sec,
            )
            if upd_other != other_w or r_reason != cur.abort_reason:
                cur = (
                    replace(cur, ce_watch=upd_other, abort_reason=r_reason)
                    if other_side is OptionType.CE
                    else replace(cur, pe_watch=upd_other, abort_reason=r_reason)
                )
                changed = True
            extra.extend(r_ints)
        if changed:
            st, reason = _derive_pair_status(
                cur.status, cur.ce_watch, cur.pe_watch, cur.abort_reason
            )
            self._roll_state = replace(cur, status=st, abort_reason=reason)
            self._save_roll_pair_state()
        return tuple(extra)

    def _clear_leg_entry_for_roll(self, side: OptionType) -> None:
        leg = self._state.ce_leg if side is OptionType.CE else self._state.pe_leg
        if leg is None or leg.status is not LegStatus.ENTRY_PENDING or leg.entry_filled_qty > 0:
            return
        cleared = replace(
            leg,
            entry_order_id=None,
            entry_tag="",
            pending_cancel_order_id=None,
            pending_cancel_sent_ns=-1,
            pending_cancel_reason=None,
        )
        self._state = (
            replace(self._state, ce_leg=cleared)
            if side is OptionType.CE
            else replace(self._state, pe_leg=cleared)
        )

    def _can_afford_roll_place(self, intent: OrderIntent) -> bool:
        pair = self._roll_state
        roll_cfg = self._cfg.premium_roll
        if pair is None or roll_cfg is None:
            return False
        prem, chg = compute_total_buy_cost_paise(
            intent.qty,
            intent.price_paise,
            intent.contract.lot_size,
            intent.contract.freeze_qty,
            self._costs,
        )
        sib_side = OptionType.PE if intent.leg_side is OptionType.CE else OptionType.CE
        sib_leg = self._state.ce_leg if sib_side is OptionType.CE else self._state.pe_leg
        sib_w = pair.ce_watch if sib_side is OptionType.CE else pair.pe_watch
        sib_est = 0
        if sib_leg is not None and sib_leg.status is not LegStatus.CLOSED:
            if sib_leg.entry_filled_value_paise > 0 and sib_leg.entry_filled_qty > 0:
                sp = sib_leg.entry_filled_value_paise
                _, sc = compute_total_buy_cost_paise(
                    sib_leg.entry_filled_qty,
                    sib_leg.entry_price_paise or (sp // sib_leg.entry_filled_qty),
                    sib_leg.contract.lot_size,
                    sib_leg.contract.freeze_qty,
                    self._costs,
                )
                sib_est = sp + sc
                rem_qty = max(0, sib_leg.qty - sib_leg.entry_filled_qty)
                if rem_qty > 0:
                    rem_px = sib_w.passive_limit_paise or roll_cfg.roll_max_buy_limit_paise
                    rp, rc = compute_total_buy_cost_paise(
                        rem_qty,
                        rem_px,
                        sib_leg.contract.lot_size,
                        sib_leg.contract.freeze_qty,
                        self._costs,
                    )
                    sib_est += rp + rc
            else:
                sib_px = sib_w.passive_limit_paise or roll_cfg.roll_max_buy_limit_paise
                sp, sc = compute_total_buy_cost_paise(
                    sib_leg.qty,
                    sib_px,
                    sib_leg.contract.lot_size,
                    sib_leg.contract.freeze_qty,
                    self._costs,
                )
                sib_est = sp + sc
        net_pnl = self._state.realized_pnl_paise - self._state.charges_paise
        return self._risk.can_open_trade(
            net_pnl, max(0, self._state.trades_today - 1), prem + chg + sib_est
        )

    def _prepare_roll_leg_for_place(self, tagged: OrderIntent) -> StrangleState:
        leg = self._state.ce_leg if tagged.leg_side is OptionType.CE else self._state.pe_leg
        if leg is None:
            return self._state
        upd = replace(
            leg,
            contract=tagged.contract,
            qty=tagged.qty,
            entry_order_id=None,
            entry_tag=tagged.order_tag,
            entry_filled_qty=0,
            entry_filled_value_paise=0,
            pending_cancel_order_id=None,
            pending_cancel_sent_ns=-1,
            pending_cancel_reason=None,
        )
        return (
            replace(self._state, ce_leg=upd)
            if tagged.leg_side is OptionType.CE
            else replace(self._state, pe_leg=upd)
        )

    def _abort_roll_pair_side(self, side: OptionType, ts_ns: int, reason: str) -> None:
        coord = self._roll_coord
        if coord is None or self._roll_state is None:
            return
        self._roll_state = coord.rollback_place(
            self._roll_state,
            side,
            failed_ts_ns=ts_ns,
            abort=True,
            reason=reason,
        )
        self._roll_state, cancel_ints = coord.force_cancel_pair(
            self._roll_state, reason=reason, now_ns=ts_ns
        )
        for cancel_int in cancel_ints:
            self._dispatch_single_roll_cancel(cancel_int, ts_ns)
        self._maybe_unwind_roll_orphan(ts_ns)
        self._finalize_terminal_roll_pair()
        self._save_roll_pair_state()

    def _handle_roll_place_error(
        self,
        tagged: OrderIntent,
        exc: Exception,
        ts_ns: int,
        prev_watch: RollLegWatch,
        prev_state: StrangleState,
    ) -> None:
        coord = self._roll_coord
        if coord is None or self._roll_state is None:
            return
        self._health.broker_errors += 1
        if isinstance(exc, BrokerAmbiguousOrderError):
            self._health.ambiguous_orders += 1
            self._reconcile_needed = True
            self._roll_state = coord.mark_place_ambiguous(self._roll_state, tagged.leg_side, ts_ns)
            self._save_roll_pair_state()
            self._health.record_alert(f"AMBIGUOUS_ROLL_PLACE: {tagged.contract.symbol} {exc}")
            return
        if isinstance(exc, BrokerStaticIpError):
            self._health.record_alert(f"STATIC_IP_BLOCKED: {exc}")
            self._abort_roll_pair_side(tagged.leg_side, ts_ns, "STATIC_IP_BLOCKED")
            return
        if isinstance(exc, BrokerRejectedError):
            self._health.record_alert(f"ROLL_PLACE_REJECTED: {tagged.contract.symbol} {exc}")
            self._abort_roll_pair_side(tagged.leg_side, ts_ns, "PLACE_ENTRY_REJECTED")
            return
        if isinstance(exc, BrokerAuthError):
            self._try_refresh_auth()
        w = (
            self._roll_state.ce_watch
            if tagged.leg_side is OptionType.CE
            else self._roll_state.pe_watch
        )
        is_retryable = isinstance(
            exc, (BrokerTransientError, BrokerRateLimitError, BrokerAuthError)
        )
        if not w.retired_order_ids and not is_retryable:
            self._abort_roll_pair_side(tagged.leg_side, ts_ns, "PLACE_ENTRY_FAILED")
            return
        self._roll_state = coord.rollback_place(
            self._roll_state,
            tagged.leg_side,
            failed_ts_ns=ts_ns,
            abort=False,
            reason="PLACE_ENTRY_FAILED",
            restore_watch=prev_watch,
        )
        prev_leg = prev_state.ce_leg if tagged.leg_side is OptionType.CE else prev_state.pe_leg
        if prev_leg is not None:
            self._state = (
                replace(self._state, ce_leg=prev_leg)
                if tagged.leg_side is OptionType.CE
                else replace(self._state, pe_leg=prev_leg)
            )
            self._save_state(self._state)
        self._save_roll_pair_state()

    def _roll_loop_stopped(self) -> bool:
        return (
            self._roll_state is None
            or self._reconcile_needed
            or self._risk.is_kill_switch_active(force=True)
            or self._state.phase
            in (StranglePhase.HALTED, StranglePhase.EXITING, StranglePhase.CLOSED)
            or self._roll_state.status
            in (
                RollPairStatus.ABORTED,
                RollPairStatus.UNWINDING_ORPHAN,
                RollPairStatus.BOTH_FILLED,
            )
        )

    def _subscribe_ws_token_if_supported(self, token: str) -> None:
        sub_fn = getattr(self._md_client, "set_subscriptions", None) or getattr(
            self._md_client, "subscribe_tokens", None
        )
        if callable(sub_fn) and token:
            try:
                sub_fn([token])
            except Exception as exc:  # noqa: BLE001 — optional WS re-sub must never crash entry
                logger.warning("Dynamic WS subscribe failed for %s: %s", token, exc)

    def _dispatch_single_roll_place(
        self,
        raw: OrderIntent,
        ts_ns: int,
        *,
        restore_watch: RollLegWatch | None = None,
    ) -> None:
        coord = self._roll_coord
        if coord is None or self._roll_loop_stopped() or self._roll_state is None:
            return
        w = (
            self._roll_state.ce_watch
            if raw.leg_side is OptionType.CE
            else self._roll_state.pe_watch
        )
        if w.status in (
            RollWatchStatus.CANCELLED,
            RollWatchStatus.EXPIRED,
            RollWatchStatus.FILLED,
        ):
            return
        if not self._can_afford_roll_place(raw):
            self._health.record_alert(f"PREMIUM_ROLL_CAP_BLOCKED: {raw.contract.symbol}")
            self._abort_roll_pair_side(raw.leg_side, ts_ns, "PREMIUM_ROLL_CAP_BLOCKED")
            return
        prev_state = self._state
        prev_watch = restore_watch if restore_watch is not None else w
        cur_state, tagged = self._tag_intent_and_state(self._state, raw)
        self._state = self._prepare_roll_leg_for_place(tagged)
        self._roll_state = coord.prepare_place(
            self._roll_state,
            raw.leg_side,
            tagged.order_tag,
            tagged.contract,
            tagged.price_paise,
            ts_ns,
        )
        state_saved = self._save_state(self._state)
        if not state_saved or not self._save_roll_pair_state():
            self._state = prev_state
            self._clear_leg_entry_for_roll(raw.leg_side)
            if state_saved:
                self._save_state(self._state)
            self._roll_state = coord.rollback_place(
                self._roll_state,
                raw.leg_side,
                failed_ts_ns=ts_ns,
                abort=True,
                reason="STATE_SAVE_FAILED",
                restore_watch=prev_watch,
            )
            self._health.record_alert("ABORTED_ROLL_ENTRY_STATE_SAVE_FAILED")
            self._abort_roll_pair_side(raw.leg_side, ts_ns, "STATE_SAVE_FAILED")
            return
        self._subscribe_ws_token_if_supported(tagged.contract.token)
        try:
            self._telemetry.record_write(ts_ns)
            updates = self._broker.submit_intent(tagged, ts_ns)
        except Exception as exc:  # noqa: BLE001 — isolate roll place failures cleanly
            self._handle_roll_place_error(tagged, exc, ts_ns, prev_watch, prev_state)
            return
        oid = self._broker.last_order_id
        if not oid:
            self._health.ambiguous_orders += 1
            self._reconcile_needed = True
            self._roll_state = coord.mark_place_ambiguous(self._roll_state, raw.leg_side, ts_ns)
            self._save_roll_pair_state()
            self._health.record_alert(f"MISSING_ROLL_ORDER_ID: {raw.contract.symbol}")
            return
        self._roll_state = coord.attach_order_id(
            self._roll_state,
            raw.leg_side,
            oid,
            now_ist_sec=self._last_ist_sec,
            now_ns=ts_ns,
        )
        self._state = self._engine.attach_order_id(
            self._state, raw.leg_side, oid, OrderSlot.ENTRY, sent_ts_ns=ts_ns
        )
        self._save_state(self._state)
        self._save_roll_pair_state()
        for upd in updates:
            self._handle_roll_pair_update(upd, allow_plan_roll=False)

    def _dispatch_single_roll_cancel(
        self, raw: OrderIntent, ts_ns: int, *, retry_attempt: int = 1
    ) -> bool:
        sync_updates: list[OrderUpdate] = []

        def _capture_cancel(upd: OrderUpdate) -> bool:
            if (
                self._roll_coord is not None
                and self._roll_state is not None
                and self._roll_coord.owns_order_id(self._roll_state, upd.order_id)
            ):
                sync_updates.append(upd)
                return True
            return False

        is_roll_cancel = self._is_non_abort_roll_cancel(raw)
        prev_phase = self._state.phase
        self._telemetry.record_write(ts_ns)
        next_state, failures = dispatch_intents_safe(
            self._engine,
            self._broker,
            self._state,
            (raw,),
            ts_ns=ts_ns,
            on_state_step=self._save_state,
            tag_intent=self._tag_intent_and_state,
            on_cancel_update=_capture_cancel,
            is_entry_roll_cancel=is_roll_cancel,
        )
        self._state = next_state
        self._stamp_closed_ist_sec(prev_phase)
        for failed_intent, exc in failures:
            self._health.broker_errors += 1
            if isinstance(exc, BrokerAmbiguousOrderError):
                self._health.ambiguous_orders += 1
            elif isinstance(exc, BrokerStaticIpError):
                self._health.record_alert(f"STATIC_IP_BLOCKED: {exc}")
            elif isinstance(exc, (BrokerTransientError, BrokerRateLimitError, BrokerAuthError)):
                if isinstance(exc, BrokerAuthError):
                    self._try_refresh_auth()
                self._enqueue_if_retryable(
                    failed_intent,
                    ts_ns,
                    attempt=retry_attempt,
                    is_entry_roll_cancel=is_roll_cancel,
                )
            self._reconcile_needed = True
        for upd in sync_updates:
            self._handle_roll_pair_update(upd, allow_plan_roll=False)
        return not failures

    def _is_non_abort_roll_cancel(self, raw: OrderIntent) -> bool:
        if raw.intent_type is not IntentType.CANCEL_ORDER or self._roll_state is None:
            return False
        w = (
            self._roll_state.ce_watch
            if raw.leg_side is OptionType.CE
            else self._roll_state.pe_watch
        )
        return w.cancel_intent in (
            RollCancelIntent.ROLL_NEXT,
            RollCancelIntent.REPRICE_MATCH,
            RollCancelIntent.REANCHOR_DOWN,
            RollCancelIntent.CHASE_MARKETABLE,
        )

    def _dispatch_roll_intents(
        self,
        intents: tuple[OrderIntent, ...],
        ts_ns: int,
    ) -> None:
        if self._roll_coord is None or not intents:
            return
        ordered = sorted(
            intents,
            key=lambda it: intent_priority(
                it, is_entry_roll_cancel=self._is_non_abort_roll_cancel(it)
            ),
        )
        for raw in ordered:
            if self._roll_state is None:
                break
            if raw.intent_type is IntentType.PLACE_ENTRY:
                if self._roll_loop_stopped():
                    break
                place_intent = self._clamp_queued_roll_place(raw, ts_ns)
                if place_intent is None:
                    self._abort_roll_pair_side(raw.leg_side, ts_ns, "BUDGET_OR_RATIO_BLOCKED")
                    break
                self._dispatch_single_roll_place(place_intent, ts_ns)
            elif raw.intent_type is IntentType.CANCEL_ORDER:
                self._dispatch_single_roll_cancel(raw, ts_ns)
        self._maybe_plan_rolling_places(ts_ns)
        self._maybe_unwind_roll_orphan(ts_ns)
        self._finalize_terminal_roll_pair()
        self._save_roll_pair_state()

    def _clamp_queued_roll_place(self, raw: OrderIntent, ts_ns: int) -> OrderIntent | None:
        pair = self._roll_state
        roll_cfg = self._cfg.premium_roll
        if pair is None or roll_cfg is None or pair.matched_ref_paise <= 0:
            return raw
        w = pair.ce_watch if raw.leg_side is OptionType.CE else pair.pe_watch
        eff_qty = (
            pair.locked_qty
            if (
                pair.locked_qty > 0
                and pair.locked_qty < raw.qty
                and pair.locked_qty % raw.contract.lot_size == 0
            )
            else raw.qty
        )
        ctx = self._roll_market_ctx(ts_ns, self._last_ist_sec)
        q = self._quotes.get(raw.contract.token)
        fresh = (
            q is not None and not q.is_rest_fallback and not self._is_quote_stale(ts_ns, q.ts_ns)
        )
        live_ask = (q.ask_paise or q.ltp_paise) if (fresh and q is not None) else 0
        if ctx is None:
            return replace(raw, qty=eff_qty) if eff_qty != raw.qty else raw
        lim = compute_roll_order_limit(
            pair,
            w,
            raw.contract,
            live_ask or raw.price_paise,
            ctx,
            roll_cfg,
            is_rolled=(w.roll_attempts > 0),
        )
        if lim is None:
            return None
        if lim < raw.price_paise or (
            roll_cfg.match_direction == "symmetric_legacy"
            and abs(lim - raw.price_paise) > roll_cfg.max_match_skew_paise
        ):
            return replace(raw, qty=eff_qty, price_paise=lim)
        return replace(raw, qty=eff_qty) if eff_qty != raw.qty else raw

    def _maybe_plan_rolling_places(self, ts_ns: int) -> None:
        if self._roll_coord is None or self._roll_loop_stopped() or self._roll_state is None:
            return
        if not any(
            w.status is RollWatchStatus.ROLLING
            or (w.status is RollWatchStatus.WATCHING and w.needs_retry)
            for w in (self._roll_state.ce_watch, self._roll_state.pe_watch)
        ):
            return
        ctx = self._roll_market_ctx(ts_ns, self._last_ist_sec)
        if ctx is None:
            return
        prev_watches = {
            OptionType.CE: self._roll_state.ce_watch,
            OptionType.PE: self._roll_state.pe_watch,
        }
        nxt, place_ints = self._roll_coord.plan_rolling_places(self._roll_state, ctx)
        self._roll_state = nxt
        for raw in place_ints:
            if self._roll_loop_stopped():
                break
            self._dispatch_single_roll_place(raw, ts_ns, restore_watch=prev_watches[raw.leg_side])

    def _sync_state_leg_before_handoff(self, side: OptionType, w: RollLegWatch) -> None:
        leg = self._state.ce_leg if side is OptionType.CE else self._state.pe_leg
        if leg is None or leg.status is not LegStatus.ENTRY_PENDING:
            return
        upd = replace(
            leg,
            contract=w.contract,
            entry_order_id=w.active_order_id or leg.entry_order_id,
        )
        self._state = (
            replace(self._state, ce_leg=upd)
            if side is OptionType.CE
            else replace(self._state, pe_leg=upd)
        )

    def _sync_roll_leg_side_transitions(
        self,
        pair: RollPairState,
        next_pair: RollPairState,
    ) -> None:
        for side in (OptionType.CE, OptionType.PE):
            prev_w = pair.ce_watch if side is OptionType.CE else pair.pe_watch
            cur_w = next_pair.ce_watch if side is OptionType.CE else next_pair.pe_watch
            if prev_w.status is not RollWatchStatus.ROLLING and (
                cur_w.status is RollWatchStatus.ROLLING
            ):
                self._clear_leg_entry_for_roll(side)

    def _maybe_flag_partial_cancel_reconcile(
        self, pair: RollPairState, update: OrderUpdate
    ) -> None:
        if update.status not in (OrderStatus.CANCELLED, OrderStatus.REJECTED):
            return
        prev_u = (
            pair.ce_watch
            if pair.ce_watch.active_order_id == update.order_id
            else (pair.pe_watch if pair.pe_watch.active_order_id == update.order_id else None)
        )
        if (
            prev_u is not None
            and prev_u.filled_qty > 0
            and update.filled_qty == 0
            and (not update.token or update.token == prev_u.contract.token)
        ):
            self._health.record_alert(
                f"PARTIAL_CANCEL_ZERO_FILL_RECONCILE: {prev_u.contract.symbol} {update.order_id}"
            )
            self._reconcile_needed = True

    def _handoff_filled_roll_legs(
        self,
        next_pair: RollPairState,
        newly_filled: tuple[OptionType, ...],
        ts_ns: int,
    ) -> None:
        coord = self._roll_coord
        roll_cfg = self._cfg.premium_roll
        if coord is None or next_pair.status is RollPairStatus.UNWINDING_ORPHAN:
            return
        is_pair_complete = roll_cfg is not None and roll_cfg.pair_handoff_policy == (
            "pair_complete_only"
        )
        if is_pair_complete and next_pair.status is not RollPairStatus.BOTH_FILLED:
            return
        handoff_sides: tuple[OptionType, ...] = (
            tuple(
                s
                for s, w, h in (
                    (OptionType.CE, next_pair.ce_watch, next_pair.ce_handed_off),
                    (OptionType.PE, next_pair.pe_watch, next_pair.pe_handed_off),
                )
                if w.status is RollWatchStatus.FILLED and not h
            )
            if (is_pair_complete or next_pair.status is RollPairStatus.BOTH_FILLED)
            else newly_filled
        )
        for leg_side in handoff_sides:
            if self._reconcile_needed:
                break
            prev_phase = self._state.phase
            w = next_pair.ce_watch if leg_side is OptionType.CE else next_pair.pe_watch
            self._sync_state_leg_before_handoff(leg_side, w)
            self._state, sl_ints = self._engine.hand_off_filled_entry(
                self._state,
                leg_side,
                w.filled_qty,
                w.avg_fill_paise,
                w.active_order_id,
                ts_ns=ts_ns,
            )
            if (
                prev_phase is not StranglePhase.ACTIVE_BOTH
                and self._state.phase is StranglePhase.ACTIVE_BOTH
            ):
                self._state = replace(
                    self._state,
                    entry_ts_ns=ts_ns,
                    entry_epoch_ms=time.time_ns() // 1_000_000,
                )
                self._sync_intraday_on_fill()
            post_leg = self._state.ce_leg if leg_side is OptionType.CE else self._state.pe_leg
            if (
                post_leg is not None
                and post_leg.status is not LegStatus.ENTRY_PENDING
                and self._roll_state is not None
            ):
                self._roll_state = coord.mark_handed_off(self._roll_state, leg_side)
            if sl_ints:
                self._dispatch_resilient(self._state, sl_ints, ts_ns)

    def _handle_roll_pair_update(
        self,
        update: OrderUpdate,
        *,
        allow_plan_roll: bool = True,
    ) -> None:
        coord = self._roll_coord
        pair = self._roll_state
        if coord is None or pair is None:
            return
        next_pair, intents, newly_filled, halt_reason = coord.on_order_update(
            pair,
            update,
            self._last_ist_sec,
            update.ts_ns,
            min_option_premium_paise=self._cfg.min_option_premium_paise,
            entry_end_sec=self._cfg.entry_end_sec,
        )
        if halt_reason:
            self._health.record_alert(f"HALTED: {halt_reason}")
            self._state = replace(self._state, phase=StranglePhase.HALTED, halt_reason=halt_reason)
            self._save_state(self._state)
            return
        if next_pair == pair:
            self._maybe_flag_partial_cancel_reconcile(pair, update)
            return
        self._roll_state = next_pair
        self._sync_roll_leg_side_transitions(pair, next_pair)
        self._handoff_filled_roll_legs(next_pair, newly_filled, update.ts_ns)
        if intents:
            self._dispatch_roll_intents(intents, update.ts_ns)
        elif allow_plan_roll:
            self._maybe_plan_rolling_places(update.ts_ns)
        self._maybe_unwind_roll_orphan(update.ts_ns)
        self._finalize_terminal_roll_pair()
        self._save_roll_pair_state()

    def _close_unfilled_roll_legs(
        self,
        pair: RollPairState,
        *,
        exit_reason: ExitReason | None = ExitReason.ORPHAN_UNWIND,
    ) -> None:
        for side, w in ((OptionType.CE, pair.ce_watch), (OptionType.PE, pair.pe_watch)):
            leg = self._state.ce_leg if side is OptionType.CE else self._state.pe_leg
            if (
                leg is not None
                and leg.status is LegStatus.ENTRY_PENDING
                and w.status in (RollWatchStatus.CANCELLED, RollWatchStatus.EXPIRED)
                and w.filled_qty == 0
            ):
                closed_leg = replace(
                    leg,
                    qty=0,
                    status=LegStatus.CLOSED,
                    exit_reason=exit_reason,
                    pending_cancel_order_id=None,
                    pending_cancel_sent_ns=-1,
                    pending_cancel_reason=None,
                )
                self._state = (
                    replace(self._state, ce_leg=closed_leg)
                    if side is OptionType.CE
                    else replace(self._state, pe_leg=closed_leg)
                )

    def _handoff_confirmed_roll_legs_for_unwind(self, ts_ns: int) -> tuple[OptionType, ...]:
        coord = self._roll_coord
        pair = self._roll_state
        if coord is None or pair is None:
            return ()
        handed_sides: list[OptionType] = []
        for leg_side, w, handed in (
            (OptionType.CE, pair.ce_watch, pair.ce_handed_off),
            (OptionType.PE, pair.pe_watch, pair.pe_handed_off),
        ):
            if w.status is not RollWatchStatus.FILLED or handed:
                continue
            self._sync_state_leg_before_handoff(leg_side, w)
            self._state, _ = self._engine.hand_off_filled_entry(
                self._state,
                leg_side,
                w.filled_qty,
                w.avg_fill_paise,
                w.active_order_id,
                ts_ns=ts_ns,
            )
            post_leg = self._state.ce_leg if leg_side is OptionType.CE else self._state.pe_leg
            if (
                post_leg is not None
                and post_leg.status is not LegStatus.ENTRY_PENDING
                and self._roll_state is not None
            ):
                self._roll_state = coord.mark_handed_off(self._roll_state, leg_side)
                handed_sides.append(leg_side)
        return tuple(handed_sides)

    def _unwind_ambiguous_orphan_filled_legs(self, pair: RollPairState, ts_ns: int) -> None:
        has_ambiguous_sibling = any(
            w.status is RollWatchStatus.CANCEL_PENDING and w.active_order_id is None
            for w in (pair.ce_watch, pair.pe_watch)
        )
        if not has_ambiguous_sibling:
            return
        handed = self._handoff_confirmed_roll_legs_for_unwind(ts_ns)
        if not handed:
            return
        sq_ce = self._state.ce_leg if OptionType.CE in handed else None
        sq_pe = self._state.pe_leg if OptionType.PE in handed else None
        sq_next, sq_ints = self._engine.force_squareoff(
            replace(self._state, ce_leg=sq_ce, pe_leg=sq_pe),
            ExitReason.ORPHAN_UNWIND,
            now_ns=ts_ns,
        )
        merged_ce = sq_next.ce_leg if sq_ce is not None else self._state.ce_leg
        merged_pe = sq_next.pe_leg if sq_pe is not None else self._state.pe_leg
        self._state = replace(
            self._state,
            phase=_compute_phase(self._state.phase, merged_ce, merged_pe),
            last_exit_reason=sq_next.last_exit_reason,
            ce_leg=merged_ce,
            pe_leg=merged_pe,
        )
        self._save_state(self._state)
        self._save_roll_pair_state()
        if sq_ints:
            self._dispatch_resilient(self._state, sq_ints, ts_ns)

    def _maybe_unwind_roll_orphan(self, ts_ns: int) -> None:
        pair = self._roll_state
        if (
            pair is None
            or self._reconcile_needed
            or pair.status is not RollPairStatus.UNWINDING_ORPHAN
        ):
            return
        settled = all(
            w.status in (RollWatchStatus.FILLED, RollWatchStatus.CANCELLED, RollWatchStatus.EXPIRED)
            for w in (pair.ce_watch, pair.pe_watch)
        )
        if not settled:
            self._unwind_ambiguous_orphan_filled_legs(pair, ts_ns)
            return
        self._handoff_confirmed_roll_legs_for_unwind(ts_ns)
        self._close_unfilled_roll_legs(pair)
        self._state, sq_ints = self._engine.force_squareoff(
            self._state, ExitReason.ORPHAN_UNWIND, now_ns=ts_ns
        )
        if sq_ints:
            self._dispatch_resilient(self._state, sq_ints, ts_ns)
        self._roll_state = None
        self._save_roll_pair_state()

    def _finalize_terminal_roll_pair(self) -> None:
        pair = self._roll_state
        if pair is None or pair.status not in (RollPairStatus.BOTH_FILLED, RollPairStatus.ABORTED):
            return
        if pair.status is RollPairStatus.BOTH_FILLED:
            unhanded = (
                pair.ce_watch.status is RollWatchStatus.FILLED and not pair.ce_handed_off
            ) or (pair.pe_watch.status is RollWatchStatus.FILLED and not pair.pe_handed_off)
            if unhanded:
                return
            if pair.abort_reason == "IMBALANCED_FILL_QTY":
                self._health.record_alert(
                    f"IMBALANCED_FILL_QTY: "
                    f"CE={pair.ce_watch.filled_qty} PE={pair.pe_watch.filled_qty}"
                )
        if pair.status is RollPairStatus.ABORTED:
            had_fill = pair.ce_watch.filled_qty > 0 or pair.pe_watch.filled_qty > 0
            clean_non_fill = not had_fill and pair.abort_reason in (
                "ENTRY_WINDOW_EXPIRED",
                "BELOW_MIN_PREMIUM_FLOOR",
            )
            abort_reason: ExitReason | None = None if clean_non_fill else ExitReason.ORPHAN_UNWIND
            self._close_unfilled_roll_legs(pair, exit_reason=abort_reason)
            ce_l, pe_l = self._state.ce_leg, self._state.pe_leg
            if (
                ce_l is not None
                and pe_l is not None
                and ce_l.status is LegStatus.CLOSED
                and pe_l.status is LegStatus.CLOSED
            ):
                next_phase = (
                    StranglePhase.HALTED
                    if self._state.phase is StranglePhase.HALTED
                    else StranglePhase.CLOSED
                )
                self._state = replace(
                    self._state,
                    phase=next_phase,
                    trades_today=(
                        max(0, self._state.trades_today - 1)
                        if clean_non_fill
                        else self._state.trades_today
                    ),
                    last_exit_reason=(
                        abort_reason if abort_reason is not None else self._state.last_exit_reason
                    ),
                )
                self._sync_intraday_after_abort(had_fill)
            elif self._state.phase is StranglePhase.ENTERING:
                self._state = replace(
                    self._state,
                    phase=StranglePhase.EXITING,
                    last_exit_reason=(
                        abort_reason if abort_reason is not None else self._state.last_exit_reason
                    ),
                )
        self._roll_state = None

    def _has_pair_ops_headroom(self) -> bool:
        limiter = getattr(self._broker, "_limiter", None)
        if limiter is None or not callable(getattr(limiter, "free_slots", None)):
            return True
        headroom = min(3, max(0, limiter.max_ops - 2))
        return int(limiter.free_slots(reserve_headroom=headroom)) >= 2

    def _start_roll_pair_entry(
        self,
        ce: OptionContract,
        pe: OptionContract,
        lots: int,
        ce_q: Tick,
        pe_q: Tick,
        ce_limit_paise: int,
        pe_limit_paise: int,
        spot_tick: Tick,
    ) -> None:
        coord = self._roll_coord
        if coord is None or self._roll_state is not None:
            return
        ce_qty = lots * ce.lot_size
        pe_qty = lots * pe.lot_size
        if ce_qty > min(self._cfg.max_order_qty, ce.freeze_qty) or pe_qty > min(
            self._cfg.max_order_qty, pe.freeze_qty
        ):
            self._health.record_alert(f"ROLL_ENTRY_QTY_EXCEEDS_FREEZE: {ce_qty}/{pe_qty}")
            return
        if not self._has_pair_ops_headroom():
            return
        ce_ref = ce_q.ask_paise if ce_q.ask_paise > 0 else ce_q.ltp_paise
        pe_ref = pe_q.ask_paise if pe_q.ask_paise > 0 else pe_q.ltp_paise
        prev_state = self._state
        self._joint_dip = JointDipState()
        self._roll_state = coord.start_pair(
            self._trade_date.isoformat(),
            ce,
            pe,
            ce_qty,
            pe_qty,
            ce_ref,
            pe_ref,
            ce_limit_paise,
            pe_limit_paise,
            now_ist_sec=spot_tick.ist_sec_of_day,
            now_ns=spot_tick.ts_ns,
            entry_spot_paise=spot_tick.ltp_paise,
        )
        self._state = replace(
            self._state,
            phase=StranglePhase.ENTERING,
            ce_leg=LegPosition(contract=ce, qty=ce_qty, status=LegStatus.ENTRY_PENDING),
            pe_leg=LegPosition(contract=pe, qty=pe_qty, status=LegStatus.ENTRY_PENDING),
            spot_at_entry_paise=spot_tick.ltp_paise,
            entry_ts_ns=spot_tick.ts_ns,
            entry_epoch_ms=time.time_ns() // 1_000_000,
            trades_today=self._state.trades_today + 1,
            max_spot_move_bps=0,
            last_exit_reason=None,
        )
        state_saved = self._save_state(self._state)
        if not state_saved or not self._save_roll_pair_state():
            self._state = prev_state
            if state_saved:
                self._save_state(self._state)
            self._roll_state = None
            self._save_roll_pair_state()
            self._health.record_alert("ABORTED_ROLL_ENTRY_INITIAL_SAVE_FAILED")
            return
        ce_int = OrderIntent(
            intent_type=IntentType.PLACE_ENTRY,
            leg_side=OptionType.CE,
            contract=ce,
            transaction_type=Side.BUY,
            variety=OrderVariety.NORMAL,
            order_type=OrderType.LIMIT,
            qty=ce_qty,
            price_paise=ce_limit_paise,
            reason="STRANGLE_ENTRY",
        )
        pe_int = OrderIntent(
            intent_type=IntentType.PLACE_ENTRY,
            leg_side=OptionType.PE,
            contract=pe,
            transaction_type=Side.BUY,
            variety=OrderVariety.NORMAL,
            order_type=OrderType.LIMIT,
            qty=pe_qty,
            price_paise=pe_limit_paise,
            reason="STRANGLE_ENTRY",
        )
        self._dispatch_roll_intents((ce_int, pe_int), spot_tick.ts_ns)

    def _cancel_roll_pair_on_kill(self, now_ns: int, *, reason: str = "KILL_SWITCH") -> None:
        if self._reconcile_needed or self._roll_coord is None or self._roll_state is None:
            return
        self._roll_state, cancel_ints = self._roll_coord.force_cancel_pair(
            self._roll_state, reason=reason, now_ns=now_ns
        )
        if cancel_ints:
            self._dispatch_roll_intents(cancel_ints, now_ns)
        else:
            self._maybe_unwind_roll_orphan(now_ns)
            self._finalize_terminal_roll_pair()
            self._save_roll_pair_state()

    def _squareoff_preserving_roll_entries(self, reason: ExitReason, ts_ns: int) -> None:
        if reason is ExitReason.KILL_SWITCH and self._state.phase is not StranglePhase.HALTED:
            self._state = replace(
                self._state,
                phase=StranglePhase.HALTED,
                halt_reason=ExitReason.KILL_SWITCH,
            )
            self._save_state(self._state)
        self._cancel_dynamic_pair_on_kill(ts_ns, reason=reason.value)
        self._cancel_roll_pair_on_kill(ts_ns, reason=reason.value)
        if self._reconcile_needed or self._has_queued_exit(self._state):
            return
        if reason is ExitReason.KILL_SWITCH and self._roll_state is not None:
            handed = self._handoff_confirmed_roll_legs_for_unwind(ts_ns)
            if handed:
                self._save_roll_pair_state()
        if self._pair_state is None and self._roll_state is None:
            self._state, intents = self._engine.force_squareoff(self._state, reason, now_ns=ts_ns)
        else:
            sq_ce = (
                None
                if (
                    self._state.ce_leg is not None
                    and self._state.ce_leg.status is LegStatus.ENTRY_PENDING
                )
                else self._state.ce_leg
            )
            sq_pe = (
                None
                if (
                    self._state.pe_leg is not None
                    and self._state.pe_leg.status is LegStatus.ENTRY_PENDING
                )
                else self._state.pe_leg
            )
            sq_next, intents = self._engine.force_squareoff(
                replace(self._state, ce_leg=sq_ce, pe_leg=sq_pe),
                reason,
                now_ns=ts_ns,
            )
            merged_ce = sq_next.ce_leg if sq_ce is not None else self._state.ce_leg
            merged_pe = sq_next.pe_leg if sq_pe is not None else self._state.pe_leg
            merged_phase = (
                sq_next.phase
                if reason is ExitReason.KILL_SWITCH
                else _compute_phase(self._state.phase, merged_ce, merged_pe)
            )
            self._state = replace(
                self._state,
                phase=merged_phase,
                halt_reason=sq_next.halt_reason,
                last_exit_reason=sq_next.last_exit_reason,
                ce_leg=merged_ce,
                pe_leg=merged_pe,
            )
        if intents:
            self._dispatch_resilient(self._state, intents, ts_ns)

    def _drive_roll_on_tick(self, tick: Tick) -> None:
        coord = self._roll_coord
        if coord is None or self._roll_state is None or self._reconcile_needed:
            return
        ctx = self._roll_market_ctx(tick.ts_ns, tick.ist_sec_of_day)
        if ctx is None:
            return
        prev_roll = self._roll_state
        nxt, ints = coord.on_option_tick(prev_roll, tick, ctx)
        self._roll_state = nxt
        if ints:
            self._dispatch_roll_intents(ints, tick.ts_ns)
        else:
            self._maybe_plan_rolling_places(tick.ts_ns)
            self._maybe_unwind_roll_orphan(tick.ts_ns)
            self._finalize_terminal_roll_pair()
            if self._roll_state is not prev_roll:
                self._save_roll_pair_state()

    def _is_pair_order_id(self, order_id: str) -> bool:
        if self._pair_coord is None or self._pair_state is None:
            return False
        return self._pair_coord.owns_order_id(self._pair_state, order_id)

    def _pair_loop_stopped(self) -> bool:
        return (
            self._pair_state is None
            or self._reconcile_needed
            or self._risk.is_kill_switch_active(force=True)
            or self._state.phase
            in (StranglePhase.HALTED, StranglePhase.EXITING, StranglePhase.CLOSED)
            or self._pair_state.status
            in (PairStatus.ABORTED, PairStatus.UNWINDING_ORPHAN, PairStatus.BOTH_FILLED)
        )

    def _dispatch_single_pair_intent(
        self,
        raw: OrderIntent,
        ts_ns: int,
        prev_pair: DynamicPairState,
    ) -> None:
        coord = self._pair_coord
        if coord is None:
            return
        prev_state = self._state
        cur_state, tagged = self._tag_intent_and_state(self._state, raw)
        self._state = cur_state
        if raw.intent_type is IntentType.PLACE_ENTRY and self._pair_state is not None:
            self._pair_state = coord.prepare_place(self._pair_state, raw.leg_side, tagged.order_tag)
            state_saved = self._save_state(self._state)
            if not state_saved or not self._save_pair_state():
                self._state = prev_state
                if state_saved:
                    self._save_state(self._state)
                self._health.record_alert("ABORTED_DYNAMIC_ENTRY_STATE_SAVE_FAILED")
                self._pair_state = coord.rollback_place(
                    self._pair_state, raw.leg_side, failed_ts_ns=ts_ns
                )
                self._save_pair_state()
                return
        try:
            self._telemetry.record_write(ts_ns)
            updates = self._broker.submit_intent(tagged, ts_ns)
        except Exception as exc:  # noqa: BLE001 — isolate dynamic pair write failures
            self._health.broker_errors += 1
            self._handle_pair_write_error(tagged, exc, ts_ns, prev_pair)
            return
        oid = self._broker.last_order_id
        if raw.intent_type is IntentType.PLACE_ENTRY and self._pair_state is not None:
            if not oid:
                self._health.ambiguous_orders += 1
                self._reconcile_needed = True
                self._pair_state = coord.mark_place_ambiguous(self._pair_state, raw.leg_side, ts_ns)
                self._health.record_alert(f"MISSING_PAIR_ORDER_ID: {raw.contract.symbol}")
                return
            self._pair_state = coord.attach_order_id(self._pair_state, raw.leg_side, oid)
            self._state = self._engine.attach_order_id(
                self._state, raw.leg_side, oid, OrderSlot.ENTRY, sent_ts_ns=ts_ns
            )
        for upd in updates:
            self._apply_order_update(upd)

    def _dispatch_pair_intents(
        self,
        intents: tuple[OrderIntent, ...],
        ts_ns: int,
        *,
        prev_pair: DynamicPairState,
    ) -> None:
        if self._pair_coord is None or not intents:
            return
        ordered = sorted(intents, key=lambda it: intent_priority(it, is_entry_roll_cancel=False))
        for raw in ordered:
            if raw.intent_type in (IntentType.PLACE_ENTRY, IntentType.MODIFY_ENTRY) and (
                self._pair_loop_stopped()
            ):
                continue
            self._dispatch_single_pair_intent(raw, ts_ns, prev_pair)
        self._save_pair_state()

    def _handle_pair_place_error(
        self,
        intent: OrderIntent,
        exc: Exception,
        ts_ns: int,
        prev_pair: DynamicPairState,
    ) -> None:
        coord = self._pair_coord
        if coord is None or self._pair_state is None:
            return
        if isinstance(exc, (BrokerRejectedError, BrokerStaticIpError)):
            reason = (
                "STATIC_IP_BLOCKED"
                if isinstance(exc, BrokerStaticIpError)
                else "PLACE_ENTRY_REJECTED"
            )
            self._health.record_alert(f"{reason}: {intent.contract.symbol} {exc}")
            self._pair_state, cancel_ints = coord.abort_pair_side(
                self._pair_state, intent.leg_side, reason, failed_ts_ns=ts_ns
            )
            if cancel_ints:
                self._dispatch_pair_intents(cancel_ints, ts_ns, prev_pair=prev_pair)
            self._maybe_unwind_pair_orphan(ts_ns)
            self._finalize_terminal_pair()
            return
        self._pair_state = coord.rollback_place(
            self._pair_state, intent.leg_side, failed_ts_ns=ts_ns
        )

    def _handle_pair_write_error(
        self,
        intent: OrderIntent,
        exc: Exception,
        ts_ns: int,
        prev_pair: DynamicPairState,
    ) -> None:
        coord = self._pair_coord
        if coord is None or self._pair_state is None:
            return
        if isinstance(exc, BrokerAmbiguousOrderError):
            self._health.ambiguous_orders += 1
            self._reconcile_needed = True
            if intent.intent_type is IntentType.PLACE_ENTRY:
                self._pair_state = coord.mark_place_ambiguous(
                    self._pair_state, intent.leg_side, ts_ns
                )
            self._health.record_alert(f"AMBIGUOUS_PAIR_ORDER: {intent.intent_type} {exc}")
            return
        if intent.intent_type is IntentType.PLACE_ENTRY:
            self._handle_pair_place_error(intent, exc, ts_ns, prev_pair)
            return
        if intent.intent_type is IntentType.MODIFY_ENTRY:
            prev_w = prev_pair.ce_watch if intent.leg_side is OptionType.CE else prev_pair.pe_watch
            cur_w = (
                self._pair_state.ce_watch
                if intent.leg_side is OptionType.CE
                else self._pair_state.pe_watch
            )
            self._pair_state = coord.rollback_modify(
                self._pair_state,
                intent.leg_side,
                prev_w,
                cur_w.lowest_ltp_paise,
                failed_ts_ns=ts_ns,
            )
            if isinstance(exc, BrokerRejectedError):
                self._reconcile_needed = True
            return
        if intent.intent_type is IntentType.CANCEL_ORDER:
            leg = self._state.ce_leg if intent.leg_side is OptionType.CE else self._state.pe_leg
            if leg is not None and intent.order_id is not None:
                upd_leg = replace(
                    leg,
                    pending_cancel_order_id=intent.order_id,
                    pending_cancel_sent_ns=ts_ns,
                )
                self._state = (
                    replace(self._state, ce_leg=upd_leg)
                    if intent.leg_side is OptionType.CE
                    else replace(self._state, pe_leg=upd_leg)
                )
            if isinstance(exc, (BrokerTransientError, BrokerRateLimitError, BrokerAuthError)):
                self._enqueue_if_retryable(intent, ts_ns)
            self._reconcile_needed = True

    def _maybe_flag_pair_partial_cancel_reconcile(
        self, pair: DynamicPairState, update: OrderUpdate
    ) -> None:
        if update.status not in (OrderStatus.CANCELLED, OrderStatus.REJECTED):
            return
        if update.filled_qty != 0:
            return
        prev_w = (
            pair.ce_watch
            if pair.ce_watch.order_id == update.order_id
            else (pair.pe_watch if pair.pe_watch.order_id == update.order_id else None)
        )
        if prev_w is not None and prev_w.filled_qty > 0:
            self._health.record_alert(
                f"PARTIAL_CANCEL_ZERO_FILL_RECONCILE: {prev_w.contract.symbol} {update.order_id}"
            )
            self._reconcile_needed = True

    def _handle_pair_update(self, update: OrderUpdate) -> None:
        coord = self._pair_coord
        pair = self._pair_state
        if coord is None or pair is None:
            return
        if update.filled_qty > 0 and self._is_retired_oid(
            (pair.ce_watch, pair.pe_watch), update.order_id
        ):
            self._health.record_alert("HALTED: STALE_RETIRED_ORDER_FILL")
            self._state = replace(
                self._state,
                phase=StranglePhase.HALTED,
                halt_reason="STALE_RETIRED_ORDER_FILL",
            )
            self._save_state(self._state)
            return
        next_pair, intents, newly_filled = coord.on_order_update(
            pair, update, self._last_ist_sec, update.ts_ns
        )
        if next_pair == pair:
            self._maybe_flag_pair_partial_cancel_reconcile(pair, update)
            return
        self._pair_state = next_pair
        skip_sl = next_pair.status is PairStatus.UNWINDING_ORPHAN
        for leg_side in newly_filled:
            prev_phase = self._state.phase
            w = next_pair.ce_watch if leg_side is OptionType.CE else next_pair.pe_watch
            self._state, sl_ints = self._engine.hand_off_filled_entry(
                self._state,
                leg_side,
                w.filled_qty,
                w.avg_fill_paise,
                w.order_id,
                ts_ns=update.ts_ns,
            )
            if (
                prev_phase is not StranglePhase.ACTIVE_BOTH
                and self._state.phase is StranglePhase.ACTIVE_BOTH
            ):
                self._state = replace(
                    self._state,
                    entry_ts_ns=update.ts_ns,
                    entry_epoch_ms=time.time_ns() // 1_000_000,
                )
                self._sync_intraday_on_fill()
            post_leg = self._state.ce_leg if leg_side is OptionType.CE else self._state.pe_leg
            if post_leg is not None and post_leg.status is not LegStatus.ENTRY_PENDING:
                self._pair_state = coord.mark_handed_off(self._pair_state, leg_side)
            if sl_ints and not skip_sl:
                self._dispatch_resilient(self._state, sl_ints, update.ts_ns)
        if intents:
            self._dispatch_pair_intents(intents, update.ts_ns, prev_pair=pair)
        self._maybe_unwind_pair_orphan(update.ts_ns)
        self._finalize_terminal_pair()
        self._save_pair_state()

    def _finalize_terminal_pair(self) -> None:
        pair = self._pair_state
        if pair is None or pair.status not in (PairStatus.BOTH_FILLED, PairStatus.ABORTED):
            return
        if pair.status is PairStatus.BOTH_FILLED and pair.abort_reason == "IMBALANCED_FILL_QTY":
            self._health.record_alert(
                f"IMBALANCED_FILL_QTY: CE={pair.ce_watch.filled_qty} PE={pair.pe_watch.filled_qty}"
            )
        if pair.status is PairStatus.ABORTED:
            had_fill = pair.ce_watch.filled_qty > 0 or pair.pe_watch.filled_qty > 0
            clean_non_fill = not had_fill and pair.abort_reason in (
                "ENTRY_WINDOW_EXPIRED",
                "BELOW_MIN_PREMIUM_FLOOR",
            )
            abort_reason: ExitReason | None = None if clean_non_fill else ExitReason.ORPHAN_UNWIND
            self._close_unfilled_pair_legs(pair, exit_reason=abort_reason)
            ce_l, pe_l = self._state.ce_leg, self._state.pe_leg
            if (
                ce_l is not None
                and pe_l is not None
                and ce_l.status is LegStatus.CLOSED
                and pe_l.status is LegStatus.CLOSED
            ):
                next_phase = (
                    StranglePhase.HALTED
                    if self._state.phase is StranglePhase.HALTED
                    else StranglePhase.CLOSED
                )
                self._state = replace(
                    self._state,
                    phase=next_phase,
                    trades_today=(
                        max(0, self._state.trades_today - 1)
                        if clean_non_fill
                        else self._state.trades_today
                    ),
                    last_exit_reason=(
                        abort_reason if abort_reason is not None else self._state.last_exit_reason
                    ),
                )
                self._sync_intraday_after_abort(had_fill)
            elif self._state.phase is StranglePhase.ENTERING:
                self._state = replace(
                    self._state,
                    phase=StranglePhase.EXITING,
                    last_exit_reason=(
                        abort_reason if abort_reason is not None else self._state.last_exit_reason
                    ),
                )
        self._pair_state = None

    def _close_unfilled_pair_legs(
        self,
        pair: DynamicPairState,
        *,
        exit_reason: ExitReason | None = ExitReason.ORPHAN_UNWIND,
    ) -> None:
        for side, w in ((OptionType.CE, pair.ce_watch), (OptionType.PE, pair.pe_watch)):
            leg = self._state.ce_leg if side is OptionType.CE else self._state.pe_leg
            if (
                leg is not None
                and leg.status is LegStatus.ENTRY_PENDING
                and w.status in (WatchStatus.CANCELLED, WatchStatus.EXPIRED)
                and w.filled_qty == 0
            ):
                closed_leg = replace(
                    leg,
                    qty=0,
                    status=LegStatus.CLOSED,
                    exit_reason=exit_reason,
                    pending_cancel_order_id=None,
                    pending_cancel_sent_ns=-1,
                    pending_cancel_reason=None,
                )
                self._state = (
                    replace(self._state, ce_leg=closed_leg)
                    if side is OptionType.CE
                    else replace(self._state, pe_leg=closed_leg)
                )

    def _maybe_unwind_pair_orphan(self, ts_ns: int) -> None:
        pair = self._pair_state
        if pair is None or self._reconcile_needed or pair.status is not PairStatus.UNWINDING_ORPHAN:
            return
        unfilled_settled = all(
            w.status in (WatchStatus.FILLED, WatchStatus.CANCELLED, WatchStatus.EXPIRED)
            for w in (pair.ce_watch, pair.pe_watch)
        )
        if not unfilled_settled:
            return
        # Close any confirmed-unfilled watch leg in StrangleState so phase reaches CLOSED.
        self._close_unfilled_pair_legs(pair)
        self._state, sq_ints = self._engine.force_squareoff(
            self._state, ExitReason.ORPHAN_UNWIND, now_ns=ts_ns
        )
        if sq_ints:
            self._dispatch_resilient(self._state, sq_ints, ts_ns)
        self._pair_state = None
        self._save_pair_state()

    def _start_dynamic_pair_entry(
        self,
        ce: OptionContract,
        pe: OptionContract,
        lots: int,
        ce_q: Tick,
        pe_q: Tick,
        spot_tick: Tick,
    ) -> None:
        coord = self._pair_coord
        if coord is None or self._pair_state is not None:
            return
        ce_qty = lots * ce.lot_size
        pe_qty = lots * pe.lot_size
        if ce_qty > min(self._cfg.max_order_qty, ce.freeze_qty) or pe_qty > min(
            self._cfg.max_order_qty, pe.freeze_qty
        ):
            self._health.record_alert(f"DYNAMIC_ENTRY_QTY_EXCEEDS_FREEZE: {ce_qty}/{pe_qty}")
            return
        if not self._has_pair_ops_headroom():
            return
        prev_state = self._state
        pair = coord.start_pair(
            ce,
            pe,
            ce_qty,
            pe_qty,
            ce_ltp_paise=ce_q.ltp_paise,
            pe_ltp_paise=pe_q.ltp_paise,
            trade_date=self._trade_date.isoformat(),
        )
        self._pair_state = pair
        self._state = replace(
            self._state,
            phase=StranglePhase.ENTERING,
            ce_leg=LegPosition(contract=ce, qty=ce_qty, status=LegStatus.ENTRY_PENDING),
            pe_leg=LegPosition(contract=pe, qty=pe_qty, status=LegStatus.ENTRY_PENDING),
            spot_at_entry_paise=spot_tick.ltp_paise,
            entry_ts_ns=spot_tick.ts_ns,
            entry_epoch_ms=time.time_ns() // 1_000_000,
            trades_today=self._state.trades_today + 1,
            max_spot_move_bps=0,
            last_exit_reason=None,
        )
        state_saved = self._save_state(self._state)
        if not state_saved or not self._save_pair_state():
            self._state = prev_state
            if state_saved:
                self._save_state(self._state)
            self._pair_state = None
            self._save_pair_state()
            self._health.record_alert("ABORTED_DYNAMIC_ENTRY_INITIAL_SAVE_FAILED")
            return
        for q in (ce_q, pe_q):
            if self._pair_state is not None and not self._pair_loop_stopped():
                prev_p = self._pair_state
                self._pair_state, pair_ints = coord.on_option_tick(prev_p, q)
                if pair_ints:
                    self._dispatch_pair_intents(pair_ints, q.ts_ns, prev_pair=prev_p)

    def _init_move_gate(self) -> None:
        if self._move_gate_cfg is None:
            return
        try:
            history_bars = load_5m_bars_csv(self._move_gate_cfg.history_csv)
            self._gate_history_loaded = True
            self._prepared_gate = prepare_live_move_gate(
                history_bars,
                self._trade_date,
                threshold_bps=self._move_gate_cfg.threshold_bps,
                cutoff=self._move_gate_cfg.cutoff,
                skip_weekdays=self._move_gate_cfg.skip_weekdays,
                max_history_age_days=6,
                max_missing_trading_days=0,
                expiry_exit_hhmm=_parse_hhmm(self._cfg.expiry_day_squareoff_ist),
                regular_exit_hhmm=_parse_hhmm(self._cfg.squareoff_ist),
            )
            self._gate_load_reason = None
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self._gate_load_reason = (
                "HISTORY_STALE"
                if str(exc).startswith("Move-gate history CSV stale:")
                else "NO_HISTORY_DATA"
            )
            self._health.record_alert(f"MOVE_GATE_LOAD_FAILED: {exc}")
            logger.warning("Move-gate CSV failed to load: %s", exc)

    @property
    def state(self) -> StrangleState:
        return self._state

    @property
    def health(self) -> SessionHealthStats:
        return self._health

    @property
    def gate_decision(self) -> LiveGateDecision | None:
        return self._gate_decision

    @property
    def tick_queue(self) -> queue.SimpleQueue[Tick]:
        return self._queue

    def push_tick(self, tick: Tick) -> None:
        self._queue.put(tick)

    def _has_open_exposure(self, state: StrangleState) -> bool:
        return any(
            leg is not None and leg.status is not LegStatus.CLOSED
            for leg in (state.ce_leg, state.pe_leg)
        )

    def _supports_full_reconcile(self) -> bool:
        return hasattr(self._broker, "fetch_trade_book") and hasattr(
            self._broker, "fetch_positions"
        )

    def _seed_tag_seq_from_state(self, state: StrangleState) -> None:
        for side, leg in ((OptionType.CE, state.ce_leg), (OptionType.PE, state.pe_leg)):
            if leg is None:
                continue
            for slot, tag in (
                (OrderSlot.ENTRY, leg.entry_tag),
                (OrderSlot.SL, leg.sl_tag),
                (OrderSlot.EXIT, leg.exit_tag),
            ):
                if not tag:
                    continue
                digits = ""
                for ch in reversed(tag):
                    if ch.isdigit():
                        digits = ch + digits
                    else:
                        break
                if digits:
                    key = (side, slot)
                    self._tag_seq[key] = max(self._tag_seq.get(key, 0), int(digits))

    def _restore_empty_or_stale(self) -> StrangleState:
        is_exp = self._is_trade_date_expiry()
        base_state = self._engine.initial_state(self._trade_date.isoformat(), is_expiry_day=is_exp)
        if not self._supports_full_reconcile():
            return base_state
        if bool(getattr(self._broker, "is_connected", True)):
            return self._reconcile_state_snapshot(
                base_state, allow_repairs=False, reset_monotonic_timers=True
            )
        self._reconcile_needed = True
        return base_state

    def _restore_and_reconcile(self) -> StrangleState:
        loaded = self._store.load() if self._store is not None else None
        is_same_day = loaded is not None and loaded.trade_date == self._trade_date.isoformat()
        carry_open = (
            loaded is not None
            and not is_same_day
            and self._product_type == "CARRYFORWARD"
            and self._has_open_exposure(loaded)
        )
        if loaded is None or (not is_same_day and not carry_open):
            base = self._restore_empty_or_stale()
            if (
                loaded is None
                and self._roll_state is not None
                and self._roll_state.trade_date == self._trade_date.isoformat()
                and self._roll_state.status
                not in (RollPairStatus.BOTH_FILLED, RollPairStatus.ABORTED)
            ):
                self._health.record_alert("HALTED: ROLL_PAIR_MISSING_MAIN_STATE")
                return replace(
                    base,
                    phase=StranglePhase.HALTED,
                    halt_reason="ROLL_PAIR_MISSING_MAIN_STATE",
                )
            return base

        self._seed_tag_seq_from_state(loaded)
        if carry_open:
            loaded = self._rollover_carryforward_state(loaded)
        if not bool(getattr(self._broker, "is_connected", True)):
            self._reconcile_needed = True
            return loaded
        kill_active = self._risk.is_kill_switch_active(force=True)
        corrupt_any = self._roll_corrupt_halt or self._pair_corrupt_halt
        reconciled = self._reconcile_state_snapshot(
            loaded,
            allow_repairs=not (kill_active or corrupt_any),
            reset_monotonic_timers=True,
        )
        if kill_active:
            self._state = reconciled
            self._squareoff_preserving_roll_entries(ExitReason.KILL_SWITCH, time.monotonic_ns())
            reconciled = self._state
        elif corrupt_any and any(
            leg is not None and leg.status is LegStatus.ENTRY_PENDING
            for leg in (loaded.ce_leg, loaded.pe_leg)
        ):
            reconciled = replace(
                reconciled,
                phase=StranglePhase.HALTED,
                halt_reason=(
                    "ROLL_PAIR_RESTORE_FAILED" if self._roll_corrupt_halt else "PAIR_RESTORE_FAILED"
                ),
            )
        if reconciled is not loaded:
            self._save_state(reconciled)
        if self._ledger is not None:
            try:
                self._ledger.record_strangle_state(reconciled, self._costs, mode=self._ledger_mode)
            except OSError as exc:
                self._health.record_alert(f"LEDGER_WRITE_FAILED: {exc}")
                logger.error("Failed recording startup strangle state to ledger: %s", exc)
        return reconciled

    def _reconcile_state_snapshot(
        self,
        target: StrangleState,
        *,
        allow_repairs: bool,
        reset_monotonic_timers: bool = False,
    ) -> StrangleState:
        self._health.reconciles += 1
        orders: Sequence[Mapping[str, object]] = ()
        skip_sides = self._skip_cancel_orphan_sides(target)
        try:
            orders = self._broker.fetch_order_book()
            if self._supports_full_reconcile():
                trades: list[dict[str, object]] = cast(Any, self._broker).fetch_trade_book()
                positions: list[dict[str, object]] = cast(Any, self._broker).fetch_positions()
                reconciled, repair_intents = reconcile_full_broker_snapshot(
                    target,
                    orders,
                    trades,
                    positions,
                    strategy_config=self._cfg,
                    cost_config=self._costs,
                    product_type=self._product_type,
                    reset_monotonic_timers=reset_monotonic_timers,
                    skip_cancel_orphan_sides=skip_sides,
                )
            else:
                reconciled, repair_intents = reconcile_with_broker_snapshot(
                    target,
                    orders,
                    self._cfg,
                    self._costs,
                    reset_monotonic_timers=reset_monotonic_timers,
                    skip_cancel_orphan_sides=skip_sides,
                )
        except BrokerAuthError:
            self._try_refresh_auth()
            self._reconcile_needed = True
            self._health.broker_errors += 1
            return target
        except Exception as exc:  # noqa: BLE001 — outage must never kill session runner
            self._health.broker_errors += 1
            self._reconcile_needed = True
            logger.warning("Reconcile deferred due to broker error: %s", exc)
            return target

        self._reconcile_needed = False
        now_rearm_ns = time.monotonic_ns()
        for leg_side in (OptionType.CE, OptionType.PE):
            leg = reconciled.ce_leg if leg_side is OptionType.CE else reconciled.pe_leg
            if (
                leg is not None
                and leg.status is LegStatus.EXIT_PENDING
                and leg.exit_order_is_limit
                and leg.exit_order_id is not None
                and leg.exit_order_sent_ns < 0
            ):
                rearmed = replace(leg, exit_order_sent_ns=now_rearm_ns)
                reconciled = (
                    replace(reconciled, ce_leg=rearmed)
                    if leg_side is OptionType.CE
                    else replace(reconciled, pe_leg=rearmed)
                )
        if reconciled.phase is StranglePhase.HALTED and reconciled.halt_reason:
            self._health.record_alert(f"HALTED: {reconciled.halt_reason}")
        if allow_repairs and repair_intents:
            self._state = reconciled
            self._dispatch_resilient(self._state, repair_intents, time.monotonic_ns())
            self._sync_roll_pair_with_state(orders, allow_repairs=allow_repairs)
            self._sync_pair_order_ids_from_state(allow_repairs=allow_repairs)
            return self._state
        if not allow_repairs and repair_intents:
            flat_cancels = tuple(
                intent
                for intent in repair_intents
                if intent.intent_type is IntentType.CANCEL_ORDER
                and (
                    (
                        intent.leg_side is OptionType.CE
                        and reconciled.ce_leg is not None
                        and reconciled.ce_leg.status is LegStatus.CLOSED
                    )
                    or (
                        intent.leg_side is OptionType.PE
                        and reconciled.pe_leg is not None
                        and reconciled.pe_leg.status is LegStatus.CLOSED
                    )
                )
            )
            if flat_cancels:
                self._state = reconciled
                self._dispatch_resilient(self._state, flat_cancels, time.monotonic_ns())
                self._sync_roll_pair_with_state(orders, allow_repairs=allow_repairs)
                self._sync_pair_order_ids_from_state(allow_repairs=allow_repairs)
                return self._state
        self._state = reconciled
        self._sync_roll_pair_with_state(orders, allow_repairs=allow_repairs)
        self._sync_pair_order_ids_from_state(allow_repairs=allow_repairs)
        return self._state

    def _rollover_carryforward_state(self, loaded: StrangleState) -> StrangleState:
        today_iso = self._trade_date.isoformat()
        active_legs = [
            leg
            for leg in (loaded.ce_leg, loaded.pe_leg)
            if leg is not None and leg.status is not LegStatus.CLOSED
        ]
        is_exp = any(leg.contract.expiry == today_iso for leg in active_legs)

        def _roll_leg(leg: LegPosition | None) -> LegPosition | None:
            if leg is None or leg.status is LegStatus.CLOSED:
                # Drop already-closed sibling legs so Day 2 rollover never double-books them.
                return None
            # Angel One DAY SL/exit orders expire at EOD; clear so day-2 reconcile re-protects.
            return replace(
                leg,
                sl_order_id=None,
                exit_order_id=None,
                pending_cancel_order_id=None,
                pending_cancel_sent_ns=-1,
                sl_filled_qty=0,
                sl_filled_value_paise=0,
                exit_filled_qty=0,
                exit_filled_value_paise=0,
                sl_tag="",
                exit_tag="",
                sl_triggered=False,
                sl_breached_ts_ns=-1,
                exit_order_is_limit=False,
                exit_order_sent_ns=-1,
            )

        return replace(
            loaded,
            trade_date=today_iso,
            is_expiry_day=is_exp,
            trades_today=0,
            realized_pnl_paise=0,
            charges_paise=0,
            last_closed_ist_sec=-1,
            last_exit_reason=None,
            ce_leg=_roll_leg(loaded.ce_leg),
            pe_leg=_roll_leg(loaded.pe_leg),
        )

    def run_reconcile(self, now_ns: int | None = None) -> StrangleState:
        """Public hook for periodic, post-reconnect, or EOD triple-source reconciliation."""
        ts = time.monotonic_ns() if now_ns is None else now_ns
        self._last_reconcile_ns = ts
        prev = self._state
        kill_active = self._risk.is_kill_switch_active(force=True)
        self._state = self._reconcile_state_snapshot(self._state, allow_repairs=not kill_active)
        self._sync_pair_order_ids_from_state(allow_repairs=not kill_active)
        if kill_active and self._state.phase is not StranglePhase.HALTED:
            self._state, sq_intents = self._engine.force_squareoff(
                self._state, ExitReason.KILL_SWITCH, now_ns=ts
            )
            if sq_intents and not self._reconcile_needed:
                self._dispatch_resilient(self._state, sq_intents, ts)
        self._stamp_closed_ist_sec(prev.phase)
        self._persist_structural_change(prev)
        return self._state

    def _is_trade_date_expiry(self) -> bool:
        try:
            expiry = self._master.select_expiry(
                self._trade_date, self._cfg.min_dte, self._cfg.max_dte
            )
            return expiry == self._trade_date
        except LookupError:
            return is_sensex_weekly_expiry_day(self._trade_date)

    def _save_state(self, state: StrangleState) -> bool:
        if self._store is None:
            return True
        try:
            self._store.save(state)
            return True
        except OSError as exc:
            self._health.record_alert(f"STATE_SAVE_FAILED: {exc}")
            logger.error("Failed persisting state JSON: %s", exc)
            return False

    def _try_refresh_auth(self) -> None:
        refresh = getattr(self._broker, "refresh_session", None)
        if not callable(refresh):
            return
        try:
            if self._has_open_exposure(self._state):
                try:
                    ok = bool(refresh(allow_echo_blip=True))
                except TypeError:
                    ok = bool(refresh())
            else:
                ok = bool(refresh())
            if ok:
                self._health.auth_refreshes += 1
                logger.warning("SmartAPI session refreshed after auth error")
        except Exception as exc:  # noqa: BLE001 — keep runner alive for next retry
            self._health.broker_errors += 1
            logger.error("Session refresh failed: %s", exc)

    def _tag_intent_and_state(
        self,
        state: StrangleState,
        intent: OrderIntent,
    ) -> tuple[StrangleState, OrderIntent]:
        if intent.intent_type not in (
            IntentType.PLACE_ENTRY,
            IntentType.PLACE_SL,
            IntentType.EXIT_MARKET,
            IntentType.EMERGENCY_UNWIND,
        ):
            return state, intent
        slot = (
            OrderSlot.ENTRY
            if intent.intent_type is IntentType.PLACE_ENTRY
            else (OrderSlot.SL if intent.intent_type is IntentType.PLACE_SL else OrderSlot.EXIT)
        )
        key = (intent.leg_side, slot)
        attempt = self._tag_seq.get(key, 0) + 1
        self._tag_seq[key] = attempt
        tag = intent.order_tag or build_order_tag(
            self._trade_date.isoformat(),
            intent.leg_side,
            slot,
            attempt,
            boot_nonce=self._boot_nonce,
        )
        tagged_intent = replace(intent, order_tag=tag)
        leg = state.ce_leg if intent.leg_side is OptionType.CE else state.pe_leg
        if leg is not None:
            if slot is OrderSlot.ENTRY:
                updated_leg = replace(leg, entry_tag=tag)
            elif slot is OrderSlot.SL:
                updated_leg = replace(leg, sl_tag=tag)
            else:
                updated_leg = replace(leg, exit_tag=tag)
            state = (
                replace(state, ce_leg=updated_leg)
                if intent.leg_side is OptionType.CE
                else replace(state, pe_leg=updated_leg)
            )
        return state, tagged_intent

    def _dispatch_resilient(
        self,
        state: StrangleState,
        intents: tuple[OrderIntent, ...],
        ts_ns: int,
        *,
        prev_legs: dict[OptionType, LegPosition] | None = None,
    ) -> None:
        if not intents:
            self._state = state
            return
        cur = state
        tagged: list[OrderIntent] = []
        for raw in intents:
            cur, t_int = self._tag_intent_and_state(cur, raw)
            tagged.append(t_int)
        # Persist assigned order tags BEFORE any broker write for crash correlation.
        if cur is not state and not self._save_state(cur):
            has_entry = any(i.intent_type is IntentType.PLACE_ENTRY for i in tagged)
            if has_entry:
                self._health.record_alert("ABORTED_ENTRY_STATE_SAVE_FAILED")
                logger.error("Aborting PLACE_ENTRY because pre-write tag persistence failed")
                if prev_legs is not None:
                    self._state = replace(
                        state,
                        phase=StranglePhase.IDLE
                        if state.trades_today <= 1
                        else StranglePhase.CLOSED,
                        ce_leg=prev_legs.get(OptionType.CE),
                        pe_leg=prev_legs.get(OptionType.PE),
                        trades_today=max(0, state.trades_today - 1),
                    )
                return

        prev_phase = cur.phase
        self._telemetry.record_write(ts_ns)
        next_state, failures = dispatch_intents_safe(
            self._engine,
            self._broker,
            cur,
            tuple(tagged),
            ts_ns=ts_ns,
            on_state_step=self._save_state,
            tag_intent=self._tag_intent_and_state,
        )
        self._state = next_state
        self._stamp_closed_ist_sec(prev_phase)
        for failed_intent, exc in failures:
            self._handle_dispatch_failure(failed_intent, exc, ts_ns, prev_legs)

    def _enqueue_if_retryable(
        self,
        intent: OrderIntent,
        ts_ns: int,
        *,
        attempt: int = 1,
        is_entry_roll_cancel: bool = False,
    ) -> bool:
        enqueued = self._pending.enqueue(
            intent,
            ts_ns,
            attempt=attempt,
            is_entry_roll_cancel=is_entry_roll_cancel,
        )
        if enqueued:
            self._health.pending_retries_enqueued += 1
        return enqueued

    def _force_sl_rejected_exit(self, ts_ns: int) -> None:
        if self._roll_state is not None or self._pair_state is not None:
            self._squareoff_preserving_roll_entries(ExitReason.SL_REJECTED_EXIT, ts_ns)
            return
        self._state, ex_int = self._engine.force_squareoff(
            self._state, ExitReason.SL_REJECTED_EXIT, now_ns=ts_ns
        )
        if ex_int:
            self._dispatch_resilient(self._state, ex_int, ts_ns)

    def _handle_rejected_order(self, intent: OrderIntent, ts_ns: int) -> None:
        if intent.intent_type is IntentType.PLACE_SL:
            self._force_sl_rejected_exit(ts_ns)
            return
        if intent.intent_type is IntentType.PLACE_ENTRY:
            self._state, sib_int = self._engine.mark_entry_rejected(self._state, intent.leg_side)
            if sib_int:
                self._dispatch_resilient(self._state, sib_int, ts_ns)
            return
        if intent.intent_type is IntentType.CANCEL_ORDER:
            self._reconcile_needed = True
            return
        if intent.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
            leg = self._state.ce_leg if intent.leg_side is OptionType.CE else self._state.pe_leg
            if leg is None or leg.status is LegStatus.CLOSED:
                return
            if leg.exit_retries >= self._cfg.max_exit_retries:
                self._health.record_alert("EXIT_ORDER_RETRIES_EXHAUSTED")
                self._state = replace(
                    self._state,
                    phase=StranglePhase.HALTED,
                    halt_reason="EXIT_ORDER_RETRIES_EXHAUSTED",
                )
                return
            bumped = replace(leg, exit_retries=leg.exit_retries + 1)
            self._state = (
                replace(self._state, ce_leg=bumped)
                if intent.leg_side is OptionType.CE
                else replace(self._state, pe_leg=bumped)
            )
            # Clear rejected tag so the retried exit mints a fresh sequence ordertag.
            self._enqueue_if_retryable(replace(intent, order_tag=""), ts_ns)

    def _handle_dispatch_failure(
        self,
        intent: OrderIntent,
        exc: Exception,
        ts_ns: int,
        prev_legs: dict[OptionType, LegPosition] | None,
    ) -> None:
        self._health.broker_errors += 1
        if isinstance(exc, BrokerAmbiguousOrderError):
            self._health.ambiguous_orders += 1
            self._reconcile_needed = True
            self._health.record_alert(f"AMBIGUOUS_ORDER: {intent.intent_type} {exc}")
            logger.error("Ambiguous write %s; deferring to reconcile: %s", intent.intent_type, exc)
            return
        if isinstance(exc, BrokerAuthError):
            self._try_refresh_auth()
            if (
                intent.intent_type is IntentType.MODIFY_SL
                and prev_legs
                and intent.leg_side in prev_legs
            ):
                self._state = self._engine.rollback_modify_sl(
                    self._state, intent.leg_side, prev_legs[intent.leg_side]
                )
            self._enqueue_if_retryable(intent, ts_ns)
            return
        if isinstance(exc, BrokerStaticIpError):
            self._health.record_alert(f"STATIC_IP_BLOCKED: {exc}")
            logger.error("Static IP blocked %s: %s", intent.intent_type, exc)
            return
        if (
            intent.intent_type is IntentType.MODIFY_SL
            and prev_legs
            and intent.leg_side in prev_legs
        ):
            logger.warning("MODIFY_SL failed (%s); rolling back target leg SL only", exc)
            self._state = self._engine.rollback_modify_sl(
                self._state, intent.leg_side, prev_legs[intent.leg_side]
            )
            if isinstance(exc, BrokerRejectedError):
                # Triggered SL orders reject MODIFY_SL -> reconcile immediately to detect OPEN.
                self._reconcile_needed = True
            return
        if isinstance(exc, (BrokerTransientError, BrokerRateLimitError)):
            self._enqueue_if_retryable(intent, ts_ns)
            logger.warning("Queued retryable intent %s: %s", intent.intent_type, exc)
            return
        if isinstance(exc, BrokerRejectedError):
            self._health.record_alert(f"ORDER_REJECTED: {intent.intent_type} {exc}")
            logger.error("Broker rejected %s: %s", intent.intent_type, exc)
            self._handle_rejected_order(intent, ts_ns)
            return
        logger.error("Unexpected dispatch error for %s: %s", intent.intent_type, exc)
        if intent.intent_type in (
            IntentType.CANCEL_ORDER,
            IntentType.EXIT_MARKET,
            IntentType.EMERGENCY_UNWIND,
            IntentType.PLACE_SL,
        ):
            self._enqueue_if_retryable(intent, ts_ns)

    def _should_skip_pending_intent(
        self,
        leg: LegPosition,
        intent: OrderIntent,
        *,
        kill_active: bool = False,
    ) -> bool:
        if leg.status is LegStatus.CLOSED:
            return not (
                intent.intent_type is IntentType.CANCEL_ORDER
                and intent.order_id is not None
                and intent.order_id == leg.pending_cancel_order_id
            )
        if intent.intent_type is IntentType.PLACE_ENTRY:
            expired = self._last_ist_sec >= 0 and self._last_ist_sec > self._cfg.entry_end_sec
            return (
                kill_active
                or expired
                or self._state.phase is not StranglePhase.ENTERING
                or leg.status is not LegStatus.ENTRY_PENDING
                or leg.entry_order_id is not None
                or leg.exit_reason is not None
            )
        if intent.intent_type is IntentType.PLACE_SL:
            return kill_active or leg.status is not LegStatus.OPEN or leg.sl_order_id is not None
        if intent.intent_type is IntentType.MODIFY_SL:
            return (
                kill_active
                or leg.status is not LegStatus.OPEN
                or leg.sl_order_id != intent.order_id
                or intent.trigger_paise <= leg.sl_trigger_paise
            )
        if intent.intent_type in (IntentType.EXIT_MARKET, IntentType.EMERGENCY_UNWIND):
            return (
                leg.exit_order_id is not None
                or leg.sl_order_id is not None
                or leg.pending_cancel_order_id is not None
            )
        if intent.intent_type is IntentType.CANCEL_ORDER:
            active_ids = (
                leg.entry_order_id,
                leg.sl_order_id,
                leg.exit_order_id,
                leg.pending_cancel_order_id,
            )
            return intent.order_id is None or intent.order_id not in active_ids
        return False

    def _handle_pending_retry_failure(
        self,
        intent: OrderIntent,
        attempt: int,
        exc: Exception,
        now_ns: int,
    ) -> bool:
        """Handle a failed queued retry. Return True if caller must stop draining."""
        if isinstance(exc, BrokerAmbiguousOrderError):
            self._health.ambiguous_orders += 1
            self._reconcile_needed = True
            return True
        if isinstance(exc, BrokerStaticIpError):
            self._health.record_alert(f"STATIC_IP_BLOCKED: {exc}")
            return False
        if isinstance(exc, BrokerAuthError):
            self._try_refresh_auth()
            self._pending.enqueue(intent, now_ns, attempt=attempt + 1)
        elif isinstance(exc, BrokerRejectedError):
            self._handle_rejected_order(intent, now_ns)
        else:
            self._pending.enqueue(intent, now_ns, attempt=attempt + 1)
        return False

    def _record_pending_retry_success(self, intent: OrderIntent) -> None:
        after_leg = self._state.ce_leg if intent.leg_side is OptionType.CE else self._state.pe_leg
        cancel_done = (
            intent.intent_type is not IntentType.CANCEL_ORDER
            or after_leg is None
            or intent.order_id
            not in (after_leg.entry_order_id, after_leg.sl_order_id, after_leg.exit_order_id)
        )
        if cancel_done:
            self._health.pending_retries_succeeded += 1

    @staticmethod
    def _is_retired_oid(watches: tuple[Any, ...], order_id: str) -> bool:
        return any(
            order_id in w.retired_order_ids
            and order_id != getattr(w, "active_order_id", getattr(w, "order_id", None))
            and order_id != getattr(w, "roll_pending_oid", None)
            for w in watches
        )

    def _try_retry_roll_cancel(self, intent: OrderIntent, attempt: int, now_ns: int) -> bool:
        if (
            intent.intent_type is not IntentType.CANCEL_ORDER
            or intent.order_id is None
            or self._roll_coord is None
            or self._roll_state is None
            or not self._roll_coord.owns_order_id(self._roll_state, intent.order_id)
        ):
            return False
        if self._is_retired_oid(
            (self._roll_state.ce_watch, self._roll_state.pe_watch), intent.order_id
        ):
            return True
        ok = self._dispatch_single_roll_cancel(intent, now_ns, retry_attempt=attempt + 1)
        self._maybe_plan_rolling_places(now_ns)
        self._maybe_unwind_roll_orphan(now_ns)
        self._finalize_terminal_roll_pair()
        self._save_roll_pair_state()
        if ok:
            self._health.pending_retries_succeeded += 1
        return True

    def _try_retry_pair_cancel(self, intent: OrderIntent, attempt: int, now_ns: int) -> bool:
        if (
            intent.intent_type is not IntentType.CANCEL_ORDER
            or intent.order_id is None
            or self._pair_coord is None
            or self._pair_state is None
            or not self._pair_coord.owns_order_id(self._pair_state, intent.order_id)
        ):
            return False
        if self._is_retired_oid(
            (self._pair_state.ce_watch, self._pair_state.pe_watch), intent.order_id
        ):
            return True
        sync_updates: list[OrderUpdate] = []

        def _capture(upd: OrderUpdate) -> bool:
            if (
                self._pair_coord is not None
                and self._pair_state is not None
                and self._pair_coord.owns_order_id(self._pair_state, upd.order_id)
            ):
                sync_updates.append(upd)
                return True
            return False

        prev_phase = self._state.phase
        self._telemetry.record_write(now_ns)
        next_state, failures = dispatch_intents_safe(
            self._engine,
            self._broker,
            self._state,
            (intent,),
            ts_ns=now_ns,
            on_state_step=self._save_state,
            tag_intent=self._tag_intent_and_state,
            on_cancel_update=_capture,
        )
        self._state = next_state
        self._stamp_closed_ist_sec(prev_phase)
        if not failures:
            self._health.pending_retries_succeeded += 1
        else:
            self._handle_pending_retry_failure(intent, attempt, failures[0][1], now_ns)
        for upd in sync_updates:
            self._handle_pair_update(upd)
        return True

    def _drain_pending_intents(
        self,
        now_ns: int,
        *,
        kill_active: bool = False,
        emergency_only: bool = False,
    ) -> None:
        if self._reconcile_needed or (
            self._state.phase is StranglePhase.HALTED and not kill_active
        ):
            return
        due = self._pending.pop_due(now_ns, emergency_only=emergency_only)
        for idx, item in enumerate(due):
            if self._reconcile_needed:
                self._pending.requeue_immediately(due[idx:])
                break
            if self._try_retry_roll_cancel(item.intent, item.attempt, now_ns):
                continue
            if self._try_retry_pair_cancel(item.intent, item.attempt, now_ns):
                continue
            leg = (
                self._state.ce_leg if item.intent.leg_side is OptionType.CE else self._state.pe_leg
            )
            if leg is None or self._should_skip_pending_intent(
                leg, item.intent, kill_active=kill_active
            ):
                continue
            try:
                prev_phase = self._state.phase
                self._telemetry.record_write(now_ns)
                next_state, failures = dispatch_intents_safe(
                    self._engine,
                    self._broker,
                    self._state,
                    (item.intent,),
                    ts_ns=now_ns,
                    on_state_step=self._save_state,
                    tag_intent=self._tag_intent_and_state,
                )
                self._state = next_state
                self._stamp_closed_ist_sec(prev_phase)
                if not failures:
                    self._record_pending_retry_success(item.intent)
                    continue
                if self._handle_pending_retry_failure(
                    item.intent, item.attempt, failures[0][1], now_ns
                ):
                    self._pending.requeue_immediately(due[idx + 1 :])
                    break
            except Exception as exc:  # noqa: BLE001 — keep runner alive
                self._health.broker_errors += 1
                self._pending.enqueue(item.intent, now_ns, attempt=item.attempt + 1)
                logger.warning("Pending intent retry failed: %s", exc)

    def _collect_tracked_order_ids(self) -> list[str]:
        tracked: list[str] = []
        for leg in (self._state.ce_leg, self._state.pe_leg):
            if leg is None:
                continue
            if leg.status is LegStatus.CLOSED:
                if leg.pending_cancel_order_id:
                    tracked.append(leg.pending_cancel_order_id)
                continue
            tracked.extend(
                oid
                for oid in (
                    leg.entry_order_id,
                    leg.sl_order_id,
                    leg.exit_order_id,
                    leg.pending_cancel_order_id,
                )
                if oid
            )
        if self._roll_state is not None:
            for w in (self._roll_state.ce_watch, self._roll_state.pe_watch):
                tracked.extend(
                    oid
                    for oid in (w.active_order_id, w.roll_pending_oid, *w.retired_order_ids)
                    if oid
                )
        if self._pair_state is not None:
            for w in (self._pair_state.ce_watch, self._pair_state.pe_watch):
                tracked.extend(oid for oid in (w.order_id, *w.retired_order_ids) if oid)
        return list(dict.fromkeys(tracked))

    def poll_open_orders(self, now_ns: int | None = None) -> None:
        ts = time.monotonic_ns() if now_ns is None else now_ns
        tracked = self._collect_tracked_order_ids()
        prev_state = self._state
        if tracked:
            try:
                for upd in self._broker.poll_order_updates(tracked):
                    self._apply_order_update(upd)
            except BrokerAuthError:
                self._try_refresh_auth()
                self._health.broker_errors += 1
            except Exception as exc:  # noqa: BLE001 — transient poll failure never crashes loop
                self._health.broker_errors += 1
                logger.warning("poll_order_updates deferred: %s", exc)
        self._repair_missing_exchange_orders(ts)
        self._persist_structural_change(prev_state)

    def _build_repair_exit_intent(
        self,
        leg_side: OptionType,
        leg: LegPosition,
        now_ns: int,
    ) -> OrderIntent:
        if leg.sl_order_id is not None:
            return OrderIntent(
                intent_type=IntentType.CANCEL_ORDER,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=OrderVariety.STOPLOSS,
                order_type=OrderType.STOPLOSS_LIMIT,
                qty=leg.qty,
                order_id=leg.sl_order_id,
                reason=leg.exit_reason or ExitReason.SL_REJECTED_EXIT,
            )
        if self._cfg.allow_raw_market_orders:
            exit_type, exit_px = OrderType.MARKET, 0
        else:
            quote = self._quotes.get(leg.contract.token)
            fresh = quote is not None and not self._is_quote_stale(now_ns, quote.ts_ns)
            ref_px = (
                resolve_reference_price_paise(
                    Side.SELL,
                    bid_paise=quote.bid_paise if (fresh and quote) else 0,
                    ltp_paise=quote.ltp_paise if (fresh and quote) else 0,
                )
                or leg.entry_price_paise
                or leg.contract.tick_size_paise
            )
            exit_type, exit_px = select_ladder_price_paise(
                Side.SELL,
                ref_px,
                leg.exit_ladder_step,
                leg.contract.tick_size_paise,
                self._cfg.limit_ladder,
                is_entry=False,
            )
            updated_leg = replace(leg, exit_order_is_limit=(exit_type is OrderType.LIMIT))
            self._state = (
                replace(self._state, ce_leg=updated_leg)
                if leg_side is OptionType.CE
                else replace(self._state, pe_leg=updated_leg)
            )
        return OrderIntent(
            intent_type=IntentType.EXIT_MARKET,
            leg_side=leg_side,
            contract=leg.contract,
            transaction_type=Side.SELL,
            variety=OrderVariety.NORMAL,
            order_type=exit_type,
            qty=leg.qty,
            price_paise=exit_px,
            reason=leg.exit_reason or ExitReason.MANUAL,
        )

    def _cancel_alert_timeout_ns(self, leg: LegPosition) -> int:
        if (
            self._roll_state is not None
            and leg.status is LegStatus.ENTRY_PENDING
            and self._cfg.premium_roll is not None
        ):
            return self._cfg.premium_roll.cancel_confirm_timeout_sec * _ONE_SEC_NS
        if (
            self._pair_state is not None
            and leg.status is LegStatus.ENTRY_PENDING
            and self._cfg.dynamic_pair is not None
        ):
            return self._cfg.dynamic_pair.cancel_confirm_timeout_sec * _ONE_SEC_NS
        return _CANCEL_ALERT_NS

    def _repair_missing_exchange_orders(self, now_ns: int) -> None:
        if self._reconcile_needed or self._state.phase is StranglePhase.HALTED:
            return
        for leg_side, leg in (
            (OptionType.CE, self._state.ce_leg),
            (OptionType.PE, self._state.pe_leg),
        ):
            if leg is None or leg.status is LegStatus.CLOSED or leg.qty <= 0:
                continue
            cancel_alert_ns = self._cancel_alert_timeout_ns(leg)
            if (
                leg.pending_cancel_order_id is not None
                and leg.pending_cancel_sent_ns >= 0
                and (now_ns - leg.pending_cancel_sent_ns) >= cancel_alert_ns
            ):
                last_stuck = self._last_stuck_cancel_reconcile_ns.get(leg_side, 0)
                if last_stuck == 0 or (now_ns - last_stuck) >= cancel_alert_ns:
                    self._last_stuck_cancel_reconcile_ns[leg_side] = now_ns
                    self._health.record_alert(
                        f"STUCK_CANCEL: {leg.contract.symbol} {leg.pending_cancel_order_id}"
                    )
                    self._reconcile_needed = True
                continue
            if (
                leg.status is LegStatus.EXIT_PENDING
                and leg.exit_order_id is None
                and leg.pending_cancel_order_id is None
                and not self._pending.has_key(leg_side, IntentType.EXIT_MARKET)
                and not self._pending.has_key(leg_side, IntentType.EMERGENCY_UNWIND)
            ):
                intent = self._build_repair_exit_intent(leg_side, leg, now_ns)
                self._dispatch_resilient(self._state, (intent,), now_ns)
                continue
            if (
                leg.status is LegStatus.OPEN
                and leg.sl_order_id is None
                and leg.exit_order_id is None
                and leg.pending_cancel_order_id is None
                and leg.sl_trigger_paise > 0
                and not self._pending.has_key(leg_side, IntentType.PLACE_SL)
                and not self._pending.has_key(leg_side, IntentType.EXIT_MARKET)
            ):
                quote = self._quotes.get(leg.contract.token)
                fresh = quote is not None and not self._is_quote_stale(now_ns, quote.ts_ns)
                if fresh and quote is not None and 0 < quote.ltp_paise <= leg.sl_trigger_paise:
                    self._force_sl_rejected_exit(now_ns)
                else:
                    intent = OrderIntent(
                        intent_type=IntentType.PLACE_SL,
                        leg_side=leg_side,
                        contract=leg.contract,
                        transaction_type=Side.SELL,
                        variety=OrderVariety.STOPLOSS,
                        order_type=OrderType.STOPLOSS_LIMIT,
                        qty=leg.qty,
                        price_paise=leg.sl_limit_paise,
                        trigger_paise=leg.sl_trigger_paise,
                        reason="REPAIR_MISSING_SL",
                    )
                    self._dispatch_resilient(self._state, (intent,), now_ns)

    def _check_ws_and_rest_fallback(self, now_ist_sec: int, now_ns: int) -> None:
        md = self._md_client
        rc_count = getattr(md, "ws_reconnect_count", None)
        if isinstance(rc_count, int) and rc_count > self._health.ws_reconnects:
            self._health.ws_reconnects = rc_count

        consume_rc = getattr(md, "consume_reconnected_flag", None)
        if callable(consume_rc) and consume_rc():
            self._reconcile_needed = True

        has_active_opts = (
            self._has_open_exposure(self._state)
            or self._roll_state is not None
            or self._pair_state is not None
        )
        watchdog = getattr(md, "check_ws_watchdog", None)
        if callable(watchdog):
            wd_code = getattr(watchdog, "__code__", None)
            if (
                has_active_opts
                and wd_code is not None
                and "require_option_ticks" in wd_code.co_varnames
            ):
                watchdog(now_ist_sec, now_ns, require_option_ticks=True)
            else:
                watchdog(now_ist_sec, now_ns)

        if not is_market_hours_ist(now_ist_sec):
            return
        last_ws_ns = getattr(md, "ws_last_tick_ns", -1)
        last_spot_ws_ns = getattr(md, "ws_last_spot_tick_ns", last_ws_ns)
        last_opt_ws_ns = getattr(md, "ws_last_option_tick_ns", last_ws_ns)
        fetch_ltp = getattr(md, "fetch_ltp_paise", None)
        if last_ws_ns < 0 or not callable(fetch_ltp):
            return
        last_spot_seen = max(last_spot_ws_ns, self._last_spot_tick_ns)
        opt_silent = has_active_opts and (
            last_opt_ws_ns == 0 or (now_ns - last_opt_ws_ns) >= self._rest_fallback_after_ns
        )
        silent = (
            last_ws_ns == 0
            or (now_ns - last_ws_ns) >= self._rest_fallback_after_ns
            or last_spot_seen == 0
            or (now_ns - last_spot_seen) >= self._rest_fallback_after_ns
            or opt_silent
        )
        if not silent or (now_ns - self._last_rest_poll_ns) < self._rest_fallback_interval_ns:
            return
        need_or5 = (
            self._move_gate_cfg is not None
            and self._gate_decision is None
            and _OR5_START_SEC <= now_ist_sec < _OR5_END_SEC
        )
        need_entry = self._cfg.entry_start_sec <= now_ist_sec <= self._cfg.entry_end_sec
        if not self._has_open_exposure(self._state) and not need_entry and not need_or5:
            return
        self._last_rest_poll_ns = now_ns
        targets: list[tuple[str, str, str]] = [("BSE", "SENSEX", self._spot_token)]
        if not (need_or5 and not self._has_open_exposure(self._state)):
            targets.extend(
                (leg.contract.exchange, leg.contract.symbol, leg.contract.token)
                for leg in (self._state.ce_leg, self._state.pe_leg)
                if leg is not None and leg.status is not LegStatus.CLOSED
            )
        self._poll_rest_targets(targets, now_ist_sec)

    def _poll_rest_targets(
        self,
        targets: list[tuple[str, str, str]],
        now_ist_sec: int,
    ) -> None:
        fetch_ltp = getattr(self._md_client, "fetch_ltp_paise", None)
        if not callable(fetch_ltp):
            return
        for exch, sym, tok in targets:
            try:
                ltp = int(fetch_ltp(exch, sym, tok))
                if ltp > 0:
                    self._health.rest_fallback_polls += 1
                    self._queue.put(
                        Tick(
                            token=tok,
                            ltp_paise=ltp,
                            bid_paise=0,
                            ask_paise=0,
                            ts_ns=time.monotonic_ns(),
                            ist_sec_of_day=now_ist_sec,
                            is_rest_fallback=True,
                        )
                    )
            except BrokerAuthError:
                refresh = getattr(self._md_client, "refresh_session", None)
                if callable(refresh):
                    try:
                        if refresh():
                            self._health.auth_refreshes += 1
                    except Exception as exc:  # noqa: BLE001 — keep runner alive
                        self._health.broker_errors += 1
                        logger.error("Market-data session refresh failed: %s", exc)
                break
            except Exception as exc:  # noqa: BLE001 — fallback failure must never kill loop
                self._health.broker_errors += 1
                logger.warning("REST LTP fallback failed for %s: %s", sym, exc)

    def _maybe_reconcile_periodic(self, now_ns: int) -> None:
        if self._reconcile_needed or (
            self._supports_full_reconcile()
            and self._last_reconcile_ns > 0
            and (now_ns - self._last_reconcile_ns) >= self._reconcile_interval_ns
        ):
            self.run_reconcile(now_ns)
        elif self._last_reconcile_ns == 0:
            self._last_reconcile_ns = now_ns

    def _has_queued_exit(self, state: StrangleState) -> bool:
        for side, leg in ((OptionType.CE, state.ce_leg), (OptionType.PE, state.pe_leg)):
            if (
                leg is not None
                and leg.status is not LegStatus.CLOSED
                and self._pending.has_key(side, IntentType.EXIT_MARKET)
            ):
                return True
        return False

    def _drain_bounded_ticks(self, start_ns: int) -> list[Tick]:
        batch: list[Tick] = []
        deadline_ns = start_ns + _MAX_DRAIN_BUDGET_NS
        while len(batch) < _MAX_DRAIN_TICKS_PER_CYCLE:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
            if time.monotonic_ns() >= deadline_ns:
                break
        if len(batch) > self._health.queue_high_watermark:
            self._health.queue_high_watermark = len(batch)
        return batch

    def _emit_heartbeat_if_due(self, now_ns: int, queue_depth: int = 0) -> None:
        last_hb = self._health.last_heartbeat_ns
        if last_hb > 0 and (now_ns - last_hb) < _HEARTBEAT_INTERVAL_NS:
            return
        self._health.last_heartbeat_ns = now_ns
        lim_fn = getattr(self._broker, "limiter_snapshot", None)
        lim_snap = lim_fn() if callable(lim_fn) else (0, 0, 0, 0)
        if lim_snap[0] > self._health.peak_ops_1s:
            self._health.peak_ops_1s = lim_snap[0]
        self._health.rate_limit_waits = lim_snap[2]
        self._health.rate_limit_rejects = lim_snap[3]
        leg_tokens = [
            leg.contract.token
            for leg in (self._state.ce_leg, self._state.pe_leg)
            if leg is not None and leg.status is not LegStatus.CLOSED
        ]
        cd_ns = (
            self._cfg.premium_roll.modify_cooldown_ns
            if self._cfg.premium_roll is not None
            else 500_000_000
        )
        ce_cd = self._cooldown.remaining_ns(OptionType.CE, now_ns, cd_ns) // 1_000_000
        pe_cd = self._cooldown.remaining_ns(OptionType.PE, now_ns, cd_ns) // 1_000_000
        snap = self._telemetry.snapshot(
            now_ns,
            self._quotes,
            self._spot_token,
            leg_tokens,
            lim_snap,
            (ce_cd, pe_cd),
            len(self._pending),
            queue_depth=queue_depth,
        )
        if snap.limiter_max_ops > 0 and snap.limiter_used_1s >= snap.limiter_max_ops - 1:
            self._health.record_alert(
                f"OPS_PRESSURE: used={snap.limiter_used_1s}/{snap.limiter_max_ops}"
            )
        logger.info(
            "HEARTBEAT ws_tps=%.1f/%.1f rest_tps=%.1f spot_age_ms=%.0f leg_age_ms=%.0f "
            "writes_1s=%d reads_1s=%d ops=%d/%d waits=%d rej=%d pending=%d q=%d cd_ms=%d/%d",
            snap.ws_tps_1s,
            snap.ws_tps_10s,
            snap.rest_tps_10s,
            snap.spot_age_ms,
            snap.max_leg_quote_age_ms,
            snap.order_writes_1s,
            snap.order_reads_1s,
            snap.limiter_used_1s,
            snap.limiter_max_ops,
            snap.limiter_waits,
            snap.limiter_rejects,
            snap.pending_queue_len,
            snap.queue_depth,
            snap.ce_cooldown_rem_ms,
            snap.pe_cooldown_rem_ms,
        )

    def _drain_active_cycle(
        self,
        now_ist_sec: int | None,
        now_ns: int,
        prev_state: StrangleState,
    ) -> int:
        if now_ist_sec is not None:
            self._check_time_squareoff(now_ist_sec, now_ns, prev_state)
        batch = self._drain_bounded_ticks(now_ns)
        for tick in batch:
            self.process_tick(tick, _defer_mtm=True)
        refreshed_ns = time.monotonic_ns()
        if batch:
            self._check_mtm_daily_loss(refreshed_ns)
        self._run_cycle_timeouts(now_ist_sec, refreshed_ns)
        return refreshed_ns

    def _run_roll_cycle_timeout(self, now_ist_sec: int | None, refreshed_ns: int) -> None:
        if self._roll_coord is None or self._roll_state is None or now_ist_sec is None:
            return
        prev_roll = self._roll_state
        self._roll_state, roll_ints = self._roll_coord.check_timeouts(
            prev_roll, now_ist_sec, refreshed_ns, self._cfg.entry_end_sec
        )
        if roll_ints:
            self._dispatch_roll_intents(roll_ints, refreshed_ns)
            return
        self._maybe_plan_rolling_places(refreshed_ns)
        self._maybe_unwind_roll_orphan(refreshed_ns)
        self._finalize_terminal_roll_pair()
        if self._roll_state is not prev_roll:
            self._save_roll_pair_state()

    def _run_cycle_timeouts(self, now_ist_sec: int | None, refreshed_ns: int) -> None:
        if self._reconcile_needed or self._state.phase in (
            StranglePhase.IDLE,
            StranglePhase.CLOSED,
        ):
            return
        if self._state.phase is not StranglePhase.HALTED:
            if (
                self._pair_coord is not None
                and self._pair_state is not None
                and now_ist_sec is not None
            ):
                prev_pair = self._pair_state
                self._pair_state, pair_ints = self._pair_coord.check_timeouts(
                    prev_pair, now_ist_sec, refreshed_ns
                )
                if pair_ints:
                    self._dispatch_pair_intents(pair_ints, refreshed_ns, prev_pair=prev_pair)
                self._maybe_unwind_pair_orphan(refreshed_ns)
                self._finalize_terminal_pair()
                self._save_pair_state()
            self._run_roll_cycle_timeout(now_ist_sec, refreshed_ns)
            self._state, gap_intents = self._engine.check_gap_escalation_timeouts(
                self._state, refreshed_ns
            )
            if gap_intents:
                self._health.gap_escalations += 1
                self._dispatch_resilient(self._state, gap_intents, refreshed_ns)
            self._check_mtm_daily_loss(refreshed_ns)
        if not self._reconcile_needed and (
            self._state.phase is not StranglePhase.HALTED
            or self._state.halt_reason in ("", ExitReason.KILL_SWITCH)
        ):
            self._state, esc_intents = self._engine.check_limit_order_escalations(
                self._state, refreshed_ns
            )
            if esc_intents:
                self._dispatch_resilient(self._state, esc_intents, refreshed_ns)

    def _cancel_dynamic_pair_on_kill(self, now_ns: int, *, reason: str = "KILL_SWITCH") -> None:
        if self._reconcile_needed or self._pair_coord is None or self._pair_state is None:
            return
        prev_pair = self._pair_state
        self._pair_state, cancel_ints = self._pair_coord.force_cancel_pair(prev_pair, reason=reason)
        if cancel_ints:
            self._dispatch_pair_intents(cancel_ints, now_ns, prev_pair=prev_pair)
        self._maybe_unwind_pair_orphan(now_ns)
        self._finalize_terminal_pair()
        self._save_pair_state()

    def _run_kill_switch_cycle(self, now_ns: int) -> None:
        for tick in self._drain_bounded_ticks(now_ns):
            self.process_tick(tick, _defer_mtm=True)
        now_ns = time.monotonic_ns()
        self._squareoff_preserving_roll_entries(ExitReason.KILL_SWITCH, now_ns)
        if self._roll_coord is not None and self._roll_state is not None:
            stalled = self._roll_coord._check_watch_stalls(
                self._roll_state, self._last_ist_sec, now_ns
            )
            if stalled is not None:
                self._roll_state, stall_ints = stalled
                if stall_ints:
                    self._dispatch_roll_intents(stall_ints, now_ns)
                self._save_roll_pair_state()
        self._state, esc_intents = self._engine.check_limit_order_escalations(self._state, now_ns)
        if esc_intents and not self._reconcile_needed:
            self._dispatch_resilient(self._state, esc_intents, now_ns)

    def drain_queue(self, now_ist_sec: int | None = None) -> None:
        prev_state = self._state
        now_ns = time.monotonic_ns()
        if now_ist_sec is not None:
            self._last_ist_sec = now_ist_sec
            self._check_ws_and_rest_fallback(now_ist_sec, now_ns)
            now_ns = time.monotonic_ns()
        # Reconcile BEFORE any squareoff/repair/retry write when state is ambiguous.
        self._maybe_reconcile_periodic(now_ns)
        now_ns = time.monotonic_ns()
        kill_active = self._risk.is_kill_switch_active(force=True)
        # Drain due emergency retries BEFORE active tick entries/rolls consume OPS tokens.
        self._drain_pending_intents(now_ns, kill_active=kill_active, emergency_only=True)
        if kill_active:
            self._run_kill_switch_cycle(now_ns)
        else:
            now_ns = self._drain_active_cycle(now_ist_sec, now_ns, prev_state)
        self._drain_pending_intents(now_ns, kill_active=kill_active)
        now_ns = time.monotonic_ns()
        if self._last_poll_ns == 0 or (now_ns - self._last_poll_ns) >= self._order_poll_interval_ns:
            self._last_poll_ns = now_ns
            self.poll_open_orders(now_ns)
        if now_ist_sec is not None and is_market_hours_ist(now_ist_sec):
            self._emit_heartbeat_if_due(now_ns)
        self._persist_structural_change(prev_state)

    def _check_time_squareoff(
        self,
        now_ist_sec: int,
        now_ns: int,
        prev_state: StrangleState,
    ) -> None:
        if self._reconcile_needed or self._has_queued_exit(self._state):
            return
        sq_sec = self._cfg.effective_squareoff_sec(self._state.is_expiry_day)
        if now_ist_sec >= sq_sec and self._state.phase not in (
            StranglePhase.IDLE,
            StranglePhase.CLOSED,
            StranglePhase.HALTED,
        ):
            self._squareoff_preserving_roll_entries(ExitReason.TIME_SQUAREOFF, now_ns)
            self._persist_structural_change(prev_state)

    def _alert_mtm_stale_quote(self, sym: str, now_ns: int) -> None:
        last_alert = self._last_mtm_alert_ns.get(sym, 0)
        if last_alert == 0 or (now_ns - last_alert) >= _MTM_ALERT_COOLDOWN_NS:
            self._last_mtm_alert_ns[sym] = now_ns
            self._health.record_alert(f"MTM_STALE_QUOTE: {sym}")

    def _partial_entry_qty_and_price(self, side: OptionType, leg: LegPosition) -> tuple[int, int]:
        qty = leg.entry_filled_qty if leg.status is LegStatus.ENTRY_PENDING else leg.qty
        entry_px = leg.entry_price_paise
        if leg.status is not LegStatus.ENTRY_PENDING or qty > 0:
            return qty, entry_px
        watch = None
        if self._roll_state is not None:
            watch = (
                self._roll_state.ce_watch if side is OptionType.CE else self._roll_state.pe_watch
            )
        elif self._pair_state is not None:
            watch = (
                self._pair_state.ce_watch if side is OptionType.CE else self._pair_state.pe_watch
            )
        if watch is not None and watch.filled_qty > 0 and watch.avg_fill_paise > 0:
            return watch.filled_qty, watch.avg_fill_paise
        return 0, entry_px

    def _compute_unrealized_pnl_paise(self, now_ns: int) -> int:
        unrealized = 0
        for side, leg in (
            (OptionType.CE, self._state.ce_leg),
            (OptionType.PE, self._state.pe_leg),
        ):
            if leg is None or leg.status is LegStatus.CLOSED:
                continue
            qty, entry_px = self._partial_entry_qty_and_price(side, leg)
            if qty <= 0 or entry_px <= 0:
                continue
            quote = self._quotes.get(leg.contract.token)
            if quote is None:
                self._alert_mtm_stale_quote(leg.contract.symbol, now_ns)
                continue
            if self._is_quote_stale(now_ns, quote.ts_ns):
                self._alert_mtm_stale_quote(leg.contract.symbol, now_ns)
            mark_px = quote.bid_paise if quote.bid_paise > 0 else quote.ltp_paise
            if mark_px > 0:
                if qty >= leg.contract.lot_size and qty % leg.contract.lot_size == 0:
                    _, est_exit_chg = compute_total_sell_cost_paise(
                        qty, mark_px, leg.contract.lot_size, leg.contract.freeze_qty, self._costs
                    )
                else:
                    est_exit_chg = compute_order_charges_paise(
                        Side.SELL, mark_px * qty, self._costs
                    )
                unrealized += (mark_px - entry_px) * qty - est_exit_chg
        return unrealized

    def _check_mtm_daily_loss(self, ts_ns: int) -> None:
        if self._state.phase in (StranglePhase.IDLE, StranglePhase.CLOSED, StranglePhase.HALTED):
            return
        net_realized = self._state.realized_pnl_paise - self._state.charges_paise
        unrealized = self._compute_unrealized_pnl_paise(ts_ns)
        if not self._risk.is_daily_loss_breached(net_realized, unrealized):
            return
        try:
            self._risk.trigger_kill_switch()
        except OSError as exc:
            logger.error("Failed persisting KILL_SWITCH on MTM breach: %s", exc)
        self._health.record_alert("DAILY_LOSS_BREACHED_KILL_SWITCH")
        self._squareoff_preserving_roll_entries(ExitReason.KILL_SWITCH, ts_ns)

    def _missing_gate_decision(self, reason: str) -> LiveGateDecision:
        cfg = self._move_gate_cfg
        assert cfg is not None  # noqa: S101 — guarded by caller
        return LiveGateDecision(
            trade_date=self._trade_date,
            threshold_bps=cfg.threshold_bps,
            cutoff=cfg.cutoff,
            p_move=0.0,
            expected_excursion_bps=0.0,
            allow_trade=cfg.fail_open,
            train_days=0,
            reason=reason,
        )

    def _save_gate_decision(self) -> None:
        if (
            self._store is None
            or self._gate_decision is None
            or self._gate_decision.reason not in _PERSISTABLE_GATE_REASONS
        ):
            return
        try:
            self._store.save_gate_decision(self._gate_decision)
        except OSError as exc:
            self._health.record_alert(f"GATE_SAVE_FAILED: {exc}")
            logger.warning("Failed persisting gate decision: %s", exc)

    def _evaluate_or5_decision(self) -> None:
        assert self._move_gate_cfg is not None  # noqa: S101 — guarded by caller
        if self._gate_decision is not None:
            return
        if self._trade_date.weekday() in self._move_gate_cfg.skip_weekdays:
            self._gate_decision = LiveGateDecision(
                trade_date=self._trade_date,
                threshold_bps=self._move_gate_cfg.threshold_bps,
                cutoff=self._move_gate_cfg.cutoff,
                p_move=0.0,
                expected_excursion_bps=0.0,
                allow_trade=False,
                train_days=0,
                reason="SKIPPED_WEEKDAY",
            )
            self._save_gate_decision()
            return
        if self._gate_load_reason is not None and self._prepared_gate is None:
            self._gate_decision = self._missing_gate_decision(self._gate_load_reason)
            return
        if not self._gate_history_loaded:
            self._gate_decision = self._missing_gate_decision("NO_HISTORY_DATA")
            return
        if not self._or5_samples:
            self._health.record_alert("MOVE_GATE_NO_OR5_DATA")
            logger.warning("OR5 missing (late start or spot outage); decision=NO_OR5_DATA")
            self._gate_decision = self._missing_gate_decision("NO_OR5_DATA")
            return
        if self._prepared_gate is None:
            self._gate_decision = self._missing_gate_decision("INSUFFICIENT_HISTORY")
            return
        if len(self._or5_samples) < 2:
            self._health.record_alert("MOVE_GATE_DEGRADED_OR5_DATA")
            logger.warning(
                "OR5 degraded (only %d sample, ws=%d rest=%d); refusing to score",
                len(self._or5_samples),
                self._or5_ws_count,
                self._or5_rest_count,
            )
            self._gate_decision = self._missing_gate_decision("DEGRADED_OR5_DATA")
            return
        ordered = sorted(self._or5_samples, key=lambda item: (item[0], item[1]))
        prices = [item[2] for item in ordered]
        first_sec = ordered[0][0]
        max_gap = self._max_or5_gap_sec(ordered)
        gap_limit = self._move_gate_cfg.or5_max_tick_gap_sec
        if (
            self._or5_ws_count == 0
            or first_sec > _OR5_LATE_START_SEC
            or (gap_limit > 0 and max_gap > gap_limit)
        ):
            self._health.record_alert("MOVE_GATE_DEGRADED_OR5_DATA")
            logger.warning(
                "OR5 quality degraded (ws=%d rest=%d first_sec=%d max_gap=%ds); "
                "refusing to score/persist",
                self._or5_ws_count,
                self._or5_rest_count,
                first_sec,
                max_gap,
            )
            self._gate_decision = self._missing_gate_decision("DEGRADED_OR5_DATA")
            return
        bar = Bar5m(
            ts_ist=datetime(
                self._trade_date.year,
                self._trade_date.month,
                self._trade_date.day,
                9,
                15,
                tzinfo=_IST_TZ,
            ),
            open=prices[0],
            high=max(prices),
            low=min(prices),
            close=prices[-1],
        )
        try:
            self._gate_decision = score_prepared_gate(self._prepared_gate, bar)
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            self._health.record_alert(f"MOVE_GATE_SCORE_FAILED: {exc}")
            logger.warning("Move-gate scoring failed: %s", exc)
            self._gate_decision = self._missing_gate_decision("SCORE_FAILED")
            return
        self._save_gate_decision()
        self._record_ml_daily_features(bar, max_gap)
        logger.info(
            "Move-gate decision: allow=%s p=%.3f exp=%.1fbps q50=%.1f q90=%.1f "
            "or5=(%.2f,%.2f,%.2f,%.2f) max_gap=%ds reason=%s",
            self._gate_decision.allow_trade,
            self._gate_decision.p_move,
            self._gate_decision.expected_excursion_bps,
            self._gate_decision.q50_excursion_bps,
            self._gate_decision.q90_excursion_bps,
            bar.open,
            bar.high,
            bar.low,
            bar.close,
            max_gap,
            self._gate_decision.reason,
        )

    def _record_ml_daily_features(self, bar: Bar5m, max_gap: int) -> None:
        if self._ml_store is None or self._gate_decision is None:
            return
        dec = self._gate_decision
        try:
            self._ml_store.append_daily_features(
                MarketDailyRecord(
                    trade_date=self._trade_date.isoformat(),
                    session_id=self._boot_nonce,
                    or5_open=bar.open,
                    or5_high=bar.high,
                    or5_low=bar.low,
                    or5_close=bar.close,
                    or5_ws_count=self._or5_ws_count,
                    or5_rest_count=self._or5_rest_count,
                    or5_max_gap_sec=max_gap,
                    threshold_bps=dec.threshold_bps,
                    cutoff=dec.cutoff,
                    p_move=dec.p_move,
                    expected_excursion_bps=dec.expected_excursion_bps,
                    q50_excursion_bps=dec.q50_excursion_bps,
                    q90_excursion_bps=dec.q90_excursion_bps,
                    allow_trade=dec.allow_trade,
                    reason=dec.reason,
                )
            )
        except OSError as exc:
            logger.warning("Failed appending ML daily features: %s", exc)

    def _record_ml_trade_outcome(self, st: StrangleState) -> None:
        if self._ml_store is None:
            return
        ce, pe = st.ce_leg, st.pe_leg
        chg = (ce.accrued_charges_paise if ce else 0) + (pe.accrued_charges_paise if pe else 0)
        ex_r = (
            ce.exit_reason.value
            if (ce and ce.exit_reason)
            else (pe.exit_reason.value if (pe and pe.exit_reason) else "")
        )
        try:
            self._ml_store.append_trade_outcome(
                TradeOutcomeRecord(
                    trade_date=self._trade_date.isoformat(),
                    session_id=self._boot_nonce,
                    mode=self._ledger_mode,
                    entered=True,
                    skip_reason="",
                    ce_symbol=ce.contract.symbol if ce else "",
                    pe_symbol=pe.contract.symbol if pe else "",
                    qty_per_leg=ce.qty if ce else (pe.qty if pe else 0),
                    actual_ce_px_paise=ce.entry_price_paise if ce else 0,
                    actual_pe_px_paise=pe.entry_price_paise if pe else 0,
                    exit_reason=ex_r,
                    gross_pnl_paise=st.realized_pnl_paise + chg,
                    charges_paise=chg,
                    net_pnl_paise=st.realized_pnl_paise,
                    ce_mfe_paise=ce.highest_ltp_paise if ce else 0,
                    ce_mae_paise=ce.lowest_ltp_paise if ce else 0,
                    pe_mfe_paise=pe.highest_ltp_paise if pe else 0,
                    pe_mae_paise=pe.lowest_ltp_paise if pe else 0,
                )
            )
        except OSError as exc:
            logger.warning("Failed appending ML trade outcome: %s", exc)

    @staticmethod
    def _max_or5_gap_sec(ordered: Sequence[tuple[int, int, float]]) -> int:
        if not ordered:
            return _OR5_END_SEC - _OR5_START_SEC
        gap = max(ordered[0][0] - _OR5_START_SEC, _OR5_END_SEC - ordered[-1][0])
        for prev, cur in zip(ordered, ordered[1:], strict=False):
            step = cur[0] - prev[0]
            if step > gap:
                gap = step
        return gap

    def _record_spot_for_or5(self, tick: Tick) -> None:
        if self._move_gate_cfg is None or self._gate_decision is not None:
            return
        if _OR5_START_SEC <= tick.ist_sec_of_day < _OR5_END_SEC:
            if self._or5_first_sec < 0 or tick.ist_sec_of_day < self._or5_first_sec:
                self._or5_first_sec = tick.ist_sec_of_day
            self._or5_samples.append(
                (tick.ist_sec_of_day, len(self._or5_samples), tick.ltp_paise / 100.0)
            )
            if tick.is_rest_fallback:
                self._or5_rest_count += 1
            else:
                self._or5_ws_count += 1
            return
        if tick.ist_sec_of_day >= _OR5_END_SEC:
            self._evaluate_or5_decision()

    def _snapshot_open_legs(self) -> dict[OptionType, LegPosition]:
        out: dict[OptionType, LegPosition] = {}
        if self._state.ce_leg is not None:
            out[OptionType.CE] = self._state.ce_leg
        if self._state.pe_leg is not None:
            out[OptionType.PE] = self._state.pe_leg
        return out

    def _feed_broker_option_tick(self, tick: Tick) -> None:
        self._engine.record_tick_ltp(
            tick.token,
            tick.ltp_paise,
            bid_paise=tick.bid_paise,
            ts_ns=tick.ts_ns,
            is_rest_fallback=tick.is_rest_fallback,
        )
        update_depth = getattr(self._broker, "update_depth", None)
        if callable(update_depth):
            depth_key = ((), ()) if tick.is_rest_fallback else (tick.bids, tick.asks)
            if self._last_depth_by_token.get(tick.token) != depth_key:
                self._last_depth_by_token[tick.token] = depth_key
                update_depth(tick.token, depth_key[0], depth_key[1])
        for upd in self._broker.on_tick(tick):
            self._apply_order_update(upd)

    def _apply_option_tick(self, tick: Tick) -> None:
        # Apply embedded 5-level depth on consumer thread BEFORE broker.on_tick (zero race).
        # Always pass depth (even empty) to clear ghost books; clear on REST fallback too.
        self._feed_broker_option_tick(tick)
        if self._pair_coord is not None and self._pair_state is not None:
            prev_pair = self._pair_state
            self._pair_state, pair_ints = self._pair_coord.on_option_tick(prev_pair, tick)
            if pair_ints:
                self._dispatch_pair_intents(pair_ints, tick.ts_ns, prev_pair=prev_pair)
            self._maybe_unwind_pair_orphan(tick.ts_ns)
            self._finalize_terminal_pair()
            self._save_pair_state()
            matching_handed_off = any(
                leg is not None
                and leg.contract.token == tick.token
                and leg.status in (LegStatus.OPEN, LegStatus.EXIT_PENDING)
                for leg in (self._state.ce_leg, self._state.pe_leg)
            )
            if not matching_handed_off:
                return
        if self._roll_coord is not None and self._roll_state is not None:
            self._drive_roll_on_tick(tick)
            matching_handed_off = any(
                leg is not None
                and leg.contract.token == tick.token
                and leg.status in (LegStatus.OPEN, LegStatus.EXIT_PENDING)
                for leg in (self._state.ce_leg, self._state.pe_leg)
            )
            if not matching_handed_off:
                return
        prev_legs = self._snapshot_open_legs()
        self._state, intents = self._engine.on_option_tick(self._state, tick)
        if intents:
            self._dispatch_resilient(self._state, intents, tick.ts_ns, prev_legs=prev_legs)
        self._cancel_unfilled_siblings_if_exiting(prev_legs, tick.ts_ns)

    def _is_stale_exchange_date(self, tick: Tick) -> bool:
        if tick.exchange_ts_ms < _MIN_EPOCH_MS_2020:
            return False
        return datetime.fromtimestamp(tick.exchange_ts_ms / 1000.0, tz=_IST_TZ).date() != (
            self._trade_date
        )

    def _handle_kill_switch_tick(self, tick: Tick, prev_state: StrangleState) -> None:
        if tick.token != self._spot_token:
            self._feed_broker_option_tick(tick)
        self._squareoff_preserving_roll_entries(ExitReason.KILL_SWITCH, tick.ts_ns)
        self._persist_structural_change(prev_state)

    def _record_tick_metrics(self, tick: Tick, now_ns: int) -> None:
        self._telemetry.record_tick(is_rest=tick.is_rest_fallback, now_ns=now_ns)
        if tick.is_rest_fallback:
            self._health.rest_ticks += 1
        else:
            self._health.ws_ticks += 1
        if tick.token == self._spot_token:
            self._health.spot_ticks += 1
        else:
            self._health.option_ticks += 1
        if tick.ts_ns > 0 and now_ns >= tick.ts_ns:
            lag_ms = (now_ns - tick.ts_ns) / 1_000_000.0
            if lag_ms > self._health.max_tick_lag_ms:
                self._health.max_tick_lag_ms = lag_ms
            if lag_ms >= _TICK_LAG_ALERT_MS:
                self._health.record_alert(f"TICK_LAG: {lag_ms:.0f}ms tok={tick.token}")

    def process_tick(self, tick: Tick, *, _defer_mtm: bool = False) -> None:
        if tick.ltp_paise <= 0 or self._is_stale_exchange_date(tick):
            self._health.stale_ticks_dropped += 1
            return
        if self._enforce_market_hours and not is_market_hours_ist(tick.ist_sec_of_day):
            self._health.ticks_dropped_off_hours += 1
            return
        self._last_ist_sec = tick.ist_sec_of_day
        self._health.ticks_processed += 1
        self._record_tick_metrics(tick, time.monotonic_ns())
        self._quotes[tick.token] = tick
        if tick.token == self._spot_token:
            self._last_spot_tick_ns = tick.ts_ns
        prev_state = self._state

        if self._risk.is_kill_switch_active():
            self._handle_kill_switch_tick(tick, prev_state)
            return

        sq_sec = self._cfg.effective_squareoff_sec(self._state.is_expiry_day)
        if (
            (self._roll_state is not None or self._pair_state is not None)
            and tick.ist_sec_of_day >= sq_sec
            and self._state.phase
            not in (StranglePhase.IDLE, StranglePhase.CLOSED, StranglePhase.HALTED)
        ):
            if tick.token != self._spot_token:
                self._feed_broker_option_tick(tick)
            self._squareoff_preserving_roll_entries(ExitReason.TIME_SQUAREOFF, tick.ts_ns)
            self._persist_structural_change(prev_state)
            return

        if tick.token == self._spot_token:
            self._record_spot_for_or5(tick)
            self._update_intraday_analytics(tick)
            self._state, spot_intents = self._engine.on_spot_tick(self._state, tick)
            if spot_intents:
                self._dispatch_resilient(self._state, spot_intents, tick.ts_ns)
            else:
                self._handle_spot_tick(tick)
        else:
            self._apply_option_tick(tick)

        if not _defer_mtm:
            self._check_mtm_daily_loss(tick.ts_ns)
        self._persist_structural_change(prev_state)

    def _resolve_entry_lots(
        self,
        ce_c: object,
        pe_c: object,
        ce_px: int,
        pe_px: int,
    ) -> int:
        if self._sizing is None or self._sizing.mode == "fixed":
            return self._cfg.lots
        capital_paise = self._sizing.capital_paise
        if self._sizing.mode == "rms":
            now_ns = time.monotonic_ns()
            if (
                self._last_funds_ns == 0
                or now_ns < self._last_funds_ns
                or (now_ns - self._last_funds_ns) >= _FUNDS_CACHE_TTL_NS
            ):
                fetch_funds = getattr(self._broker, "fetch_funds", None) or getattr(
                    self._md_client, "fetch_funds", None
                )
                if callable(fetch_funds):
                    try:
                        funds = fetch_funds()
                        self._cached_funds_cash_paise = max(
                            0,
                            min(int(funds.net_available_paise), int(funds.available_cash_paise)),
                        )
                    except BrokerAuthError as exc:
                        self._health.broker_errors += 1
                        self._try_refresh_auth()
                        logger.warning("fetch_funds auth error; deferring RMS sizing: %s", exc)
                    except BrokerTransientError as exc:
                        self._health.broker_errors += 1
                        logger.warning("fetch_funds transient error; deferring RMS sizing: %s", exc)
                    finally:
                        # Always advance cache timestamp so rate-limit blips back off for TTL.
                        self._last_funds_ns = now_ns
            capital_paise = self._cached_funds_cash_paise
        if not isinstance(ce_c, OptionContract) or not isinstance(pe_c, OptionContract):
            return 0
        alloc = allocate_strangle_lots(
            capital_paise,
            ce_c,
            pe_c,
            ce_px,
            pe_px,
            self._costs,
            safety_buffer_bps=self._sizing.safety_buffer_bps,
            max_combined_premium_paise=self._risk_cfg.max_combined_premium_paise,
            require_equal_lots=self._sizing.require_equal_lots,
        )
        if not alloc.can_enter:
            logger.warning("Capital sizing blocked entry: %s", alloc.reason)
            return 0
        ce_max_lots = min(self._cfg.max_order_qty, ce_c.freeze_qty) // ce_c.lot_size
        pe_max_lots = min(self._cfg.max_order_qty, pe_c.freeze_qty) // pe_c.lot_size
        return min(alloc.ce_lots, alloc.pe_lots, ce_max_lots, pe_max_lots)

    def _entry_buy_price(self, quote: Tick, tick_size_paise: int) -> int:
        px = quote.ask_paise or quote.ltp_paise
        if self._cfg.entry_mode == "target_premium_roll" and self._cfg.premium_roll is not None:
            computed = compute_passive_buy_limit_paise(
                px,
                tick_size_paise,
                self._cfg.premium_roll,
                is_rolled=False,
                min_option_premium_paise=self._cfg.min_option_premium_paise,
            )
            return computed if computed is not None else 0
        if not self._cfg.allow_raw_market_orders:
            _, limit_px = select_ladder_price_paise(
                Side.BUY,
                px,
                0,
                tick_size_paise,
                self._cfg.limit_ladder,
                is_entry=True,
            )
            return limit_px
        if self._cfg.entry_order_type == "LIMIT":
            return round_to_tick(
                px + (px * self._cfg.entry_limit_slippage_bps) // 10_000,
                tick_size_paise,
                mode="up",
            )
        return px

    def _entry_allowed(self, tick: Tick) -> bool:
        if self._state.phase not in (StranglePhase.IDLE, StranglePhase.CLOSED):
            return False
        if self._state.trades_today > 0:
            if not self._cfg.allow_reentry:
                return False
            if self._state.last_exit_reason in _BLOCKING_EXIT_REASONS:
                return False
            if (
                self._state.last_closed_ist_sec >= 0
                and (tick.ist_sec_of_day - self._state.last_closed_ist_sec)
                < self._cfg.reentry_cooldown_sec
            ):
                return False
        end_ok = (
            tick.ist_sec_of_day < self._cfg.entry_end_sec
            if (self._roll_coord is not None or self._pair_coord is not None)
            else tick.ist_sec_of_day <= self._cfg.entry_end_sec
        )
        if not (self._cfg.entry_start_sec <= tick.ist_sec_of_day and end_ok):
            return False
        if tick.is_rest_fallback and self._cfg.require_bid_ask_quotes:
            return False
        if self._move_gate_cfg is not None:
            if self._trade_date.weekday() in self._move_gate_cfg.skip_weekdays:
                return False
            return self._gate_decision is not None and self._gate_decision.allow_trade
        return True

    def _effective_entry_buy_px(self, quote: Tick, tick_size_paise: int) -> int:
        px = self._entry_buy_price(quote, tick_size_paise)
        if self._pair_coord is None or self._cfg.dynamic_pair is None:
            return px
        dyn_cfg = self._cfg.dynamic_pair.entry
        dyn_prices = compute_buy_stop_prices(quote.ltp_paise, tick_size_paise, dyn_cfg)
        if dyn_prices is not None:
            return dyn_prices[1]
        if dyn_cfg.max_entry_price_paise > 0:
            return dyn_cfg.max_entry_price_paise
        return px

    def _select_entry_pair(
        self,
        expiry: date,
        tick: Tick,
        ltp_map: dict[str, int],
        bid_ask_map: dict[str, tuple[int, int]],
    ) -> tuple[OptionContract, OptionContract]:
        roll_cfg = self._cfg.premium_roll
        if self._cfg.entry_mode == "target_premium_roll" and roll_cfg is not None:
            eligible: dict[str, int] = {}
            for tok, q_ltp in ltp_map.items():
                q = self._quotes.get(tok)
                if q is None:
                    continue
                if self._cfg.require_bid_ask_quotes and (
                    q.is_rest_fallback or q.bid_paise <= 0 or q.ask_paise < q.bid_paise
                ):
                    continue
                ref_px = q.ask_paise if q.ask_paise > 0 else q_ltp
                min_ref = (
                    max(self._cfg.min_option_premium_paise, roll_cfg.fixed_buy_limit_paise + 1)
                    if roll_cfg.limit_mode == "fixed_passive"
                    else self._cfg.min_option_premium_paise
                )
                if q_ltp < self._cfg.min_option_premium_paise or not (
                    min_ref <= ref_px <= roll_cfg.entry_limit_cap_paise
                ):
                    continue
                if not SensexScripMaster._is_spread_acceptable(
                    tok, bid_ask_map, self._cfg.max_bid_ask_spread_bps
                ):
                    continue
                eligible[tok] = ref_px
            return self._master.select_symmetric_target_premium_contracts(
                expiry=expiry,
                spot_paise=tick.ltp_paise,
                target_min_paise=roll_cfg.target_min_paise,
                target_max_paise=roll_cfg.entry_limit_cap_paise,
                ltp_by_token=eligible,
                max_distance_skew_paise=roll_cfg.max_distance_skew_paise,
                target_premium_paise=roll_cfg.target_premium_paise,
                prefer_lowest_combined=roll_cfg.prefer_lowest_combined,
                max_combined_paise=roll_cfg.max_combined_per_share_paise,
                bid_ask_by_token=bid_ask_map,
                strict_band=(roll_cfg.limit_mode == "fixed_passive"),
            )
        return self._master.select_balanced_strangle_contracts(
            expiry=expiry,
            spot_paise=tick.ltp_paise,
            offset_mode=self._cfg.otm_offset_mode,
            offset_value=self._cfg.otm_offset_value,
            ltp_by_token=ltp_map,
            max_adjust_steps=self._cfg.balance_premium_max_steps,
            max_skew_bps=self._cfg.balance_premium_max_skew_bps,
            min_option_premium_paise=self._cfg.min_option_premium_paise,
            bid_ask_by_token=bid_ask_map,
            max_spread_bps=self._cfg.max_bid_ask_spread_bps,
        )

    def _fresh_entry_quote_maps(
        self, ts_ns: int
    ) -> tuple[dict[str, int], dict[str, tuple[int, int]]]:
        ltp_map: dict[str, int] = {}
        bid_ask_map: dict[str, tuple[int, int]] = {}
        for tok, q in self._quotes.items():
            if self._is_quote_stale(ts_ns, q.ts_ns):
                continue
            if q.ltp_paise > 0:
                ltp_map[tok] = q.ltp_paise
            if q.bid_paise > 0 and q.ask_paise > 0:
                bid_ask_map[tok] = (q.bid_paise, q.ask_paise)
        return ltp_map, bid_ask_map

    def _try_build_spot_entry(self, tick: Tick) -> tuple[OrderIntent, ...]:
        expiry = self._master.select_expiry(self._trade_date, self._cfg.min_dte, self._cfg.max_dte)
        ltp_map, bid_ask_map = self._fresh_entry_quote_maps(tick.ts_ns)
        ce, pe = self._select_entry_pair(expiry, tick, ltp_map, bid_ask_map)
        ce_q = self._quotes.get(ce.token)
        pe_q = self._quotes.get(pe.token)
        if ce_q is None or pe_q is None or ce_q.token not in ltp_map or pe_q.token not in ltp_map:
            return ()

        ce_px = self._effective_entry_buy_px(ce_q, ce.tick_size_paise)
        pe_px = self._effective_entry_buy_px(pe_q, pe.tick_size_paise)
        if ce_px <= 0 or pe_px <= 0:
            return ()
        if not self._check_joint_dip_ready(ce, pe, ce_q, pe_q, tick):
            return ()
        ce_res_px, pe_res_px = self._reservation_prices(ce_px, pe_px)
        lots = self._resolve_entry_lots(ce, pe, ce_res_px, pe_res_px)
        if lots <= 0:
            self._joint_dip = JointDipState()
            return ()
        if not self._check_intraday_and_stage2(ce, pe, ce_q, pe_q, lots, tick):
            self._joint_dip = JointDipState()
            return ()
        ce_prem, ce_chg = compute_total_buy_cost_paise(
            lots * ce.lot_size, ce_res_px, ce.lot_size, ce.freeze_qty, self._costs
        )
        pe_prem, pe_chg = compute_total_buy_cost_paise(
            lots * pe.lot_size, pe_res_px, pe.lot_size, pe.freeze_qty, self._costs
        )
        buy_est = ce_prem + ce_chg + pe_prem + pe_chg
        net_pnl = self._state.realized_pnl_paise - self._state.charges_paise
        if not self._risk.can_open_trade(net_pnl, self._state.trades_today, buy_est):
            self._joint_dip = JointDipState()
            return ()
        self._log_entry_iv_vs_gate(ce, pe, ce_q, pe_q, lots, tick)
        if lots != self._cfg.lots:
            self._cfg = replace(self._cfg, lots=lots)
            self._engine.set_lots(lots)
        return self._dispatch_entry_mode(ce, pe, lots, ce_q, pe_q, ce_px, pe_px, tick)

    def _dispatch_entry_mode(
        self,
        ce: OptionContract,
        pe: OptionContract,
        lots: int,
        ce_q: Tick,
        pe_q: Tick,
        ce_px: int,
        pe_px: int,
        tick: Tick,
    ) -> tuple[OrderIntent, ...]:
        if self._pair_coord is not None:
            self._start_dynamic_pair_entry(ce, pe, lots, ce_q, pe_q, tick)
            if self._intraday_gate_mode == "enforce" and self._pair_state is not None:
                self._intraday_sm_state = self._intraday_sm.on_signal(
                    self._intraday_sm_state, tick.ist_sec_of_day
                )
            return ()
        if self._roll_coord is not None:
            self._start_roll_pair_entry(ce, pe, lots, ce_q, pe_q, ce_px, pe_px, tick)
            if self._intraday_gate_mode == "enforce" and self._roll_state is not None:
                self._intraday_sm_state = self._intraday_sm.on_signal(
                    self._intraday_sm_state, tick.ist_sec_of_day
                )
            return ()
        quotes = EntryQuotes(ce, pe, ce_q, pe_q, tick.ltp_paise)
        self._state, intents = self._engine.request_entry(self._state, quotes)
        if (
            self._intraday_gate_mode == "enforce"
            and intents
            and self._state.phase is StranglePhase.ENTERING
        ):
            self._intraday_sm_state = self._intraday_sm.on_signal(
                self._intraday_sm_state, tick.ist_sec_of_day
            )
        return intents

    def _log_entry_iv_vs_gate(
        self,
        ce: OptionContract,
        pe: OptionContract,
        ce_q: Tick,
        pe_q: Tick,
        lots: int,
        tick: Tick,
    ) -> None:
        if self._gate_decision is None or tick.ltp_paise <= 0:
            return
        raw_ce_px = ce_q.ask_paise if ce_q.ask_paise > 0 else ce_q.ltp_paise
        raw_pe_px = pe_q.ask_paise if pe_q.ask_paise > 0 else pe_q.ltp_paise
        qty_ce, qty_pe = lots * ce.lot_size, lots * pe.lot_size
        _, raw_ce_buy = compute_total_buy_cost_paise(
            qty_ce, raw_ce_px, ce.lot_size, ce.freeze_qty, self._costs
        )
        _, raw_pe_buy = compute_total_buy_cost_paise(
            qty_pe, raw_pe_px, pe.lot_size, pe.freeze_qty, self._costs
        )
        # Estimate single-leg breakeven exit STT (winner covers both premiums; loser ~0).
        be_sell_px = raw_ce_px + raw_pe_px
        _, raw_ce_sell = compute_total_sell_cost_paise(
            qty_ce, be_sell_px, ce.lot_size, ce.freeze_qty, self._costs
        )
        _, raw_pe_sell = compute_total_sell_cost_paise(
            qty_pe, be_sell_px, pe.lot_size, pe.freeze_qty, self._costs
        )
        est_rt_charges = raw_ce_buy + raw_pe_buy + max(raw_ce_sell, raw_pe_sell)
        avg_qty = min(qty_ce, qty_pe) if (qty_ce > 0 and qty_pe > 0) else max(qty_ce, qty_pe)
        straddle_bps, _ = compute_strangle_breakeven_metrics(
            tick.ltp_paise, raw_ce_px, raw_pe_px, self._gate_decision.expected_excursion_bps
        )
        strangle_be_bps, be_ratio = compute_strangle_breakeven_metrics(
            tick.ltp_paise,
            raw_ce_px,
            raw_pe_px,
            self._gate_decision.expected_excursion_bps,
            ce_strike_paise=ce.strike_paise,
            pe_strike_paise=pe.strike_paise,
            round_trip_charges_paise=est_rt_charges,
            qty_per_leg=avg_qty,
        )
        try:
            dte_days = max(0, (date.fromisoformat(ce.expiry) - self._trade_date).days)
        except ValueError:
            dte_days = 0
        logger.info(
            "entry_iv_vs_gate combined_prem_bps=%.1f strangle_be_bps=%.1f "
            "exp_exc_bps=%.1f be_ratio=%.2f p_move=%.3f thr_bps=%d cut=%.2f reason=%s "
            "mode=%s entry_mode=%s dte=%d q50=%.1f q90=%.1f",
            straddle_bps,
            strangle_be_bps,
            self._gate_decision.expected_excursion_bps,
            be_ratio,
            self._gate_decision.p_move,
            self._gate_decision.threshold_bps,
            self._gate_decision.cutoff,
            self._gate_decision.reason,
            self._ledger_mode,
            self._cfg.entry_mode,
            dte_days,
            self._gate_decision.q50_excursion_bps,
            self._gate_decision.q90_excursion_bps,
        )

    def _reservation_prices(self, ce_px: int, pe_px: int) -> tuple[int, int]:
        roll_cfg = self._cfg.premium_roll
        if (
            self._roll_coord is not None
            and roll_cfg is not None
            and (roll_cfg.max_rolls_per_leg > 0 or roll_cfg.chase_after_sec > 0)
        ):
            if roll_cfg.limit_mode == "fixed_passive" and roll_cfg.chase_after_sec == 0:
                return ce_px, pe_px
            hi = roll_cfg.roll_max_buy_limit_paise
            return max(ce_px, hi), max(pe_px, hi)
        return ce_px, pe_px

    def _init_intraday_components(self, session_config: SessionConfig) -> None:
        self._intraday_gate_mode = session_config.intraday_gate_mode
        self._intraday_gate_cutoff = session_config.intraday_gate_cutoff
        self._intraday_gate_model: IntradayBarrierModel | None = (
            load_intraday_model(session_config.intraday_gate_model_path)
            if session_config.intraday_gate_model_path
            else None
        )
        self._intraday_daily_ctx: IntradayDailyContext | None = self._load_fresh_intraday_ctx(
            session_config
        )
        self._intraday_ewma = (
            load_ewma_state(self._ml_store.root_dir / "intraday_ewma_state.json")
            if self._ml_store is not None
            else IntradayEwmaState()
        )
        self._intraday_bars = SensexIntradayBars(session_config.trade_date)
        eff_cd = (
            max(7200, self._cfg.reentry_cooldown_sec)
            if self._intraday_gate_mode == "enforce"
            else self._cfg.reentry_cooldown_sec
        )
        self._intraday_sm = IntradayGateStateMachine(
            cooldown_sec=eff_cd, max_trades_per_day=session_config.risk.max_trades_per_day
        )
        self._intraday_sm_state = IntradayGateState()
        self._last_intraday_decision: IntradayGateDecision | None = None
        self._last_intraday_tod_min = -1
        self._stage2_mode = session_config.stage2_gate_mode
        self._stage2_max_dte = session_config.stage2_max_dte
        self._stage2_min_vrp_ratio = session_config.stage2_min_vrp_ratio
        self._stage2_max_spread_pct = session_config.stage2_max_spread_pct
        self._wall_trackers: dict[str, SensexWallTracker] = {}
        self._last_stage2_decision: Stage2GateDecision | None = None
        self._last_stage2_log_sig: tuple[bool, str, int] | None = None
        self._last_wall_update_key: tuple[str, int] | None = None
        self._last_wall_state: SensexChainWallState | None = None
        self._vix_lock = threading.Lock()
        self._vix_by_min: deque[tuple[int, float]] = deque(maxlen=240)
        self._latest_vix_level = 0.0
        self._last_mode3_log_min = -1

    def _load_fresh_intraday_ctx(
        self, session_config: SessionConfig
    ) -> IntradayDailyContext | None:
        if session_config.intraday_history_csv and session_config.intraday_vix_csv:
            try:
                return compute_latest_daily_context(
                    session_config.intraday_history_csv,
                    session_config.intraday_vix_csv,
                    as_of_date=session_config.trade_date,
                )
            except (OSError, ValueError) as exc:
                logger.warning("Failed refreshing live intraday daily_ctx: %s", exc)
        if self._intraday_gate_model is not None and self._intraday_gate_model.daily_ctx:
            ctx = self._intraday_gate_model.daily_ctx
            if ctx.ctx_as_of_date:
                try:
                    age_days = (
                        session_config.trade_date - date.fromisoformat(ctx.ctx_as_of_date)
                    ).days
                    if age_days > 5:
                        logger.warning(
                            "Intraday model daily_ctx is stale (as_of=%s, age=%dd); "
                            "pass --intraday-history-csv/--intraday-vix-csv to refresh",
                            ctx.ctx_as_of_date,
                            age_days,
                        )
                except ValueError:
                    pass
            return ctx
        return None

    def _seed_intraday_sm_from_state(self) -> None:
        in_pos = self._state.phase in (
            StranglePhase.ENTERING,
            StranglePhase.ACTIVE_BOTH,
            StranglePhase.CE_STOPPED_PE_ACTIVE,
            StranglePhase.PE_STOPPED_CE_ACTIVE,
            StranglePhase.EXITING,
        )
        self._intraday_sm_state = self._intraday_sm.seed_from_restored(
            trades_today=self._state.trades_today,
            in_position=in_pos,
            last_closed_ist_sec=self._state.last_closed_ist_sec,
            now_ist_sec=self._last_ist_sec,
        )

    def _sync_intraday_on_fill(self) -> None:
        self._intraday_sm_state = self._intraday_sm.on_fill(
            self._intraday_sm_state, target_trades=self._state.trades_today
        )

    def _sync_intraday_after_abort(self, had_fill: bool) -> None:
        if had_fill and self._last_ist_sec >= 0:
            self._intraday_sm_state = self._intraday_sm.on_exit(
                self._intraday_sm_state, self._last_ist_sec
            )
        else:
            self._intraday_sm_state = self._intraday_sm.on_cancel_pending(self._intraday_sm_state)

    def record_vix_tick(self, tick: Tick) -> None:
        """Thread-safe handler for isolated NSE INDIA VIX (99926017) ticks (1 entry/min)."""
        if tick.ltp_paise <= 0:
            return
        level = tick.ltp_paise / 100.0
        bucket_min = tick.ist_sec_of_day // 60
        with self._vix_lock:
            self._latest_vix_level = level
            if self._vix_by_min and self._vix_by_min[-1][0] == bucket_min:
                self._vix_by_min[-1] = (bucket_min, level)
            elif not self._vix_by_min or bucket_min > self._vix_by_min[-1][0]:
                self._vix_by_min.append((bucket_min, level))

    def _vix_features(self, now_sec: int) -> tuple[float, float, float]:
        cur_min = now_sec // 60
        with self._vix_lock:
            level = self._latest_vix_level
            hist = list(self._vix_by_min)
        if level < 1.0 or not hist:
            return 0.0, 0.0, 0.0

        def _ago_min(delta_min: int) -> float:
            target = cur_min - delta_min
            ref = 0.0
            for bm, val in hist:
                if bm <= target:
                    ref = val
            return math.log(max(level, 1.0) / max(ref, 1.0)) * 100.0 if ref >= 1.0 else 0.0

        return level, _ago_min(15), _ago_min(60)

    def _leg_snapshot(self, contract: OptionContract, q: Tick) -> SensexLegSnapshot:
        return SensexLegSnapshot(
            option_type=contract.option_type,
            strike_inr=contract.strike_paise / 100.0,
            ltp_paise=q.ltp_paise,
            bid_paise=q.bid_paise,
            ask_paise=q.ask_paise,
            open_interest=q.open_interest,
            volume=q.volume,
            vwap_paise=q.vwap_paise,
            depth5_bid_qty=sum(lvl.qty for lvl in q.bids),
            depth5_ask_qty=sum(lvl.qty for lvl in q.asks),
        )

    def _trading_dte(self, expiry: date) -> int:
        if expiry <= self._trade_date:
            return 0
        cnt = 0
        cur = self._trade_date
        while cur < expiry:
            cur += timedelta(days=1)
            if cur.weekday() < 5 and cur not in DEFAULT_BSE_TRADING_HOLIDAYS:
                cnt += 1
        return cnt

    def _build_chain_wall_snaps(
        self, expiry: str, spot_inr: float, ts_ns: int
    ) -> tuple[SensexLegSnapshot, ...]:
        if spot_inr <= 0.0:
            return ()
        snaps: list[SensexLegSnapshot] = []
        for tok, q in self._quotes.items():
            if self._is_quote_stale(ts_ns, q.ts_ns) or q.ltp_paise <= 0:
                continue
            contract = self._master.get_by_token(tok)
            if contract is None or contract.expiry != expiry:
                continue
            strike_inr = contract.strike_paise / 100.0
            if abs(strike_inr - spot_inr) / spot_inr <= 0.025:
                snaps.append(self._leg_snapshot(contract, q))
        return tuple(snaps)

    def _update_intraday_analytics(self, tick: Tick) -> None:
        if tick.ltp_paise <= 0:
            return
        self._intraday_sm_state = self._intraday_sm.on_tick(
            self._intraday_sm_state, tick.ist_sec_of_day
        )
        done_1m, done_5m = self._intraday_bars.ingest_spot_tick(
            tick.ltp_paise / 100.0, tick.ist_sec_of_day
        )
        if done_5m is not None:
            self._score_intraday_snapshot(done_5m, tick.ist_sec_of_day)
        if done_1m is not None and self._ml_store is not None:
            self._maybe_log_mode3_snapshot(tick, done_1m.bucket_min)

    def _score_intraday_snapshot(self, snap: IntradayFeatureSnapshot, now_sec: int) -> None:
        if self._intraday_gate_mode == "off" or self._intraday_gate_model is None:
            return
        if not (560 <= snap.tod_min <= 790) or snap.has_gap or (now_sec - snap.tod_min * 60) > 120:
            self._last_intraday_decision = None
            self._last_intraday_tod_min = -1
            return
        if snap.or5_range_bps <= 0.0:
            logger.warning(
                "Intraday 2h bar tod_min=%d missing opening OR5 (mid-day restart); "
                "clearing decision",
                snap.tod_min,
            )
            self._last_intraday_decision = None
            self._last_intraday_tod_min = -1
            return
        vix_lvl, v15, v1h = self._vix_features(now_sec)
        try:
            dec = score_intraday_bar(
                self._intraday_gate_model,
                snap,
                self._trade_date,
                vix_level=vix_lvl,
                vix_chg_15m=v15,
                vix_chg_1h=v1h,
                ewma_state=self._intraday_ewma,
                daily_ctx=self._intraday_daily_ctx,
                cutoff=self._intraday_gate_cutoff,
            )
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            self._last_intraday_decision = None
            self._last_intraday_tod_min = -1
            logger.warning("Intraday 2h gate scoring failed: %s", exc)
            return
        self._last_intraday_decision = dec
        self._last_intraday_tod_min = snap.tod_min
        logger.info(
            "intraday_2h_gate mode=%s tod=%d allow=%s p=%.3f p0=%.3f sigma_2h=%.1fbps "
            "bias=%+.3f reason=%s er15=%.2f vr5=%.2f",
            self._intraday_gate_mode,
            snap.tod_min,
            dec.allow_trade,
            dec.p_move,
            dec.p_barrier_prior,
            dec.sigma_2h_pred_bps,
            dec.ewma_bias,
            dec.reason,
            snap.shadow_1m.er_15m,
            snap.shadow_1m.vr_5m,
        )

    def _eval_stage2_for_pair(
        self,
        ce: OptionContract,
        pe: OptionContract,
        ce_q: Tick,
        pe_q: Tick,
        qty_per_leg: int,
        spot_tick: Tick,
    ) -> Stage2GateDecision:
        try:
            exp_d = date.fromisoformat(ce.expiry)
            cal_dte = max(0, (exp_d - self._trade_date).days)
            t_dte = self._trading_dte(exp_d)
        except ValueError:
            cal_dte = 0
            t_dte = 0
        rem_hr = max(1.0 / 60.0, (15 * 3600 + 30 * 60 - spot_tick.ist_sec_of_day) / 3600.0)
        t_years = (cal_dte * 24.0 + rem_hr) / (365.0 * 24.0)
        ce_snap = self._leg_snapshot(ce, ce_q)
        pe_snap = self._leg_snapshot(pe, pe_q)
        spot_inr = spot_tick.ltp_paise / 100.0
        cur_min = spot_tick.ist_sec_of_day // 60
        wall_key = (ce.expiry, cur_min)
        if wall_key != self._last_wall_update_key or self._last_wall_state is None:
            tracker = self._wall_trackers.setdefault(ce.expiry, SensexWallTracker())
            chain_snaps = self._build_chain_wall_snaps(ce.expiry, spot_inr, spot_tick.ts_ns)
            wall = tracker.update(
                spot_tick.ist_sec_of_day,
                spot_inr,
                chain_snaps if chain_snaps else (ce_snap, pe_snap),
                t_years,
            )
            self._last_wall_update_key = wall_key
            self._last_wall_state = wall
        else:
            wall = self._last_wall_state
        vix_lvl, _, _ = self._vix_features(spot_tick.ist_sec_of_day)
        sigma_2h = (
            self._last_intraday_decision.sigma_2h_pred_bps
            if self._last_intraday_decision is not None
            else 0.0
        )
        return evaluate_stage2_gate(
            spot_inr=spot_inr,
            ce_leg=ce_snap,
            pe_leg=pe_snap,
            t_years=t_years,
            dte=t_dte,
            qty_per_leg=max(qty_per_leg, ce.lot_size),
            costs=self._costs,
            sigma_2h_pred_bps=sigma_2h,
            tod_2h_var_share=compute_tod_2h_var_share(cur_min),
            vix_level=vix_lvl,
            wall=wall,
            max_dte=self._stage2_max_dte,
            min_vrp_ratio=self._stage2_min_vrp_ratio,
            max_spread_pct=self._stage2_max_spread_pct,
            lot_size=ce.lot_size,
            freeze_qty=ce.freeze_qty,
        )

    def _check_intraday_and_stage2(
        self,
        ce: OptionContract,
        pe: OptionContract,
        ce_q: Tick,
        pe_q: Tick,
        lots: int,
        spot_tick: Tick,
    ) -> bool:
        if self._intraday_gate_mode == "enforce":
            dec = self._last_intraday_decision
            if dec is None or not dec.allow_trade or self._last_intraday_tod_min < 0:
                return False
            age_sec = spot_tick.ist_sec_of_day - self._last_intraday_tod_min * 60
            if not (0 <= age_sec < 360):
                return False
            if not self._intraday_sm.can_enter(self._intraday_sm_state, spot_tick.ist_sec_of_day):
                return False
        if self._stage2_mode == "off":
            return True
        cur_min = spot_tick.ist_sec_of_day // 60
        # Always evaluate 2-leg Stage-2 fresh against current bid/ask/lots (wall scan stays 1/min).
        s2 = self._eval_stage2_for_pair(ce, pe, ce_q, pe_q, lots * ce.lot_size, spot_tick)
        self._last_stage2_decision = s2
        log_sig = (s2.allow_trade, s2.reason, cur_min)
        if log_sig != self._last_stage2_log_sig:
            self._last_stage2_log_sig = log_sig
            logger.info(
                "stage2_gate mode=%s allow=%s reason=%s vrp=%.2f spread=%.3f "
                "kappa_ce=%.2f kappa_pe=%.2f pin=%s unpin=%s cost_inr=%.2f",
                self._stage2_mode,
                s2.allow_trade,
                s2.reason,
                s2.vrp_ratio,
                s2.spread_pct,
                s2.kappa_ce,
                s2.kappa_pe,
                s2.pin_veto,
                s2.unpin_squeeze,
                s2.live_cost_paise / 100.0,
            )
        return True if self._stage2_mode == "shadow" else s2.allow_trade

    def _resolve_snapshot_pair(
        self, spot_tick: Tick
    ) -> tuple[OptionContract, OptionContract, Tick, Tick] | None:
        ce_leg, pe_leg = self._state.ce_leg, self._state.pe_leg
        ce_c = ce_leg.contract if ce_leg is not None else None
        pe_c = pe_leg.contract if pe_leg is not None else None
        if ce_c is None or pe_c is None:
            try:
                exp = self._master.select_expiry(
                    self._trade_date, self._cfg.min_dte, self._cfg.max_dte
                )
                ltp_m, ba_m = self._fresh_entry_quote_maps(spot_tick.ts_ns)
                if not ltp_m:
                    return None
                ce_c, pe_c = self._select_entry_pair(exp, spot_tick, ltp_m, ba_m)
            except (LookupError, ValueError):
                return None
        ce_q = self._quotes.get(ce_c.token)
        pe_q = self._quotes.get(pe_c.token)
        if (
            ce_q is None
            or pe_q is None
            or self._is_quote_stale(spot_tick.ts_ns, ce_q.ts_ns)
            or self._is_quote_stale(spot_tick.ts_ns, pe_q.ts_ns)
        ):
            return None
        return ce_c, pe_c, ce_q, pe_q

    def _maybe_log_mode3_snapshot(self, spot_tick: Tick, bucket_min: int) -> None:
        if self._ml_store is None or bucket_min == self._last_mode3_log_min:
            return
        pair = self._resolve_snapshot_pair(spot_tick)
        if pair is None:
            return
        ce_c, pe_c, ce_q, pe_q = pair
        self._last_mode3_log_min = bucket_min
        s2 = self._eval_stage2_for_pair(
            ce_c, pe_c, ce_q, pe_q, max(self._cfg.lots, 1) * ce_c.lot_size, spot_tick
        )
        vix_lvl, _, _ = self._vix_features(spot_tick.ist_sec_of_day)
        sh = self._intraday_bars.latest_shadow_1m
        d_dec = self._last_intraday_decision
        try:
            dte_val = self._trading_dte(date.fromisoformat(ce_c.expiry))
        except ValueError:
            dte_val = 0
        close_min = bucket_min + 1
        ts_ist = (
            f"{self._trade_date.isoformat()}T{close_min // 60:02d}:{close_min % 60:02d}:00+05:30"
        )
        try:
            self._ml_store.append_mode3_snapshot(
                SensexMode3SnapshotRecord(
                    ts_ist=ts_ist,
                    trade_date=self._trade_date.isoformat(),
                    spot_paise=spot_tick.ltp_paise,
                    vix_level=vix_lvl,
                    dte=dte_val,
                    ce_symbol=ce_c.symbol,
                    pe_symbol=pe_c.symbol,
                    ce_strike_paise=ce_c.strike_paise,
                    pe_strike_paise=pe_c.strike_paise,
                    ce_bid_paise=ce_q.bid_paise,
                    ce_ask_paise=ce_q.ask_paise,
                    ce_ltp_paise=ce_q.ltp_paise,
                    ce_oi=ce_q.open_interest,
                    pe_bid_paise=pe_q.bid_paise,
                    pe_ask_paise=pe_q.ask_paise,
                    pe_ltp_paise=pe_q.ltp_paise,
                    pe_oi=pe_q.open_interest,
                    iv_ask_ce=s2.iv_ask_ce,
                    iv_ask_pe=s2.iv_ask_pe,
                    kappa_ce=s2.kappa_ce,
                    kappa_pe=s2.kappa_pe,
                    spread_pct=s2.spread_pct,
                    vrp_ratio=s2.vrp_ratio,
                    pin_veto=s2.pin_veto,
                    unpin_squeeze=s2.unpin_squeeze,
                    wall_strike_inr=s2.wall_strike_inr,
                    stage1_p_move=d_dec.p_move if d_dec is not None else 0.0,
                    stage1_sigma_2h_bps=d_dec.sigma_2h_pred_bps if d_dec is not None else 0.0,
                    stage2_allow=s2.allow_trade,
                    stage2_reason=s2.reason,
                    tod_min=close_min,
                    stage1_p_barrier_prior=d_dec.p_barrier_prior if d_dec is not None else 0.0,
                    ewma_bias=d_dec.ewma_bias if d_dec is not None else 0.0,
                    live_cost_paise=s2.live_cost_paise,
                    shadow_er_15m=sh.er_15m,
                    shadow_vr_5m=sh.vr_5m,
                    shadow_bpv_30m_bps=sh.bpv_30m_bps,
                )
            )
        except OSError as exc:
            logger.warning("Failed appending Sensex mode=3 snapshot: %s", exc)

    def _check_joint_dip_ready(
        self,
        ce: OptionContract,
        pe: OptionContract,
        ce_q: Tick,
        pe_q: Tick,
        spot_tick: Tick,
    ) -> bool:
        roll_cfg = self._cfg.premium_roll
        if self._roll_coord is None or roll_cfg is None or roll_cfg.joint_dip_mode != "rebound":
            return True
        ce_ask = ce_q.ask_paise if ce_q.ask_paise > 0 else ce_q.ltp_paise
        pe_ask = pe_q.ask_paise if pe_q.ask_paise > 0 else pe_q.ltp_paise
        self._joint_dip, enter_now = update_joint_dip(
            self._joint_dip,
            ce.token,
            pe.token,
            ce_ask,
            pe_ask,
            roll_cfg,
            now_ist_sec=spot_tick.ist_sec_of_day,
            entry_end_sec=self._cfg.entry_end_sec,
        )
        return enter_now

    def _handle_spot_tick(self, tick: Tick) -> None:
        if not self._entry_allowed(tick):
            return
        try:
            intents = self._try_build_spot_entry(tick)
        except BrokerAuthError as exc:
            self._try_refresh_auth()
            logger.warning("Entry skipped on auth error: %s", exc)
            return
        except (
            LookupError,
            ValueError,
            BrokerTransientError,
            BrokerRateLimitError,
            BrokerStaticIpError,
        ) as exc:
            logger.warning("Entry skipped on tick: %s", exc)
            return

        if intents:
            prev_legs = self._snapshot_open_legs()
            self._dispatch_resilient(self._state, intents, tick.ts_ns, prev_legs=prev_legs)

    def _is_quote_stale(self, now_ns: int, quote_ts_ns: int) -> bool:
        if quote_ts_ns <= 0 or now_ns < quote_ts_ns:
            return True
        return (now_ns - quote_ts_ns) > self._risk_cfg.quote_max_age_ns

    def _stamp_closed_ist_sec(self, prev_phase: StranglePhase) -> None:
        if (
            self._state.phase is StranglePhase.CLOSED
            and prev_phase is not StranglePhase.CLOSED
            and self._last_ist_sec >= 0
        ):
            self._state = replace(self._state, last_closed_ist_sec=self._last_ist_sec)
            if prev_phase in (
                StranglePhase.ACTIVE_BOTH,
                StranglePhase.CE_STOPPED_PE_ACTIVE,
                StranglePhase.PE_STOPPED_CE_ACTIVE,
                StranglePhase.EXITING,
            ):
                self._intraday_sm_state = self._intraday_sm.on_exit(
                    self._intraday_sm_state, self._last_ist_sec
                )
            elif prev_phase is StranglePhase.ENTERING:
                self._intraday_sm_state = self._intraday_sm.on_cancel_pending(
                    self._intraday_sm_state
                )
        elif (
            self._state.phase is StranglePhase.ACTIVE_BOTH
            and prev_phase is not StranglePhase.ACTIVE_BOTH
        ):
            self._sync_intraday_on_fill()

    def _cancel_unfilled_siblings_if_exiting(
        self,
        prev_legs: Mapping[OptionType, LegPosition],
        ts_ns: int,
    ) -> None:
        if self._roll_state is None and self._pair_state is None:
            return
        entered_exit_or_closed = any(
            prev_legs.get(side) is not None
            and prev_legs[side].status is not LegStatus.CLOSED
            and cur is not None
            and (
                cur.status is LegStatus.CLOSED
                or (
                    prev_legs[side].status is LegStatus.OPEN
                    and cur.status is LegStatus.EXIT_PENDING
                )
            )
            for side, cur in (
                (OptionType.CE, self._state.ce_leg),
                (OptionType.PE, self._state.pe_leg),
            )
        )
        if entered_exit_or_closed:
            self._cancel_dynamic_pair_on_kill(ts_ns, reason="ORPHAN_UNWIND")
            self._cancel_roll_pair_on_kill(ts_ns, reason="ORPHAN_UNWIND")

    def _apply_order_update(self, update: OrderUpdate) -> None:
        if update.filled_qty > 0:
            self._last_funds_ns = 0
        if self._pair_coord is not None and self._is_pair_order_id(update.order_id):
            self._handle_pair_update(update)
            return
        if (
            self._roll_coord is not None
            and self._roll_state is not None
            and self._roll_coord.owns_order_id(self._roll_state, update.order_id)
        ):
            self._handle_roll_pair_update(update)
            return
        prev_phase = self._state.phase
        prev_legs = self._snapshot_open_legs()
        self._state, followups = self._engine.on_order_update(self._state, update)
        self._stamp_closed_ist_sec(prev_phase)
        if followups:
            self._dispatch_resilient(self._state, followups, update.ts_ns, prev_legs=prev_legs)
        self._cancel_unfilled_siblings_if_exiting(prev_legs, update.ts_ns)

    def _persist_structural_change(self, prev_state: StrangleState) -> None:
        if self._state is prev_state:
            return
        stag_crossed = (
            prev_state.max_spot_move_bps < self._cfg.stagnation_min_spot_move_bps
            and self._state.max_spot_move_bps >= self._cfg.stagnation_min_spot_move_bps
        )
        structural = (
            self._state.phase is not prev_state.phase
            or self._state.trades_today != prev_state.trades_today
            or self._state.realized_pnl_paise != prev_state.realized_pnl_paise
            or stag_crossed
            or _leg_sig(self._state.ce_leg) != _leg_sig(prev_state.ce_leg)
            or _leg_sig(self._state.pe_leg) != _leg_sig(prev_state.pe_leg)
        )
        if structural:
            if self._store is not None:
                self._save_state(self._state)
            has_closed_leg = (
                self._state.ce_leg is not None and self._state.ce_leg.status is LegStatus.CLOSED
            ) or (self._state.pe_leg is not None and self._state.pe_leg.status is LegStatus.CLOSED)
            if self._ledger is not None and has_closed_leg:
                try:
                    self._ledger.record_strangle_state(
                        self._state, self._costs, mode=self._ledger_mode
                    )
                except OSError as exc:
                    self._health.record_alert(f"LEDGER_WRITE_FAILED: {exc}")
                    logger.error("Failed persisting closed leg to ledger: %s", exc)
            if (
                self._state.phase is StranglePhase.CLOSED
                and prev_state.phase is not StranglePhase.CLOSED
            ):
                self._record_ml_trade_outcome(self._state)


def _leg_sig(leg: LegPosition | None) -> tuple[object, ...]:
    if leg is None:
        return ()
    return (
        leg.status,
        leg.qty,
        leg.entry_order_id,
        leg.entry_tag,
        leg.sl_order_id,
        leg.sl_tag,
        leg.sl_trigger_paise,
        leg.sl_triggered,
        leg.exit_order_id,
        leg.exit_tag,
        leg.exit_retries,
        leg.exit_reason,
        leg.pending_cancel_order_id,
        leg.entry_filled_qty,
        leg.sl_filled_qty,
        leg.exit_filled_qty,
    )
