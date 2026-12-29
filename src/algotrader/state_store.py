from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from typing import TypedDict

from algotrader.config import CostConfig, StrategyConfig
from algotrader.costs import compute_order_charges_paise, compute_sl_limit_paise, round_to_tick
from algotrader.dynamic_pair import DynamicPairState, pair_from_dict, pair_to_dict
from algotrader.limit_ladder import select_ladder_price_paise
from algotrader.models import (
    ExitReason,
    IntentType,
    LegPosition,
    LegStatus,
    OptionContract,
    OptionType,
    OrderIntent,
    OrderType,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
)
from algotrader.move_gate import LiveGateDecision
from algotrader.premium_roll_pair import RollPairState, roll_pair_from_dict, roll_pair_to_dict


class OrderBookRow(TypedDict, total=False):
    orderid: str
    status: str
    filledshares: str | int
    averageprice: str | float | int


_MAX_STATE_FILE_BYTES = 16 * 1024 * 1024
_BLOCKING_EXIT_REASONS = (
    ExitReason.ORPHAN_UNWIND,
    ExitReason.SL_REJECTED_EXIT,
    ExitReason.KILL_SWITCH,
)


def _safe_exit_pricing(
    leg: LegPosition,
    strategy_config: StrategyConfig,
) -> tuple[OrderType, int] | None:
    if strategy_config.allow_raw_market_orders:
        return OrderType.MARKET, 0
    ref_px = (
        leg.sl_limit_paise or leg.entry_price_paise or leg.highest_ltp_paise or leg.sl_trigger_paise
    )
    if ref_px <= 0:
        return None
    return select_ladder_price_paise(
        Side.SELL,
        ref_px,
        leg.exit_ladder_step,
        leg.contract.tick_size_paise,
        strategy_config.limit_ladder,
        is_entry=False,
    )


def _atomic_replace(tmp_path: Path, target: Path) -> None:
    for attempt in range(5):
        try:
            os.replace(tmp_path, target)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


_GATE_REQUIRED_KEYS = (
    "trade_date",
    "threshold_bps",
    "cutoff",
    "p_move",
    "expected_excursion_bps",
    "allow_trade",
    "train_days",
    "reason",
)


def _is_strict_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: object) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _validate_gate_numeric_fields(
    raw: Mapping[str, object],
) -> tuple[int, int, float, float, float]:
    thr, train_days = raw["threshold_bps"], raw["train_days"]
    cutoff_raw, p_raw, exp_raw = raw["cutoff"], raw["p_move"], raw["expected_excursion_bps"]
    if not (
        _is_strict_int(thr)
        and int(str(thr)) > 0
        and _is_strict_int(train_days)
        and int(str(train_days)) >= 0
    ):
        raise ValueError("Invalid persisted gate integer bounds")
    if not all(_is_finite_number(v) for v in (cutoff_raw, p_raw, exp_raw)):
        raise ValueError("Non-finite persisted gate float field")
    cutoff, p_move, exp_bps = float(str(cutoff_raw)), float(str(p_raw)), float(str(exp_raw))
    if not (0.0 < cutoff < 1.0 and 0.0 <= p_move <= 1.0 and exp_bps >= 0.0):
        raise ValueError("Persisted gate float field out of valid bounds")
    return int(str(thr)), int(str(train_days)), cutoff, p_move, exp_bps


def _parse_gate_decision(raw: object, trade_date: date) -> LiveGateDecision | None:
    if not isinstance(raw, Mapping):
        raise ValueError("Persisted gate decision root must be a JSON object")
    missing = [k for k in _GATE_REQUIRED_KEYS if k not in raw]
    if missing:
        raise ValueError(f"Persisted gate decision missing keys: {missing}")
    schema_ver = raw.get("schema_version", 1)
    if not _is_strict_int(schema_ver) or int(str(schema_ver)) != 1:
        raise ValueError(f"Unsupported gate decision schema_version={schema_ver!r}")
    if not isinstance(raw["trade_date"], str):
        raise ValueError("Persisted gate trade_date must be a string")
    dec_date = date.fromisoformat(raw["trade_date"])
    if dec_date != trade_date:
        return None
    if not isinstance(raw["allow_trade"], bool) or not isinstance(raw["reason"], str):
        raise ValueError("Persisted gate allow_trade must be bool and reason must be str")
    thr, train_days, cutoff, p_move, exp_bps = _validate_gate_numeric_fields(raw)
    q50_raw = raw.get("q50_excursion_bps", 0.0)
    q90_raw = raw.get("q90_excursion_bps", 0.0)
    q50 = float(str(q50_raw)) if q50_raw is not None else 0.0
    q90 = float(str(q90_raw)) if q90_raw is not None else 0.0
    return LiveGateDecision(
        trade_date=dec_date,
        threshold_bps=thr,
        cutoff=cutoff,
        p_move=p_move,
        expected_excursion_bps=exp_bps,
        allow_trade=raw["allow_trade"],
        train_days=train_days,
        reason=raw["reason"],
        q50_excursion_bps=q50 if math.isfinite(q50) and q50 >= 0.0 else 0.0,
        q90_excursion_bps=q90 if math.isfinite(q90) and q90 >= 0.0 else 0.0,
    )


def _sl_variety_from_row(row: Mapping[str, object] | None) -> OrderVariety:
    if row is None:
        return OrderVariety.STOPLOSS
    var_str = str(row.get("variety") or "STOPLOSS").strip().upper()
    return OrderVariety.NORMAL if var_str == "NORMAL" else OrderVariety.STOPLOSS


def _safe_float(raw: object) -> float:
    if raw is None or raw == "" or isinstance(raw, bool):
        return 0.0
    val = float(str(raw))
    return val if math.isfinite(val) else 0.0


def _safe_int(raw: object) -> int:
    if raw is None or raw == "" or isinstance(raw, bool):
        return 0
    val = float(str(raw))
    if not math.isfinite(val) or val < 0:
        return 0
    return round(val)


def _contract_from_dict(raw: Mapping[str, object]) -> OptionContract:
    symbol = str(raw["symbol"]).strip()
    token = str(raw["token"]).strip()
    exchange = str(raw.get("exchange", "BFO")).strip().upper()
    lot_size = int(str(raw["lot_size"]))
    tick_size_paise = int(str(raw["tick_size_paise"]))
    freeze_qty = int(str(raw.get("freeze_qty", 1000)))
    strike_paise = int(str(raw["strike_paise"]))
    if (
        not symbol
        or not token
        or exchange != "BFO"
        or lot_size <= 0
        or tick_size_paise <= 0
        or freeze_qty < lot_size
        or strike_paise <= 0
    ):
        raise ValueError("Invalid persisted BFO contract invariants")
    return OptionContract(
        symbol=symbol,
        token=token,
        expiry=str(raw["expiry"]),
        strike_paise=strike_paise,
        option_type=OptionType(str(raw["option_type"])),
        lot_size=lot_size,
        tick_size_paise=tick_size_paise,
        exchange=exchange,
        freeze_qty=freeze_qty,
    )


def _leg_from_dict(raw: Mapping[str, object] | None) -> LegPosition | None:
    if raw is None:
        return None
    contract_raw = raw["contract"]
    if not isinstance(contract_raw, Mapping):
        raise ValueError("Invalid persisted contract payload")
    exit_reason_raw = raw.get("exit_reason")
    pending_cancel_reason_raw = raw.get("pending_cancel_reason")
    qty = int(str(raw["qty"]))
    entry_price_paise = int(str(raw["entry_price_paise"]))
    exit_price_paise = int(str(raw["exit_price_paise"]))
    highest_ltp_paise = int(str(raw["highest_ltp_paise"]))
    sl_trigger = int(str(raw["sl_trigger_paise"]))
    sl_limit = int(str(raw["sl_limit_paise"]))
    exit_retries = int(str(raw.get("exit_retries", 0)))
    closed_exit_qty = int(str(raw.get("closed_exit_qty", 0)))
    closed_exit_value_paise = int(str(raw.get("closed_exit_value_paise", 0)))
    if (
        qty < 0
        or entry_price_paise < 0
        or exit_price_paise < 0
        or highest_ltp_paise < 0
        or sl_trigger < 0
        or sl_limit < 0
        or exit_retries < 0
        or closed_exit_qty < 0
        or closed_exit_value_paise < 0
        or (sl_trigger > 0 and sl_limit > sl_trigger)
    ):
        raise ValueError("Invalid persisted leg invariants")
    return LegPosition(
        contract=_contract_from_dict(contract_raw),
        qty=qty,
        status=LegStatus(str(raw["status"])),
        entry_order_id=str(raw["entry_order_id"]) if raw.get("entry_order_id") else None,
        entry_price_paise=entry_price_paise,
        highest_ltp_paise=highest_ltp_paise,
        sl_order_id=str(raw["sl_order_id"]) if raw.get("sl_order_id") else None,
        sl_trigger_paise=sl_trigger,
        sl_limit_paise=sl_limit,
        sl_breached_ts_ns=int(str(raw.get("sl_breached_ts_ns", -1))),
        sl_triggered=bool(raw.get("sl_triggered", False)),
        exit_order_id=str(raw["exit_order_id"]) if raw.get("exit_order_id") else None,
        exit_price_paise=exit_price_paise,
        exit_reason=ExitReason(str(exit_reason_raw)) if exit_reason_raw else None,
        trail_active=bool(raw.get("trail_active", False)),
        exit_retries=exit_retries,
        closed_exit_qty=closed_exit_qty,
        closed_exit_value_paise=closed_exit_value_paise,
        exit_order_is_limit=bool(raw.get("exit_order_is_limit", False)),
        entry_filled_qty=max(0, int(str(raw.get("entry_filled_qty", 0)))),
        entry_filled_value_paise=max(0, int(str(raw.get("entry_filled_value_paise", 0)))),
        sl_filled_qty=max(0, int(str(raw.get("sl_filled_qty", 0)))),
        sl_filled_value_paise=max(0, int(str(raw.get("sl_filled_value_paise", 0)))),
        exit_filled_qty=max(0, int(str(raw.get("exit_filled_qty", 0)))),
        exit_filled_value_paise=max(0, int(str(raw.get("exit_filled_value_paise", 0)))),
        entry_tag=str(raw.get("entry_tag", "")),
        sl_tag=str(raw.get("sl_tag", "")),
        exit_tag=str(raw.get("exit_tag", "")),
        pending_cancel_order_id=(
            str(raw["pending_cancel_order_id"]) if raw.get("pending_cancel_order_id") else None
        ),
        pending_cancel_sent_ns=int(str(raw.get("pending_cancel_sent_ns", -1))),
        pending_cancel_reason=(
            ExitReason(str(pending_cancel_reason_raw)) if pending_cancel_reason_raw else None
        ),
        buy_order_count=max(0, int(str(raw.get("buy_order_count", 0)))),
        sell_order_count=max(0, int(str(raw.get("sell_order_count", 0)))),
        accrued_charges_paise=max(0, int(str(raw.get("accrued_charges_paise", 0)))),
        entry_ladder_step=max(0, int(str(raw.get("entry_ladder_step", 0)))),
        entry_order_sent_ns=int(str(raw.get("entry_order_sent_ns", -1))),
        exit_ladder_step=max(0, int(str(raw.get("exit_ladder_step", 0)))),
        exit_order_sent_ns=int(str(raw.get("exit_order_sent_ns", -1))),
        lowest_ltp_paise=max(0, int(str(raw.get("lowest_ltp_paise", 0)))),
        loser_tighten_active=bool(raw.get("loser_tighten_active", False)),
        loser_ref_paise=max(0, int(str(raw.get("loser_ref_paise", 0)))),
    )


class JsonStateStore:
    """Crash-safe atomic JSON persistence for StrangleState with Windows retry."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def save(self, state: StrangleState) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        body = asdict(state)
        body["schema_version"] = 1
        payload = json.dumps(body, separators=(",", ":"), allow_nan=False)
        _atomic_write_json(self._path, payload)

    def _pair_path(self) -> Path:
        return self._path.with_name(f"{self._path.stem}_pair.json")

    def save_dynamic_pair(self, pair: DynamicPairState | None) -> None:
        target = self._pair_path()
        if pair is None:
            target.unlink(missing_ok=True)
            return
        payload = json.dumps(pair_to_dict(pair), separators=(",", ":"), allow_nan=False)
        _atomic_write_json(target, payload)

    def load_dynamic_pair(self) -> DynamicPairState | None:
        target = self._pair_path()
        if not target.exists():
            return None
        if target.stat().st_size > _MAX_STATE_FILE_BYTES:
            raise ValueError(f"Pair state file {target} exceeds max size {_MAX_STATE_FILE_BYTES}")
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("Persisted dynamic pair root must be a JSON object")
        return pair_from_dict(raw)

    def _roll_pair_path(self) -> Path:
        return self._path.with_name(f"{self._path.stem}_roll_pair.json")

    def save_roll_pair(self, pair: RollPairState | None) -> None:
        target = self._roll_pair_path()
        if pair is None:
            target.unlink(missing_ok=True)
            return
        payload = json.dumps(roll_pair_to_dict(pair), separators=(",", ":"), allow_nan=False)
        _atomic_write_json(target, payload)

    def load_roll_pair(self) -> RollPairState | None:
        target = self._roll_pair_path()
        if not target.exists():
            return None
        if target.stat().st_size > _MAX_STATE_FILE_BYTES:
            raise ValueError(f"Roll pair file {target} exceeds max size {_MAX_STATE_FILE_BYTES}")
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("Persisted roll pair root must be a JSON object")
        return roll_pair_from_dict(raw)

    def _gate_path(self) -> Path:
        return self._path.with_name(f"{self._path.stem}_gate.json")

    def save_gate_decision(self, decision: LiveGateDecision) -> None:
        target = self._gate_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "schema_version": 1,
                "trade_date": decision.trade_date.isoformat(),
                "threshold_bps": decision.threshold_bps,
                "cutoff": decision.cutoff,
                "p_move": decision.p_move,
                "expected_excursion_bps": decision.expected_excursion_bps,
                "allow_trade": decision.allow_trade,
                "train_days": decision.train_days,
                "reason": decision.reason,
                "q50_excursion_bps": decision.q50_excursion_bps,
                "q90_excursion_bps": decision.q90_excursion_bps,
            },
            separators=(",", ":"),
            allow_nan=False,
        )
        fd, tmp_name = tempfile.mkstemp(
            dir=target.parent,
            prefix=f".{target.name}.{os.getpid()}.{threading.get_ident()}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            _atomic_replace(tmp_path, target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def load_gate_decision(self, trade_date: date) -> LiveGateDecision | None:
        target = self._gate_path()
        if not target.exists():
            return None
        if target.stat().st_size > _MAX_STATE_FILE_BYTES:
            raise ValueError(
                f"Gate decision file {target} exceeds max size {_MAX_STATE_FILE_BYTES}"
            )
        raw = json.loads(target.read_text(encoding="utf-8"))
        return _parse_gate_decision(raw, trade_date)

    def load(self) -> StrangleState | None:
        if not self._path.exists():
            return None
        if self._path.stat().st_size > _MAX_STATE_FILE_BYTES:
            raise ValueError(f"State file {self._path} exceeds max size {_MAX_STATE_FILE_BYTES}")
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt state file {self._path}: {exc}") from exc
        if not isinstance(raw, Mapping):
            raise ValueError("Persisted state root must be a JSON object")
        schema_ver = raw.get("schema_version", 1)
        if not _is_strict_int(schema_ver) or int(str(schema_ver)) != 1:
            raise ValueError(f"Unsupported state schema_version={schema_ver!r}")
        trades_today = int(str(raw["trades_today"]))
        spot_at_entry = int(str(raw["spot_at_entry_paise"]))
        charges_paise = int(str(raw["charges_paise"]))
        entry_ts_ns = int(str(raw["entry_ts_ns"]))
        max_spot_move_bps = int(str(raw.get("max_spot_move_bps", 0)))
        last_exit_raw = raw.get("last_exit_reason")
        if (
            trades_today < 0
            or spot_at_entry < 0
            or charges_paise < 0
            or entry_ts_ns < 0
            or max_spot_move_bps < 0
        ):
            raise ValueError("Persisted state numeric fields must be non-negative")
        return StrangleState(
            phase=StranglePhase(str(raw["phase"])),
            trade_date=str(raw["trade_date"]),
            ce_leg=_leg_from_dict(raw.get("ce_leg")),
            pe_leg=_leg_from_dict(raw.get("pe_leg")),
            spot_at_entry_paise=spot_at_entry,
            realized_pnl_paise=int(str(raw["realized_pnl_paise"])),
            charges_paise=charges_paise,
            entry_ts_ns=entry_ts_ns,
            trades_today=trades_today,
            halt_reason=str(raw.get("halt_reason", "")),
            is_expiry_day=bool(raw.get("is_expiry_day", False)),
            max_spot_move_bps=max_spot_move_bps,
            entry_epoch_ms=max(0, int(str(raw.get("entry_epoch_ms", 0)))),
            last_closed_ist_sec=int(str(raw.get("last_closed_ist_sec", -1))),
            last_exit_reason=ExitReason(str(last_exit_raw)) if last_exit_raw else None,
        )


def _atomic_write_json(target: Path, payload: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.{os.getpid()}.{threading.get_ident()}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _atomic_replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _reconcile_missing_entry_oid(
    leg: LegPosition,
    leg_side: OptionType,
    skip_cancel_orphan_sides: frozenset[OptionType],
) -> tuple[LegPosition, list[OrderIntent], int, str]:
    if leg_side in skip_cancel_orphan_sides:
        return leg, [], 0, ""
    return leg, [], 0, "ENTRY_ORDER_ID_MISSING"


def _reconcile_pending_entry(
    leg: LegPosition,
    leg_side: OptionType,
    orders_by_id: dict[str, Mapping[str, object]],
    strategy_config: StrategyConfig,
    cost_config: CostConfig,
    state_phase: StranglePhase,
    *,
    skip_cancel_orphan_sides: frozenset[OptionType] = frozenset(),
) -> tuple[LegPosition, list[OrderIntent], int, str]:
    oid = leg.entry_order_id
    if not oid:
        return _reconcile_missing_entry_oid(leg, leg_side, skip_cancel_orphan_sides)
    if oid not in orders_by_id:
        return leg, [], 0, ""

    row = orders_by_id[oid]
    status_str = str(row.get("status") or "").strip().lower()
    fill_qty = _safe_int(row.get("filledshares"))
    if status_str == "complete" or (
        status_str in ("cancelled", "rejected") and (fill_qty > 0 or leg.entry_filled_qty > 0)
    ):
        avg_px = round(_safe_float(row.get("averageprice")) * 100)
        if avg_px <= 0 and leg.entry_filled_qty > 0:
            avg_px = leg.entry_filled_value_paise // leg.entry_filled_qty
        if avg_px <= 0:
            return leg, [], 0, ""
        effective_qty = max(fill_qty, leg.entry_filled_qty) or leg.qty
        delta_qty = max(0, effective_qty - leg.entry_filled_qty)
        new_val = effective_qty * avg_px
        val_delta = (
            max(0, new_val - leg.entry_filled_value_paise) if leg.entry_filled_qty > 0 else new_val
        )
        charges = (
            compute_order_charges_paise(
                Side.BUY,
                val_delta,
                cost_config,
                include_flat_brokerage=(leg.entry_filled_qty == 0),
            )
            if delta_qty > 0
            else 0
        )
        buy_ord_cnt = max(1, leg.buy_order_count)
        if (
            state_phase in (StranglePhase.EXITING, StranglePhase.HALTED)
            or leg.exit_reason is not None
        ):
            reason = (
                ExitReason.KILL_SWITCH
                if state_phase is StranglePhase.HALTED
                else (leg.exit_reason or ExitReason.ORPHAN_UNWIND)
            )
            base_unwound = replace(
                leg,
                qty=effective_qty,
                entry_price_paise=avg_px,
                highest_ltp_paise=avg_px,
                status=LegStatus.EXIT_PENDING,
                exit_reason=reason,
                sl_breached_ts_ns=-1,
                entry_filled_qty=effective_qty,
                entry_filled_value_paise=new_val,
                buy_order_count=buy_ord_cnt,
                pending_cancel_order_id=None,
                pending_cancel_sent_ns=-1,
                pending_cancel_reason=None,
            )
            pricing = _safe_exit_pricing(base_unwound, strategy_config)
            if pricing is None:
                return base_unwound, [], charges, "MISSING_EXIT_REFERENCE_PRICE"
            exit_type, exit_px = pricing
            unwound = replace(base_unwound, exit_order_is_limit=(exit_type is OrderType.LIMIT))
            intent = OrderIntent(
                intent_type=IntentType.EMERGENCY_UNWIND,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=OrderVariety.NORMAL,
                order_type=exit_type,
                qty=effective_qty,
                price_paise=exit_px,
                reason=reason,
            )
            return unwound, [intent], charges, ""
        tick = leg.contract.tick_size_paise
        sl_trigger = round_to_tick(
            (avg_px * (10_000 - strategy_config.sl_bps)) // 10_000, tick, "down"
        )
        sl_limit = compute_sl_limit_paise(
            sl_trigger,
            strategy_config.sl_limit_buffer_bps,
            strategy_config.sl_limit_min_ticks,
            tick,
        )
        open_leg = replace(
            leg,
            qty=effective_qty,
            entry_price_paise=avg_px,
            highest_ltp_paise=avg_px,
            lowest_ltp_paise=avg_px,
            status=LegStatus.OPEN,
            sl_trigger_paise=sl_trigger,
            sl_limit_paise=sl_limit,
            sl_breached_ts_ns=-1,
            entry_filled_qty=effective_qty,
            entry_filled_value_paise=new_val,
            buy_order_count=buy_ord_cnt,
            pending_cancel_order_id=None,
            pending_cancel_sent_ns=-1,
            pending_cancel_reason=None,
        )
        intent = OrderIntent(
            intent_type=IntentType.PLACE_SL,
            leg_side=leg_side,
            contract=leg.contract,
            transaction_type=Side.SELL,
            variety=OrderVariety.STOPLOSS,
            order_type=OrderType.STOPLOSS_LIMIT,
            qty=effective_qty,
            price_paise=sl_limit,
            trigger_paise=sl_trigger,
            reason="RECONCILE_ENTRY_COMPLETE",
        )
        return open_leg, [intent], charges, ""

    if status_str in ("cancelled", "rejected"):
        if leg_side in skip_cancel_orphan_sides:
            return leg, [], 0, ""
        closed = replace(leg, qty=0, status=LegStatus.CLOSED, exit_reason=ExitReason.ORPHAN_UNWIND)
        return closed, [], 0, ""
    return leg, [], 0, ""


def _build_repair_intents(
    leg: LegPosition,
    leg_side: OptionType,
    strategy_config: StrategyConfig,
    orders_by_id: Mapping[str, Mapping[str, object]],
) -> tuple[LegPosition, list[OrderIntent]]:
    if leg.status is LegStatus.OPEN and leg.sl_order_id is None and leg.sl_trigger_paise > 0:
        return leg, [
            OrderIntent(
                intent_type=IntentType.PLACE_SL,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=OrderVariety.STOPLOSS,
                order_type=OrderType.STOPLOSS_LIMIT,
                qty=leg.qty,
                price_paise=leg.sl_limit_paise,
                trigger_paise=leg.sl_trigger_paise,
                reason="RECONCILE_MISSING_SL",
            )
        ]
    if leg.status is LegStatus.EXIT_PENDING and leg.exit_order_id is None:
        if leg.pending_cancel_order_id is not None:
            return leg, []
        if leg.sl_order_id is not None:
            sl_variety = _sl_variety_from_row(orders_by_id.get(leg.sl_order_id))
            return leg, [
                OrderIntent(
                    intent_type=IntentType.CANCEL_ORDER,
                    leg_side=leg_side,
                    contract=leg.contract,
                    transaction_type=Side.SELL,
                    variety=sl_variety,
                    order_type=(
                        OrderType.STOPLOSS_LIMIT
                        if sl_variety is OrderVariety.STOPLOSS
                        else OrderType.LIMIT
                    ),
                    qty=leg.qty,
                    order_id=leg.sl_order_id,
                    reason=leg.exit_reason or ExitReason.SL_REJECTED_EXIT,
                )
            ]
        pricing = _safe_exit_pricing(leg, strategy_config)
        if pricing is None:
            return leg, []
        exit_type, exit_px = pricing
        return replace(leg, exit_order_is_limit=(exit_type is OrderType.LIMIT)), [
            OrderIntent(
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
        ]
    return leg, []


def _reconcile_complete_exit_row(
    leg: LegPosition,
    oid: str,
    row: Mapping[str, object],
    reason: ExitReason,
    cost_config: CostConfig,
) -> tuple[LegPosition, bool, int, int]:
    fill_qty = _safe_int(row.get("filledshares"))
    avg_px = round(_safe_float(row.get("averageprice")) * 100)
    if avg_px <= 0:
        return leg, False, 0, 0
    is_sl = oid == leg.sl_order_id
    already = leg.sl_filled_qty if is_sl else leg.exit_filled_qty
    prev_val = leg.sl_filled_value_paise if is_sl else leg.exit_filled_value_paise
    if fill_qty > 0:
        delta_qty = max(0, fill_qty - already)
    else:
        delta_qty = max(0, leg.qty) if already == 0 else 0
    effective_qty = min(delta_qty, leg.qty) if delta_qty > 0 else 0
    remaining_after = leg.qty - effective_qty
    if fill_qty > 0 and remaining_after > 0 and effective_qty <= 0:
        return leg, False, 0, 0
    new_ord_qty = already + effective_qty
    new_ord_val = (
        fill_qty * avg_px
        if (fill_qty > 0 and fill_qty == new_ord_qty)
        else prev_val + effective_qty * avg_px
    )
    val_delta = (new_ord_val - prev_val) if effective_qty > 0 else 0
    pnl_delta = val_delta - effective_qty * leg.entry_price_paise
    charges = (
        compute_order_charges_paise(
            Side.SELL, max(0, val_delta), cost_config, include_flat_brokerage=(already == 0)
        )
        if effective_qty > 0
        else 0
    )
    new_sell_cnt = leg.sell_order_count + (1 if (effective_qty > 0 and already == 0) else 0)
    cum_qty = leg.closed_exit_qty + effective_qty
    cum_val = leg.closed_exit_value_paise + val_delta
    if fill_qty > 0 and remaining_after > 0:
        updated = replace(
            leg,
            qty=remaining_after,
            exit_price_paise=cum_val // cum_qty if cum_qty > 0 else avg_px,
            closed_exit_qty=cum_qty,
            closed_exit_value_paise=cum_val,
            sl_order_id=None if is_sl else leg.sl_order_id,
            sl_tag="" if is_sl else leg.sl_tag,
            exit_order_id=None if not is_sl else leg.exit_order_id,
            exit_tag="" if not is_sl else leg.exit_tag,
            exit_order_is_limit=False if not is_sl else leg.exit_order_is_limit,
            exit_order_sent_ns=-1 if not is_sl else leg.exit_order_sent_ns,
            # Reset per-order cumulative trackers when retiring a finished partial order ID.
            sl_filled_qty=0 if is_sl else leg.sl_filled_qty,
            sl_filled_value_paise=0 if is_sl else leg.sl_filled_value_paise,
            exit_filled_qty=0 if not is_sl else leg.exit_filled_qty,
            exit_filled_value_paise=0 if not is_sl else leg.exit_filled_value_paise,
            sell_order_count=new_sell_cnt,
        )
        return updated, False, pnl_delta, charges
    closed = replace(
        leg,
        qty=cum_qty,
        status=LegStatus.CLOSED,
        exit_order_id=oid,
        exit_price_paise=cum_val // cum_qty if cum_qty > 0 else avg_px,
        exit_reason=reason,
        sl_order_id=None,
        closed_exit_qty=cum_qty,
        closed_exit_value_paise=cum_val,
        exit_order_is_limit=False,
        exit_order_sent_ns=-1,
        sl_filled_qty=new_ord_qty if is_sl else leg.sl_filled_qty,
        sl_filled_value_paise=new_ord_val if is_sl else leg.sl_filled_value_paise,
        exit_filled_qty=new_ord_qty if not is_sl else leg.exit_filled_qty,
        exit_filled_value_paise=new_ord_val if not is_sl else leg.exit_filled_value_paise,
        pending_cancel_order_id=None,
        sell_order_count=new_sell_cnt,
    )
    return closed, True, pnl_delta, charges


def _reconcile_cancelled_exit_row(
    leg: LegPosition,
    leg_side: OptionType,
    oid: str,
    row: Mapping[str, object],
    reason: ExitReason,
    cost_config: CostConfig,
) -> tuple[LegPosition, list[OrderIntent], bool, int, int]:
    fill_qty = _safe_int(row.get("filledshares"))
    is_sl = oid == leg.sl_order_id
    already = leg.sl_filled_qty if is_sl else leg.exit_filled_qty
    prev_val = leg.sl_filled_value_paise if is_sl else leg.exit_filled_value_paise
    delta_fill = max(0, fill_qty - already)
    if delta_fill <= 0:
        cleared = (
            replace(
                leg,
                sl_order_id=None,
                sl_tag="",
                sl_filled_qty=0,
                sl_filled_value_paise=0,
                pending_cancel_order_id=None
                if leg.pending_cancel_order_id == oid
                else leg.pending_cancel_order_id,
            )
            if is_sl
            else replace(
                leg,
                exit_order_id=None,
                exit_tag="",
                exit_order_is_limit=False,
                exit_order_sent_ns=-1,
                exit_filled_qty=0,
                exit_filled_value_paise=0,
                pending_cancel_order_id=None
                if leg.pending_cancel_order_id == oid
                else leg.pending_cancel_order_id,
            )
        )
        return cleared, [], False, 0, 0
    avg_px = round(_safe_float(row.get("averageprice")) * 100)
    if avg_px <= 0:
        return leg, [], False, 0, 0
    partial_qty = min(delta_fill, leg.qty)
    new_ord_qty = already + partial_qty
    new_ord_val = fill_qty * avg_px if fill_qty == new_ord_qty else prev_val + partial_qty * avg_px
    val_delta = max(0, new_ord_val - prev_val)
    pnl_delta = val_delta - partial_qty * leg.entry_price_paise
    charges = compute_order_charges_paise(
        Side.SELL, val_delta, cost_config, include_flat_brokerage=(already == 0)
    )
    new_sell_cnt = leg.sell_order_count + (1 if already == 0 else 0)
    remaining = leg.qty - partial_qty
    cum_qty = leg.closed_exit_qty + partial_qty
    cum_val = leg.closed_exit_value_paise + val_delta
    if remaining <= 0:
        closed = replace(
            leg,
            qty=cum_qty,
            status=LegStatus.CLOSED,
            exit_order_id=oid,
            exit_price_paise=cum_val // cum_qty if cum_qty > 0 else avg_px,
            exit_reason=reason,
            sl_order_id=None,
            closed_exit_qty=cum_qty,
            closed_exit_value_paise=cum_val,
            exit_order_is_limit=False,
            exit_order_sent_ns=-1,
            sl_filled_qty=new_ord_qty if is_sl else leg.sl_filled_qty,
            sl_filled_value_paise=new_ord_val if is_sl else leg.sl_filled_value_paise,
            exit_filled_qty=new_ord_qty if not is_sl else leg.exit_filled_qty,
            exit_filled_value_paise=new_ord_val if not is_sl else leg.exit_filled_value_paise,
            pending_cancel_order_id=None,
            sell_order_count=new_sell_cnt,
        )
        return closed, [], True, pnl_delta, charges
    other_oid = leg.exit_order_id if is_sl else leg.sl_order_id
    updated = replace(
        leg,
        qty=remaining,
        exit_price_paise=cum_val // cum_qty if cum_qty > 0 else avg_px,
        closed_exit_qty=cum_qty,
        closed_exit_value_paise=cum_val,
        sl_order_id=None if is_sl else leg.sl_order_id,
        sl_tag="" if is_sl else leg.sl_tag,
        exit_order_id=None if not is_sl else leg.exit_order_id,
        exit_tag="" if not is_sl else leg.exit_tag,
        exit_order_is_limit=False if not is_sl else leg.exit_order_is_limit,
        exit_order_sent_ns=-1 if not is_sl else leg.exit_order_sent_ns,
        # Reset per-order cumulative trackers when retiring a cancelled partial order ID.
        sl_filled_qty=0 if is_sl else leg.sl_filled_qty,
        sl_filled_value_paise=0 if is_sl else leg.sl_filled_value_paise,
        exit_filled_qty=0 if not is_sl else leg.exit_filled_qty,
        exit_filled_value_paise=0 if not is_sl else leg.exit_filled_value_paise,
        pending_cancel_order_id=(
            other_oid
            if other_oid is not None
            else (None if leg.pending_cancel_order_id == oid else leg.pending_cancel_order_id)
        ),
        sell_order_count=new_sell_cnt,
    )
    other_is_exit = oid == leg.sl_order_id
    cancel_order_type = (
        (OrderType.LIMIT if leg.exit_order_is_limit else OrderType.MARKET)
        if other_is_exit
        else OrderType.STOPLOSS_LIMIT
    )
    cancel_intents = (
        [
            OrderIntent(
                intent_type=IntentType.CANCEL_ORDER,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=OrderVariety.NORMAL if other_is_exit else OrderVariety.STOPLOSS,
                order_type=cancel_order_type,
                qty=remaining + partial_qty,
                order_id=other_oid,
                reason="RESIZE_AFTER_PARTIAL",
            )
        ]
        if other_oid is not None
        else []
    )
    return updated, cancel_intents, False, pnl_delta, charges


def _reconcile_partial_open_exit_row(
    leg: LegPosition,
    oid: str,
    row: Mapping[str, object],
    reason: ExitReason,
    cost_config: CostConfig,
) -> tuple[LegPosition, bool, int, int]:
    fill_qty = _safe_int(row.get("filledshares"))
    is_sl = oid == leg.sl_order_id
    already = leg.sl_filled_qty if is_sl else leg.exit_filled_qty
    prev_val = leg.sl_filled_value_paise if is_sl else leg.exit_filled_value_paise
    delta_fill = max(0, fill_qty - already)
    avg_px = round(_safe_float(row.get("averageprice")) * 100)
    if delta_fill <= 0 or avg_px <= 0:
        return leg, False, 0, 0
    partial_qty = min(delta_fill, leg.qty)
    new_ord_qty = already + partial_qty
    new_ord_val = fill_qty * avg_px if fill_qty == new_ord_qty else prev_val + partial_qty * avg_px
    val_delta = max(0, new_ord_val - prev_val)
    pnl_delta = val_delta - partial_qty * leg.entry_price_paise
    charges = compute_order_charges_paise(
        Side.SELL, val_delta, cost_config, include_flat_brokerage=(already == 0)
    )
    new_sell_cnt = leg.sell_order_count + (1 if already == 0 else 0)
    remaining = leg.qty - partial_qty
    cum_qty = leg.closed_exit_qty + partial_qty
    cum_val = leg.closed_exit_value_paise + val_delta
    if remaining <= 0:
        closed = replace(
            leg,
            qty=cum_qty,
            status=LegStatus.CLOSED,
            exit_order_id=oid,
            exit_price_paise=cum_val // cum_qty if cum_qty > 0 else avg_px,
            exit_reason=reason,
            sl_order_id=None,
            closed_exit_qty=cum_qty,
            closed_exit_value_paise=cum_val,
            exit_order_is_limit=False,
            exit_order_sent_ns=-1,
            sl_filled_qty=new_ord_qty if is_sl else leg.sl_filled_qty,
            sl_filled_value_paise=new_ord_val if is_sl else leg.sl_filled_value_paise,
            exit_filled_qty=new_ord_qty if not is_sl else leg.exit_filled_qty,
            exit_filled_value_paise=new_ord_val if not is_sl else leg.exit_filled_value_paise,
            pending_cancel_order_id=None,
            sell_order_count=new_sell_cnt,
        )
        return closed, True, pnl_delta, charges
    updated = replace(
        leg,
        qty=remaining,
        exit_price_paise=cum_val // cum_qty if cum_qty > 0 else avg_px,
        closed_exit_qty=cum_qty,
        closed_exit_value_paise=cum_val,
        sl_filled_qty=new_ord_qty if is_sl else leg.sl_filled_qty,
        sl_filled_value_paise=new_ord_val if is_sl else leg.sl_filled_value_paise,
        exit_filled_qty=new_ord_qty if not is_sl else leg.exit_filled_qty,
        exit_filled_value_paise=new_ord_val if not is_sl else leg.exit_filled_value_paise,
        sell_order_count=new_sell_cnt,
    )
    return updated, False, pnl_delta, charges


def _sync_exit_orders(
    leg: LegPosition,
    leg_side: OptionType,
    sl_row: Mapping[str, object] | None,
    exit_row: Mapping[str, object] | None,
    cost_config: CostConfig,
) -> tuple[LegPosition, list[OrderIntent], bool, int, int]:
    total_pnl = 0
    total_chg = 0
    default_sl_reason = ExitReason.TRAILING_SL if leg.trail_active else ExitReason.STOP_LOSS
    for oid, row, reason in (
        (leg.sl_order_id, sl_row, default_sl_reason),
        (leg.exit_order_id, exit_row, leg.exit_reason or ExitReason.MANUAL),
    ):
        if oid is None or row is None:
            continue
        status_str = str(row.get("status") or "").strip().lower()
        if status_str == "complete":
            leg, is_closed, pnl_d, chg_d = _reconcile_complete_exit_row(
                leg, oid, row, reason, cost_config
            )
            total_pnl += pnl_d
            total_chg += chg_d
            if is_closed:
                return leg, [], True, total_pnl, total_chg
        elif status_str in ("cancelled", "rejected"):
            leg, cancel_int, is_closed, pnl_d, chg_d = _reconcile_cancelled_exit_row(
                leg, leg_side, oid, row, reason, cost_config
            )
            total_pnl += pnl_d
            total_chg += chg_d
            if is_closed or cancel_int:
                return leg, cancel_int, is_closed, total_pnl, total_chg
        elif status_str == "open":
            leg, is_closed, pnl_d, chg_d = _reconcile_partial_open_exit_row(
                leg, oid, row, reason, cost_config
            )
            total_pnl += pnl_d
            total_chg += chg_d
            if is_closed:
                return leg, [], True, total_pnl, total_chg
            if oid == leg.sl_order_id and not leg.sl_triggered:
                breach_ns = (
                    leg.sl_breached_ts_ns if leg.sl_breached_ts_ns >= 0 else time.monotonic_ns()
                )
                leg = replace(leg, sl_triggered=True, sl_breached_ts_ns=breach_ns)
    return leg, [], False, total_pnl, total_chg


def _reconcile_leg(
    leg: LegPosition | None,
    leg_side: OptionType,
    orders_by_id: dict[str, Mapping[str, object]],
    strategy_config: StrategyConfig,
    cost_config: CostConfig,
    state_phase: StranglePhase,
    *,
    reset_monotonic_timers: bool = True,
    skip_cancel_orphan_sides: frozenset[OptionType] = frozenset(),
) -> tuple[LegPosition | None, list[OrderIntent], int, int, str]:
    if leg is None or leg.status is LegStatus.CLOSED:
        return leg, [], 0, 0, ""
    if leg.status is LegStatus.ENTRY_PENDING:
        rec_leg, intents, charges, halt_reason = _reconcile_pending_entry(
            leg,
            leg_side,
            orders_by_id,
            strategy_config,
            cost_config,
            state_phase,
            skip_cancel_orphan_sides=skip_cancel_orphan_sides,
        )
        return rec_leg, intents, 0, charges, halt_reason

    sl_row = orders_by_id.get(leg.sl_order_id) if leg.sl_order_id else None
    exit_row = orders_by_id.get(leg.exit_order_id) if leg.exit_order_id else None
    sl_done = sl_row is not None and str(sl_row.get("status") or "").strip().lower() == "complete"
    exit_done = (
        exit_row is not None and str(exit_row.get("status") or "").strip().lower() == "complete"
    )
    sl_filled = _safe_int(sl_row.get("filledshares")) if sl_row is not None else 0
    exit_filled = _safe_int(exit_row.get("filledshares")) if exit_row is not None else 0
    unbooked_sl = max(0, sl_filled - leg.sl_filled_qty)
    unbooked_exit = max(0, exit_filled - leg.exit_filled_qty)
    unbooked_total = unbooked_sl + unbooked_exit
    if (sl_done and exit_done and (unbooked_total == 0 or sl_filled == 0 or exit_filled == 0)) or (
        unbooked_total > leg.qty
    ):
        return leg, [], 0, 0, "DOUBLE_FILL_DETECTED"

    if reset_monotonic_timers:
        # Reset monotonic timers ONLY after restart/reboot (never on in-process periodic reconcile).
        cancel_ns = -1 if leg.pending_cancel_sent_ns >= 0 else leg.pending_cancel_sent_ns
        exit_ns = -1 if leg.exit_order_sent_ns >= 0 else leg.exit_order_sent_ns
        pend_oid = leg.pending_cancel_order_id
        if pend_oid is not None and leg.status is not LegStatus.CLOSED:
            pend_row = orders_by_id.get(pend_oid)
            pend_st = str(pend_row.get("status") or "").strip().lower() if pend_row else ""
            if pend_st in (
                "open",
                "trigger pending",
                "after market order req received",
                "validation pending",
            ):
                pend_oid = None
                cancel_ns = -1
        leg = replace(
            leg,
            sl_breached_ts_ns=-1,
            pending_cancel_order_id=pend_oid,
            pending_cancel_sent_ns=cancel_ns,
            exit_order_sent_ns=exit_ns,
        )
    leg, sync_intents, is_closed, total_pnl, total_chg = _sync_exit_orders(
        leg, leg_side, sl_row, exit_row, cost_config
    )
    if is_closed or sync_intents:
        return leg, sync_intents, total_pnl, total_chg, ""
    repaired_leg, repairs = _build_repair_intents(leg, leg_side, strategy_config, orders_by_id)
    return repaired_leg, repairs, total_pnl, total_chg, ""


def _unwind_orphan_intents(
    leg: LegPosition,
    leg_side: OptionType,
    strategy_config: StrategyConfig,
    orders_by_id: Mapping[str, Mapping[str, object]],
) -> tuple[LegPosition, list[OrderIntent]]:
    intents: list[OrderIntent] = []
    if leg.sl_order_id is not None:
        sl_variety = _sl_variety_from_row(orders_by_id.get(leg.sl_order_id))
        intents.append(
            OrderIntent(
                intent_type=IntentType.CANCEL_ORDER,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=sl_variety,
                order_type=(
                    OrderType.STOPLOSS_LIMIT
                    if sl_variety is OrderVariety.STOPLOSS
                    else OrderType.LIMIT
                ),
                qty=leg.qty,
                order_id=leg.sl_order_id,
                reason=ExitReason.ORPHAN_UNWIND,
            )
        )
    pricing = _safe_exit_pricing(leg, strategy_config)
    if pricing is None:
        return leg, intents
    exit_type, exit_px = pricing
    unwound = replace(
        leg,
        status=LegStatus.EXIT_PENDING,
        exit_reason=ExitReason.ORPHAN_UNWIND,
        exit_order_is_limit=(exit_type is OrderType.LIMIT),
    )
    intents.append(
        OrderIntent(
            intent_type=IntentType.EMERGENCY_UNWIND,
            leg_side=leg_side,
            contract=leg.contract,
            transaction_type=Side.SELL,
            variety=OrderVariety.NORMAL,
            order_type=exit_type,
            qty=leg.qty,
            price_paise=exit_px,
            reason=ExitReason.ORPHAN_UNWIND,
        )
    )
    return unwound, intents


def _handle_orphan_legs(
    ce_leg: LegPosition | None,
    pe_leg: LegPosition | None,
    ce_intents: list[OrderIntent],
    pe_intents: list[OrderIntent],
    strategy_config: StrategyConfig,
    orders_by_id: Mapping[str, Mapping[str, object]],
    *,
    skip_cancel_orphan_sides: frozenset[OptionType] = frozenset(),
) -> tuple[LegPosition | None, LegPosition | None, list[OrderIntent], list[OrderIntent]]:
    if ce_leg is None or pe_leg is None:
        return ce_leg, pe_leg, ce_intents, pe_intents
    if (
        ce_leg.status is LegStatus.OPEN
        and pe_leg.status is LegStatus.CLOSED
        and pe_leg.qty == 0
        and OptionType.PE not in skip_cancel_orphan_sides
    ):
        ce_leg, unwind = _unwind_orphan_intents(
            ce_leg, OptionType.CE, strategy_config, orders_by_id
        )
        return ce_leg, pe_leg, unwind, pe_intents
    if (
        pe_leg.status is LegStatus.OPEN
        and ce_leg.status is LegStatus.CLOSED
        and ce_leg.qty == 0
        and OptionType.CE not in skip_cancel_orphan_sides
    ):
        pe_leg, unwind = _unwind_orphan_intents(
            pe_leg, OptionType.PE, strategy_config, orders_by_id
        )
        return ce_leg, pe_leg, ce_intents, unwind
    if (
        ce_leg.status is LegStatus.ENTRY_PENDING
        and pe_leg.status is LegStatus.CLOSED
        and OptionType.CE not in skip_cancel_orphan_sides
    ):
        ce_leg = replace(ce_leg, exit_reason=ExitReason.ORPHAN_UNWIND)
        cancel = _build_orphan_entry_cancel(ce_leg, OptionType.CE, strategy_config, orders_by_id)
        return ce_leg, pe_leg, cancel, pe_intents
    if (
        pe_leg.status is LegStatus.ENTRY_PENDING
        and ce_leg.status is LegStatus.CLOSED
        and OptionType.PE not in skip_cancel_orphan_sides
    ):
        pe_leg = replace(pe_leg, exit_reason=ExitReason.ORPHAN_UNWIND)
        cancel = _build_orphan_entry_cancel(pe_leg, OptionType.PE, strategy_config, orders_by_id)
        return ce_leg, pe_leg, ce_intents, cancel
    return ce_leg, pe_leg, ce_intents, pe_intents


def _build_orphan_entry_cancel(
    leg: LegPosition,
    leg_side: OptionType,
    strategy_config: StrategyConfig,
    orders_by_id: Mapping[str, Mapping[str, object]],
) -> list[OrderIntent]:
    if not leg.entry_order_id:
        return []
    row = orders_by_id.get(leg.entry_order_id)
    if row is not None:
        variety = _sl_variety_from_row(row)
    elif strategy_config.entry_mode == "dynamic_buy_stop":
        variety = OrderVariety.STOPLOSS
    else:
        variety = OrderVariety.NORMAL
    return [
        OrderIntent(
            intent_type=IntentType.CANCEL_ORDER,
            leg_side=leg_side,
            contract=leg.contract,
            transaction_type=Side.BUY,
            variety=variety,
            order_type=(
                OrderType.STOPLOSS_LIMIT if variety is OrderVariety.STOPLOSS else OrderType.LIMIT
            ),
            qty=leg.qty,
            order_id=leg.entry_order_id,
            reason=ExitReason.ORPHAN_UNWIND,
        )
    ]


def _resolve_reconciled_phase(
    current_phase: StranglePhase,
    ce_leg: LegPosition | None,
    pe_leg: LegPosition | None,
    *,
    halted: bool,
) -> StranglePhase:
    if halted:
        return StranglePhase.HALTED
    if current_phase is StranglePhase.HALTED or ce_leg is None or pe_leg is None:
        return current_phase
    statuses = (ce_leg.status, pe_leg.status)
    if LegStatus.EXIT_PENDING in statuses:
        return StranglePhase.EXITING
    if LegStatus.ENTRY_PENDING in statuses:
        has_orphan_exit = (ce_leg.exit_reason is not None) or (pe_leg.exit_reason is not None)
        return StranglePhase.EXITING if has_orphan_exit else StranglePhase.ENTERING
    if ce_leg.status is LegStatus.CLOSED and pe_leg.status is LegStatus.CLOSED:
        return StranglePhase.CLOSED
    if ce_leg.status is LegStatus.CLOSED and pe_leg.status is LegStatus.OPEN:
        return StranglePhase.CE_STOPPED_PE_ACTIVE
    if ce_leg.status is LegStatus.OPEN and pe_leg.status is LegStatus.CLOSED:
        return StranglePhase.PE_STOPPED_CE_ACTIVE
    if ce_leg.status is LegStatus.OPEN and pe_leg.status is LegStatus.OPEN:
        return StranglePhase.ACTIVE_BOTH
    return current_phase


def reconcile_with_broker_snapshot(
    state: StrangleState,
    order_book: Sequence[Mapping[str, object]],
    strategy_config: StrategyConfig | None = None,
    cost_config: CostConfig | None = None,
    *,
    reset_monotonic_timers: bool = True,
    skip_cancel_orphan_sides: frozenset[OptionType] = frozenset(),
) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
    """Reconcile persisted state against Angel One orderBook after restart/disconnect."""
    cfg = strategy_config or StrategyConfig()
    costs = cost_config or CostConfig.for_trade_date(date.fromisoformat(state.trade_date))
    orders_by_id: dict[str, Mapping[str, object]] = {
        str(r["orderid"]): r for r in order_book if r.get("orderid")
    }

    ce_leg, ce_intents, ce_pnl, ce_chg, ce_halt = _reconcile_leg(
        state.ce_leg,
        OptionType.CE,
        orders_by_id,
        cfg,
        costs,
        state.phase,
        reset_monotonic_timers=reset_monotonic_timers,
        skip_cancel_orphan_sides=skip_cancel_orphan_sides,
    )
    pe_leg, pe_intents, pe_pnl, pe_chg, pe_halt = _reconcile_leg(
        state.pe_leg,
        OptionType.PE,
        orders_by_id,
        cfg,
        costs,
        state.phase,
        reset_monotonic_timers=reset_monotonic_timers,
        skip_cancel_orphan_sides=skip_cancel_orphan_sides,
    )
    ce_leg, pe_leg, ce_intents, pe_intents = _handle_orphan_legs(
        ce_leg,
        pe_leg,
        ce_intents,
        pe_intents,
        cfg,
        orders_by_id,
        skip_cancel_orphan_sides=skip_cancel_orphan_sides,
    )
    last_reason = state.last_exit_reason
    for prev_l, cur_l in ((state.ce_leg, ce_leg), (state.pe_leg, pe_leg)):
        if (
            cur_l is not None
            and cur_l.status is LegStatus.CLOSED
            and (prev_l is None or prev_l.status is not LegStatus.CLOSED)
            and cur_l.exit_reason is not None
            and last_reason not in _BLOCKING_EXIT_REASONS
        ):
            last_reason = cur_l.exit_reason
    halt_reason = ce_halt or pe_halt or state.halt_reason
    next_phase = _resolve_reconciled_phase(
        state.phase, ce_leg, pe_leg, halted=bool(ce_halt or pe_halt)
    )

    return replace(
        state,
        phase=next_phase,
        ce_leg=ce_leg,
        pe_leg=pe_leg,
        realized_pnl_paise=state.realized_pnl_paise + ce_pnl + pe_pnl,
        charges_paise=state.charges_paise + ce_chg + pe_chg,
        halt_reason=halt_reason,
        entry_ts_ns=0 if reset_monotonic_timers else state.entry_ts_ns,
        last_exit_reason=last_reason,
    ), tuple(ce_intents + pe_intents)
