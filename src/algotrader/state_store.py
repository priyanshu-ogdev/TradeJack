from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import TypedDict

from algotrader.config import CostConfig, StrategyConfig
from algotrader.costs import compute_order_charges_paise, compute_sl_limit_paise, round_to_tick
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


class OrderBookRow(TypedDict, total=False):
    orderid: str
    status: str
    filledshares: str | int
    averageprice: str | float | int


def _safe_float(raw: object) -> float:
    if raw is None or raw == "":
        return 0.0
    return float(str(raw))


def _safe_int(raw: object) -> int:
    if raw is None or raw == "":
        return 0
    return round(float(str(raw)))


def _contract_from_dict(raw: Mapping[str, object]) -> OptionContract:
    return OptionContract(
        symbol=str(raw["symbol"]),
        token=str(raw["token"]),
        expiry=str(raw["expiry"]),
        strike_paise=int(str(raw["strike_paise"])),
        option_type=OptionType(str(raw["option_type"])),
        lot_size=int(str(raw["lot_size"])),
        tick_size_paise=int(str(raw["tick_size_paise"])),
        exchange=str(raw.get("exchange", "BFO")),
        freeze_qty=int(str(raw.get("freeze_qty", 1000))),
    )


def _leg_from_dict(raw: Mapping[str, object] | None) -> LegPosition | None:
    if raw is None:
        return None
    contract_raw = raw["contract"]
    if not isinstance(contract_raw, Mapping):
        raise ValueError("Invalid persisted contract payload")
    exit_reason_raw = raw.get("exit_reason")
    qty = int(str(raw["qty"]))
    entry_price_paise = int(str(raw["entry_price_paise"]))
    exit_price_paise = int(str(raw["exit_price_paise"]))
    sl_trigger = int(str(raw["sl_trigger_paise"]))
    sl_limit = int(str(raw["sl_limit_paise"]))
    if (
        qty < 0
        or entry_price_paise < 0
        or exit_price_paise < 0
        or (sl_trigger > 0 and sl_limit > sl_trigger)
    ):
        raise ValueError("Invalid persisted leg invariants")
    return LegPosition(
        contract=_contract_from_dict(contract_raw),
        qty=qty,
        status=LegStatus(str(raw["status"])),
        entry_order_id=str(raw["entry_order_id"]) if raw.get("entry_order_id") else None,
        entry_price_paise=entry_price_paise,
        highest_ltp_paise=int(str(raw["highest_ltp_paise"])),
        sl_order_id=str(raw["sl_order_id"]) if raw.get("sl_order_id") else None,
        sl_trigger_paise=sl_trigger,
        sl_limit_paise=sl_limit,
        sl_breached_ts_ns=int(str(raw.get("sl_breached_ts_ns", -1))),
        exit_order_id=str(raw["exit_order_id"]) if raw.get("exit_order_id") else None,
        exit_price_paise=exit_price_paise,
        exit_reason=ExitReason(str(exit_reason_raw)) if exit_reason_raw else None,
        trail_active=bool(raw.get("trail_active", False)),
        exit_retries=int(str(raw.get("exit_retries", 0))),
        closed_exit_qty=int(str(raw.get("closed_exit_qty", 0))),
        closed_exit_value_paise=int(str(raw.get("closed_exit_value_paise", 0))),
        exit_order_is_limit=bool(raw.get("exit_order_is_limit", False)),
    )


class JsonStateStore:
    """Crash-safe atomic JSON persistence for StrangleState."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def save(self, state: StrangleState) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_name(
            f".{self._path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        payload = json.dumps(asdict(state), separators=(",", ":"))
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self._path)

    def load(self) -> StrangleState | None:
        if not self._path.exists():
            return None
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt state file {self._path}: {exc}") from exc
        if not isinstance(raw, Mapping):
            raise ValueError("Persisted state root must be a JSON object")
        trades_today = int(str(raw["trades_today"]))
        if trades_today < 0:
            raise ValueError("Persisted trades_today must be non-negative")
        return StrangleState(
            phase=StranglePhase(str(raw["phase"])),
            trade_date=str(raw["trade_date"]),
            ce_leg=_leg_from_dict(raw.get("ce_leg")),
            pe_leg=_leg_from_dict(raw.get("pe_leg")),
            spot_at_entry_paise=int(str(raw["spot_at_entry_paise"])),
            realized_pnl_paise=int(str(raw["realized_pnl_paise"])),
            charges_paise=int(str(raw["charges_paise"])),
            entry_ts_ns=int(str(raw["entry_ts_ns"])),
            trades_today=trades_today,
            halt_reason=str(raw.get("halt_reason", "")),
            is_expiry_day=bool(raw.get("is_expiry_day", False)),
            max_spot_move_bps=int(str(raw.get("max_spot_move_bps", 0))),
        )


def _reconcile_pending_entry(
    leg: LegPosition,
    leg_side: OptionType,
    orders_by_id: dict[str, Mapping[str, object]],
    strategy_config: StrategyConfig,
    cost_config: CostConfig,
    state_phase: StranglePhase,
) -> tuple[LegPosition, list[OrderIntent], int, str]:
    oid = leg.entry_order_id
    if not oid:
        return leg, [], 0, "ENTRY_ORDER_ID_MISSING"
    if oid not in orders_by_id:
        return leg, [], 0, ""

    row = orders_by_id[oid]
    status_str = str(row.get("status") or "").strip().lower()
    fill_qty = _safe_int(row.get("filledshares"))
    if status_str == "complete" or (status_str in ("cancelled", "rejected") and fill_qty > 0):
        avg_px = round(_safe_float(row.get("averageprice")) * 100)
        effective_qty = fill_qty or leg.qty
        charges = compute_order_charges_paise(Side.BUY, effective_qty * avg_px, cost_config)
        if (
            state_phase in (StranglePhase.EXITING, StranglePhase.HALTED)
            or leg.exit_reason is not None
        ):
            reason = (
                ExitReason.KILL_SWITCH
                if state_phase is StranglePhase.HALTED
                else (leg.exit_reason or ExitReason.ORPHAN_UNWIND)
            )
            unwound = replace(
                leg,
                qty=effective_qty,
                entry_price_paise=avg_px,
                highest_ltp_paise=avg_px,
                status=LegStatus.EXIT_PENDING,
                exit_reason=reason,
                sl_breached_ts_ns=-1,
            )
            intent = OrderIntent(
                intent_type=IntentType.EMERGENCY_UNWIND,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=OrderVariety.NORMAL,
                order_type=OrderType.MARKET,
                qty=effective_qty,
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
            status=LegStatus.OPEN,
            sl_trigger_paise=sl_trigger,
            sl_limit_paise=sl_limit,
            sl_breached_ts_ns=-1,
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
        closed = replace(leg, qty=0, status=LegStatus.CLOSED, exit_reason=ExitReason.ORPHAN_UNWIND)
        return closed, [], 0, ""
    return leg, [], 0, ""


def _build_repair_intents(leg: LegPosition, leg_side: OptionType) -> list[OrderIntent]:
    if leg.status is LegStatus.OPEN and leg.sl_order_id is None and leg.sl_trigger_paise > 0:
        return [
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
        return [
            OrderIntent(
                intent_type=IntentType.EXIT_MARKET,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=OrderVariety.NORMAL,
                order_type=OrderType.MARKET,
                qty=leg.qty,
                reason=leg.exit_reason or ExitReason.MANUAL,
            )
        ]
    return []


def _reconcile_leg(
    leg: LegPosition | None,
    leg_side: OptionType,
    orders_by_id: dict[str, Mapping[str, object]],
    strategy_config: StrategyConfig,
    cost_config: CostConfig,
    state_phase: StranglePhase,
) -> tuple[LegPosition | None, list[OrderIntent], int, int, str]:
    if leg is None or leg.status is LegStatus.CLOSED:
        return leg, [], 0, 0, ""
    if leg.status is LegStatus.ENTRY_PENDING:
        rec_leg, intents, charges, halt_reason = _reconcile_pending_entry(
            leg, leg_side, orders_by_id, strategy_config, cost_config, state_phase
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
    if (sl_done and exit_done) or (sl_filled + exit_filled > leg.qty):
        return leg, [], 0, 0, "DOUBLE_FILL_DETECTED"

    # Reset monotonic gap timer after restart/reboot so elapsed math stays valid.
    leg = replace(leg, sl_breached_ts_ns=-1) if leg.sl_breached_ts_ns >= 0 else leg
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
        fill_qty = _safe_int(row.get("filledshares"))
        if status_str == "complete":
            avg_px = round(_safe_float(row.get("averageprice")) * 100)
            effective_qty = min(fill_qty, leg.qty) if fill_qty > 0 else leg.qty
            pnl_delta = (avg_px - leg.entry_price_paise) * effective_qty
            charges = compute_order_charges_paise(Side.SELL, effective_qty * avg_px, cost_config)
            cum_qty = leg.closed_exit_qty + effective_qty
            cum_val = leg.closed_exit_value_paise + effective_qty * avg_px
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
            )
            return closed, [], total_pnl + pnl_delta, total_chg + charges, ""
        if status_str in ("cancelled", "rejected"):
            if fill_qty > 0:
                avg_px = round(_safe_float(row.get("averageprice")) * 100)
                partial_qty = min(fill_qty, leg.qty)
                total_pnl += (avg_px - leg.entry_price_paise) * partial_qty
                total_chg += compute_order_charges_paise(
                    Side.SELL, partial_qty * avg_px, cost_config
                )
                remaining = leg.qty - partial_qty
                cum_qty = leg.closed_exit_qty + partial_qty
                cum_val = leg.closed_exit_value_paise + partial_qty * avg_px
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
                    )
                    return closed, [], total_pnl, total_chg, ""
                leg = replace(
                    leg,
                    qty=remaining,
                    exit_price_paise=avg_px,
                    closed_exit_qty=cum_qty,
                    closed_exit_value_paise=cum_val,
                )
            leg = (
                replace(leg, sl_order_id=None)
                if oid == leg.sl_order_id
                else replace(leg, exit_order_id=None)
            )

    return leg, _build_repair_intents(leg, leg_side), total_pnl, total_chg, ""


def _unwind_orphan_intents(
    leg: LegPosition,
    leg_side: OptionType,
) -> tuple[LegPosition, list[OrderIntent]]:
    intents: list[OrderIntent] = []
    if leg.sl_order_id is not None:
        intents.append(
            OrderIntent(
                intent_type=IntentType.CANCEL_ORDER,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=OrderVariety.STOPLOSS,
                order_type=OrderType.STOPLOSS_LIMIT,
                qty=leg.qty,
                order_id=leg.sl_order_id,
                reason=ExitReason.ORPHAN_UNWIND,
            )
        )
    unwound = replace(leg, status=LegStatus.EXIT_PENDING, exit_reason=ExitReason.ORPHAN_UNWIND)
    intents.append(
        OrderIntent(
            intent_type=IntentType.EMERGENCY_UNWIND,
            leg_side=leg_side,
            contract=leg.contract,
            transaction_type=Side.SELL,
            variety=OrderVariety.NORMAL,
            order_type=OrderType.MARKET,
            qty=leg.qty,
            reason=ExitReason.ORPHAN_UNWIND,
        )
    )
    return unwound, intents


def _handle_orphan_legs(
    ce_leg: LegPosition | None,
    pe_leg: LegPosition | None,
    ce_intents: list[OrderIntent],
    pe_intents: list[OrderIntent],
) -> tuple[LegPosition | None, LegPosition | None, list[OrderIntent], list[OrderIntent]]:
    if ce_leg is None or pe_leg is None:
        return ce_leg, pe_leg, ce_intents, pe_intents
    if ce_leg.status is LegStatus.OPEN and pe_leg.status is LegStatus.CLOSED and pe_leg.qty == 0:
        ce_leg, unwind = _unwind_orphan_intents(ce_leg, OptionType.CE)
        return ce_leg, pe_leg, unwind, pe_intents
    if pe_leg.status is LegStatus.OPEN and ce_leg.status is LegStatus.CLOSED and ce_leg.qty == 0:
        pe_leg, unwind = _unwind_orphan_intents(pe_leg, OptionType.PE)
        return ce_leg, pe_leg, ce_intents, unwind
    return ce_leg, pe_leg, ce_intents, pe_intents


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
        return StranglePhase.ENTERING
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
) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
    """Reconcile persisted state against Angel One orderBook after restart/disconnect."""
    cfg = strategy_config or StrategyConfig()
    costs = cost_config or CostConfig()
    orders_by_id: dict[str, Mapping[str, object]] = {
        str(r["orderid"]): r for r in order_book if r.get("orderid")
    }

    ce_leg, ce_intents, ce_pnl, ce_chg, ce_halt = _reconcile_leg(
        state.ce_leg, OptionType.CE, orders_by_id, cfg, costs, state.phase
    )
    pe_leg, pe_intents, pe_pnl, pe_chg, pe_halt = _reconcile_leg(
        state.pe_leg, OptionType.PE, orders_by_id, cfg, costs, state.phase
    )
    ce_leg, pe_leg, ce_intents, pe_intents = _handle_orphan_legs(
        ce_leg, pe_leg, ce_intents, pe_intents
    )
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
    ), tuple(ce_intents + pe_intents)
