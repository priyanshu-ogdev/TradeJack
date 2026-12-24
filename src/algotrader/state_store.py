from __future__ import annotations

import json
import os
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
    )


def _leg_from_dict(raw: Mapping[str, object] | None) -> LegPosition | None:
    if raw is None:
        return None
    contract_raw = raw["contract"]
    if not isinstance(contract_raw, Mapping):
        raise ValueError("Invalid persisted contract payload")
    exit_reason_raw = raw.get("exit_reason")
    qty = int(str(raw["qty"]))
    sl_trigger = int(str(raw["sl_trigger_paise"]))
    sl_limit = int(str(raw["sl_limit_paise"]))
    if qty < 0 or (sl_trigger > 0 and sl_limit > sl_trigger):
        raise ValueError("Invalid persisted leg invariants")
    return LegPosition(
        contract=_contract_from_dict(contract_raw),
        qty=qty,
        status=LegStatus(str(raw["status"])),
        entry_order_id=str(raw["entry_order_id"]) if raw.get("entry_order_id") else None,
        entry_price_paise=int(str(raw["entry_price_paise"])),
        highest_ltp_paise=int(str(raw["highest_ltp_paise"])),
        sl_order_id=str(raw["sl_order_id"]) if raw.get("sl_order_id") else None,
        sl_trigger_paise=sl_trigger,
        sl_limit_paise=sl_limit,
        sl_breached_ts_ns=int(str(raw.get("sl_breached_ts_ns", -1))),
        exit_order_id=str(raw["exit_order_id"]) if raw.get("exit_order_id") else None,
        exit_price_paise=int(str(raw["exit_price_paise"])),
        exit_reason=ExitReason(str(exit_reason_raw)) if exit_reason_raw else None,
        trail_active=bool(raw.get("trail_active", False)),
        exit_retries=int(str(raw.get("exit_retries", 0))),
    )


class JsonStateStore:
    """Crash-safe atomic JSON persistence for StrangleState."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def save(self, state: StrangleState) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_name(f".{self._path.name}.{os.getpid()}.tmp")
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
        return StrangleState(
            phase=StranglePhase(str(raw["phase"])),
            trade_date=str(raw["trade_date"]),
            ce_leg=_leg_from_dict(raw.get("ce_leg")),
            pe_leg=_leg_from_dict(raw.get("pe_leg")),
            spot_at_entry_paise=int(str(raw["spot_at_entry_paise"])),
            realized_pnl_paise=int(str(raw["realized_pnl_paise"])),
            charges_paise=int(str(raw["charges_paise"])),
            entry_ts_ns=int(str(raw["entry_ts_ns"])),
            trades_today=int(str(raw["trades_today"])),
            halt_reason=str(raw.get("halt_reason", "")),
            is_expiry_day=bool(raw.get("is_expiry_day", False)),
        )


def _reconcile_pending_entry(
    leg: LegPosition,
    leg_side: OptionType,
    orders_by_id: dict[str, Mapping[str, object]],
    strategy_config: StrategyConfig,
    cost_config: CostConfig,
) -> tuple[LegPosition, list[OrderIntent], int]:
    oid = leg.entry_order_id
    if not oid or oid not in orders_by_id:
        return leg, [], 0

    row = orders_by_id[oid]
    status_str = str(row.get("status") or "").strip().lower()
    if status_str == "complete":
        avg_px = round(_safe_float(row.get("averageprice")) * 100)
        fill_qty = _safe_int(row.get("filledshares")) or leg.qty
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
        charges = compute_order_charges_paise(Side.BUY, fill_qty * avg_px, cost_config)
        open_leg = replace(
            leg,
            qty=fill_qty,
            entry_price_paise=avg_px,
            highest_ltp_paise=avg_px,
            status=LegStatus.OPEN,
            sl_trigger_paise=sl_trigger,
            sl_limit_paise=sl_limit,
        )
        intent = OrderIntent(
            intent_type=IntentType.PLACE_SL,
            leg_side=leg_side,
            contract=leg.contract,
            transaction_type=Side.SELL,
            variety=OrderVariety.STOPLOSS,
            order_type=OrderType.STOPLOSS_LIMIT,
            qty=fill_qty,
            price_paise=sl_limit,
            trigger_paise=sl_trigger,
            reason="RECONCILE_ENTRY_COMPLETE",
        )
        return open_leg, [intent], charges

    if status_str in ("cancelled", "rejected"):
        closed = replace(
            leg, qty=0, status=LegStatus.CLOSED, exit_reason=ExitReason.ORPHAN_UNWIND
        )
        return closed, [], 0
    return leg, [], 0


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
) -> tuple[LegPosition | None, list[OrderIntent], int, int]:
    if leg is None or leg.status is LegStatus.CLOSED:
        return leg, [], 0, 0
    if leg.status is LegStatus.ENTRY_PENDING:
        rec_leg, intents, charges = _reconcile_pending_entry(
            leg, leg_side, orders_by_id, strategy_config, cost_config
        )
        return rec_leg, intents, 0, charges

    for oid, reason in (
        (leg.sl_order_id, ExitReason.STOP_LOSS),
        (leg.exit_order_id, leg.exit_reason or ExitReason.MANUAL),
    ):
        row = orders_by_id.get(oid) if oid else None
        if row is None:
            continue
        status_str = str(row.get("status") or "").strip().lower()
        if status_str == "complete":
            avg_px = round(_safe_float(row.get("averageprice")) * 100)
            fill_qty = _safe_int(row.get("filledshares")) or leg.qty
            pnl_delta = (avg_px - leg.entry_price_paise) * fill_qty
            charges = compute_order_charges_paise(Side.SELL, fill_qty * avg_px, cost_config)
            closed = replace(
                leg,
                status=LegStatus.CLOSED,
                exit_price_paise=avg_px,
                exit_reason=reason,
                sl_order_id=None,
            )
            return closed, [], pnl_delta, charges
        if status_str in ("cancelled", "rejected"):
            leg = replace(leg, sl_order_id=None) if oid == leg.sl_order_id else replace(
                leg, exit_order_id=None
            )

    return leg, _build_repair_intents(leg, leg_side), 0, 0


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

    ce_leg, ce_intents, ce_pnl, ce_chg = _reconcile_leg(
        state.ce_leg, OptionType.CE, orders_by_id, cfg, costs
    )
    pe_leg, pe_intents, pe_pnl, pe_chg = _reconcile_leg(
        state.pe_leg, OptionType.PE, orders_by_id, cfg, costs
    )

    next_phase = state.phase
    if state.phase is not StranglePhase.HALTED and ce_leg is not None and pe_leg is not None:
        statuses = (ce_leg.status, pe_leg.status)
        if LegStatus.EXIT_PENDING in statuses:
            next_phase = StranglePhase.EXITING
        elif LegStatus.ENTRY_PENDING in statuses:
            next_phase = StranglePhase.ENTERING
        elif ce_leg.status is LegStatus.CLOSED and pe_leg.status is LegStatus.CLOSED:
            next_phase = StranglePhase.CLOSED
        elif ce_leg.status is LegStatus.CLOSED and pe_leg.status is LegStatus.OPEN:
            next_phase = StranglePhase.CE_STOPPED_PE_ACTIVE
        elif ce_leg.status is LegStatus.OPEN and pe_leg.status is LegStatus.CLOSED:
            next_phase = StranglePhase.PE_STOPPED_CE_ACTIVE
        elif ce_leg.status is LegStatus.OPEN and pe_leg.status is LegStatus.OPEN:
            next_phase = StranglePhase.ACTIVE_BOTH

    return replace(
        state,
        phase=next_phase,
        ce_leg=ce_leg,
        pe_leg=pe_leg,
        realized_pnl_paise=state.realized_pnl_paise + ce_pnl + pe_pnl,
        charges_paise=state.charges_paise + ce_chg + pe_chg,
    ), tuple(ce_intents + pe_intents)
