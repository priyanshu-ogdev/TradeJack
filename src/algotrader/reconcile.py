from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from algotrader.config import CostConfig, StrategyConfig
from algotrader.costs import compute_order_charges_paise
from algotrader.models import (
    ExitReason,
    IntentType,
    LegPosition,
    LegStatus,
    OptionType,
    OrderIntent,
    OrderType,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
)
from algotrader.state_store import reconcile_with_broker_snapshot


def _safe_int(raw: object) -> int:
    if raw is None or raw == "" or isinstance(raw, bool):
        return 0
    return round(float(str(raw)))


def _safe_paise(raw: object) -> int:
    if raw is None or raw == "" or isinstance(raw, bool):
        return 0
    val = float(str(raw))
    return round(val * 100.0) if val > 0 else 0


def _order_tag_of(row: Mapping[str, object]) -> str:
    return str(row.get("ordertag") or "").strip().upper()


def _tradebook_vwap_by_order(
    trade_book: Sequence[Mapping[str, object]],
) -> dict[str, tuple[int, int]]:
    """Map orderid -> (total_qty, vwap_paise) from authoritative tradeBook fills."""
    qty_by_oid: dict[str, int] = {}
    val_by_oid: dict[str, int] = {}
    for row in trade_book:
        oid = str(row.get("orderid") or "").strip()
        if not oid:
            continue
        qty = _safe_int(row.get("fillsize") or row.get("quantity") or row.get("filledshares"))
        px = _safe_paise(row.get("fillprice") or row.get("averageprice") or row.get("price"))
        if qty <= 0 or px <= 0:
            continue
        qty_by_oid[oid] = qty_by_oid.get(oid, 0) + qty
        val_by_oid[oid] = val_by_oid.get(oid, 0) + qty * px
    return {oid: (q, val_by_oid[oid] // q) for oid, q in qty_by_oid.items() if q > 0}


def _enrich_order_book_with_trades(
    order_book: Sequence[Mapping[str, object]],
    trade_book: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    vwaps = _tradebook_vwap_by_order(trade_book)
    enriched: list[dict[str, object]] = []
    for row in order_book:
        copy = dict(row)
        oid = str(copy.get("orderid") or "").strip()
        if oid in vwaps:
            t_qty, t_vwap = vwaps[oid]
            if _safe_paise(copy.get("averageprice")) <= 0 and t_vwap > 0:
                copy["averageprice"] = f"{t_vwap / 100.0:.2f}"
            if _safe_int(copy.get("filledshares")) < t_qty:
                copy["filledshares"] = str(t_qty)
        enriched.append(copy)
    return enriched


def _row_matches_slot(
    row: Mapping[str, object],
    tok: str,
    side_str: str,
    want_tag: str,
    slot_attr: str,
    *,
    is_sl: bool,
) -> bool:
    if str(row.get("symboltoken") or "") != tok:
        return False
    if str(row.get("transactiontype") or "").strip().upper() != side_str:
        return False
    row_variety = str(row.get("variety") or "NORMAL").strip().upper()
    if is_sl and row_variety != "STOPLOSS":
        return False
    if not is_sl and slot_attr == "exit_order_id" and row_variety == "STOPLOSS":
        return False
    row_tag = _order_tag_of(row)
    if want_tag:
        return row_tag == want_tag
    return row_tag.startswith("TJ") or row_tag == "TRADEJACK"


def _correlate_missing_order_ids(
    leg: LegPosition | None,
    orders: Sequence[Mapping[str, object]],
) -> LegPosition | None:
    if leg is None or leg.status is LegStatus.CLOSED:
        return leg
    slot_checks = (
        ("entry_order_id", "entry_tag", "BUY", False, LegStatus.ENTRY_PENDING),
        ("sl_order_id", "sl_tag", "SELL", True, LegStatus.OPEN),
        ("exit_order_id", "exit_tag", "SELL", False, LegStatus.EXIT_PENDING),
    )
    updated = leg
    for slot_attr, tag_attr, side_str, is_sl, req_status in slot_checks:
        if getattr(updated, slot_attr) is not None or updated.status is not req_status:
            continue
        want_tag = str(getattr(updated, tag_attr) or "").strip().upper()
        for row in reversed(orders):
            if not _row_matches_slot(
                row, leg.contract.token, side_str, want_tag, slot_attr, is_sl=is_sl
            ):
                continue
            oid = str(row.get("orderid") or "").strip()
            if oid:
                updated = replace(updated, **{slot_attr: oid})
                break
    return updated


def _bfo_netqty_by_token(
    positions: Sequence[Mapping[str, object]],
    product_type: str,
) -> dict[str, int]:
    want_prod = product_type.strip().upper()
    out: dict[str, int] = {}
    for row in positions:
        exch = str(row.get("exchange") or "").strip().upper()
        prod = str(row.get("producttype") or "").strip().upper()
        if exch and exch != "BFO":
            continue
        if prod and prod != want_prod:
            continue
        tok = str(row.get("symboltoken") or "").strip()
        if not tok:
            continue
        netqty = _safe_int(row.get("netqty"))
        out[tok] = out.get(tok, 0) + netqty
    return out


def _apply_position_crosscheck_for_leg(
    leg: LegPosition | None,
    leg_side: OptionType,
    netqty_by_tok: dict[str, int],
    trade_vwaps: dict[str, tuple[int, int]],
    cost_config: CostConfig,
) -> tuple[LegPosition | None, list[OrderIntent], int, int, str]:
    if leg is None or leg.status is LegStatus.CLOSED:
        return leg, [], 0, 0, ""
    if leg.status is LegStatus.ENTRY_PENDING:
        return leg, [], 0, 0, ""

    actual_net = netqty_by_tok.get(leg.contract.token, 0)
    if actual_net < 0:
        return leg, [], 0, 0, "UNEXPECTED_SHORT_POSITION"
    if actual_net == leg.qty:
        return leg, [], 0, 0, ""
    if actual_net == 0:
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
                    reason=ExitReason.MANUAL,
                )
            )
        exit_px = leg.exit_price_paise or leg.entry_price_paise
        for oid in (leg.exit_order_id, leg.sl_order_id):
            if oid and oid in trade_vwaps:
                exit_px = trade_vwaps[oid][1]
                break
        pnl_delta = (exit_px - leg.entry_price_paise) * leg.qty if leg.entry_price_paise > 0 else 0
        chg_delta = (
            compute_order_charges_paise(Side.SELL, leg.qty * exit_px, cost_config)
            if exit_px > 0
            else 0
        )
        cum_qty = leg.closed_exit_qty + leg.qty
        cum_val = leg.closed_exit_value_paise + leg.qty * exit_px
        closed = replace(
            leg,
            qty=cum_qty,
            status=LegStatus.CLOSED,
            exit_price_paise=cum_val // cum_qty if cum_qty > 0 else exit_px,
            exit_reason=ExitReason.MANUAL,
            sl_order_id=None,
            exit_order_id=leg.exit_order_id,
            closed_exit_qty=cum_qty,
            closed_exit_value_paise=cum_val,
            exit_order_is_limit=False,
            pending_cancel_order_id=None,
        )
        return closed, intents, pnl_delta, chg_delta, ""
    if actual_net > leg.qty:
        return leg, [], 0, 0, "POSITION_SIZE_MISMATCH"
    # Partial external close (0 < actual_net < leg.qty): halt for operator verification.
    return leg, [], 0, 0, "PARTIAL_EXTERNAL_POSITION_MISMATCH"


def reconcile_full_broker_snapshot(
    state: StrangleState,
    order_book: Sequence[Mapping[str, object]],
    trade_book: Sequence[Mapping[str, object]],
    positions: Sequence[Mapping[str, object]],
    *,
    strategy_config: StrategyConfig | None = None,
    cost_config: CostConfig | None = None,
    product_type: str = "INTRADAY",
) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
    """Triple-source reconciliation: orderBook + tradeBook + position cross-check."""
    cfg = strategy_config or StrategyConfig()
    costs = cost_config or CostConfig()
    netqty_by_tok = _bfo_netqty_by_token(positions, product_type)
    trade_vwaps = _tradebook_vwap_by_order(trade_book)
    enriched_orders = _enrich_order_book_with_trades(order_book, trade_book)

    # Fresh-start / flat-state check: never enter on top of untracked live BFO positions.
    tracked_tokens = {
        leg.contract.token
        for leg in (state.ce_leg, state.pe_leg)
        if leg is not None and leg.status is not LegStatus.CLOSED
    }
    for tok, nq in netqty_by_tok.items():
        if nq == 0 or tok in tracked_tokens:
            continue
        reason = "UNEXPECTED_SHORT_POSITION" if nq < 0 else "UNTRACKED_BROKER_POSITION"
        return replace(state, phase=StranglePhase.HALTED, halt_reason=reason), ()

    correlated = replace(
        state,
        ce_leg=_correlate_missing_order_ids(state.ce_leg, enriched_orders),
        pe_leg=_correlate_missing_order_ids(state.pe_leg, enriched_orders),
    )
    reconciled, repair_intents = reconcile_with_broker_snapshot(
        correlated, enriched_orders, cfg, costs
    )
    if reconciled.phase is StranglePhase.HALTED:
        return reconciled, repair_intents

    ce_leg, ce_pos_int, ce_pnl, ce_chg, ce_halt = _apply_position_crosscheck_for_leg(
        reconciled.ce_leg, OptionType.CE, netqty_by_tok, trade_vwaps, costs
    )
    pe_leg, pe_pos_int, pe_pnl, pe_chg, pe_halt = _apply_position_crosscheck_for_leg(
        reconciled.pe_leg, OptionType.PE, netqty_by_tok, trade_vwaps, costs
    )
    if ce_halt or pe_halt:
        return replace(
            reconciled,
            phase=StranglePhase.HALTED,
            halt_reason=ce_halt or pe_halt,
        ), ()

    # Suppress duplicate repair intents on legs already closed by position() sync.
    kept_repairs = tuple(
        intent
        for intent in repair_intents
        if (
            (
                intent.leg_side is OptionType.CE
                and ce_leg is not None
                and ce_leg.status is not LegStatus.CLOSED
            )
            or (
                intent.leg_side is OptionType.PE
                and pe_leg is not None
                and pe_leg.status is not LegStatus.CLOSED
            )
        )
    )
    final_phase = reconciled.phase
    if ce_leg is not None and pe_leg is not None:
        if ce_leg.status is LegStatus.CLOSED and pe_leg.status is LegStatus.CLOSED:
            final_phase = StranglePhase.CLOSED
        elif ce_leg.status is LegStatus.CLOSED and pe_leg.status is LegStatus.OPEN:
            final_phase = StranglePhase.CE_STOPPED_PE_ACTIVE
        elif ce_leg.status is LegStatus.OPEN and pe_leg.status is LegStatus.CLOSED:
            final_phase = StranglePhase.PE_STOPPED_CE_ACTIVE

    return replace(
        reconciled,
        phase=final_phase,
        ce_leg=ce_leg,
        pe_leg=pe_leg,
        realized_pnl_paise=reconciled.realized_pnl_paise + ce_pnl + pe_pnl,
        charges_paise=reconciled.charges_paise + ce_chg + pe_chg,
    ), tuple(ce_pos_int + pe_pos_int) + kept_repairs
