from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date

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
    val = float(str(raw))
    return round(val) if math.isfinite(val) else 0


def _safe_paise(raw: object) -> int:
    if raw is None or raw == "" or isinstance(raw, bool):
        return 0
    # Check JSON/float bounds safely to avoid OverflowError on 1e308 * 100.
    raw = str(raw)
    val = float(raw)
    scaled = val * 100.0
    return round(scaled) if (math.isfinite(scaled) and scaled > 0.0) else 0


def _order_tag_of(row: Mapping[str, object]) -> str:
    return str(row.get("ordertag") or "").strip().upper()


def _row_matches_exch_prod(row: Mapping[str, object], want_prod: str) -> bool:
    exch = str(row.get("exchange") or "").strip().upper()
    prod = str(row.get("producttype") or "").strip().upper()
    if exch and exch != "BFO":
        return False
    return not (prod and prod != want_prod)


def _row_fill_paise(row: Mapping[str, object]) -> int:
    for key in ("fillprice", "averageprice", "price"):
        px = _safe_paise(row.get(key))
        if px > 0:
            return px
    return 0


def _tradebook_vwap_by_order(
    trade_book: Sequence[Mapping[str, object]],
    *,
    product_type: str | None = None,
) -> dict[str, tuple[int, int]]:
    """Map orderid -> (total_qty, total_value_paise) from deduplicated tradeBook fills."""
    want_prod = product_type.strip().upper() if product_type else ""
    qty_by_oid: dict[str, int] = {}
    val_by_oid: dict[str, int] = {}
    seen_fills: set[str] = set()
    for row in trade_book:
        if want_prod and not _row_matches_exch_prod(row, want_prod):
            continue
        fill_id = str(row.get("tradeid") or row.get("fillid") or "").strip()
        if fill_id:
            if fill_id in seen_fills:
                continue
            seen_fills.add(fill_id)
        oid = str(row.get("orderid") or "").strip()
        if not oid:
            continue
        raw_qty = row.get("fillsize")
        if raw_qty in (None, ""):
            raw_qty = row.get("filledshares")
        qty = _safe_int(raw_qty)
        px = _row_fill_paise(row)
        if qty <= 0 or px <= 0:
            continue
        qty_by_oid[oid] = qty_by_oid.get(oid, 0) + qty
        val_by_oid[oid] = val_by_oid.get(oid, 0) + qty * px
    return {oid: (q, val_by_oid[oid]) for oid, q in qty_by_oid.items() if q > 0}


def _enrich_order_book_with_trades(
    order_book: Sequence[Mapping[str, object]],
    trade_book: Sequence[Mapping[str, object]],
    *,
    product_type: str | None = None,
) -> list[dict[str, object]]:
    totals = _tradebook_vwap_by_order(trade_book, product_type=product_type)
    enriched: list[dict[str, object]] = []
    for row in order_book:
        copy = dict(row)
        oid = str(copy.get("orderid") or "").strip()
        if oid in totals:
            t_qty, t_val = totals[oid]
            t_vwap = (t_val + t_qty // 2) // t_qty
            prev_qty = _safe_int(copy.get("filledshares"))
            if (_safe_paise(copy.get("averageprice")) <= 0 or t_qty > prev_qty) and t_vwap > 0:
                copy["averageprice"] = f"{t_vwap / 100.0:.2f}"
            if prev_qty < t_qty:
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
    product_type: str = "",
) -> bool:
    if product_type and not _row_matches_exch_prod(row, product_type.strip().upper()):
        return False
    if str(row.get("symboltoken") or "") != tok:
        return False
    if str(row.get("transactiontype") or "").strip().upper() != side_str:
        return False
    row_variety = str(row.get("variety") or "NORMAL").strip().upper()
    row_ordertype = str(row.get("ordertype") or "").strip().upper()
    is_sl_row = row_variety == "STOPLOSS" or row_ordertype in ("STOPLOSS_LIMIT", "STOPLOSS_MARKET")
    if is_sl and not is_sl_row:
        return False
    if not is_sl and slot_attr == "exit_order_id" and is_sl_row:
        return False
    row_tag = _order_tag_of(row)
    if not want_tag:
        return False
    return row_tag == want_tag


def _correlate_missing_order_ids(
    leg: LegPosition | None,
    orders: Sequence[Mapping[str, object]],
    *,
    product_type: str = "",
    used_order_ids: set[str] | None = None,
) -> LegPosition | None:
    if leg is None or leg.status is LegStatus.CLOSED:
        return leg
    used = used_order_ids if used_order_ids is not None else set()
    for existing in (leg.entry_order_id, leg.sl_order_id, leg.exit_order_id):
        if existing:
            used.add(existing)
    slot_checks = (
        ("entry_order_id", "entry_tag", "BUY", False, (LegStatus.ENTRY_PENDING,)),
        ("sl_order_id", "sl_tag", "SELL", True, (LegStatus.OPEN, LegStatus.EXIT_PENDING)),
        ("exit_order_id", "exit_tag", "SELL", False, (LegStatus.EXIT_PENDING,)),
    )
    updated = leg
    for slot_attr, tag_attr, side_str, is_sl, req_statuses in slot_checks:
        if getattr(updated, slot_attr) is not None or updated.status not in req_statuses:
            continue
        want_tag = str(getattr(updated, tag_attr) or "").strip().upper()
        if not want_tag:
            continue
        for row in reversed(orders):
            oid = str(row.get("orderid") or "").strip()
            if not oid or oid in used:
                continue
            if not _row_matches_slot(
                row,
                leg.contract.token,
                side_str,
                want_tag,
                slot_attr,
                is_sl=is_sl,
                product_type=product_type,
            ):
                continue
            used.add(oid)
            updated = replace(updated, **{slot_attr: oid})
            break
    return updated


def _bfo_netqty_by_token(
    positions: Sequence[Mapping[str, object]],
    product_type: str,
) -> tuple[dict[str, int], set[str]]:
    """Return (matching_netqty_by_token, other_product_tokens) requiring explicit BFO/product."""
    want_prod = product_type.strip().upper()
    out: dict[str, int] = {}
    other_prod: set[str] = set()
    for row in positions:
        exch = str(row.get("exchange") or "").strip().upper()
        prod = str(row.get("producttype") or "").strip().upper()
        tok = str(row.get("symboltoken") or "").strip()
        if not tok or exch != "BFO":
            continue
        netqty = _safe_int(row.get("netqty"))
        if prod != want_prod:
            if netqty != 0:
                other_prod.add(tok)
            continue
        out[tok] = out.get(tok, 0) + netqty
    return out, other_prod


def _tradebook_sell_stats_by_token(
    trade_book: Sequence[Mapping[str, object]],
    *,
    product_type: str = "",
) -> dict[str, tuple[int, int, frozenset[str]]]:
    """Return token -> (total_sell_qty, total_sell_value_paise, distinct_order_ids)."""
    want_prod = product_type.strip().upper()
    qty_by_tok: dict[str, int] = {}
    val_by_tok: dict[str, int] = {}
    oids_by_tok: dict[str, set[str]] = {}
    seen_fills: set[str] = set()
    for row in trade_book:
        if want_prod and not _row_matches_exch_prod(row, want_prod):
            continue
        fill_id = str(row.get("tradeid") or row.get("fillid") or "").strip()
        if fill_id:
            if fill_id in seen_fills:
                continue
            seen_fills.add(fill_id)
        tok = str(row.get("symboltoken") or "").strip()
        side = str(row.get("transactiontype") or "").strip().upper()
        if not tok or side != "SELL":
            continue
        raw_qty = row.get("fillsize")
        if raw_qty in (None, ""):
            raw_qty = row.get("filledshares")
        qty = _safe_int(raw_qty)
        px = _row_fill_paise(row)
        if qty <= 0 or px <= 0:
            continue
        qty_by_tok[tok] = qty_by_tok.get(tok, 0) + qty
        val_by_tok[tok] = val_by_tok.get(tok, 0) + qty * px
        oid = str(row.get("orderid") or "").strip()
        oids_by_tok.setdefault(tok, set()).add(oid or f"anon_{len(oids_by_tok.get(tok, ()))}")
    return {
        tok: (qty_by_tok[tok], val_by_tok[tok], frozenset(oids_by_tok.get(tok, ())))
        for tok in qty_by_tok
        if qty_by_tok[tok] > 0
    }


def _match_sell_for_order_id(
    leg: LegPosition,
    oid: str,
    trade_totals: dict[str, tuple[int, int]],
) -> tuple[int, bool] | None:
    if oid not in trade_totals:
        return None
    t_qty, t_val = trade_totals[oid]
    is_sl = oid == leg.sl_order_id
    already = leg.sl_filled_qty if is_sl else leg.exit_filled_qty
    prev_val = leg.sl_filled_value_paise if is_sl else leg.exit_filled_value_paise
    if t_qty - already != leg.qty:
        return None
    delta_val = t_val - prev_val
    if delta_val <= 0:
        return None
    return delta_val, (already == 0)


def _sell_tag_delta(
    leg: LegPosition,
    row: Mapping[str, object],
    trade_totals: dict[str, tuple[int, int]],
    want_tags: set[str],
) -> tuple[int, bool] | None:
    if str(row.get("symboltoken") or "") != leg.contract.token:
        return None
    if str(row.get("transactiontype") or "").strip().upper() != "SELL":
        return None
    row_tag = _order_tag_of(row)
    if row_tag not in want_tags:
        return None
    is_sl_tag = bool(leg.sl_tag and row_tag == leg.sl_tag.strip().upper())
    already = leg.sl_filled_qty if is_sl_tag else leg.exit_filled_qty
    prev_val = leg.sl_filled_value_paise if is_sl_tag else leg.exit_filled_value_paise
    oid = str(row.get("orderid") or "").strip()
    if oid and oid in trade_totals:
        t_qty, t_val = trade_totals[oid]
        if t_qty - already == leg.qty and t_val - prev_val > 0:
            return t_val - prev_val, (already == 0)
    status_str = str(row.get("status") or "").strip().lower()
    row_qty = _safe_int(row.get("filledshares"))
    if status_str == "complete" and row_qty - already == leg.qty:
        px = _safe_paise(row.get("averageprice"))
        if px > 0 and row_qty * px - prev_val > 0:
            return row_qty * px - prev_val, (already == 0)
    return None


def _match_sell_by_tags(
    leg: LegPosition,
    orders: Sequence[Mapping[str, object]],
    trade_totals: dict[str, tuple[int, int]],
    *,
    product_type: str = "",
) -> tuple[int, bool] | None:
    want_prod = product_type.strip().upper()
    want_tags = {t.strip().upper() for t in (leg.exit_tag, leg.sl_tag) if t.strip()}
    if not want_tags:
        return None
    for row in reversed(orders):
        if want_prod and not _row_matches_exch_prod(row, want_prod):
            continue
        matched = _sell_tag_delta(leg, row, trade_totals, want_tags)
        if matched is not None:
            return matched
    return None


def _match_single_complete_sell_order(
    leg: LegPosition,
    orders: Sequence[Mapping[str, object]],
    *,
    product_type: str = "",
) -> tuple[int, bool] | None:
    if leg.closed_exit_qty > 0:
        return None
    want_prod = product_type.strip().upper()
    complete_sells = [
        row
        for row in orders
        if (not want_prod or _row_matches_exch_prod(row, want_prod))
        and str(row.get("symboltoken") or "") == leg.contract.token
        and str(row.get("transactiontype") or "").strip().upper() == "SELL"
        and str(row.get("status") or "").strip().lower() == "complete"
        and _safe_int(row.get("filledshares")) >= leg.qty
        and _safe_paise(row.get("averageprice")) > 0
    ]
    if len(complete_sells) == 1:
        return leg.qty * _safe_paise(complete_sells[0].get("averageprice")), True
    return None


def _token_sell_match(
    leg: LegPosition,
    stats: tuple[int, int, frozenset[str]],
) -> tuple[int, bool] | None:
    tok_qty, tok_val, tok_oids = stats
    if len(tok_oids) != 1 or tok_val <= 0:
        return None
    if leg.closed_exit_qty > 0:
        if tok_qty - leg.closed_exit_qty != leg.qty or tok_val <= leg.closed_exit_value_paise:
            return None
        return tok_val - leg.closed_exit_value_paise, False
    if tok_qty == leg.qty:
        return tok_val, True
    return None


def _match_sell_for_leg(
    leg: LegPosition,
    orders: Sequence[Mapping[str, object]],
    trade_vwaps: dict[str, tuple[int, int]],
    sell_stats_by_tok: dict[str, tuple[int, int, frozenset[str]]],
    *,
    trades_today: int,
    product_type: str = "",
) -> tuple[int, bool] | None:
    """Return (marginal_fill_val_paise, is_new_order) strictly avoiding cross-trade mixing."""
    for oid in (leg.exit_order_id, leg.sl_order_id):
        if oid:
            matched = _match_sell_for_order_id(leg, oid, trade_vwaps)
            if matched is not None:
                return matched
    tag_match = _match_sell_by_tags(leg, orders, trade_vwaps, product_type=product_type)
    if tag_match is not None:
        return tag_match
    if trades_today > 1:
        return None
    stats = sell_stats_by_tok.get(leg.contract.token)
    if stats is None:
        return _match_single_complete_sell_order(leg, orders, product_type=product_type)
    return _token_sell_match(leg, stats)


def _sl_cancel_variety(orders: Sequence[Mapping[str, object]], sl_oid: str) -> OrderVariety:
    for row in orders:
        if str(row.get("orderid") or "").strip() == sl_oid:
            if str(row.get("variety") or "").strip().upper() == "NORMAL":
                return OrderVariety.NORMAL
            break
    return OrderVariety.STOPLOSS


def _handle_flat_position_leg(
    leg: LegPosition,
    leg_side: OptionType,
    orders: Sequence[Mapping[str, object]],
    trade_vwaps: dict[str, tuple[int, int]],
    sell_stats_by_tok: dict[str, tuple[int, int, frozenset[str]]],
    cost_config: CostConfig,
    *,
    trades_today: int,
    product_type: str = "",
) -> tuple[LegPosition, list[OrderIntent], int, int, str]:
    matched = _match_sell_for_leg(
        leg,
        orders,
        trade_vwaps,
        sell_stats_by_tok,
        trades_today=trades_today,
        product_type=product_type,
    )
    if matched is None:
        # Explicit netqty==0 with no unambiguous matching sell fill: halt!
        return leg, [], 0, 0, "EXTERNAL_CLOSE_PRICE_UNKNOWN"
    fill_val_delta, is_new_order = matched
    corroborated_px = fill_val_delta // leg.qty if leg.qty > 0 else 0
    intents: list[OrderIntent] = []
    pending_cancel_oid: str | None = leg.pending_cancel_order_id
    if leg.sl_order_id is not None:
        pending_cancel_oid = leg.sl_order_id
        intents.append(
            OrderIntent(
                intent_type=IntentType.CANCEL_ORDER,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=_sl_cancel_variety(orders, leg.sl_order_id),
                order_type=OrderType.STOPLOSS_LIMIT,
                qty=leg.qty,
                order_id=leg.sl_order_id,
                reason=ExitReason.MANUAL,
            )
        )
    if leg.exit_order_id is not None and leg.exit_order_is_limit:
        pending_cancel_oid = pending_cancel_oid or leg.exit_order_id
        intents.append(
            OrderIntent(
                intent_type=IntentType.CANCEL_ORDER,
                leg_side=leg_side,
                contract=leg.contract,
                transaction_type=Side.SELL,
                variety=OrderVariety.NORMAL,
                order_type=OrderType.LIMIT,
                qty=leg.qty,
                order_id=leg.exit_order_id,
                reason=ExitReason.MANUAL,
            )
        )
    pnl_delta = fill_val_delta - leg.entry_price_paise * leg.qty if leg.entry_price_paise > 0 else 0
    chg_delta = compute_order_charges_paise(
        Side.SELL, fill_val_delta, cost_config, include_flat_brokerage=is_new_order
    )
    cum_qty = leg.closed_exit_qty + leg.qty
    cum_val = leg.closed_exit_value_paise + fill_val_delta
    closed = replace(
        leg,
        qty=cum_qty,
        status=LegStatus.CLOSED,
        exit_price_paise=cum_val // cum_qty if cum_qty > 0 else corroborated_px,
        exit_reason=ExitReason.MANUAL,
        sl_order_id=None,
        exit_order_id=leg.exit_order_id or leg.sl_order_id,
        closed_exit_qty=cum_qty,
        closed_exit_value_paise=cum_val,
        exit_order_is_limit=False,
        exit_order_sent_ns=-1,
        # Preserve pending_cancel_order_id on CLOSED leg so transient cancel retries survive!
        pending_cancel_order_id=pending_cancel_oid,
        sell_order_count=leg.sell_order_count + (1 if is_new_order else 0),
    )
    return closed, intents, pnl_delta, chg_delta, ""


def _apply_position_crosscheck_for_leg(
    leg: LegPosition | None,
    leg_side: OptionType,
    netqty_by_tok: dict[str, int],
    other_prod_tokens: set[str],
    orders: Sequence[Mapping[str, object]],
    trade_vwaps: dict[str, tuple[int, int]],
    sell_stats_by_tok: dict[str, tuple[int, int, frozenset[str]]],
    cost_config: CostConfig,
    *,
    trades_today: int,
    product_type: str = "",
) -> tuple[LegPosition | None, list[OrderIntent], int, int, str]:
    if leg is None or leg.status is LegStatus.CLOSED or leg.status is LegStatus.ENTRY_PENDING:
        return leg, [], 0, 0, ""
    if leg.contract.token in other_prod_tokens:
        return leg, [], 0, 0, "OTHER_PRODUCT_POSITION_MISMATCH"
    if leg.contract.token not in netqty_by_tok:
        # Missing/empty position snapshot may be transient broker lag; never cancel live SL!
        return leg, [], 0, 0, ""

    actual_net = netqty_by_tok[leg.contract.token]
    if actual_net < 0:
        return leg, [], 0, 0, "UNEXPECTED_SHORT_POSITION"
    if actual_net == leg.qty:
        return leg, [], 0, 0, ""
    if actual_net == 0:
        return _handle_flat_position_leg(
            leg,
            leg_side,
            orders,
            trade_vwaps,
            sell_stats_by_tok,
            cost_config,
            trades_today=trades_today,
            product_type=product_type,
        )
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
    reset_monotonic_timers: bool = True,
    skip_cancel_orphan_sides: frozenset[OptionType] = frozenset(),
) -> tuple[StrangleState, tuple[OrderIntent, ...]]:
    """Triple-source reconciliation: orderBook + tradeBook + position cross-check."""
    cfg = strategy_config or StrategyConfig()
    costs = cost_config or CostConfig.for_trade_date(date.fromisoformat(state.trade_date))
    netqty_by_tok, other_prod_tokens = _bfo_netqty_by_token(positions, product_type)
    trade_vwaps = _tradebook_vwap_by_order(trade_book, product_type=product_type)
    sell_stats_by_tok = _tradebook_sell_stats_by_token(trade_book, product_type=product_type)
    enriched_orders = _enrich_order_book_with_trades(
        order_book, trade_book, product_type=product_type
    )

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

    used_oids: set[str] = set()
    correlated = replace(
        state,
        ce_leg=_correlate_missing_order_ids(
            state.ce_leg, enriched_orders, product_type=product_type, used_order_ids=used_oids
        ),
        pe_leg=_correlate_missing_order_ids(
            state.pe_leg, enriched_orders, product_type=product_type, used_order_ids=used_oids
        ),
    )
    reconciled, repair_intents = reconcile_with_broker_snapshot(
        correlated,
        enriched_orders,
        cfg,
        costs,
        reset_monotonic_timers=reset_monotonic_timers,
        skip_cancel_orphan_sides=skip_cancel_orphan_sides,
    )
    if reconciled.phase is StranglePhase.HALTED:
        return reconciled, ()

    ce_leg, ce_pos_int, ce_pnl, ce_chg, ce_halt = _apply_position_crosscheck_for_leg(
        reconciled.ce_leg,
        OptionType.CE,
        netqty_by_tok,
        other_prod_tokens,
        enriched_orders,
        trade_vwaps,
        sell_stats_by_tok,
        costs,
        trades_today=reconciled.trades_today,
        product_type=product_type,
    )
    pe_leg, pe_pos_int, pe_pnl, pe_chg, pe_halt = _apply_position_crosscheck_for_leg(
        reconciled.pe_leg,
        OptionType.PE,
        netqty_by_tok,
        other_prod_tokens,
        enriched_orders,
        trade_vwaps,
        sell_stats_by_tok,
        costs,
        trades_today=reconciled.trades_today,
        product_type=product_type,
    )
    if ce_halt or pe_halt:
        # Apply any non-halting flat sibling state BEFORE emitting flat_cancels so cancel
        # confirmation can NEVER trigger SL_REJECTED_EXIT naked short SELL!
        next_ce = ce_leg if not ce_halt else reconciled.ce_leg
        next_pe = pe_leg if not pe_halt else reconciled.pe_leg
        pnl_add = (ce_pnl if not ce_halt else 0) + (pe_pnl if not pe_halt else 0)
        chg_add = (ce_chg if not ce_halt else 0) + (pe_chg if not pe_halt else 0)
        flat_cancels = tuple(
            it
            for it in (ce_pos_int + pe_pos_int)
            if it.intent_type is IntentType.CANCEL_ORDER
            and (
                (it.leg_side is OptionType.CE and not ce_halt)
                or (it.leg_side is OptionType.PE and not pe_halt)
            )
        )
        return replace(
            reconciled,
            phase=StranglePhase.HALTED,
            halt_reason=ce_halt or pe_halt,
            ce_leg=next_ce,
            pe_leg=next_pe,
            realized_pnl_paise=reconciled.realized_pnl_paise + pnl_add,
            charges_paise=reconciled.charges_paise + chg_add,
        ), flat_cancels

    # Suppress duplicate repair intents on legs already closed by position() sync.
    kept_repairs = tuple(
        intent
        for intent in repair_intents
        if (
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
    last_reason = reconciled.last_exit_reason
    for prev_l, cur_l in ((reconciled.ce_leg, ce_leg), (reconciled.pe_leg, pe_leg)):
        if (
            cur_l is not None
            and cur_l.status is LegStatus.CLOSED
            and (prev_l is None or prev_l.status is not LegStatus.CLOSED)
            and cur_l.exit_reason is not None
            and last_reason
            not in (
                ExitReason.ORPHAN_UNWIND,
                ExitReason.SL_REJECTED_EXIT,
                ExitReason.KILL_SWITCH,
            )
        ):
            last_reason = cur_l.exit_reason
    final_phase = _compute_reconciled_phase(reconciled.phase, ce_leg, pe_leg)
    return replace(
        reconciled,
        phase=final_phase,
        ce_leg=ce_leg,
        pe_leg=pe_leg,
        realized_pnl_paise=reconciled.realized_pnl_paise + ce_pnl + pe_pnl,
        charges_paise=reconciled.charges_paise + ce_chg + pe_chg,
        last_exit_reason=last_reason,
    ), tuple(ce_pos_int + pe_pos_int) + kept_repairs


def _compute_reconciled_phase(
    current: StranglePhase,
    ce_leg: LegPosition | None,
    pe_leg: LegPosition | None,
) -> StranglePhase:
    if current is StranglePhase.HALTED or ce_leg is None or pe_leg is None:
        return current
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
    return current
