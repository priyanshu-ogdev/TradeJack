from __future__ import annotations

from dataclasses import dataclass

from algotrader.config import CostConfig
from algotrader.costs import compute_order_charges_paise
from algotrader.models import OptionContract, OrderIntent, Side


@dataclass(frozen=True, slots=True)
class AllocationResult:
    """Exact integer-paise 50/50 capital allocation and BFO freeze-qty slice plan."""

    can_enter: bool
    reason: str
    total_capital_paise: int
    usable_capital_paise: int
    per_leg_budget_paise: int
    ce_lots: int
    pe_lots: int
    ce_qty: int
    pe_qty: int
    ce_slices: tuple[int, ...]
    pe_slices: tuple[int, ...]
    ce_premium_paise: int
    pe_premium_paise: int
    ce_buy_charges_paise: int
    pe_buy_charges_paise: int
    total_estimated_cost_paise: int
    remaining_cash_paise: int
    capped_by_capital: bool


def compute_order_slices(total_qty: int, lot_size: int, freeze_qty: int = 1000) -> tuple[int, ...]:
    """Split total_qty into legal lot-aligned child sizes each <= freeze_qty."""
    if total_qty <= 0:
        raise ValueError(f"total_qty must be > 0, got {total_qty}")
    if lot_size <= 0:
        raise ValueError(f"lot_size must be > 0, got {lot_size}")
    if freeze_qty < lot_size:
        raise ValueError(f"freeze_qty ({freeze_qty}) must be >= lot_size ({lot_size})")
    if total_qty % lot_size != 0:
        raise ValueError(f"total_qty ({total_qty}) must be a multiple of lot_size ({lot_size})")

    max_slice_qty = (freeze_qty // lot_size) * lot_size
    if total_qty <= max_slice_qty:
        return (total_qty,)

    full_slices, rem = divmod(total_qty, max_slice_qty)
    slices = [max_slice_qty] * full_slices
    if rem > 0:
        slices.append(rem)
    return tuple(slices)


def compute_total_buy_cost_paise(
    qty: int,
    price_paise: int,
    lot_size: int,
    freeze_qty: int,
    cost_config: CostConfig,
) -> tuple[int, int]:
    """Return (premium_paise, buy_charges_paise) in O(1) including per-slice brokerage & GST."""
    return _compute_total_side_cost_paise(
        Side.BUY, qty, price_paise, lot_size, freeze_qty, cost_config
    )


def compute_total_sell_cost_paise(
    qty: int,
    price_paise: int,
    lot_size: int,
    freeze_qty: int,
    cost_config: CostConfig,
) -> tuple[int, int]:
    """Return (proceeds_paise, sell_charges_paise) in O(1) incl. per-slice brokerage, STT & GST."""
    return _compute_total_side_cost_paise(
        Side.SELL, qty, price_paise, lot_size, freeze_qty, cost_config
    )


def _compute_total_side_cost_paise(
    side: Side,
    qty: int,
    price_paise: int,
    lot_size: int,
    freeze_qty: int,
    cost_config: CostConfig,
) -> tuple[int, int]:
    if qty < 0:
        raise ValueError(f"qty must be >= 0, got {qty}")
    if qty == 0:
        return 0, 0
    if price_paise <= 0:
        raise ValueError(f"price_paise must be > 0, got {price_paise}")
    if lot_size <= 0 or freeze_qty < lot_size or qty % lot_size != 0:
        raise ValueError("Invalid qty, lot_size, or freeze_qty for slice cost calculation")
    max_slice_qty = (freeze_qty // lot_size) * lot_size
    full_slices, rem = divmod(qty, max_slice_qty)
    notional = qty * price_paise
    total_charges = 0
    if full_slices > 0:
        total_charges += full_slices * compute_order_charges_paise(
            side, max_slice_qty * price_paise, cost_config
        )
    if rem > 0:
        total_charges += compute_order_charges_paise(side, rem * price_paise, cost_config)
    return notional, total_charges


def _max_affordable_lots(
    budget_paise: int,
    max_price_paise: int,
    lot_size: int,
    freeze_qty: int,
    cost_config: CostConfig,
    lot_cap: int | None,
) -> tuple[int, int, int, int]:
    """Return (lots, qty, premium_paise, buy_charges_paise) via O(log N) binary search."""
    if budget_paise <= 0 or max_price_paise <= 0 or lot_size <= 0:
        return 0, 0, 0, 0
    one_lot_prem = lot_size * max_price_paise
    hi = budget_paise // one_lot_prem
    if lot_cap is not None:
        hi = min(hi, lot_cap)
    if hi <= 0:
        return 0, 0, 0, 0

    lo = 1
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        qty = mid * lot_size
        prem, chg = compute_total_buy_cost_paise(
            qty, max_price_paise, lot_size, freeze_qty, cost_config
        )
        if prem + chg <= budget_paise:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best <= 0:
        return 0, 0, 0, 0
    qty = best * lot_size
    prem, chg = compute_total_buy_cost_paise(
        qty, max_price_paise, lot_size, freeze_qty, cost_config
    )
    return best, qty, prem, chg


def _max_equal_lots(
    usable_paise: int,
    ce_contract: OptionContract,
    pe_contract: OptionContract,
    ce_max_price_paise: int,
    pe_max_price_paise: int,
    cost_config: CostConfig,
    lot_cap: int | None,
) -> tuple[int, int, int, int, int]:
    """Return (common_lots, ce_prem, ce_chg, pe_prem, pe_chg) via combined binary search."""
    one_pair = ce_contract.lot_size * ce_max_price_paise + pe_contract.lot_size * pe_max_price_paise
    if usable_paise <= 0 or one_pair <= 0:
        return 0, 0, 0, 0, 0
    hi = usable_paise // one_pair
    if lot_cap is not None:
        hi = min(hi, lot_cap)
    if hi <= 0:
        return 0, 0, 0, 0, 0
    lo = 1
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        c_p, c_c = compute_total_buy_cost_paise(
            mid * ce_contract.lot_size,
            ce_max_price_paise,
            ce_contract.lot_size,
            ce_contract.freeze_qty,
            cost_config,
        )
        p_p, p_c = compute_total_buy_cost_paise(
            mid * pe_contract.lot_size,
            pe_max_price_paise,
            pe_contract.lot_size,
            pe_contract.freeze_qty,
            cost_config,
        )
        if c_p + c_c + p_p + p_c <= usable_paise:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best <= 0:
        return 0, 0, 0, 0, 0
    c_p, c_c = compute_total_buy_cost_paise(
        best * ce_contract.lot_size,
        ce_max_price_paise,
        ce_contract.lot_size,
        ce_contract.freeze_qty,
        cost_config,
    )
    p_p, p_c = compute_total_buy_cost_paise(
        best * pe_contract.lot_size,
        pe_max_price_paise,
        pe_contract.lot_size,
        pe_contract.freeze_qty,
        cost_config,
    )
    return best, c_p, c_c, p_p, p_c


def _empty_allocation(
    reason: str,
    total_capital_paise: int,
    usable_capital_paise: int,
    per_leg_budget_paise: int,
) -> AllocationResult:
    return AllocationResult(
        can_enter=False,
        reason=reason,
        total_capital_paise=total_capital_paise,
        usable_capital_paise=usable_capital_paise,
        per_leg_budget_paise=per_leg_budget_paise,
        ce_lots=0,
        pe_lots=0,
        ce_qty=0,
        pe_qty=0,
        ce_slices=(),
        pe_slices=(),
        ce_premium_paise=0,
        pe_premium_paise=0,
        ce_buy_charges_paise=0,
        pe_buy_charges_paise=0,
        total_estimated_cost_paise=0,
        remaining_cash_paise=max(0, total_capital_paise),
        capped_by_capital=True,
    )


def allocate_strangle_lots(
    total_capital_paise: int,
    ce_contract: OptionContract,
    pe_contract: OptionContract,
    ce_max_price_paise: int,
    pe_max_price_paise: int,
    cost_config: CostConfig,
    *,
    target_lots: int | None = None,
    safety_buffer_bps: int = 200,
    max_combined_premium_paise: int | None = None,
    require_equal_lots: bool = True,
) -> AllocationResult:
    """Allocate capital 50% CE / 50% PE in exact whole lots including slice fees & buffer."""
    if total_capital_paise < 0:
        raise ValueError(f"total_capital_paise must be >= 0, got {total_capital_paise}")
    if ce_max_price_paise <= 0 or pe_max_price_paise <= 0:
        raise ValueError("ce_max_price_paise and pe_max_price_paise must be > 0")
    if not (0 <= safety_buffer_bps < 10_000):
        raise ValueError(f"safety_buffer_bps must be in [0, 10000), got {safety_buffer_bps}")
    if target_lots is not None and target_lots < 1:
        raise ValueError(f"target_lots must be >= 1 when set, got {target_lots}")

    effective_cap = total_capital_paise
    if max_combined_premium_paise is not None:
        if max_combined_premium_paise <= 0:
            raise ValueError(
                f"max_combined_premium_paise must be > 0 when set, got {max_combined_premium_paise}"
            )
        effective_cap = min(total_capital_paise, max_combined_premium_paise)
    usable = (effective_cap * (10_000 - safety_buffer_bps)) // 10_000
    per_leg = usable // 2

    if require_equal_lots:
        common, ce_prem, ce_chg, pe_prem, pe_chg = _max_equal_lots(
            usable,
            ce_contract,
            pe_contract,
            ce_max_price_paise,
            pe_max_price_paise,
            cost_config,
            target_lots,
        )
        ce_lots = pe_lots = common
        ce_qty = common * ce_contract.lot_size
        pe_qty = common * pe_contract.lot_size
    else:
        ce_lots, ce_qty, ce_prem, ce_chg = _max_affordable_lots(
            per_leg,
            ce_max_price_paise,
            ce_contract.lot_size,
            ce_contract.freeze_qty,
            cost_config,
            target_lots,
        )
        pe_lots, pe_qty, pe_prem, pe_chg = _max_affordable_lots(
            per_leg,
            pe_max_price_paise,
            pe_contract.lot_size,
            pe_contract.freeze_qty,
            cost_config,
            target_lots,
        )

    if ce_lots < 1 or pe_lots < 1:
        return _empty_allocation(
            "INSUFFICIENT_CAPITAL_FOR_BOTH_LEGS", total_capital_paise, usable, per_leg
        )

    ce_slices = compute_order_slices(ce_qty, ce_contract.lot_size, ce_contract.freeze_qty)
    pe_slices = compute_order_slices(pe_qty, pe_contract.lot_size, pe_contract.freeze_qty)
    total_cost = ce_prem + ce_chg + pe_prem + pe_chg
    capped = target_lots is not None and (ce_lots < target_lots or pe_lots < target_lots)
    reason = "OK_CAPPED_BY_CAPITAL" if capped else "OK"
    return AllocationResult(
        can_enter=True,
        reason=reason,
        total_capital_paise=total_capital_paise,
        usable_capital_paise=usable,
        per_leg_budget_paise=per_leg,
        ce_lots=ce_lots,
        pe_lots=pe_lots,
        ce_qty=ce_qty,
        pe_qty=pe_qty,
        ce_slices=ce_slices,
        pe_slices=pe_slices,
        ce_premium_paise=ce_prem,
        pe_premium_paise=pe_prem,
        ce_buy_charges_paise=ce_chg,
        pe_buy_charges_paise=pe_chg,
        total_estimated_cost_paise=total_cost,
        remaining_cash_paise=total_capital_paise - total_cost,
        capped_by_capital=capped,
    )


def slice_intent(intent: OrderIntent) -> tuple[OrderIntent, ...]:
    """Split an OrderIntent exceeding contract.freeze_qty into lot-aligned child intents."""
    slices = compute_order_slices(intent.qty, intent.contract.lot_size, intent.contract.freeze_qty)
    if len(slices) == 1:
        return (intent,)
    if intent.order_id is not None:
        raise ValueError(
            "Cannot slice an intent bound to an existing order_id; modify/cancel per child order"
        )
    max_suffix_len = len(f"S{len(slices)}")
    if intent.order_tag and len(intent.order_tag) + max_suffix_len > 19:
        raise ValueError(
            f"order_tag {intent.order_tag!r} leaves insufficient room for slice suffix "
            f"(max base len {19 - max_suffix_len})"
        )
    return tuple(
        OrderIntent(
            intent_type=intent.intent_type,
            leg_side=intent.leg_side,
            contract=intent.contract,
            transaction_type=intent.transaction_type,
            variety=intent.variety,
            order_type=intent.order_type,
            qty=sq,
            price_paise=intent.price_paise,
            trigger_paise=intent.trigger_paise,
            order_id=intent.order_id,
            reason=intent.reason,
            order_tag=f"{intent.order_tag}S{idx}" if intent.order_tag else "",
        )
        for idx, sq in enumerate(slices, start=1)
    )
