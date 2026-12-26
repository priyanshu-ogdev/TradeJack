from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from algotrader.config import CostConfig
from algotrader.costs import (
    compute_order_charges_breakdown,
    compute_sl_limit_paise,
    round_to_tick,
)
from algotrader.dynamic_entry import DynamicEntryConfig, compute_buy_stop_prices
from algotrader.models import OptionType, Side
from algotrader.sizing import compute_order_slices, compute_total_buy_cost_paise

_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_DEFAULT_RISK_FREE_RATE = 0.065  # ~6.5% RBI T-bill proxy for forward discounting
_MIN_IV = 0.005
_MAX_IV = 5.0
_MIN_T_YEARS = 1.0 / (365.0 * 24.0 * 60.0)  # 1-minute floor prevents 0-DTE div-by-zero


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x * _INV_SQRT_2))


def _norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


@dataclass(frozen=True, slots=True)
class Black76Greeks:
    """European option price & Greeks under Black-76 (pure stdlib, BSE Sensex safe)."""

    price: float
    delta: float
    gamma: float
    vega_per_1pct: float
    theta_per_day: float
    theta_per_hour: float


@dataclass(frozen=True, slots=True)
class StrangleDecisionCard:
    """Exact post-charge pre-trade decision summary in integer paise (rupees for Greeks)."""

    trade_date: str
    qty_per_leg: int
    lot_size: int
    ce_slices: tuple[int, ...]
    pe_slices: tuple[int, ...]
    ce_premium_paise: int
    pe_premium_paise: int
    total_buy_charges_paise: int
    total_buy_cost_paise: int
    sl_trigger_ce_paise: int
    sl_limit_ce_paise: int
    sl_trigger_pe_paise: int
    sl_limit_pe_paise: int
    both_sl_at_trigger_net_paise: int
    both_sl_at_limit_net_paise: int
    one_sl_one_cost_net_paise: int
    full_wipeout_loss_paise: int
    upper_breakeven_paise: int
    lower_breakeven_paise: int
    required_up_bps: float
    required_down_bps: float
    ce_iv: float | None
    pe_iv: float | None
    net_delta: float
    net_gamma: float
    net_vega_per_1pct_inr: float
    theta_per_15m_inr: float
    theta_per_hour_inr: float
    within_max_combined_premium: bool | None


@dataclass(frozen=True, slots=True)
class MidTradeSnapshot:
    """Live mid-trade economics after estimated round-trip sell charges."""

    ce_exit_px_paise: int
    pe_exit_px_paise: int
    est_sell_charges_paise: int
    net_liquidation_pnl_paise: int
    pnl_bps_of_cost: int
    ce_sl_trigger_paise: int
    ce_sl_limit_paise: int
    pe_sl_trigger_paise: int
    pe_sl_limit_paise: int
    ce_gap_exposure_paise: int
    pe_gap_exposure_paise: int
    ce_tp_price_paise: int | None
    pe_tp_price_paise: int | None
    ce_trail_activate_paise: int | None
    pe_trail_activate_paise: int | None
    ce_cost_trigger_paise: int
    pe_cost_trigger_paise: int
    in_stagnation_band: bool


@dataclass(frozen=True, slots=True)
class DynamicStopStep:
    dip_pct: float
    low_ltp_paise: int
    trigger_paise: int | None
    limit_paise: int | None
    status: str


def black76_price(
    forward: float,
    strike: float,
    t_years: float,
    sigma: float,
    option_type: OptionType,
    *,
    rate: float = _DEFAULT_RISK_FREE_RATE,
) -> float:
    """Price a European option on forward/futures price F under Black-76."""
    if forward <= 0.0 or strike <= 0.0:
        raise ValueError("forward and strike must be positive")
    t = max(t_years, _MIN_T_YEARS)
    sig = max(sigma, _MIN_IV)
    disc = math.exp(-rate * t)
    vol_sqrt_t = sig * math.sqrt(t)
    d1 = (math.log(forward / strike) + 0.5 * sig * sig * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    if option_type is OptionType.CE:
        return disc * (forward * _norm_cdf(d1) - strike * _norm_cdf(d2))
    return disc * (strike * _norm_cdf(-d2) - forward * _norm_cdf(-d1))


def black76_greeks(
    forward: float,
    strike: float,
    t_years: float,
    sigma: float,
    option_type: OptionType,
    *,
    rate: float = _DEFAULT_RISK_FREE_RATE,
) -> Black76Greeks:
    """Compute Black-76 price, Delta, Gamma, Vega (per 1% IV), and Theta (day & 60m)."""
    t = max(t_years, _MIN_T_YEARS)
    sig = max(sigma, _MIN_IV)
    disc = math.exp(-rate * t)
    sqrt_t = math.sqrt(t)
    vol_sqrt_t = sig * sqrt_t
    d1 = (math.log(forward / strike) + 0.5 * sig * sig * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    pdf = _norm_pdf(d1)
    if option_type is OptionType.CE:
        price = disc * (forward * _norm_cdf(d1) - strike * _norm_cdf(d2))
        delta = disc * _norm_cdf(d1)
    else:
        price = disc * (strike * _norm_cdf(-d2) - forward * _norm_cdf(-d1))
        delta = disc * (_norm_cdf(d1) - 1.0)
    gamma = disc * pdf / (forward * vol_sqrt_t)
    vega_1pct = disc * forward * sqrt_t * pdf * 0.01
    dt_day = min(1.0 / 365.0, t * 0.5)
    dt_hr = min(1.0 / (252.0 * 6.25), t * 0.5)
    theta_day = (
        black76_price(forward, strike, t - dt_day, sig, option_type, rate=rate) - price
    ) * ((1.0 / 365.0) / dt_day)
    theta_hr = (black76_price(forward, strike, t - dt_hr, sig, option_type, rate=rate) - price) * (
        (1.0 / (252.0 * 6.25)) / dt_hr
    )
    return Black76Greeks(
        price=price,
        delta=delta,
        gamma=gamma,
        vega_per_1pct=vega_1pct,
        theta_per_day=theta_day,
        theta_per_hour=theta_hr,
    )


def solve_black76_iv(
    market_price: float,
    forward: float,
    strike: float,
    t_years: float,
    option_type: OptionType,
    *,
    rate: float = _DEFAULT_RISK_FREE_RATE,
) -> float | None:
    """Invert Black-76 implied volatility via safeguarded bisection in [0.5%, 500%]."""
    if (
        not (math.isfinite(market_price) and math.isfinite(forward) and math.isfinite(strike))
        or market_price <= 0.0
        or forward <= 0.0
        or strike <= 0.0
    ):
        return None
    t = max(t_years, _MIN_T_YEARS)
    disc = math.exp(-rate * t)
    intrinsic = disc * max(
        0.0, (forward - strike) if option_type is OptionType.CE else (strike - forward)
    )
    if market_price < intrinsic - 1e-6:
        return None
    lo, hi = _MIN_IV, _MAX_IV
    p_lo = black76_price(forward, strike, t, lo, option_type, rate=rate)
    p_hi = black76_price(forward, strike, t, hi, option_type, rate=rate)
    if market_price <= p_lo:
        return lo
    if market_price >= p_hi:
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p_mid = black76_price(forward, strike, t, mid, option_type, rate=rate)
        if abs(p_mid - market_price) < 1e-5:
            return mid
        if p_mid < market_price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _sell_charges_paise(
    qty: int,
    price_paise: int,
    lot_size: int,
    freeze_qty: int,
    costs: CostConfig,
) -> int:
    slices = compute_order_slices(qty, lot_size, freeze_qty)
    total = 0
    for s_qty in slices:
        bd = compute_order_charges_breakdown(Side.SELL, s_qty * price_paise, costs)
        total += bd.total_paise
    return total


def _solve_post_charge_breakeven(
    strike_paise: int,
    total_buy_cost_paise: int,
    qty: int,
    lot_size: int,
    freeze_qty: int,
    costs: CostConfig,
    *,
    is_upper: bool,
) -> int:
    """Solve spot S where intrinsic * qty - sell_charges(intrinsic) == total_buy_cost_paise."""
    lo = 0
    hi = max(strike_paise, total_buy_cost_paise * 2 // max(1, qty)) + 100_000
    for _ in range(48):
        mid_intrinsic = (lo + hi) // 2
        if mid_intrinsic <= 0:
            net = 0
        else:
            chg = _sell_charges_paise(qty, mid_intrinsic, lot_size, freeze_qty, costs)
            net = qty * mid_intrinsic - chg
        if net < total_buy_cost_paise:
            lo = mid_intrinsic + 1
        else:
            hi = mid_intrinsic
    needed_intrinsic = lo
    if is_upper:
        return strike_paise + needed_intrinsic
    return max(0, strike_paise - needed_intrinsic)


def _strangle_greeks_summary(
    spot_paise: int,
    ce_strike_paise: int,
    pe_strike_paise: int,
    ce_price_paise: int,
    pe_price_paise: int,
    qty_per_leg: int,
    t_years: float,
    rate: float,
) -> tuple[float | None, float | None, float, float, float, float]:
    fwd = spot_paise / 100.0
    k_ce = ce_strike_paise / 100.0
    k_pe = pe_strike_paise / 100.0
    ce_iv = solve_black76_iv(ce_price_paise / 100.0, fwd, k_ce, t_years, OptionType.CE, rate=rate)
    pe_iv = solve_black76_iv(pe_price_paise / 100.0, fwd, k_pe, t_years, OptionType.PE, rate=rate)
    if ce_iv is None or pe_iv is None:
        return ce_iv, pe_iv, 0.0, 0.0, 0.0, 0.0
    gc = black76_greeks(fwd, k_ce, t_years, ce_iv, OptionType.CE, rate=rate)
    gp = black76_greeks(fwd, k_pe, t_years, pe_iv, OptionType.PE, rate=rate)
    theta_hr_inr = (gc.theta_per_hour + gp.theta_per_hour) * qty_per_leg
    vega_1pct_inr = (gc.vega_per_1pct + gp.vega_per_1pct) * qty_per_leg
    return ce_iv, pe_iv, gc.delta + gp.delta, gc.gamma + gp.gamma, vega_1pct_inr, theta_hr_inr


def compute_strangle_decision_card(
    trade_date: date,
    spot_paise: int,
    ce_strike_paise: int,
    pe_strike_paise: int,
    ce_price_paise: int,
    pe_price_paise: int,
    lots: int,
    lot_size: int,
    base_costs: CostConfig,
    *,
    freeze_qty: int = 1000,
    tick_size_paise: int = 5,
    sl_pct: float = 0.50,
    sl_limit_buffer_bps: int = 500,
    sl_limit_min_ticks: int = 2,
    t_years: float = 2.0 / 365.0,
    rate: float = _DEFAULT_RISK_FREE_RATE,
    max_combined_premium_paise: int | None = None,
) -> StrangleDecisionCard:
    """Compute exact pre-trade decision card matching live TradeJack execution math 1:1."""
    if lots <= 0 or lot_size <= 0 or spot_paise <= 0 or ce_price_paise <= 0 or pe_price_paise <= 0:
        raise ValueError("lots, lot_size, spot_paise, and option prices must be positive")
    costs = base_costs.for_trade_date(trade_date)
    qty = lots * lot_size
    slices = compute_order_slices(qty, lot_size, freeze_qty)
    ce_prem, ce_buy_chg = compute_total_buy_cost_paise(
        qty, ce_price_paise, lot_size, freeze_qty, costs
    )
    pe_prem, pe_buy_chg = compute_total_buy_cost_paise(
        qty, pe_price_paise, lot_size, freeze_qty, costs
    )
    total_buy_chg = ce_buy_chg + pe_buy_chg
    total_buy_cost = ce_prem + pe_prem + total_buy_chg

    sl_bps = round(sl_pct * 10_000)
    ce_sl_trig = round_to_tick(
        (ce_price_paise * (10_000 - sl_bps)) // 10_000, tick_size_paise, "down"
    )
    pe_sl_trig = round_to_tick(
        (pe_price_paise * (10_000 - sl_bps)) // 10_000, tick_size_paise, "down"
    )
    ce_sl_lim = compute_sl_limit_paise(
        ce_sl_trig, sl_limit_buffer_bps, sl_limit_min_ticks, tick_size_paise
    )
    pe_sl_lim = compute_sl_limit_paise(
        pe_sl_trig, sl_limit_buffer_bps, sl_limit_min_ticks, tick_size_paise
    )

    ce_trig_net = qty * ce_sl_trig - _sell_charges_paise(
        qty, ce_sl_trig, lot_size, freeze_qty, costs
    )
    pe_trig_net = qty * pe_sl_trig - _sell_charges_paise(
        qty, pe_sl_trig, lot_size, freeze_qty, costs
    )
    ce_lim_net = qty * ce_sl_lim - _sell_charges_paise(qty, ce_sl_lim, lot_size, freeze_qty, costs)
    pe_lim_net = qty * pe_sl_lim - _sell_charges_paise(qty, pe_sl_lim, lot_size, freeze_qty, costs)
    ce_cost_trig = round_to_tick(ce_price_paise, tick_size_paise, "up")
    ce_cost_net = qty * ce_cost_trig - _sell_charges_paise(
        qty, ce_cost_trig, lot_size, freeze_qty, costs
    )
    pe_cost_trig = round_to_tick(pe_price_paise, tick_size_paise, "up")
    pe_cost_net = qty * pe_cost_trig - _sell_charges_paise(
        qty, pe_cost_trig, lot_size, freeze_qty, costs
    )
    one_sl_one_cost = min(ce_trig_net + pe_cost_net, pe_trig_net + ce_cost_net) - total_buy_cost

    upper_be = _solve_post_charge_breakeven(
        ce_strike_paise, total_buy_cost, qty, lot_size, freeze_qty, costs, is_upper=True
    )
    lower_be = _solve_post_charge_breakeven(
        pe_strike_paise, total_buy_cost, qty, lot_size, freeze_qty, costs, is_upper=False
    )
    req_up_bps = ((upper_be - spot_paise) * 10_000.0) / spot_paise
    req_dn_bps = ((spot_paise - lower_be) * 10_000.0) / spot_paise
    ce_iv, pe_iv, net_delta, net_gamma, vega_inr, theta_hr_inr = _strangle_greeks_summary(
        spot_paise,
        ce_strike_paise,
        pe_strike_paise,
        ce_price_paise,
        pe_price_paise,
        qty,
        t_years,
        rate,
    )
    within_cap = (
        None
        if max_combined_premium_paise is None
        else (ce_prem + pe_prem) <= max_combined_premium_paise
    )
    return StrangleDecisionCard(
        trade_date=trade_date.isoformat(),
        qty_per_leg=qty,
        lot_size=lot_size,
        ce_slices=slices,
        pe_slices=slices,
        ce_premium_paise=ce_prem,
        pe_premium_paise=pe_prem,
        total_buy_charges_paise=total_buy_chg,
        total_buy_cost_paise=total_buy_cost,
        sl_trigger_ce_paise=ce_sl_trig,
        sl_limit_ce_paise=ce_sl_lim,
        sl_trigger_pe_paise=pe_sl_trig,
        sl_limit_pe_paise=pe_sl_lim,
        both_sl_at_trigger_net_paise=(ce_trig_net + pe_trig_net) - total_buy_cost,
        both_sl_at_limit_net_paise=(ce_lim_net + pe_lim_net) - total_buy_cost,
        one_sl_one_cost_net_paise=one_sl_one_cost,
        full_wipeout_loss_paise=-total_buy_cost,
        upper_breakeven_paise=upper_be,
        lower_breakeven_paise=lower_be,
        required_up_bps=req_up_bps,
        required_down_bps=req_dn_bps,
        ce_iv=ce_iv,
        pe_iv=pe_iv,
        net_delta=net_delta,
        net_gamma=net_gamma,
        net_vega_per_1pct_inr=vega_inr,
        theta_per_15m_inr=theta_hr_inr * 0.25,
        theta_per_hour_inr=theta_hr_inr,
        within_max_combined_premium=within_cap,
    )


def compute_midtrade_snapshot(
    trade_date: date,
    ce_entry_paise: int,
    pe_entry_paise: int,
    ce_mark_paise: int,
    pe_mark_paise: int,
    qty_per_leg: int,
    lot_size: int,
    base_costs: CostConfig,
    *,
    freeze_qty: int = 1000,
    tick_size_paise: int = 5,
    sl_pct: float = 0.50,
    sl_limit_buffer_bps: int = 500,
    sl_limit_min_ticks: int = 2,
    tp_multiplier: float | None = None,
    trail_activate_pct: float | None = None,
    stagnation_max_loss_bps: int = 1500,
    stagnation_max_profit_bps: int = 1500,
) -> MidTradeSnapshot:
    """Compute live mid-trade net liquidation P&L, SL gap risk, TP, trail & stagnation band."""
    costs = base_costs.for_trade_date(trade_date)
    ce_prem, ce_buy_chg = compute_total_buy_cost_paise(
        qty_per_leg, ce_entry_paise, lot_size, freeze_qty, costs
    )
    pe_prem, pe_buy_chg = compute_total_buy_cost_paise(
        qty_per_leg, pe_entry_paise, lot_size, freeze_qty, costs
    )
    entry_cost = ce_prem + pe_prem
    ce_sell_chg = _sell_charges_paise(qty_per_leg, ce_mark_paise, lot_size, freeze_qty, costs)
    pe_sell_chg = _sell_charges_paise(qty_per_leg, pe_mark_paise, lot_size, freeze_qty, costs)
    est_sell_chg = ce_sell_chg + pe_sell_chg
    gross = (ce_mark_paise - ce_entry_paise + pe_mark_paise - pe_entry_paise) * qty_per_leg
    net_liq = gross - ce_buy_chg - pe_buy_chg - est_sell_chg
    cur_val = (ce_mark_paise + pe_mark_paise) * qty_per_leg
    pnl_bps = ((cur_val - entry_cost) * 10_000) // entry_cost if entry_cost > 0 else 0

    sl_bps = round(sl_pct * 10_000)
    ce_sl_trig = round_to_tick(
        (ce_entry_paise * (10_000 - sl_bps)) // 10_000, tick_size_paise, "down"
    )
    pe_sl_trig = round_to_tick(
        (pe_entry_paise * (10_000 - sl_bps)) // 10_000, tick_size_paise, "down"
    )
    ce_sl_lim = compute_sl_limit_paise(
        ce_sl_trig, sl_limit_buffer_bps, sl_limit_min_ticks, tick_size_paise
    )
    pe_sl_lim = compute_sl_limit_paise(
        pe_sl_trig, sl_limit_buffer_bps, sl_limit_min_ticks, tick_size_paise
    )
    tp_bps = round(tp_multiplier * 10_000) if tp_multiplier is not None else None
    tr_bps = round(trail_activate_pct * 10_000) if trail_activate_pct is not None else None

    return MidTradeSnapshot(
        ce_exit_px_paise=ce_mark_paise,
        pe_exit_px_paise=pe_mark_paise,
        est_sell_charges_paise=est_sell_chg,
        net_liquidation_pnl_paise=net_liq,
        pnl_bps_of_cost=pnl_bps,
        ce_sl_trigger_paise=ce_sl_trig,
        ce_sl_limit_paise=ce_sl_lim,
        pe_sl_trigger_paise=pe_sl_trig,
        pe_sl_limit_paise=pe_sl_lim,
        ce_gap_exposure_paise=(ce_sl_trig - ce_sl_lim) * qty_per_leg,
        pe_gap_exposure_paise=(pe_sl_trig - pe_sl_lim) * qty_per_leg,
        ce_tp_price_paise=(ce_entry_paise * tp_bps) // 10_000 if tp_bps is not None else None,
        pe_tp_price_paise=(pe_entry_paise * tp_bps) // 10_000 if tp_bps is not None else None,
        ce_trail_activate_paise=(
            (ce_entry_paise * (10_000 + tr_bps)) // 10_000 if tr_bps is not None else None
        ),
        pe_trail_activate_paise=(
            (pe_entry_paise * (10_000 + tr_bps)) // 10_000 if tr_bps is not None else None
        ),
        ce_cost_trigger_paise=round_to_tick(ce_entry_paise, tick_size_paise, "up"),
        pe_cost_trigger_paise=round_to_tick(pe_entry_paise, tick_size_paise, "up"),
        in_stagnation_band=-stagnation_max_loss_bps <= pnl_bps <= stagnation_max_profit_bps,
    )


def compute_dynamic_buy_stop_preview(
    current_ltp_paise: int,
    cfg: DynamicEntryConfig,
    *,
    tick_size_paise: int = 5,
    dip_pcts: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 30.0),
) -> tuple[DynamicStopStep, ...]:
    """Preview downward-ratcheting BUY STOPLOSS_LIMIT levels across hypothetical dips."""
    steps: list[DynamicStopStep] = []
    for dip in dip_pcts:
        low_px = round_to_tick(
            max(tick_size_paise, round(current_ltp_paise * (1.0 - dip / 100.0))),
            tick_size_paise,
            "down",
        )
        if low_px < cfg.min_entry_price_paise:
            steps.append(DynamicStopStep(dip, low_px, None, None, "BELOW_FLOOR"))
            continue
        prices = compute_buy_stop_prices(low_px, tick_size_paise, cfg)
        if prices is None:
            steps.append(DynamicStopStep(dip, low_px, None, None, "BLOCKED_BY_CEILING"))
            continue
        trig, lim = prices
        steps.append(DynamicStopStep(dip, low_px, trig, lim, "ARMED"))
    return tuple(steps)
