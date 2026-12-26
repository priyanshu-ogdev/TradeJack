from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from algotrader.config import CostConfig
from algotrader.costs import compute_sl_limit_paise, round_to_tick
from algotrader.dynamic_entry import DynamicEntryConfig, compute_buy_stop_prices
from algotrader.models import OptionType
from algotrader.sizing import compute_total_buy_cost_paise, compute_total_sell_cost_paise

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


def default_sensex_lot_size(trade_d: date, *, expiry_date: date | None = None) -> int:
    """Return statutory BSE Sensex option lot size (20 -> 25 from 07JAN2027 expiry)."""
    if expiry_date is not None:
        return 25 if expiry_date >= date(2027, 1, 7) else 20
    return 25 if trade_d >= date(2027, 1, 1) else 20


@dataclass(frozen=True, slots=True)
class Black76Greeks:
    """European option price & Greeks under Black-76 (pure stdlib, calendar-year theta)."""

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
    upper_breakeven_paise: int | None
    lower_breakeven_paise: int | None
    required_up_bps: float | None
    required_down_bps: float | None
    ce_iv: float | None
    pe_iv: float | None
    net_delta: float | None
    net_gamma: float | None
    net_vega_per_1pct_inr: float | None
    theta_per_15m_inr: float | None
    theta_per_hour_inr: float | None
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


def _validate_b76_inputs(
    forward: float,
    strike: float,
    t_years: float,
    sigma: float,
    rate: float,
) -> tuple[float, float]:
    if not all(math.isfinite(v) for v in (forward, strike, t_years, sigma, rate)):
        raise ValueError("Black-76 inputs must be finite")
    if forward <= 0.0 or strike <= 0.0:
        raise ValueError("forward and strike must be positive")
    if t_years <= 0.0:
        raise ValueError("t_years must be positive")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    return max(t_years, _MIN_T_YEARS), max(sigma, _MIN_IV)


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
    t, sig = _validate_b76_inputs(forward, strike, t_years, sigma, rate)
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
    """Compute Black-76 price, Delta, Gamma, Vega (1% IV), and analytical calendar Theta."""
    t, sig = _validate_b76_inputs(forward, strike, t_years, sigma, rate)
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
    # Exact analytical Black-76 calendar theta (identical formula for CE and PE).
    theta_annual = -(disc * forward * pdf * sig / (2.0 * sqrt_t)) + rate * price
    return Black76Greeks(
        price=price,
        delta=delta,
        gamma=gamma,
        vega_per_1pct=vega_1pct,
        theta_per_day=theta_annual / 365.0,
        theta_per_hour=theta_annual / (365.0 * 24.0),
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
    """Invert Black-76 implied volatility via bisection in [0.5%, 500%] (None on violation)."""
    if (
        not all(math.isfinite(v) for v in (market_price, forward, strike, t_years, rate))
        or market_price <= 0.0
        or forward <= 0.0
        or strike <= 0.0
        or t_years <= 0.0
    ):
        return None
    t = max(t_years, _MIN_T_YEARS)
    disc = math.exp(-rate * t)
    intrinsic = disc * max(
        0.0, (forward - strike) if option_type is OptionType.CE else (strike - forward)
    )
    upper_bound = disc * (forward if option_type is OptionType.CE else strike)
    if market_price < intrinsic - 1e-6 or market_price > upper_bound + 1e-6:
        return None
    lo, hi = _MIN_IV, _MAX_IV
    p_lo = black76_price(forward, strike, t, lo, option_type, rate=rate)
    p_hi = black76_price(forward, strike, t, hi, option_type, rate=rate)
    if market_price < p_lo - 1e-5 or market_price > p_hi + 1e-5:
        return None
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
    """O(1) sell-side charge computation matching per-slice flat brokerage."""
    _, total = compute_total_sell_cost_paise(qty, price_paise, lot_size, freeze_qty, costs)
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
) -> int | None:
    """Solve spot S where intrinsic * qty - sell_charges(intrinsic) == total_buy_cost_paise."""
    if qty <= 0 or total_buy_cost_paise <= 0:
        return strike_paise
    lo = 0
    hi = max(1, (total_buy_cost_paise * 2) // qty) + 10_000
    for _ in range(32):
        net_hi = qty * hi - _sell_charges_paise(qty, hi, lot_size, freeze_qty, costs)
        if net_hi >= total_buy_cost_paise:
            break
        hi *= 2
    else:
        return None
    for _ in range(56):
        if lo >= hi:
            break
        mid_intrinsic = (lo + hi) // 2
        chg = _sell_charges_paise(qty, mid_intrinsic, lot_size, freeze_qty, costs)
        net = qty * mid_intrinsic - chg
        if net < total_buy_cost_paise:
            lo = mid_intrinsic + 1
        else:
            hi = mid_intrinsic
    needed_intrinsic = lo
    if is_upper:
        return strike_paise + needed_intrinsic
    if needed_intrinsic >= strike_paise:
        return None
    return strike_paise - needed_intrinsic


def _validate_sl_and_contract(
    lot_size: int,
    freeze_qty: int,
    tick_size_paise: int,
    sl_pct: float,
    sl_limit_buffer_bps: int,
    sl_limit_min_ticks: int,
) -> None:
    if lot_size <= 0 or tick_size_paise <= 0 or freeze_qty < lot_size:
        raise ValueError("Require lot_size > 0, tick_size_paise > 0, and freeze_qty >= lot_size")
    if (
        not math.isfinite(sl_pct)
        or not (0.0 < sl_pct < 1.0)
        or not (1 <= round(sl_pct * 10_000) < 10_000)
    ):
        raise ValueError(f"sl_pct must be finite in (0, 1) within [1, 9999] bps, got {sl_pct}")
    if not (0 <= sl_limit_buffer_bps < 10_000) or sl_limit_min_ticks < 1:
        raise ValueError("Require 0 <= sl_limit_buffer_bps < 10000 and sl_limit_min_ticks >= 1")


def _slices_tuple(qty: int, lot_size: int, freeze_qty: int) -> tuple[int, ...]:
    max_slice_qty = (freeze_qty // lot_size) * lot_size
    full_slices, rem_qty = divmod(qty, max_slice_qty)
    out = [max_slice_qty] * full_slices
    if rem_qty > 0:
        out.append(rem_qty)
    return tuple(out)


def _strangle_greeks_summary(
    spot_paise: int,
    ce_strike_paise: int,
    pe_strike_paise: int,
    ce_price_paise: int,
    pe_price_paise: int,
    qty_per_leg: int,
    t_years: float,
    rate: float,
    forward_paise: int | None = None,
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    t_eff = max(t_years, _MIN_T_YEARS)
    fwd = (
        forward_paise / 100.0
        if forward_paise is not None and forward_paise > 0
        else (spot_paise / 100.0) * math.exp(rate * t_eff)
    )
    k_ce = ce_strike_paise / 100.0
    k_pe = pe_strike_paise / 100.0
    ce_iv = solve_black76_iv(ce_price_paise / 100.0, fwd, k_ce, t_years, OptionType.CE, rate=rate)
    pe_iv = solve_black76_iv(pe_price_paise / 100.0, fwd, k_pe, t_years, OptionType.PE, rate=rate)
    if ce_iv is None or pe_iv is None:
        return ce_iv, pe_iv, None, None, None, None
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
    _validate_sl_and_contract(
        lot_size, freeze_qty, tick_size_paise, sl_pct, sl_limit_buffer_bps, sl_limit_min_ticks
    )
    if (
        lots <= 0
        or spot_paise <= 0
        or ce_strike_paise <= 0
        or pe_strike_paise <= 0
        or ce_price_paise <= 0
        or pe_price_paise <= 0
    ):
        raise ValueError("lots, spot_paise, strikes, and option prices must be positive")
    if not (math.isfinite(t_years) and t_years > 0.0 and math.isfinite(rate)):
        raise ValueError("t_years must be finite > 0 and rate must be finite")
    if max_combined_premium_paise is not None and max_combined_premium_paise <= 0:
        raise ValueError("max_combined_premium_paise must be positive")
    costs = base_costs.for_date(trade_date)
    qty = lots * lot_size
    slices = _slices_tuple(qty, lot_size, freeze_qty)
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
    req_up_bps = ((upper_be - spot_paise) * 10_000.0) / spot_paise if upper_be is not None else None
    req_dn_bps = ((spot_paise - lower_be) * 10_000.0) / spot_paise if lower_be is not None else None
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
    # Match live runner.py:1952 which compares buy_est (premium + buy charges) to max_combined.
    within_cap = (
        None if max_combined_premium_paise is None else total_buy_cost <= max_combined_premium_paise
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
        theta_per_15m_inr=(theta_hr_inr * 0.25) if theta_hr_inr is not None else None,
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
    ce_ltp_paise: int | None = None,
    pe_ltp_paise: int | None = None,
) -> MidTradeSnapshot:
    """Compute live mid-trade net liquidation P&L, SL gap risk, TP, trail & stagnation band."""
    _validate_sl_and_contract(
        lot_size, freeze_qty, tick_size_paise, sl_pct, sl_limit_buffer_bps, sl_limit_min_ticks
    )
    if qty_per_leg <= 0 or qty_per_leg % lot_size != 0:
        raise ValueError(f"qty_per_leg ({qty_per_leg}) must be a positive multiple of {lot_size}")
    if ce_entry_paise <= 0 or pe_entry_paise <= 0:
        raise ValueError("entry prices must be positive")
    if ce_mark_paise < 0 or pe_mark_paise < 0:
        raise ValueError("mark prices must be non-negative")
    eff_ce_ltp = ce_mark_paise if ce_ltp_paise is None else ce_ltp_paise
    eff_pe_ltp = pe_mark_paise if pe_ltp_paise is None else pe_ltp_paise
    if eff_ce_ltp < 0 or eff_pe_ltp < 0:
        raise ValueError("LTP prices must be non-negative")
    if tp_multiplier is not None and (
        not math.isfinite(tp_multiplier)
        or tp_multiplier <= 1.0
        or round(tp_multiplier * 10_000) <= 10_000
    ):
        raise ValueError("tp_multiplier must be finite > 1.0 (> 10000 bps)")
    if trail_activate_pct is not None and (
        not math.isfinite(trail_activate_pct)
        or trail_activate_pct <= 0.0
        or round(trail_activate_pct * 10_000) < 1
    ):
        raise ValueError("trail_activate_pct must be finite >= 1 bps")
    if stagnation_max_loss_bps < 0 or stagnation_max_profit_bps < 0:
        raise ValueError("stagnation bps bounds must be non-negative")

    costs = base_costs.for_date(trade_date)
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
    cur_val = (eff_ce_ltp + eff_pe_ltp) * qty_per_leg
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


def _validate_preview_args(
    current_ltp_paise: int, tick_size_paise: int, dip_pcts: tuple[float, ...]
) -> None:
    if current_ltp_paise <= 0 or tick_size_paise <= 0:
        raise ValueError("current_ltp_paise and tick_size_paise must be positive")
    for dip in dip_pcts:
        if not math.isfinite(dip) or not (0.0 <= dip < 100.0):
            raise ValueError(f"dip_pct must be finite in [0, 100), got {dip}")


def compute_dynamic_buy_stop_preview(
    current_ltp_paise: int,
    cfg: DynamicEntryConfig,
    *,
    tick_size_paise: int = 5,
    dip_pcts: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 30.0),
) -> tuple[DynamicStopStep, ...]:
    """Preview downward-ratcheting BUY STOPLOSS_LIMIT levels honoring step_ticks & floor rules."""
    _validate_preview_args(current_ltp_paise, tick_size_paise, dip_pcts)
    steps: list[DynamicStopStep] = []
    lowest_seen = 0
    armed_trigger: int | None = None
    armed_limit: int | None = None
    cancelled = False
    step_paise = cfg.step_ticks * tick_size_paise
    for dip in dip_pcts:
        dip_px = (
            current_ltp_paise
            if dip == 0.0
            else round_to_tick(
                max(tick_size_paise, round(current_ltp_paise * (1.0 - dip / 100.0))),
                tick_size_paise,
                "down",
            )
        )
        if cancelled:
            steps.append(DynamicStopStep(dip, lowest_seen, None, None, "CANCELLED"))
            continue
        if dip_px < cfg.min_entry_price_paise:
            if cfg.cancel_on_floor_breach and armed_trigger is not None:
                armed_trigger = None
                armed_limit = None
                cancelled = True
                steps.append(DynamicStopStep(dip, lowest_seen, None, None, "BELOW_FLOOR"))
            elif armed_trigger is None:
                steps.append(DynamicStopStep(dip, lowest_seen, None, None, "BELOW_FLOOR"))
            else:
                steps.append(
                    DynamicStopStep(
                        dip, lowest_seen, armed_trigger, armed_limit, "HELD_BELOW_FLOOR"
                    )
                )
            continue
        lowest_seen = dip_px if lowest_seen <= 0 else min(lowest_seen, dip_px)
        prices = compute_buy_stop_prices(lowest_seen, tick_size_paise, cfg)
        if prices is None:
            steps.append(
                DynamicStopStep(dip, lowest_seen, armed_trigger, armed_limit, "BLOCKED_BY_CEILING")
            )
            continue
        trig, lim = prices
        if trig <= dip_px:
            steps.append(
                DynamicStopStep(dip, lowest_seen, armed_trigger, armed_limit, "TRIGGER_BELOW_LTP")
            )
            continue
        if armed_trigger is None or trig <= armed_trigger - step_paise:
            armed_trigger, armed_limit = trig, lim
            status = "ARMED"
        else:
            status = "HELD_STEP_TICKS"
        steps.append(DynamicStopStep(dip, lowest_seen, armed_trigger, armed_limit, status))
    return tuple(steps)
