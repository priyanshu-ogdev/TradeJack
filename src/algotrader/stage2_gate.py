"""Sensex-only Stage-2 live physics & EV gate (zero historical training).

Operates strictly on BSE Sensex BFO mode=3 option chain depth/OI/IV plus Stage-1
predicted 2h realized volatility and exact CostConfig round-trip charges.
Uses Indian short-strangle GEX convention (gross wall pin vs short-covering unpin),
NOT US SpotGamma (+Call OI - Put OI).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from algotrader.config import CostConfig
from algotrader.decision_math import black76_greeks, solve_black76_iv
from algotrader.models import OptionType
from algotrader.sizing import compute_total_buy_cost_paise, compute_total_sell_cost_paise

_DAYS_PER_YEAR = 365.0
_MIN_UNWIND_OI = 100


@dataclass(frozen=True, slots=True)
class SensexLegSnapshot:
    """Single live BFO Sensex option quote snapshot (public mode=3 fields)."""

    option_type: OptionType
    strike_inr: float
    ltp_paise: int
    bid_paise: int
    ask_paise: int
    open_interest: int
    volume: int
    vwap_paise: int
    depth5_bid_qty: int
    depth5_ask_qty: int


@dataclass(frozen=True, slots=True)
class SensexChainWallState:
    """Rolling 15m summary of nearest top-OI wall dynamics (requires both CE & PE sides)."""

    wall_strike_inr: float
    dist_wall_bps: float
    pin_veto: bool
    unpin_squeeze: bool
    doi_15m_ce: int
    doi_15m_pe: int
    div_15m_atm_pts: float
    ask_depth_ratio: float
    has_both_sides: bool = False


@dataclass(frozen=True, slots=True)
class Stage2GateDecision:
    """Deterministic Stage-2 gate output plus live kappa = IV_ask / (VIX/100)."""

    allow_trade: bool
    reason: str
    vrp_ratio: float
    spread_pct: float
    iv_ask_ce: float
    iv_ask_pe: float
    kappa_ce: float
    kappa_pe: float
    live_cost_paise: int
    expected_net_ev_paise: int | None
    pin_veto: bool
    unpin_squeeze: bool
    wall_strike_inr: float


@dataclass(frozen=True, slots=True)
class _WallSample:
    ts_sec: int
    spot_inr: float
    wall_strike: float
    ce_oi: int
    pe_oi: int
    atm_iv: float
    ask_depth: int


def compute_tod_2h_var_share(tod_min: int) -> float:
    """Smooth U-shaped Sensex intraday 2h share of daily variance (09:20..13:10 IST)."""
    if tod_min <= 575:
        return 0.42
    if tod_min <= 630:
        return 0.36
    if tod_min <= 720:
        return 0.28
    return 0.34


class SensexWallTracker:
    """Tracks 15m OI, IV, and 5-level ask depth at the Sensex gross-GEX wall."""

    def __init__(
        self,
        window_sec: int = 900,
        min_elapsed_sec: int = 300,
        min_bucket_sec: int = 30,
        max_samples: int = 600,
    ) -> None:
        self._window_sec = max(60, window_sec)
        self._min_elapsed_sec = max(60, min(min_elapsed_sec, self._window_sec))
        self._min_bucket_sec = max(0, min_bucket_sec)
        self._samples: deque[_WallSample] = deque(maxlen=max_samples)
        self._ema_ask_by_strike: dict[float, float] = {}
        self._last_strike_ts: dict[float, int] = {}

    def update(
        self,
        ts_sec: int,
        spot_inr: float,
        chain_legs: tuple[SensexLegSnapshot, ...],
        t_years: float,
        rate: float = 0.065,
    ) -> SensexChainWallState:
        if spot_inr <= 0.0 or not chain_legs or t_years <= 0.0:
            return SensexChainWallState(0.0, 9999.0, False, False, 0, 0, 0.0, 1.0, False)
        forward_inr = spot_inr * math.exp(rate * t_years)
        by_strike: dict[float, list[SensexLegSnapshot]] = {}
        for leg in chain_legs:
            if abs(leg.strike_inr - spot_inr) / spot_inr <= 0.025:
                by_strike.setdefault(leg.strike_inr, []).append(leg)
        if not by_strike:
            return SensexChainWallState(0.0, 9999.0, False, False, 0, 0, 0.0, 1.0, False)

        best_strike, best_gex = _pick_gross_gamma_wall(by_strike, forward_inr, t_years, rate)
        if best_gex <= 0.0:
            return SensexChainWallState(0.0, 9999.0, False, False, 0, 0, 0.0, 1.0, False)

        wall_legs = by_strike[best_strike]
        types = {leg.option_type for leg in wall_legs}
        has_both = OptionType.CE in types and OptionType.PE in types
        ce_oi, pe_oi, ask_depth, atm_iv = _strike_summary(wall_legs, forward_inr, t_years, rate)

        self._evict_old(ts_sec)
        ref = self._find_reference(ts_sec, best_strike)
        prior_ema = self._ema_ask_by_strike.get(best_strike, 0.0)
        ask_ratio = (ask_depth / prior_ema) if (prior_ema > 0.0 and ask_depth > 0) else 1.0

        last_ts = self._last_strike_ts.get(best_strike, -1)
        if last_ts < 0 or (ts_sec - last_ts) >= self._min_bucket_sec:
            self._samples.append(
                _WallSample(ts_sec, spot_inr, best_strike, ce_oi, pe_oi, atm_iv, ask_depth)
            )
            self._last_strike_ts[best_strike] = ts_sec
            if ask_depth > 0:
                alpha = 2.0 / (15.0 + 1.0)
                self._ema_ask_by_strike[best_strike] = (
                    float(ask_depth)
                    if prior_ema <= 0.0
                    else (alpha * ask_depth + (1.0 - alpha) * prior_ema)
                )

        dist_bps = (abs(spot_inr - best_strike) / spot_inr) * 10_000.0
        if not has_both or ref is None or atm_iv <= 0.0 or ref.atm_iv <= 0.0:
            return SensexChainWallState(
                best_strike, dist_bps, False, False, 0, 0, 0.0, ask_ratio, has_both
            )

        doi_ce = ce_oi - ref.ce_oi
        doi_pe = pe_oi - ref.pe_oi
        div_pts = (atm_iv - ref.atm_iv) * 100.0
        pin_veto = dist_bps < 15.0 and doi_ce > 0 and doi_pe > 0 and div_pts < -0.20
        crossed = (ref.spot_inr <= best_strike < spot_inr) or (
            spot_inr < best_strike <= ref.spot_inr
        )
        unpin = (
            crossed and (doi_ce + doi_pe) <= -_MIN_UNWIND_OI and div_pts > 0.25 and ask_ratio < 0.55
        )
        return SensexChainWallState(
            wall_strike_inr=best_strike,
            dist_wall_bps=dist_bps,
            pin_veto=pin_veto,
            unpin_squeeze=unpin,
            doi_15m_ce=doi_ce,
            doi_15m_pe=doi_pe,
            div_15m_atm_pts=div_pts,
            ask_depth_ratio=ask_ratio,
            has_both_sides=has_both,
        )

    def _evict_old(self, ts_sec: int) -> None:
        floor_ts = ts_sec - self._window_sec - 300
        while self._samples and self._samples[0].ts_sec < floor_ts:
            self._samples.popleft()

    def _find_reference(self, ts_sec: int, strike: float) -> _WallSample | None:
        target_cutoff = ts_sec - self._window_sec
        min_age_cutoff = ts_sec - self._min_elapsed_sec
        best: _WallSample | None = None
        for sample in self._samples:
            if sample.wall_strike != strike or sample.ts_sec > min_age_cutoff:
                continue
            if sample.ts_sec <= target_cutoff or best is None:
                best = sample
        return best


def _pick_gross_gamma_wall(
    by_strike: dict[float, list[SensexLegSnapshot]],
    forward_inr: float,
    t_years: float,
    rate: float,
) -> tuple[float, float]:
    best_strike = 0.0
    best_gex = -1.0
    for strike, legs in by_strike.items():
        gross = 0.0
        for leg in legs:
            if leg.open_interest <= 0:
                continue
            mid = _mid_price_inr(leg)
            if mid <= 0.0:
                continue
            iv = solve_black76_iv(mid, forward_inr, strike, t_years, leg.option_type, rate=rate)
            if iv is None:
                continue
            gamma = black76_greeks(
                forward_inr, strike, t_years, iv, leg.option_type, rate=rate
            ).gamma
            gross += leg.open_interest * gamma * forward_inr * forward_inr * 0.01
        if gross > best_gex:
            best_gex = gross
            best_strike = strike
    return best_strike, best_gex


def _strike_summary(
    legs: list[SensexLegSnapshot], forward_inr: float, t_years: float, rate: float
) -> tuple[int, int, int, float]:
    ce_oi = 0
    pe_oi = 0
    ask_depth = 0
    ivs: list[float] = []
    for leg in legs:
        if leg.option_type is OptionType.CE:
            ce_oi += max(0, leg.open_interest)
        else:
            pe_oi += max(0, leg.open_interest)
        ask_depth += max(0, leg.depth5_ask_qty)
        mid = _mid_price_inr(leg)
        if mid > 0.0:
            iv = solve_black76_iv(
                mid, forward_inr, leg.strike_inr, t_years, leg.option_type, rate=rate
            )
            if iv is not None:
                ivs.append(iv)
    avg_iv = (sum(ivs) / len(ivs)) if ivs else 0.0
    return ce_oi, pe_oi, ask_depth, avg_iv


def _mid_price_inr(leg: SensexLegSnapshot) -> float:
    if leg.bid_paise > 0 and leg.ask_paise >= leg.bid_paise:
        return (leg.bid_paise + leg.ask_paise) / 200.0
    return (leg.ltp_paise / 100.0) if leg.ltp_paise > 0 else 0.0


def _ask_iv(leg: SensexLegSnapshot, forward_inr: float, t_years: float, rate: float) -> float:
    px = (leg.ask_paise if leg.ask_paise > 0 else leg.ltp_paise) / 100.0
    if px <= 0.0:
        return 0.0
    iv = solve_black76_iv(px, forward_inr, leg.strike_inr, t_years, leg.option_type, rate=rate)
    return 0.0 if iv is None else iv


def _compute_round_trip_cost_paise(
    ce_leg: SensexLegSnapshot,
    pe_leg: SensexLegSnapshot,
    qty_per_leg: int,
    lot_size: int,
    freeze_qty: int,
    costs: CostConfig,
) -> int:
    eff_lot = max(1, lot_size)
    eff_freeze = max(eff_lot, freeze_qty)
    ce_buy_px = ce_leg.ask_paise if ce_leg.ask_paise > 0 else ce_leg.ltp_paise
    pe_buy_px = pe_leg.ask_paise if pe_leg.ask_paise > 0 else pe_leg.ltp_paise
    ce_sell_px = ce_leg.bid_paise if ce_leg.bid_paise > 0 else ce_leg.ltp_paise
    pe_sell_px = pe_leg.bid_paise if pe_leg.bid_paise > 0 else pe_leg.ltp_paise
    _, buy_ce = compute_total_buy_cost_paise(qty_per_leg, ce_buy_px, eff_lot, eff_freeze, costs)
    _, buy_pe = compute_total_buy_cost_paise(qty_per_leg, pe_buy_px, eff_lot, eff_freeze, costs)
    _, sell_ce = compute_total_sell_cost_paise(qty_per_leg, ce_sell_px, eff_lot, eff_freeze, costs)
    _, sell_pe = compute_total_sell_cost_paise(qty_per_leg, pe_sell_px, eff_lot, eff_freeze, costs)
    return buy_ce + buy_pe + sell_ce + sell_pe


def _evaluate_veto_reason(
    *,
    dte: int,
    max_dte: int,
    missing_quote: bool,
    pin_veto: bool,
    spread_pct: float,
    max_spread_pct: float,
    sigma_2h_pred_bps: float,
    unpin: bool,
    vrp_ratio: float,
    min_vrp_ratio: float,
    net_ev: int | None,
    live_cost: int,
) -> tuple[bool, str]:
    if dte > max_dte:
        return False, f"VETO_DTE({dte}>{max_dte})"
    if missing_quote:
        return False, "VETO_NO_BID_QUOTE"
    if pin_veto:
        return False, "VETO_OI_WALL_PIN"
    if spread_pct > max_spread_pct:
        return False, f"VETO_BFO_SPREAD({spread_pct:.3f})"
    if sigma_2h_pred_bps <= 0.0 and not unpin:
        return False, "VETO_NO_SIGMA_2H"
    if not unpin and vrp_ratio < min_vrp_ratio:
        return False, f"VETO_VRP_EXPENSIVE({vrp_ratio:.2f})"
    if net_ev is not None and net_ev <= (3 * live_cost) // 2:
        return False, f"VETO_LOW_EV({net_ev})"
    return True, f"ENTER(VRP={vrp_ratio:.2f},UNPIN={unpin})"


def evaluate_stage2_gate(
    *,
    spot_inr: float,
    ce_leg: SensexLegSnapshot,
    pe_leg: SensexLegSnapshot,
    t_years: float,
    dte: int,
    qty_per_leg: int,
    costs: CostConfig,
    sigma_2h_pred_bps: float,
    tod_2h_var_share: float = 0.32,
    vix_level: float = 0.0,
    wall: SensexChainWallState | None = None,
    max_dte: int = 1,
    min_vrp_ratio: float = 1.15,
    max_spread_pct: float = 0.025,
    expected_gross_paise: int | None = None,
    lot_size: int = 20,
    freeze_qty: int = 1000,
    rate: float = 0.065,
) -> Stage2GateDecision:
    """Evaluate Sensex-only deterministic Stage-2 physics, VRP, spread, and EV hurdles.

    `live_cost_paise` represents exact statutory + sliced brokerage charges on an ask-buy /
    bid-exit round trip (no double-counted half-spread; `expected_gross_paise` must therefore
    be supplied on an ask-to-bid basis).
    """
    if qty_per_leg <= 0:
        raise ValueError(f"qty_per_leg must be > 0, got {qty_per_leg}")
    forward_inr = spot_inr * math.exp(rate * max(t_years, 0.0))
    iv_ce = _ask_iv(ce_leg, forward_inr, t_years, rate)
    iv_pe = _ask_iv(pe_leg, forward_inr, t_years, rate)
    valid_ivs = [v for v in (iv_ce, iv_pe) if v > 0.0]
    iv_avg = (sum(valid_ivs) / len(valid_ivs)) if valid_ivs else 0.0
    vix_dec = (vix_level / 100.0) if vix_level > 0.0 else 0.0
    kappa_ce = (iv_ce / vix_dec) if (iv_ce > 0.0 and vix_dec > 0.0) else 0.0
    kappa_pe = (iv_pe / vix_dec) if (iv_pe > 0.0 and vix_dec > 0.0) else 0.0

    missing_quote = (
        ce_leg.bid_paise <= 0
        or pe_leg.bid_paise <= 0
        or ce_leg.ask_paise <= 0
        or pe_leg.ask_paise <= 0
        or ce_leg.ask_paise < ce_leg.bid_paise
        or pe_leg.ask_paise < pe_leg.bid_paise
    )
    comb_ask = ce_leg.ask_paise + pe_leg.ask_paise
    if missing_quote or comb_ask <= 0:
        spread_pct = 1.0
    else:
        comb_spread = (ce_leg.ask_paise - ce_leg.bid_paise) + (pe_leg.ask_paise - pe_leg.bid_paise)
        spread_pct = comb_spread / comb_ask

    # Consistent 365-day annualization matching `t_years` passed into Black-76.
    var_share = max(0.05, min(1.0, tod_2h_var_share))
    iv_2h_equiv = iv_avg * math.sqrt(var_share / _DAYS_PER_YEAR)
    rv_2h_dec = max(0.0, sigma_2h_pred_bps) / 10_000.0
    vrp_ratio = (
        (rv_2h_dec / iv_2h_equiv) if (sigma_2h_pred_bps > 0.0 and iv_2h_equiv > 1e-6) else 0.0
    )
    live_cost = _compute_round_trip_cost_paise(
        ce_leg, pe_leg, qty_per_leg, lot_size, freeze_qty, costs
    )
    net_ev = (expected_gross_paise - live_cost) if expected_gross_paise is not None else None
    pin_veto = wall.pin_veto if wall is not None else False
    unpin = wall.unpin_squeeze if wall is not None else False
    wall_strike = wall.wall_strike_inr if wall is not None else 0.0
    allow, reason = _evaluate_veto_reason(
        dte=dte,
        max_dte=max_dte,
        missing_quote=missing_quote,
        pin_veto=pin_veto,
        spread_pct=spread_pct,
        max_spread_pct=max_spread_pct,
        sigma_2h_pred_bps=sigma_2h_pred_bps,
        unpin=unpin,
        vrp_ratio=vrp_ratio,
        min_vrp_ratio=min_vrp_ratio,
        net_ev=net_ev,
        live_cost=live_cost,
    )
    return Stage2GateDecision(
        allow_trade=allow,
        reason=reason,
        vrp_ratio=vrp_ratio,
        spread_pct=spread_pct,
        iv_ask_ce=iv_ce,
        iv_ask_pe=iv_pe,
        kappa_ce=kappa_ce,
        kappa_pe=kappa_pe,
        live_cost_paise=live_cost,
        expected_net_ev_paise=net_ev,
        pin_veto=pin_veto,
        unpin_squeeze=unpin,
        wall_strike_inr=wall_strike,
    )
