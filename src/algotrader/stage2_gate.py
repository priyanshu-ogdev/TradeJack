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
from algotrader.costs import compute_order_charges_paise
from algotrader.decision_math import black76_greeks, solve_black76_iv
from algotrader.models import OptionType, Side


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
    """Short rolling 15m summary of nearest top-OI wall dynamics."""

    wall_strike_inr: float
    dist_wall_bps: float
    pin_veto: bool
    unpin_squeeze: bool
    doi_15m_ce: int
    doi_15m_pe: int
    div_15m_atm_pts: float
    ask_depth_ratio: float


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


class SensexWallTracker:
    """Tracks 15-minute OI, IV, and 5-level ask depth changes at the Sensex gross-GEX wall."""

    def __init__(self, window_sec: int = 900, max_samples: int = 240) -> None:
        self._window_sec = max(60, window_sec)
        self._samples: deque[_WallSample] = deque(maxlen=max_samples)

    def update(
        self,
        ts_sec: int,
        spot_inr: float,
        chain_legs: tuple[SensexLegSnapshot, ...],
        t_years: float,
        rate: float = 0.065,
    ) -> SensexChainWallState:
        if spot_inr <= 0.0 or not chain_legs or t_years <= 0.0:
            return SensexChainWallState(0.0, 9999.0, False, False, 0, 0, 0.0, 1.0)
        by_strike: dict[float, list[SensexLegSnapshot]] = {}
        for leg in chain_legs:
            if abs(leg.strike_inr - spot_inr) / spot_inr <= 0.025:
                by_strike.setdefault(leg.strike_inr, []).append(leg)
        if not by_strike:
            return SensexChainWallState(0.0, 9999.0, False, False, 0, 0, 0.0, 1.0)

        best_strike, best_gex = _pick_gross_gamma_wall(by_strike, spot_inr, t_years, rate)
        if best_gex <= 0.0:
            return SensexChainWallState(0.0, 9999.0, False, False, 0, 0, 0.0, 1.0)

        ce_oi, pe_oi, ask_depth, atm_iv = _strike_summary(
            by_strike[best_strike], spot_inr, t_years, rate
        )
        cur = _WallSample(ts_sec, spot_inr, best_strike, ce_oi, pe_oi, atm_iv, ask_depth)
        self._samples.append(cur)
        ref = self._find_reference(ts_sec, best_strike)
        ema_ask = _mean_positive(
            [s.ask_depth for s in self._samples if s.wall_strike == best_strike]
        )
        ask_ratio = (ask_depth / ema_ask) if (ema_ask > 0.0 and ask_depth > 0) else 1.0
        dist_bps = (abs(spot_inr - best_strike) / spot_inr) * 10_000.0
        if ref is None or atm_iv <= 0.0 or ref.atm_iv <= 0.0:
            return SensexChainWallState(best_strike, dist_bps, False, False, 0, 0, 0.0, ask_ratio)

        doi_ce = ce_oi - ref.ce_oi
        doi_pe = pe_oi - ref.pe_oi
        div_pts = (atm_iv - ref.atm_iv) * 100.0
        pin_veto = dist_bps < 15.0 and doi_ce > 0 and doi_pe > 0 and div_pts < -0.20
        crossed = (ref.spot_inr <= best_strike < spot_inr) or (
            spot_inr < best_strike <= ref.spot_inr
        )
        unpin = crossed and (doi_ce + doi_pe) < 0 and div_pts > 0.25 and ask_ratio < 0.55
        return SensexChainWallState(
            wall_strike_inr=best_strike,
            dist_wall_bps=dist_bps,
            pin_veto=pin_veto,
            unpin_squeeze=unpin,
            doi_15m_ce=doi_ce,
            doi_15m_pe=doi_pe,
            div_15m_atm_pts=div_pts,
            ask_depth_ratio=ask_ratio,
        )

    def _find_reference(self, ts_sec: int, strike: float) -> _WallSample | None:
        cutoff = ts_sec - self._window_sec
        best: _WallSample | None = None
        for sample in self._samples:
            if sample.wall_strike != strike:
                continue
            if sample.ts_sec <= cutoff or best is None:
                best = sample
        return best


def _mean_positive(vals: list[int]) -> float:
    pos = [v for v in vals if v > 0]
    return (sum(pos) / len(pos)) if pos else 0.0


def _pick_gross_gamma_wall(
    by_strike: dict[float, list[SensexLegSnapshot]],
    spot_inr: float,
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
            iv = solve_black76_iv(mid, spot_inr, strike, t_years, leg.option_type, rate=rate)
            if iv is None:
                continue
            gamma = black76_greeks(spot_inr, strike, t_years, iv, leg.option_type, rate=rate).gamma
            gross += leg.open_interest * gamma * spot_inr * spot_inr * 0.01
        if gross > best_gex:
            best_gex = gross
            best_strike = strike
    return best_strike, best_gex


def _strike_summary(
    legs: list[SensexLegSnapshot], spot_inr: float, t_years: float, rate: float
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
                mid, spot_inr, leg.strike_inr, t_years, leg.option_type, rate=rate
            )
            if iv is not None:
                ivs.append(iv)
    avg_iv = (sum(ivs) / len(ivs)) if ivs else 0.0
    return ce_oi, pe_oi, ask_depth, avg_iv


def _mid_price_inr(leg: SensexLegSnapshot) -> float:
    if leg.bid_paise > 0 and leg.ask_paise >= leg.bid_paise:
        return (leg.bid_paise + leg.ask_paise) / 200.0
    return (leg.ltp_paise / 100.0) if leg.ltp_paise > 0 else 0.0


def _ask_iv(leg: SensexLegSnapshot, spot_inr: float, t_years: float, rate: float) -> float:
    px = (leg.ask_paise if leg.ask_paise > 0 else leg.ltp_paise) / 100.0
    if px <= 0.0:
        return 0.0
    iv = solve_black76_iv(px, spot_inr, leg.strike_inr, t_years, leg.option_type, rate=rate)
    return 0.0 if iv is None else iv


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
    rate: float = 0.065,
) -> Stage2GateDecision:
    """Evaluate Sensex-only deterministic Stage-2 physics, VRP, spread, and EV hurdles."""
    iv_ce = _ask_iv(ce_leg, spot_inr, t_years, rate)
    iv_pe = _ask_iv(pe_leg, spot_inr, t_years, rate)
    valid_ivs = [v for v in (iv_ce, iv_pe) if v > 0.0]
    iv_avg = (sum(valid_ivs) / len(valid_ivs)) if valid_ivs else 0.0
    vix_dec = (vix_level / 100.0) if vix_level > 0.0 else 0.0
    kappa_ce = (iv_ce / vix_dec) if (iv_ce > 0.0 and vix_dec > 0.0) else 0.0
    kappa_pe = (iv_pe / vix_dec) if (iv_pe > 0.0 and vix_dec > 0.0) else 0.0

    ce_ask = ce_leg.ask_paise if ce_leg.ask_paise > 0 else ce_leg.ltp_paise
    pe_ask = pe_leg.ask_paise if pe_leg.ask_paise > 0 else pe_leg.ltp_paise
    ce_bid = ce_leg.bid_paise if ce_leg.bid_paise > 0 else ce_ask
    pe_bid = pe_leg.bid_paise if pe_leg.bid_paise > 0 else pe_ask
    comb_ask = ce_ask + pe_ask
    comb_spread = max(0, ce_ask - ce_bid) + max(0, pe_ask - pe_bid)
    spread_pct = (comb_spread / comb_ask) if comb_ask > 0 else 1.0

    var_share = max(0.05, min(1.0, tod_2h_var_share))
    iv_2h_equiv = iv_avg * math.sqrt(var_share / 252.0)
    rv_2h_dec = max(0.0, sigma_2h_pred_bps) / 10_000.0
    vrp_ratio = (rv_2h_dec / iv_2h_equiv) if iv_2h_equiv > 1e-6 else 0.0

    buy_chg = compute_order_charges_paise(
        Side.BUY, ce_ask * qty_per_leg, costs
    ) + compute_order_charges_paise(Side.BUY, pe_ask * qty_per_leg, costs)
    sell_chg = compute_order_charges_paise(
        Side.SELL, ce_bid * qty_per_leg, costs
    ) + compute_order_charges_paise(Side.SELL, pe_bid * qty_per_leg, costs)
    live_cost = buy_chg + sell_chg + (comb_spread * qty_per_leg) // 2
    net_ev = (expected_gross_paise - live_cost) if expected_gross_paise is not None else None

    pin_veto = wall.pin_veto if wall is not None else False
    unpin = wall.unpin_squeeze if wall is not None else False
    wall_strike = wall.wall_strike_inr if wall is not None else 0.0

    def _out(allow: bool, reason: str) -> Stage2GateDecision:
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

    if dte > max_dte:
        return _out(False, f"VETO_DTE({dte}>{max_dte})")
    if pin_veto:
        return _out(False, "VETO_OI_WALL_PIN")
    if spread_pct > max_spread_pct:
        return _out(False, f"VETO_BFO_SPREAD({spread_pct:.3f})")
    if not unpin and vrp_ratio < min_vrp_ratio:
        return _out(False, f"VETO_VRP_EXPENSIVE({vrp_ratio:.2f})")
    if net_ev is not None and net_ev <= (3 * live_cost) // 2:
        return _out(False, f"VETO_LOW_EV({net_ev})")
    return _out(True, f"ENTER(VRP={vrp_ratio:.2f},UNPIN={unpin})")
