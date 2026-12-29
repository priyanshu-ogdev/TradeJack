from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

from algotrader.broker import PaperBroker
from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.dynamic_pair import DynamicPairConfig, DynamicPairCoordinator
from algotrader.models import (
    ExitReason,
    IntentType,
    LegPosition,
    LegStatus,
    OptionType,
    OrderStatus,
    OrderUpdate,
    StranglePhase,
    Tick,
)
from algotrader.paper_sim import PaperSimConfig
from algotrader.premium_roll import (
    JointDipState,
    TargetPremiumRollConfig,
    compute_match_buy_limit_paise,
    select_closest_match_contract,
    select_next_roll_contract,
    update_joint_dip,
)
from algotrader.premium_roll_pair import (
    PremiumRollPairCoordinator,
    RollCancelIntent,
    RollMarketCtx,
    RollPairStatus,
    RollWatchStatus,
    roll_pair_from_dict,
    roll_pair_to_dict,
)
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.scrip_master import SensexScripMaster
from algotrader.state_store import JsonStateStore


def _chain() -> SensexScripMaster:
    rows: list[dict[str, object]] = []
    for i, strike in enumerate((82_800, 82_900, 83_000, 83_100, 83_200, 83_300), start=1):
        rows.append(
            {
                "token": f"C{i}",
                "symbol": f"SENSEX26DEC{strike}CE",
                "name": "SENSEX",
                "expiry": "31DEC2026",
                "strike": f"{strike * 100:.6f}",
                "lotsize": "20",
                "instrumenttype": "OPTIDX",
                "exch_seg": "BFO",
                "tick_size": "5.000000",
            }
        )
    for i, strike in enumerate((81_700, 81_800, 81_900, 82_000, 82_100, 82_200), start=1):
        rows.append(
            {
                "token": f"P{i}",
                "symbol": f"SENSEX26DEC{strike}PE",
                "name": "SENSEX",
                "expiry": "31DEC2026",
                "strike": f"{strike * 100:.6f}",
                "lotsize": "20",
                "instrumenttype": "OPTIDX",
                "exch_seg": "BFO",
                "tick_size": "5.000000",
            }
        )
    return SensexScripMaster.from_records(rows)


def _ctx(
    master: SensexScripMaster,
    quotes: dict[str, Tick],
    *,
    spot_paise: int = 8_250_000,
    now_ist_sec: int = 33_600,
    now_ns: int = 1_000_000_000,
    entry_end_sec: int = 36_000,
) -> RollMarketCtx:
    return RollMarketCtx(
        master=master,
        expiry=date(2026, 12, 31),
        spot_paise=spot_paise,
        quotes_by_token=quotes,
        now_ist_sec=now_ist_sec,
        now_ns=now_ns,
        max_age_ns=10_000_000_000,
        min_option_premium_paise=500,
        max_spread_bps=1_000,
        entry_end_sec=entry_end_sec,
        require_bid_ask_quotes=True,
    )


def _resting_pair(
    master: SensexScripMaster,
    cfg: TargetPremiumRollConfig,
    *,
    ce_strike: int = 8_300_000,
    pe_strike: int = 8_200_000,
    ce_ref: int = 4_900,
    pe_ref: int = 4_900,
    ce_limit: int = 4_165,
    pe_limit: int = 4_165,
    qty: int = 20,
    ist: int = 33_600,
    t1: int = 1_000_000_000,
):
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(ce_strike, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(pe_strike, OptionType.PE)]
    coord = PremiumRollPairCoordinator(cfg)
    pair = coord.start_pair(
        "2026-12-28",
        ce,
        pe,
        qty,
        qty,
        ce_ref,
        pe_ref,
        ce_limit,
        pe_limit,
        now_ist_sec=ist,
        now_ns=t1,
        entry_spot_paise=8_250_000,
    )
    pair = coord.attach_order_id(pair, OptionType.CE, "CE_1", now_ist_sec=ist, now_ns=t1)
    pair = coord.attach_order_id(pair, OptionType.PE, "PE_1", now_ist_sec=ist, now_ns=t1)
    return coord, pair


def test_lowest_combined_pair_selection_and_joint_dip_tracker() -> None:
    master = _chain()
    exp = date(2026, 12, 31)
    # 83000CE/82000PE = Rs 49+49 (dist_skew=0) vs 83200CE/81900PE = Rs 36+36 (dist_skew=100).
    ltps = {"C3": 4_900, "P4": 4_900, "C5": 3_600, "P3": 3_600}
    ce, pe = master.select_symmetric_target_premium_contracts(
        exp,
        8_250_000,
        3_500,
        5_000,
        ltps,
        max_distance_skew_paise=30_000,
        target_premium_paise=4_000,
        prefer_lowest_combined=True,
    )
    assert (ce.strike_paise, pe.strike_paise) == (8_320_000, 8_190_000)

    cfg = TargetPremiumRollConfig(
        joint_dip_mode="rebound",
        joint_rebound_bps=300,
        joint_min_confirm_ticks=2,
        max_combined_per_share_paise=8_500,
        dip_deadline_reserve_sec=60,
    )
    dip = JointDipState()
    # Over budget -> wait
    dip, go = update_joint_dip(
        dip, "C3", "P4", 4_500, 4_500, cfg, now_ist_sec=100, entry_end_sec=600
    )
    assert not go
    # Monotonic fall -> 0 OPS, keeps tracking lowest
    dip, go = update_joint_dip(
        dip, "C3", "P4", 4_000, 4_000, cfg, now_ist_sec=110, entry_end_sec=600
    )
    assert not go and dip.lowest_combined_paise == 8_000
    dip, go = update_joint_dip(
        dip, "C3", "P4", 3_800, 3_800, cfg, now_ist_sec=120, entry_end_sec=600
    )
    assert not go and dip.lowest_combined_paise == 7_600
    # 1st rebound tick (+3.95%) -> needs 2 confirms
    dip, go = update_joint_dip(
        dip, "C3", "P4", 3_950, 3_950, cfg, now_ist_sec=130, entry_end_sec=600
    )
    assert not go and dip.confirm_ticks == 1
    # 2nd rebound tick -> enter BOTH!
    dip, go = update_joint_dip(
        dip, "C3", "P4", 3_960, 3_960, cfg, now_ist_sec=140, entry_end_sec=600
    )
    assert go
    # Deadline fallback when <= budget
    dip2, go2 = update_joint_dip(
        JointDipState(), "C3", "P4", 4_000, 4_000, cfg, now_ist_sec=540, entry_end_sec=600
    )
    assert go2 and dip2.lowest_combined_paise == 8_000


def test_directional_match_never_cancels_cheaper_sibling_and_clamps_live_ask() -> None:
    master = _chain()
    cfg = TargetPremiumRollConfig(
        target_premium_paise=4_900,
        target_min_paise=4_400,
        entry_limit_cap_paise=5_200,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        limit_mode="pct_discount",
        passive_discount_bps=1_500,
        max_match_skew_paise=500,
        max_combined_per_share_paise=8_000,
        modify_cooldown_ns=0,
    )
    # Cheaper resting PE at Rs 35.00 MUST NOT be cancelled when CE fills at Rs 41.65!
    coord, pair = _resting_pair(master, cfg, ce_limit=4_165, pe_limit=3_500)
    nxt, ints, newly, halt = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", "C3", OrderStatus.COMPLETE, 20, 4_165, 1_000_000_100),
        33_605,
        1_000_000_100,
    )
    assert halt == "" and newly == (OptionType.CE,) and ints == ()
    assert nxt.pe_watch.status is RollWatchStatus.ORDER_RESTING
    assert nxt.pe_watch.passive_limit_paise == 3_500

    # Overpriced resting PE at Rs 48.00 (> 80 - 41.65 = 38.35 budget) IS cancelled to reprice down!
    _, pair_hi = _resting_pair(master, cfg, ce_limit=4_165, pe_limit=4_800)
    nxt_hi, hi_ints, _, _ = coord.on_order_update(
        pair_hi,
        OrderUpdate("CE_1", "C3", OrderStatus.COMPLETE, 20, 4_165, 1_000_000_100),
        33_605,
        1_000_000_100,
    )
    assert len(hi_ints) == 1 and nxt_hi.pe_watch.cancel_intent is RollCancelIntent.REPRICE_MATCH
    assert nxt_hi.rem_budget_paise == 3_835

    # Match pricer clamps against BOTH live ask (+2% buf) and remaining budget cap!
    px_ask = compute_match_buy_limit_paise(
        4_165, 5, cfg, ref_px_paise=3_500, strict_budget_cap_paise=3_835
    )
    assert px_ask == 3_570  # Rs 35.00 * 1.02 = 35.70 (never overpays Rs 41.65!)
    px_bud = compute_match_buy_limit_paise(
        4_165, 5, cfg, ref_px_paise=4_400, strict_budget_cap_paise=3_835
    )
    assert px_bud == 3_835  # Hard combined cap Rs 41.65 + 38.35 = Rs 80.00!


def test_match_on_order_limit_and_roll_distance_skew_symmetry() -> None:
    master = _chain()
    exp = date(2026, 12, 31)
    cfg = TargetPremiumRollConfig(
        target_premium_paise=4_900,
        target_min_paise=4_400,
        entry_limit_cap_paise=5_200,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        limit_mode="pct_discount",
        passive_discount_bps=1_500,
        max_distance_skew_paise=30_000,
        enforce_roll_distance_skew=True,
    )
    # CE 83000 (dist=500) filled at Rs 41.65 (-15% of 49).
    # PE 82000 (dist=500, ask=49 -> lim=41.65) MUST beat PE 81800 (dist=700, ask=41.65)!
    quotes = {
        "P4": Tick("P4", 4_900, 4_880, 4_900, 100, 33_600),
        "P2": Tick("P2", 4_165, 4_145, 4_165, 100, 33_600),
    }
    matched = select_closest_match_contract(
        master,
        exp,
        OptionType.PE,
        4_165,
        8_300_000,
        8_250_000,
        quotes,
        now_ns=200,
        max_age_ns=10_000,
        min_option_premium_paise=500,
        max_spread_bps=1_000,
        cfg=cfg,
        require_bid_ask_quotes=True,
        match_on_order_limit=True,
    )
    assert matched is not None and matched[0].strike_paise == 8_200_000

    # Roll selector enforces max_distance_skew_paise against sibling PE 82000 (dist=500):
    # max_distance_skew_paise=100 pts allows CE 83100 (dist=600) and rejects 83300 (dist=800).
    tight_cfg = replace(cfg, max_distance_skew_paise=10_000)
    cur_ce = master._contracts_by_expiry[exp][(8_300_000, OptionType.CE)]
    r_quotes = {
        "C4": Tick("C4", 5_100, 5_080, 5_100, 100, 33_600),
        "C6": Tick("C6", 4_000, 3_980, 4_000, 100, 33_600),
    }
    rolled = select_next_roll_contract(
        master,
        exp,
        cur_ce,
        8_250_000,
        r_quotes,
        now_ns=200,
        max_age_ns=10_000,
        min_option_premium_paise=500,
        max_spread_bps=1_000,
        cfg=tight_cfg,
        sibling_strike_paise=8_200_000,
        target_premium_paise=4_000,
    )
    assert rolled is not None and rolled[0].strike_paise == 8_310_000


def test_reanchor_down_floor_cancel_and_spike_confirm_ticks() -> None:
    master = _chain()
    cfg = TargetPremiumRollConfig(
        target_premium_paise=4_900,
        target_min_paise=4_400,
        entry_limit_cap_paise=5_200,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        limit_mode="pct_discount",
        passive_discount_bps=1_500,
        reanchor_down_bps=500,
        spike_confirm_ticks=2,
        modify_cooldown_ns=0,
    )
    coord, pair = _resting_pair(master, cfg, ce_ref=4_900, ce_limit=4_165)
    # Ask drops 8.2% to Rs 45.00 (> Rs 41.65 resting bid) -> cancels to re-anchor lower!
    q_drop = Tick("C3", 4_500, 4_480, 4_500, 1_000_000_100, 33_605)
    p_re, ints = coord.on_option_tick(
        pair, q_drop, _ctx(master, {"C3": q_drop}, now_ist_sec=33_605, now_ns=1_000_000_100)
    )
    assert len(ints) == 1 and p_re.ce_watch.cancel_intent is RollCancelIntent.REANCHOR_DOWN
    p_roll, _, _, _ = coord.on_order_update(
        p_re,
        OrderUpdate("CE_1", "C3", OrderStatus.CANCELLED, 0, 0, 1_000_000_200),
        33_605,
        1_000_000_200,
    )
    assert p_roll.ce_watch.status is RollWatchStatus.ROLLING
    assert p_roll.ce_watch.roll_attempts == 0  # Re-anchor does NOT burn spike rolls!
    _, p_ints = coord.plan_rolling_places(
        p_roll, _ctx(master, {"C3": q_drop}, now_ist_sec=33_605, now_ns=1_000_000_300)
    )
    assert len(p_ints) == 1 and p_ints[0].price_paise == 3_825  # 4500 * 0.85

    # 1-tick freak spike ignored; 2nd consecutive spike tick rolls!
    q_spk = Tick("C3", 6_100, 6_080, 6_100, 1_000_000_100, 33_605)
    q_alt = Tick("C4", 4_500, 4_480, 4_500, 1_000_000_100, 33_605)
    p_1, ints1 = coord.on_option_tick(
        pair,
        q_spk,
        _ctx(master, {"C3": q_spk, "C4": q_alt}, now_ist_sec=33_605, now_ns=1_000_000_100),
    )
    assert ints1 == () and p_1.ce_watch.spike_confirm_count == 1
    p_2, ints2 = coord.on_option_tick(
        p_1,
        q_spk,
        _ctx(master, {"C3": q_spk, "C4": q_alt}, now_ist_sec=33_605, now_ns=1_000_000_200),
    )
    assert len(ints2) == 1 and p_2.ce_watch.cancel_intent is RollCancelIntent.ROLL_NEXT

    # Floor breach cancels both resting orders immediately
    q_floor = Tick("C3", 300, 290, 310, 1_000_000_100, 33_605)
    p_fl, fl_ints = coord.on_option_tick(
        pair, q_floor, _ctx(master, {"C3": q_floor}, now_ist_sec=33_605, now_ns=1_000_000_100)
    )
    assert len(fl_ints) == 2 and p_fl.abort_reason == "BELOW_MIN_PREMIUM_FLOOR"


def test_cancel_retry_after_restart_rolling_timeout_and_needs_retry() -> None:
    master = _chain()
    cfg = TargetPremiumRollConfig(
        cancel_confirm_timeout_sec=5,
        max_rolling_wait_sec=10,
        max_spot_drift_bps=200,
        modify_cooldown_ns=0,
    )
    coord, pair = _resting_pair(master, cfg, ist=33_600, t1=1_000_000_000)
    # Persist CANCEL_PENDING, simulate restart (reset monotonic timers) -> wall-clock retry fires!
    cp = replace(
        pair,
        ce_watch=replace(
            pair.ce_watch,
            status=RollWatchStatus.CANCEL_PENDING,
            roll_pending_oid="CE_1",
            cancel_intent=RollCancelIntent.ROLL_NEXT,
            cancel_sent_ist_sec=33_600,
            cancel_sent_ns=1_000_000_000,
        ),
    )
    loaded = coord.reset_monotonic_timers(roll_pair_from_dict(roll_pair_to_dict(cp)))
    assert loaded.ce_watch.cancel_sent_ns == -1 and loaded.ce_watch.cancel_sent_ist_sec == 33_600
    _, c_ints = coord.check_timeouts(loaded, 33_606, 2_000_000_000, 36_000)
    assert len(c_ints) == 1 and c_ints[0].intent_type is IntentType.CANCEL_ORDER

    # Unplaced WATCHING leg shielded in rolling_sides() + needs_retry survives restart!
    rp = replace(
        pair,
        ce_watch=replace(
            pair.ce_watch, status=RollWatchStatus.WATCHING, active_order_id=None, needs_retry=True
        ),
    )
    assert OptionType.CE in coord.rolling_sides(rp)
    rp_reloaded = coord.reset_monotonic_timers(roll_pair_from_dict(roll_pair_to_dict(rp)))
    assert rp_reloaded.ce_watch.needs_retry is True

    # Bounded ROLLING wait aborts cleanly instead of hanging forever
    stalled = replace(
        pair,
        ce_watch=replace(
            pair.ce_watch,
            status=RollWatchStatus.ROLLING,
            active_order_id=None,
            rolling_since_ist_sec=33_600,
            rolling_since_ts_ns=1_000_000_000,
        ),
    )
    ab, ab_ints = coord.check_timeouts(stalled, 33_611, 12_000_000_000, 36_000)
    assert ab.abort_reason == "ROLLING_NO_CANDIDATE_TIMEOUT" and len(ab_ints) == 1

    # Partial-fill locked_qty propagated to unfilled sibling on place
    pf = replace(
        pair,
        locked_qty=20,
        matched_ref_paise=4_100,
        ce_watch=replace(
            pair.ce_watch,
            qty=40,
            filled_qty=20,
            avg_fill_paise=4_100,
            status=RollWatchStatus.FILLED,
        ),
        pe_watch=replace(
            pair.pe_watch,
            qty=40,
            active_order_id=None,
            status=RollWatchStatus.ROLLING,
            cancel_intent=RollCancelIntent.REPRICE_MATCH,
        ),
        status=RollPairStatus.ONE_FILLED_WAITING,
    )
    _, q_ints = coord.plan_rolling_places(
        pf,
        _ctx(
            master,
            {"P4": Tick("P4", 4_100, 4_080, 4_100, 1_000_000_100, 33_605)},
            now_ist_sec=33_605,
            now_ns=1_000_000_100,
        ),
    )
    assert len(q_ints) == 1 and q_ints[0].qty == 20


def test_runner_reentry_guard_sync_cancel_dispatch_and_pair_complete_handoff(
    tmp_path: Path,
) -> None:
    master = _chain()
    costs = CostConfig.for_trade_date(date(2026, 12, 28))
    roll_cfg = TargetPremiumRollConfig(
        pair_handoff_policy="pair_complete_only",
        modify_cooldown_ns=0,
    )
    s_cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="10:00:00",
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        allow_reentry=True,
        reentry_cooldown_sec=300,
        entry_mode="target_premium_roll",
        premium_roll=roll_cfg,
    )
    pb = PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0))
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        pb,
        JsonStateStore(tmp_path / "r.json"),
    )
    ist = parse_ist_time_sec("09:25:00")
    # 1. _entry_allowed blocks re-entry after ORPHAN_UNWIND and inside cooldown!
    runner._state = replace(
        runner._state,
        phase=StranglePhase.CLOSED,
        trades_today=1,
        last_exit_reason=ExitReason.ORPHAN_UNWIND,
        last_closed_ist_sec=ist - 10,
    )
    assert not runner._entry_allowed(Tick("99919000", 8_250_000, 8_250_000, 8_250_000, 100, ist))

    # 2. pair_complete_only holds PLACE_SL until BOTH_FILLED!
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_300_000, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(8_200_000, OptionType.PE)]
    ce_q = Tick("C3", 4_900, 4_880, 5_100, 1_000_000_000, ist)
    pe_q = Tick("P4", 4_900, 4_880, 5_100, 1_000_000_000, ist)
    runner._state = replace(
        runner._state, phase=StranglePhase.IDLE, trades_today=0, last_exit_reason=None
    )
    runner._quotes = {
        "99919000": Tick("99919000", 8_250_000, 8_250_000, 8_250_000, 1_000_000_000, ist),
        "C3": ce_q,
        "P4": pe_q,
    }
    runner._feed_broker_option_tick(ce_q)
    runner._feed_broker_option_tick(pe_q)
    runner._start_roll_pair_entry(ce, pe, 1, ce_q, pe_q, 5_000, 5_000, runner._quotes["99919000"])
    assert runner._roll_state is not None
    ce_oid = runner._roll_state.ce_watch.active_order_id
    pe_oid = runner._roll_state.pe_watch.active_order_id
    assert ce_oid and pe_oid
    runner._handle_roll_pair_update(
        OrderUpdate(ce_oid, "C3", OrderStatus.COMPLETE, 20, 4_900, 1_000_000_100)
    )
    assert runner._state.ce_leg is not None and runner._state.ce_leg.sl_order_id is None
    runner._handle_roll_pair_update(
        OrderUpdate(pe_oid, "P4", OrderStatus.COMPLETE, 20, 4_900, 1_000_000_200)
    )
    assert runner._state.ce_leg.status is LegStatus.OPEN
    assert runner._state.pe_leg is not None and runner._state.pe_leg.status is LegStatus.OPEN

    # 3. Clean zero-fill ENTRY_WINDOW_EXPIRED decrements trades_today!
    assert runner._roll_coord is not None
    runner._roll_state = replace(
        runner._roll_coord.start_pair(
            "2026-12-28", ce, pe, 20, 20, 4_900, 4_900, 5_000, 5_000, now_ist_sec=ist, now_ns=1
        ),
        status=RollPairStatus.ABORTED,
        abort_reason="ENTRY_WINDOW_EXPIRED",
        ce_watch=replace(
            runner._roll_coord.start_pair(
                "2026-12-28", ce, pe, 20, 20, 4_900, 4_900, 5_000, 5_000, now_ist_sec=ist, now_ns=1
            ).ce_watch,
            status=RollWatchStatus.EXPIRED,
        ),
        pe_watch=replace(
            runner._roll_coord.start_pair(
                "2026-12-28", ce, pe, 20, 20, 4_900, 4_900, 5_000, 5_000, now_ist_sec=ist, now_ns=1
            ).pe_watch,
            status=RollWatchStatus.EXPIRED,
        ),
    )
    runner._state = replace(
        runner._state,
        phase=StranglePhase.ENTERING,
        trades_today=1,
        ce_leg=LegPosition(ce, 20, status=LegStatus.ENTRY_PENDING),
        pe_leg=LegPosition(pe, 20, status=LegStatus.ENTRY_PENDING),
    )
    runner._finalize_terminal_roll_pair()
    assert runner._state.trades_today == 0 and runner._state.phase is StranglePhase.CLOSED

    # 4. dynamic_pair _dispatch_pair_intents still sends CANCEL_ORDER while _reconcile_needed=True!
    dyn_cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="10:00:00",
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        entry_mode="dynamic_buy_stop",
        dynamic_pair=DynamicPairConfig(),
    )
    pb2 = PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0))
    d_runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), dyn_cfg, costs, RiskConfig()),
        master,
        pb2,
        JsonStateStore(tmp_path / "d.json"),
    )
    d_coord = DynamicPairCoordinator(DynamicPairConfig())
    dp = d_coord.start_pair(ce, pe, 20, 20)
    dp, ints = d_coord.on_option_tick(dp, Tick("C3", 4_900, 4_880, 4_920, 1_000_000_000, ist))
    d_runner._pair_state = dp
    d_runner._state = replace(
        d_runner._state,
        phase=StranglePhase.ENTERING,
        ce_leg=LegPosition(ce, 20, status=LegStatus.ENTRY_PENDING),
        pe_leg=LegPosition(pe, 20, status=LegStatus.ENTRY_PENDING),
    )
    d_runner._dispatch_pair_intents(ints, 1_000_000_000, prev_pair=dp)
    assert d_runner._pair_state is not None
    ce_d_oid = d_runner._pair_state.ce_watch.order_id
    assert ce_d_oid
    d_runner._reconcile_needed = True
    d_runner._pair_state, c_ints = d_coord.force_cancel_pair(d_runner._pair_state)
    d_runner._dispatch_pair_intents(c_ints, 1_000_000_100, prev_pair=d_runner._pair_state)
    assert d_runner._pair_state is None
    assert d_runner._state.ce_leg is not None
    assert d_runner._state.ce_leg.status is LegStatus.CLOSED
    assert d_runner._state.phase is StranglePhase.CLOSED


def test_runner_sync_roll_entry_emits_cancel_on_cancel_pending_attach(tmp_path: Path) -> None:
    master = _chain()
    costs = CostConfig.for_trade_date(date(2026, 12, 28))
    s_cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="10:00:00",
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        entry_mode="target_premium_roll",
        premium_roll=TargetPremiumRollConfig(modify_cooldown_ns=0),
    )
    pb = PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0))
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        pb,
        JsonStateStore(tmp_path / "sync_cancel.json"),
    )
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_300_000, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(8_200_000, OptionType.PE)]
    ist = parse_ist_time_sec("09:25:00")
    ce_q = Tick("C3", 4_900, 4_880, 5_100, 1_000_000_000, ist)
    pe_q = Tick("P4", 4_900, 4_880, 5_100, 1_000_000_000, ist)
    runner._feed_broker_option_tick(ce_q)
    runner._feed_broker_option_tick(pe_q)
    runner._start_roll_pair_entry(
        ce,
        pe,
        1,
        ce_q,
        pe_q,
        5_000,
        5_000,
        Tick("99919000", 8_250_000, 8_250_000, 8_250_000, 1_000_000_000, ist),
    )
    assert runner._roll_state is not None and runner._state.ce_leg is not None
    ce_oid = runner._roll_state.ce_watch.active_order_id
    pe_oid = runner._roll_state.pe_watch.active_order_id
    assert ce_oid and pe_oid
    # Simulate broker cancelling PE while WS missed it -> reconcile MUST cancel CE too!
    runner._sync_roll_pair_with_state(
        [
            {"orderid": ce_oid, "status": "open", "filledshares": "0"},
            {"orderid": pe_oid, "status": "cancelled", "filledshares": "0"},
        ],
        allow_repairs=True,
    )
    assert runner._roll_state is None
    assert runner._state.ce_leg.status is LegStatus.CLOSED
    assert runner._state.pe_leg is not None and runner._state.pe_leg.status is LegStatus.CLOSED


def test_review_fixes_exhausted_budget_qty_shrink_dip_switch_and_partial_cancel(
    tmp_path: Path,
) -> None:
    master = _chain()
    # 1. Exhausted combined budget (rem_budget=0 != None) cancels resting Leg 2 immediately.
    b_cfg = TargetPremiumRollConfig(
        target_premium_paise=4_000,
        target_min_paise=3_500,
        entry_limit_cap_paise=5_000,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        max_combined_per_share_paise=8_000,
        max_match_skew_paise=0,
        modify_cooldown_ns=0,
    )
    b_coord, b_pair = _resting_pair(master, b_cfg, ce_limit=5_000, pe_limit=5_000)
    b_nxt, b_ints, _, _ = b_coord.on_order_update(
        b_pair,
        OrderUpdate("CE_1", "C3", OrderStatus.COMPLETE, 20, 8_500, 1_000_000_100),
        33_605,
        1_000_000_100,
    )
    assert len(b_ints) == 1 and b_nxt.abort_reason == "BUDGET_EXHAUSTED"
    assert b_nxt.pe_watch.cancel_intent is RollCancelIntent.ABORT_CANCEL

    # 2. Resting cheaper sibling with qty=40 MUST shrink when Leg 1 settles FILLED(20).
    q_cfg = TargetPremiumRollConfig(
        target_premium_paise=4_900,
        target_min_paise=4_400,
        entry_limit_cap_paise=5_200,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        limit_mode="pct_discount",
        passive_discount_bps=1_500,
        match_direction="cheaper_or_equal",
        modify_cooldown_ns=0,
    )
    q_coord, q_pair = _resting_pair(master, q_cfg, qty=40, ce_limit=4_165, pe_limit=3_500)
    q_nxt, q_ints, _, _ = q_coord.on_order_update(
        q_pair,
        OrderUpdate("CE_1", "C3", OrderStatus.CANCELLED, 20, 4_165, 1_000_000_100),
        33_605,
        1_000_000_100,
    )
    assert q_nxt.locked_qty == 20 and len(q_ints) == 1
    assert q_nxt.pe_watch.cancel_reason == "QTY_LOCK_RESIZE_SIBLING"

    # 3. update_joint_dip resets lowest when switching (ce_token, pe_token) pair!
    d_cfg = TargetPremiumRollConfig(
        joint_dip_mode="rebound",
        joint_rebound_bps=300,
        joint_min_confirm_ticks=1,
        max_combined_per_share_paise=9_000,
    )
    dip = JointDipState()
    dip, go1 = update_joint_dip(
        dip, "C3", "P4", 3_500, 3_500, d_cfg, now_ist_sec=100, entry_end_sec=600
    )
    assert not go1 and dip.lowest_combined_paise == 7_000
    dip, go2 = update_joint_dip(
        dip, "C4", "P3", 4_000, 4_000, d_cfg, now_ist_sec=110, entry_end_sec=600
    )
    assert not go2 and dip.lowest_combined_paise == 8_000 and dip.best_ce_token == "C4"

    # 4. PARTIAL_FILL + CANCELLED(filled=0) triggers _reconcile_needed (never silently drops).
    costs = CostConfig.for_trade_date(date(2026, 12, 28))
    s_cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="10:00:00",
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        entry_mode="target_premium_roll",
        premium_roll=q_cfg,
    )
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0)),
        JsonStateStore(tmp_path / "pf_rec.json"),
    )
    runner._roll_state = replace(
        q_pair,
        ce_watch=replace(
            q_pair.ce_watch,
            status=RollWatchStatus.PARTIAL_FILL,
            filled_qty=20,
            avg_fill_paise=4_165,
        ),
    )
    runner._handle_roll_pair_update(
        OrderUpdate("CE_1", "C3", OrderStatus.CANCELLED, 0, 0, 1_000_000_200)
    )
    assert runner._reconcile_needed is True


def test_baseline_crit_leg1_exiting_cancels_leg2_and_race_fill_unwinds(tmp_path: Path) -> None:
    """CRIT-1: Leg 1 EXIT_PENDING cancels resting Leg 2; race fill still hands off & unwinds."""
    master = _chain()
    costs = CostConfig.for_trade_date(date(2026, 12, 28))
    roll_cfg = TargetPremiumRollConfig(
        target_premium_paise=4_900,
        target_min_paise=4_400,
        entry_limit_cap_paise=5_200,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        limit_mode="pct_discount",
        passive_discount_bps=1_500,
        reanchor_down_bps=500,
        pair_handoff_policy="per_leg_immediate",
        pair_fill_timeout_sec=1_200,
        chase_after_sec=900,
        modify_cooldown_ns=0,
    )
    s_cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="10:00:00",
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        entry_mode="target_premium_roll",
        premium_roll=roll_cfg,
    )
    pb = PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=1_000_000_000))
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        pb,
        JsonStateStore(tmp_path / "crit1.json"),
    )
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_300_000, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(8_200_000, OptionType.PE)]
    ist = parse_ist_time_sec("09:25:00")
    t1 = 1_000_000_000
    ce_q = Tick("C3", 4_900, 4_880, 4_900, t1, ist)
    pe_q = Tick("P4", 4_900, 4_880, 4_900, t1, ist)
    spot_q = Tick("99919000", 8_250_000, 8_250_000, 8_250_000, t1, ist)
    runner._quotes = {"99919000": spot_q, "C3": ce_q, "P4": pe_q}
    runner._feed_broker_option_tick(ce_q)
    runner._feed_broker_option_tick(pe_q)
    runner._start_roll_pair_entry(ce, pe, 1, ce_q, pe_q, 4_165, 4_165, spot_q)
    assert runner._roll_state is not None
    ce_oid = runner._roll_state.ce_watch.active_order_id
    pe_oid = runner._roll_state.pe_watch.active_order_id
    assert ce_oid and pe_oid
    runner._handle_roll_pair_update(
        OrderUpdate(ce_oid, "C3", OrderStatus.COMPLETE, 20, 4_165, t1 + 100)
    )
    assert runner._state.ce_leg is not None and runner._state.ce_leg.status is LegStatus.OPEN
    assert runner._state.ce_leg.sl_order_id is not None
    prev_legs = runner._snapshot_open_legs()
    runner._state, exit_ints = runner._engine.force_squareoff(
        runner._state, ExitReason.SL_REJECTED_EXIT, now_ns=t1 + 200
    )
    assert exit_ints
    runner._cancel_unfilled_siblings_if_exiting(prev_legs, t1 + 200)
    assert runner._roll_state is not None
    assert runner._roll_state.status is RollPairStatus.UNWINDING_ORPHAN
    assert runner._roll_state.pe_watch.cancel_intent is RollCancelIntent.ABORT_CANCEL
    runner._handle_roll_pair_update(
        OrderUpdate(pe_oid, "P4", OrderStatus.COMPLETE, 20, 4_165, t1 + 300)
    )
    assert runner._state.pe_leg is not None
    assert runner._state.pe_leg.status is not LegStatus.ENTRY_PENDING


def test_baseline_high_ws_resub_reanchor_cap_sync_closed_and_chase_anchor(tmp_path: Path) -> None:
    master = _chain()
    costs = CostConfig.for_trade_date(date(2026, 12, 28))
    cfg = TargetPremiumRollConfig(
        target_premium_paise=4_900,
        target_min_paise=4_400,
        entry_limit_cap_paise=5_200,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        limit_mode="pct_discount",
        passive_discount_bps=1_500,
        reanchor_down_bps=500,
        max_reanchor_attempts=1,
        pair_fill_timeout_sec=1_200,
        chase_after_sec=900,
        max_combined_per_share_paise=8_000,
        modify_cooldown_ns=0,
    )
    sub_calls: list[list[str]] = []

    class _FakeMdBroker(PaperBroker):
        def set_subscriptions(self, bfo_tokens, bse_cm_spot_token=None):
            sub_calls.append(list(bfo_tokens))

    s_cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="10:00:00",
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        entry_mode="target_premium_roll",
        premium_roll=cfg,
    )
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        _FakeMdBroker(costs),
        JsonStateStore(tmp_path / "ws.json"),
    )
    runner._subscribe_ws_token_if_supported("C4")
    assert sub_calls == [["C4"]]

    coord, pair = _resting_pair(master, cfg, ce_ref=4_900, ce_limit=4_165)
    q_drop = Tick("C3", 4_500, 4_480, 4_500, 1_000_000_100, 33_605)
    p_re, _ = coord.on_option_tick(
        pair, q_drop, _ctx(master, {"C3": q_drop}, now_ist_sec=33_605, now_ns=1_000_000_100)
    )
    p_roll, _, _, _ = coord.on_order_update(
        p_re,
        OrderUpdate("CE_1", "C3", OrderStatus.CANCELLED, 0, 0, 1_000_000_200),
        33_605,
        1_000_000_200,
    )
    assert p_roll.ce_watch.reanchor_attempts == 1
    q_bounce = Tick("C3", 5_750, 5_730, 5_750, 1_000_000_300, 33_605)
    _, p_ints = coord.plan_rolling_places(
        p_roll, _ctx(master, {"C3": q_bounce}, now_ist_sec=33_605, now_ns=1_000_000_300)
    )
    assert len(p_ints) == 1 and p_ints[0].price_paise == 4_165
    p_rest = coord.attach_order_id(
        p_roll, OptionType.CE, "CE_2", now_ist_sec=33_605, now_ns=1_000_000_300
    )
    q_drop2 = Tick("C3", 4_200, 4_180, 4_200, 1_000_000_400, 33_606)
    _, ints_capped = coord.on_option_tick(
        p_rest, q_drop2, _ctx(master, {"C3": q_drop2}, now_ist_sec=33_606, now_ns=1_000_000_400)
    )
    assert ints_capped == ()

    amb_pair = replace(
        pair,
        pe_watch=replace(
            pair.pe_watch,
            status=RollWatchStatus.WATCHING,
            active_order_id=None,
            ambiguous_place=True,
        ),
    )
    exp = date(2026, 12, 31)
    ce_closed = LegPosition(
        master._contracts_by_expiry[exp][(8_300_000, OptionType.CE)], 20, status=LegStatus.CLOSED
    )
    after_amb, _ = runner._sync_closed_roll_watch(
        amb_pair, OptionType.CE, amb_pair.ce_watch, ce_closed
    )
    assert after_amb.pe_watch.status is RollWatchStatus.WATCHING
    assert after_amb.pe_watch.ambiguous_place is True
    cp_pair = replace(
        pair,
        pe_watch=replace(
            pair.pe_watch,
            status=RollWatchStatus.CANCEL_PENDING,
            cancel_intent=RollCancelIntent.ROLL_NEXT,
        ),
    )
    after_cp, chg = runner._sync_closed_roll_watch(
        cp_pair, OptionType.CE, cp_pair.ce_watch, ce_closed
    )
    assert chg and after_cp.pe_watch.cancel_intent is RollCancelIntent.ABORT_CANCEL

    b_nxt, _, _, _ = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", "C3", OrderStatus.COMPLETE, 20, 8_500, 1_000_000_100),
        33_605,
        1_000_000_100,
    )
    assert b_nxt.status is RollPairStatus.UNWINDING_ORPHAN
    ch_pair = replace(
        pair,
        status=RollPairStatus.ONE_FILLED_WAITING,
        first_fill_ist_sec=33_600,
        first_fill_ts_ns=1_000_000_000,
        ce_watch=replace(
            pair.ce_watch, status=RollWatchStatus.FILLED, filled_qty=20, avg_fill_paise=4_165
        ),
        pe_watch=replace(
            pair.pe_watch, phase_entered_ist_sec=34_000, phase_entered_ts_ns=401_000_000_000
        ),
    )
    assert coord._chase_due(ch_pair, ch_pair.pe_watch, 34_500, 901_000_000_000) is True


def test_final_audit_fixes_sl_reject_sync_cancel_ws_delta_reanchor_and_cli(
    tmp_path: Path,
) -> None:
    from algotrader.broker import SmartAPIBroker
    from algotrader.cli import _build_session_configs, build_parser
    from algotrader.models import OrderIntent, OrderType, OrderVariety, Side
    from algotrader.premium_roll import _eligible_roll_ref_px

    master = _chain()
    costs = CostConfig.for_trade_date(date(2026, 12, 28))
    cfg = TargetPremiumRollConfig(
        target_premium_paise=4_900,
        target_min_paise=4_400,
        entry_limit_cap_paise=5_200,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        roll_trigger_mode="pct",
        roll_spike_pct_bps=2_000,
        limit_mode="pct_discount",
        passive_discount_bps=1_500,
        reanchor_down_bps=500,
        max_reanchor_attempts=2,
        modify_cooldown_ns=0,
    )
    # 1. REANCHOR_DOWN bounce clamp preserves initial_ref_paise & roll_trigger_paise!
    coord, pair = _resting_pair(master, cfg, ce_ref=4_900, ce_limit=4_165)
    orig_trig = pair.ce_watch.roll_trigger_paise
    q_drop = Tick("C3", 4_500, 4_480, 4_500, 1_000_000_100, 33_605)
    p_re, _ = coord.on_option_tick(
        pair, q_drop, _ctx(master, {"C3": q_drop}, now_ist_sec=33_605, now_ns=1_000_000_100)
    )
    p_roll, _, _, _ = coord.on_order_update(
        p_re,
        OrderUpdate("CE_1", "C3", OrderStatus.CANCELLED, 0, 0, 1_000_000_200),
        33_605,
        1_000_000_200,
    )
    q_bounce = Tick("C3", 5_750, 5_730, 5_750, 1_000_000_300, 33_605)
    p_next, p_ints = coord.plan_rolling_places(
        p_roll, _ctx(master, {"C3": q_bounce}, now_ist_sec=33_605, now_ns=1_000_000_300)
    )
    assert len(p_ints) == 1 and p_ints[0].price_paise == 4_165
    assert p_next.ce_watch.initial_ref_paise == 4_900
    assert p_next.ce_watch.roll_trigger_paise == orig_trig

    # 2. One-sided book rejected when max_spread_bps > 0 (LOW-10 mixed quote basis).
    assert (
        _eligible_roll_ref_px(
            Tick("C3", 4_900, 0, 4_900, 100, 33_605), 200, 10_000, 500, 1_000, 6_000
        )
        == 0
    )

    # 3. SmartAPIBroker.set_subscriptions sends DELTA only (never duplicates already-subscribed)!
    sent_deltas: list[list[dict[str, object]]] = []

    class _FakeWS:
        def subscribe(
            self, correlation_id: str, mode: int, token_list: list[dict[str, object]]
        ) -> None:
            sent_deltas.append(token_list)

    sb = SmartAPIBroker.__new__(SmartAPIBroker)
    import threading

    sb._ws_lock = threading.Lock()
    sb._ws_token_list = [
        {"exchangeType": 4, "tokens": ["C3"]},
        {"exchangeType": 3, "tokens": ["99919000"]},
    ]
    sb._ws_client = _FakeWS()  # type: ignore[assignment]
    sb._ws_connected = True
    sb.set_subscriptions(["C3"])
    assert sent_deltas == []
    sb.set_subscriptions(["C3", "C4"])
    assert sent_deltas == [[{"exchangeType": 4, "tokens": ["C4"]}]]
    assert sb._ws_token_list == [
        {"exchangeType": 4, "tokens": ["C3", "C4"]},
        {"exchangeType": 3, "tokens": ["99919000"]},
    ]

    # 4. SL_REJECTED_EXIT cancels resting roll sibling via _roll_coord & syncs CLOSED sibling!
    s_cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="10:00:00",
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        entry_mode="target_premium_roll",
        premium_roll=cfg,
        stagnation_check_sec=1_800,
    )
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=1_000_000_000)),
        JsonStateStore(tmp_path / "sl_rej.json"),
    )
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_300_000, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(8_200_000, OptionType.PE)]
    ist = parse_ist_time_sec("09:25:00")
    t1 = 1_000_000_000
    ce_q = Tick("C3", 4_900, 4_880, 4_900, t1, ist)
    pe_q = Tick("P4", 4_900, 4_880, 4_900, t1, ist)
    spot_q = Tick("99919000", 8_250_000, 8_250_000, 8_250_000, t1, ist)
    runner._quotes = {"99919000": spot_q, "C3": ce_q, "P4": pe_q}
    runner._feed_broker_option_tick(ce_q)
    runner._feed_broker_option_tick(pe_q)
    runner._start_roll_pair_entry(ce, pe, 1, ce_q, pe_q, 4_165, 4_165, spot_q)
    assert runner._roll_state is not None
    ce_oid = runner._roll_state.ce_watch.active_order_id
    pe_oid = runner._roll_state.pe_watch.active_order_id
    assert ce_oid and pe_oid
    runner._handle_roll_pair_update(
        OrderUpdate(ce_oid, "C3", OrderStatus.COMPLETE, 20, 4_165, t1 + 100)
    )
    runner._handle_rejected_order(
        OrderIntent(
            intent_type=IntentType.PLACE_SL,
            leg_side=OptionType.CE,
            contract=ce,
            transaction_type=Side.SELL,
            variety=OrderVariety.STOPLOSS,
            order_type=OrderType.STOPLOSS_LIMIT,
            qty=20,
            price_paise=1_900,
            trigger_paise=2_000,
        ),
        t1 + 500,
    )
    assert runner._roll_state is not None
    assert runner._roll_state.status is RollPairStatus.UNWINDING_ORPHAN
    assert runner._roll_state.pe_watch.cancel_intent is RollCancelIntent.ABORT_CANCEL

    # External close of CE while PE is ORDER_RESTING emits cancel intent via sync helper.
    ext_runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0)),
        JsonStateStore(tmp_path / "ext_close.json"),
    )
    ext_runner._quotes = {"99919000": spot_q, "C3": ce_q, "P4": pe_q}
    ext_runner._feed_broker_option_tick(ce_q)
    ext_runner._feed_broker_option_tick(pe_q)
    ext_runner._start_roll_pair_entry(ce, pe, 1, ce_q, pe_q, 4_165, 4_165, spot_q)
    assert ext_runner._roll_state is not None
    ce_closed = LegPosition(ce, 20, status=LegStatus.CLOSED)
    nxt_ext, chg_ext, _, ext_cancels, _ = ext_runner._sync_roll_watch_with_leg(
        ext_runner._roll_state, OptionType.CE, ce_closed, {}, t1 + 900, allow_repairs=True
    )
    assert chg_ext and len(ext_cancels) >= 1
    assert nxt_ext.pe_watch.cancel_intent is RollCancelIntent.ABORT_CANCEL

    # 5. Stagnation entry_ts_ns refreshes on transition into ACTIVE_BOTH!
    stag_runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0)),
        JsonStateStore(tmp_path / "stag.json"),
    )
    stag_runner._quotes = {"99919000": spot_q, "C3": ce_q, "P4": pe_q}
    stag_runner._feed_broker_option_tick(ce_q)
    stag_runner._feed_broker_option_tick(pe_q)
    stag_runner._start_roll_pair_entry(ce, pe, 1, ce_q, pe_q, 4_165, 4_165, spot_q)
    assert stag_runner._roll_state is not None
    s_ce_oid = stag_runner._roll_state.ce_watch.active_order_id
    s_pe_oid = stag_runner._roll_state.pe_watch.active_order_id
    assert s_ce_oid and s_pe_oid
    stag_runner._handle_roll_pair_update(
        OrderUpdate(s_ce_oid, "C3", OrderStatus.COMPLETE, 20, 4_165, t1 + 100)
    )
    t_second = t1 + 900_000_000_000
    stag_runner._handle_roll_pair_update(
        OrderUpdate(s_pe_oid, "P4", OrderStatus.COMPLETE, 20, 4_165, t_second)
    )
    assert stag_runner._state.phase is StranglePhase.ACTIVE_BOTH
    assert stag_runner._state.entry_ts_ns == t_second

    # 6. CLI exposes new retry/attempt flags and rejects negative --roll-modify-cooldown-ms!
    parser = build_parser()
    bad_args = parser.parse_args(
        ["paper-live", "--entry-mode", "target_premium_roll", "--roll-modify-cooldown-ms", "-10"]
    )
    try:
        _build_session_configs(bad_args, is_live=False, static_v4=None, static_v6=None)
    except ValueError as exc:
        assert "roll-modify-cooldown-ms" in str(exc)
    else:
        raise AssertionError("Expected ValueError for negative --roll-modify-cooldown-ms")
    ok_args = parser.parse_args(
        [
            "paper-live",
            "--entry-mode",
            "target_premium_roll",
            "--roll-max-reanchor-attempts",
            "4",
            "--roll-max-match-attempts",
            "3",
            "--roll-max-chase-steps",
            "2",
            "--roll-max-transient-retries",
            "5",
        ]
    )
    s_ok, _, _, _ = _build_session_configs(ok_args, is_live=False, static_v4=None, static_v6=None)
    assert s_ok.premium_roll is not None
    assert s_ok.premium_roll.max_reanchor_attempts == 4
    assert s_ok.premium_roll.max_match_attempts == 3
    assert s_ok.premium_roll.max_chase_steps == 2
    assert s_ok.premium_roll.max_transient_retries == 5


def test_consolidated_buy_audit_kill_both_filled_math_broker_and_customizations(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    from algotrader.broker import SmartAPIBroker
    from algotrader.cli import _build_session_configs, build_parser
    from algotrader.dynamic_entry import WatchStatus
    from algotrader.models import OrderIntent, OrderType, OrderVariety, Side
    from algotrader.premium_roll import compute_match_buy_limit_paise
    from algotrader.roll_pair_policy import is_spot_drift_exceeded, pick_roll_or_match_contract

    master = _chain()
    costs = CostConfig.for_trade_date(date(2026, 12, 28))
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_300_000, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(8_200_000, OptionType.PE)]
    ist = parse_ist_time_sec("09:25:00")
    t1 = 1_000_000_000

    # 1. Math: capped rolled match uses live ask (not filled_ref) & clamps above live ask.
    cap_cfg = TargetPremiumRollConfig(
        entry_limit_cap_paise=5_000,
        roll_max_buy_limit_paise=5_800,
        roll_trigger_paise=6_000,
        roll_buffer_bps=200,
        limit_mode="capped",
    )
    assert (
        compute_match_buy_limit_paise(5_200, 5, cap_cfg, is_rolled=True, ref_px_paise=5_500)
        == 5_610
    )
    assert (
        compute_match_buy_limit_paise(5_500, 5, cap_cfg, is_rolled=True, ref_px_paise=4_200)
        == 4_285
    )

    # 2. Math: exact spot drift cross-mult (50.999 bps > 50 bps!) + match picks live ask.
    d_cfg = TargetPremiumRollConfig(
        target_premium_paise=4_900,
        target_min_paise=4_400,
        entry_limit_cap_paise=5_200,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        limit_mode="pct_discount",
        passive_discount_bps=1_500,
        max_spot_drift_bps=50,
        max_leg_price_ratio_bps=15_000,
        max_match_attempts=0,
        modify_cooldown_ns=0,
    )
    d_coord, d_pair = _resting_pair(master, d_cfg, qty=40, ce_limit=4_165, pe_limit=3_500)
    d_pair = replace(d_pair, entry_spot_paise=8_000_000)
    assert is_spot_drift_exceeded(d_pair, 8_040_799, d_cfg) is True
    # Match on live ask picks P2 (ask=4165) over P4 (ask=4900) under REPRICE_MATCH.
    m_pair = replace(
        d_pair,
        entry_spot_paise=8_250_000,
        matched_ref_paise=4_165,
        pe_watch=replace(
            d_pair.pe_watch,
            status=RollWatchStatus.ROLLING,
            active_order_id=None,
            cancel_intent=RollCancelIntent.REPRICE_MATCH,
        ),
    )
    picked = pick_roll_or_match_contract(
        m_pair,
        OptionType.PE,
        _ctx(
            master,
            {
                "P4": Tick("P4", 4_900, 4_880, 4_900, t1, ist),
                "P2": Tick("P2", 4_165, 4_145, 4_165, t1, ist),
            },
            now_ist_sec=ist,
            now_ns=t1,
        ),
        d_cfg,
    )
    assert picked is not None and picked[0].token == "P2"

    # 3. QTY_LOCK_RESIZE_SIBLING works even when max_match_attempts == 0!
    q_nxt, q_ints, _, _ = d_coord.on_order_update(
        d_pair, OrderUpdate("CE_1", "C3", OrderStatus.CANCELLED, 20, 4_165, t1 + 100), ist, t1 + 100
    )
    assert len(q_ints) == 1 and q_nxt.pe_watch.cancel_reason == "QTY_LOCK_RESIZE_SIBLING"
    q_roll, _, _, _ = d_coord.on_order_update(
        q_nxt, OrderUpdate("PE_1", "P4", OrderStatus.CANCELLED, 0, 0, t1 + 200), ist, t1 + 200
    )
    assert q_roll.pe_watch.status is RollWatchStatus.ROLLING

    # 4. dynamic_buy_stop preserves CANCEL_PENDING when attaching ambiguous order_id!
    from algotrader.dynamic_entry import LegEntryWatch

    stub_w = LegEntryWatch(
        contract=ce,
        qty=20,
        status=WatchStatus.CANCEL_PENDING,
        order_id=None,
        ambiguous_place=True,
        pending_cancel_reason="BELOW_MIN_PREMIUM_FLOOR",
    )
    synced_w, _, chg_w = TradingSessionRunner._sync_watch_with_leg(
        stub_w,
        LegPosition(ce, 20, status=LegStatus.ENTRY_PENDING, entry_order_id="D_ORD_1"),
        False,
    )
    assert (
        chg_w and synced_w.status is WatchStatus.CANCEL_PENDING and synced_w.order_id == "D_ORD_1"
    )

    # 5. KILL_SWITCH attaches & cancels ambiguous CANCEL_PENDING roll order (allow_repairs=False).
    ks_file = tmp_path / "KILL_SWITCH"
    ks_file.write_text("STOP", encoding="utf-8")
    s_cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="10:00:00",
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        entry_mode="target_premium_roll",
        premium_roll=TargetPremiumRollConfig(modify_cooldown_ns=0),
    )
    ks_runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig(kill_switch_file=str(ks_file))),
        master,
        PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0)),
        JsonStateStore(tmp_path / "ks.json"),
    )
    assert ks_runner._roll_coord is not None
    ks_pair = ks_runner._roll_coord.start_pair(
        "2026-12-28", ce, pe, 20, 20, 4_900, 4_900, 4_165, 4_165, now_ist_sec=ist, now_ns=t1
    )
    ks_runner._roll_state = replace(
        ks_pair,
        ce_watch=replace(
            ks_pair.ce_watch,
            status=RollWatchStatus.CANCEL_PENDING,
            active_order_id=None,
            ambiguous_place=True,
            cancel_intent=RollCancelIntent.ABORT_CANCEL,
            cancel_reason="KILL_SWITCH",
        ),
        pe_watch=replace(ks_pair.pe_watch, status=RollWatchStatus.CANCELLED),
    )
    ks_runner._state = replace(
        ks_runner._state,
        phase=StranglePhase.HALTED,
        ce_leg=LegPosition(ce, 20, status=LegStatus.ENTRY_PENDING, entry_order_id="AMB_CE_1"),
        pe_leg=LegPosition(pe, 0, status=LegStatus.CLOSED),
    )
    ks_runner._sync_roll_pair_with_state(
        [{"orderid": "AMB_CE_1", "status": "open", "filledshares": "0"}],
        allow_repairs=False,
    )
    assert ks_runner._state.ce_leg is not None
    assert ks_runner._state.ce_leg.pending_cancel_order_id == "AMB_CE_1"

    # 6. BOTH_FILLED with pe_handed_off=False hands off under default per_leg_immediate!
    ks_file.unlink()
    bf_runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), s_cfg, costs, RiskConfig()),
        master,
        PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0)),
        JsonStateStore(tmp_path / "bf.json"),
    )
    bf_pair = replace(
        ks_pair,
        status=RollPairStatus.BOTH_FILLED,
        ce_handed_off=True,
        pe_handed_off=False,
        ce_watch=replace(
            ks_pair.ce_watch,
            status=RollWatchStatus.FILLED,
            filled_qty=20,
            avg_fill_paise=4_165,
            active_order_id="C_BF",
        ),
        pe_watch=replace(
            ks_pair.pe_watch,
            status=RollWatchStatus.FILLED,
            filled_qty=20,
            avg_fill_paise=4_165,
            active_order_id="P_BF",
        ),
    )
    bf_runner._roll_state = bf_pair
    bf_runner._state = replace(
        bf_runner._state,
        phase=StranglePhase.ENTERING,
        ce_leg=LegPosition(
            ce, 20, status=LegStatus.OPEN, entry_price_paise=4_165, entry_order_id="C_BF"
        ),
        pe_leg=LegPosition(pe, 20, status=LegStatus.ENTRY_PENDING, entry_order_id="P_BF"),
    )
    bf_runner._sync_roll_pair_with_state([], allow_repairs=True)
    assert bf_runner._roll_state is None
    assert bf_runner._state.pe_leg is not None and bf_runner._state.pe_leg.status is LegStatus.OPEN

    # 7. SmartAPIBroker._modify_sl sends "0" (not "0.00") & live CLI forces LIMIT ladder!
    captured: list[dict[str, str]] = []

    class _FakeClient:
        def modifyOrder(self, params: dict[str, str]):
            captured.append(params)
            return {"status": True, "data": {"orderid": "O1"}}

    sb = SmartAPIBroker.__new__(SmartAPIBroker)
    from algotrader.config import BrokerConfig
    from algotrader.risk_guard import TokenBucketRateLimiter

    sb._cfg = BrokerConfig()
    sb._risk = RiskConfig()
    sb._limiter = TokenBucketRateLimiter()
    sb._client = _FakeClient()  # type: ignore[assignment]
    sb._last_order_id = None
    sb._modify_sl(
        OrderIntent(
            intent_type=IntentType.MODIFY_ENTRY,
            leg_side=OptionType.CE,
            contract=ce,
            transaction_type=Side.BUY,
            variety=OrderVariety.NORMAL,
            order_type=OrderType.LIMIT,
            qty=20,
            price_paise=4_165,
            trigger_paise=0,
            order_id="O1",
        )
    )
    assert captured and captured[0]["triggerprice"] == "0"

    parser = build_parser()
    live_args = parser.parse_args(["trade", "--mode", "live"])
    s_live, _, sz_live, _ = _build_session_configs(
        live_args, is_live=True, static_v4="1.2.3.4", static_v6=None
    )
    assert s_live.allow_raw_market_orders is False
    assert s_live.entry_order_type == "LIMIT" and s_live.exit_order_type == "LIMIT"
    assert sz_live is None

    # 8. calc_strangle_card.py honors --expiry-date 2027-01-07 (lot=25) during Dec 2026!
    r = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "scripts/calc_strangle_card.py",
            "--spot",
            "80000",
            "--ce-strike",
            "80500",
            "--pe-strike",
            "79500",
            "--ce-price",
            "49",
            "--pe-price",
            "49",
            "--trade-date",
            "2026-12-28",
            "--expiry-date",
            "2027-01-07",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "lot_size=25" in r.stdout or "qty=25" in r.stdout


def test_deep_audit_remaining_bugs_and_lot_size_rules(tmp_path: Path) -> None:
    import queue
    import threading
    import time
    from datetime import UTC, datetime

    import pytest

    from algotrader import cli
    from algotrader.broker import SmartAPIBroker, SmartAPIDeps, dispatch_intents_safe
    from algotrader.broker_errors import BrokerAmbiguousOrderError, BrokerTransientError
    from algotrader.config import BrokerConfig
    from algotrader.dynamic_entry import DynamicEntryConfig, LegEntryWatch, WatchStatus
    from algotrader.dynamic_pair import DynamicPairConfig, DynamicPairState, PairStatus
    from algotrader.models import OrderIntent, OrderType, OrderVariety, Side
    from algotrader.move_gate import Bar5m, PreparedMoveGate
    from algotrader.risk_guard import TokenBucketRateLimiter
    from algotrader.runner import MoveGateConfig
    from algotrader.strategy import StrangleEngine, StrangleState

    master = _chain()
    costs = CostConfig.for_trade_date(date(2026, 12, 28))
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_300_000, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(8_200_000, OptionType.PE)]
    ist = parse_ist_time_sec("09:25:00")
    t1 = 1_000_000_000
    spot_q = Tick("99919000", 8_250_000, 8_250_000, 8_250_000, t1, ist)
    ce_q = Tick("C3", 4_900, 4_880, 4_900, t1, ist)
    pe_q = Tick("P4", 4_900, 4_880, 4_900, t1, ist)

    # 1. CRITICAL: pair_complete_only + ambiguous_place sibling (active_order_id=None)
    #    must hand off & unwind filled CE instead of stranding it naked!
    pc_cfg = TargetPremiumRollConfig(
        target_premium_paise=4_900,
        target_min_paise=4_400,
        entry_limit_cap_paise=5_200,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        pair_handoff_policy="pair_complete_only",
        modify_cooldown_ns=0,
    )
    pc_s_cfg = StrategyConfig(
        entry_start_ist="09:20:00",
        entry_end_ist="10:00:00",
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        entry_mode="target_premium_roll",
        premium_roll=pc_cfg,
    )
    pc_runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), pc_s_cfg, costs, RiskConfig()),
        master,
        PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0)),
        JsonStateStore(tmp_path / "pc_ambig.json"),
    )
    pc_runner._quotes = {"99919000": spot_q, "C3": ce_q, "P4": pe_q}
    pc_runner._feed_broker_option_tick(ce_q)
    pc_runner._feed_broker_option_tick(pe_q)
    pc_runner._start_roll_pair_entry(ce, pe, 1, ce_q, pe_q, 4_165, 4_165, spot_q)
    assert pc_runner._roll_state is not None
    pc_runner._roll_state = replace(
        pc_runner._roll_state,
        status=RollPairStatus.UNWINDING_ORPHAN,
        ce_watch=replace(
            pc_runner._roll_state.ce_watch,
            status=RollWatchStatus.FILLED,
            filled_qty=20,
            avg_fill_paise=4_165,
            filled_value_paise=83_300,
        ),
        pe_watch=replace(
            pc_runner._roll_state.pe_watch,
            status=RollWatchStatus.CANCEL_PENDING,
            active_order_id=None,
            ambiguous_place=True,
            cancel_intent=RollCancelIntent.ABORT_CANCEL,
        ),
    )
    pc_runner._maybe_unwind_roll_orphan(t1 + 500)
    assert pc_runner._state.ce_leg is not None
    assert pc_runner._state.ce_leg.status in (LegStatus.EXIT_PENDING, LegStatus.CLOSED)
    assert pc_runner._roll_state is not None and pc_runner._roll_state.ce_handed_off is True

    # 2. HIGH: is_entry_roll_cancel forwarded through dispatch_intents_safe & retry queue,
    #    and non-abort roll cancel transient error does not trigger _reconcile_needed storm.
    seen_roll_flags: list[bool] = []

    class _RollFlagBroker:
        last_order_id: str | None = None

        def submit_intent(
            self,
            intent: OrderIntent,
            ts_ns: int,
            *,
            is_entry_roll_cancel: bool = False,
        ) -> list[OrderUpdate]:
            del intent, ts_ns
            seen_roll_flags.append(is_entry_roll_cancel)
            raise BrokerTransientError("async cancel lag")

        def on_tick(self, tick: Tick) -> list[OrderUpdate]:
            del tick
            return []

        def poll_order_updates(self, order_ids: list[str]) -> list[OrderUpdate]:
            del order_ids
            return []

        def fetch_order_book(self) -> list[dict[str, object]]:
            return []

    rf_broker = _RollFlagBroker()
    cancel_int = OrderIntent(
        IntentType.CANCEL_ORDER,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.LIMIT,
        qty=20,
        order_id="CE_1",
    )
    dispatch_intents_safe(
        StrangleEngine(pc_s_cfg, costs),
        rf_broker,
        StrangleState(phase=StranglePhase.ENTERING, trade_date="2026-12-28"),
        (cancel_int,),
        ts_ns=t1,
        is_entry_roll_cancel=True,
    )
    assert seen_roll_flags == [True]
    rc_runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), pc_s_cfg, costs, RiskConfig()),
        master,
        rf_broker,
        JsonStateStore(tmp_path / "rc_flag.json"),
    )
    _, r_pair = _resting_pair(master, pc_cfg)
    rc_runner._roll_state = replace(
        r_pair,
        ce_watch=replace(
            r_pair.ce_watch,
            status=RollWatchStatus.CANCEL_PENDING,
            cancel_intent=RollCancelIntent.ROLL_NEXT,
        ),
    )
    assert rc_runner._dispatch_single_roll_cancel(cancel_int, t1) is False
    assert rc_runner._reconcile_needed is True
    assert seen_roll_flags[-1] is True
    assert len(rc_runner._pending) == 1

    # 3. HIGH: _ws_last_option_tick_ns tracks BFO independently & watchdog recycles silent BFO.
    class _StubWs:
        closed = False

        def close_connection(self) -> None:
            self.closed = True

    b_cfg = BrokerConfig(
        api_key="K",
        client_code="C1",
        pin="1234",
        totp_secret="SECRET",
        ws_stale_timeout_sec=5.0,
    )
    sb = SmartAPIBroker(
        b_cfg, RiskConfig(require_static_ip_for_live=False), TokenBucketRateLimiter(8)
    )
    stub_ws = _StubWs()
    sb._ws_client = stub_ws  # type: ignore[assignment]
    q_ticks: queue.SimpleQueue[Tick] = queue.SimpleQueue()
    sb._handle_ws_message(
        {"exchange_type": 4, "token": "C3", "last_traded_price": 4900},
        q_ticks,
        lambda: ist,
        None,
    )
    assert sb.ws_last_option_tick_ns > 0
    old_opt_ns = sb.ws_last_option_tick_ns - 10_000_000_000
    sb._ws_last_option_tick_ns = old_opt_ns
    sb._ws_last_spot_tick_ns = time.monotonic_ns()
    sb._ws_last_tick_ns = sb._ws_last_spot_tick_ns
    assert sb.check_ws_watchdog(ist, time.monotonic_ns(), require_option_ticks=False) is False
    assert sb.check_ws_watchdog(ist, time.monotonic_ns(), require_option_ticks=True) is True
    assert stub_ws.closed is True

    # 4. HIGH: Truncated late-start OR5 is NOT scored or persisted!
    mg_runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(entry_start_ist="09:20:00", entry_end_ist="10:00:00"),
            costs,
            RiskConfig(),
            move_gate=MoveGateConfig(history_csv=str(tmp_path / "h.csv")),
        ),
        master,
        PaperBroker(costs),
        JsonStateStore(tmp_path / "late_or5.json"),
    )
    mg_runner._gate_history = [
        Bar5m(
            datetime(2026, 12, 24, 9, 15, tzinfo=UTC),
            100.0,
            101.0,
            99.0,
            100.0,
        )
    ]
    mg_runner._prepared_gate = PreparedMoveGate(
        date(2026, 12, 28),
        70,
        0.50,
        (),
        300,
        (0.0,) * 13,
        (1.0,) * 13,
        0.0,
        (0.0,) * 13,
        0.0,
        (0.0,) * 13,
        (),
    )
    mg_runner.process_tick(Tick("99919000", 8_000_000, 0, 0, 1_000, parse_ist_time_sec("09:16:00")))
    mg_runner.process_tick(Tick("99919000", 8_005_000, 0, 0, 2_000, parse_ist_time_sec("09:19:50")))
    mg_runner.process_tick(Tick("99919000", 8_006_000, 0, 0, 3_000, parse_ist_time_sec("09:20:01")))
    assert mg_runner.gate_decision is not None
    assert mg_runner.gate_decision.reason == "DEGRADED_OR5_DATA"
    assert not (tmp_path / "late_or5_gate.json").exists()

    # 5. HIGH: Post-restart Leg 1 fill in _sync_roll_pair_with_state reacts on resting sibling!
    sync_cfg = TargetPremiumRollConfig(
        target_premium_paise=4_900,
        target_min_paise=4_400,
        entry_limit_cap_paise=5_200,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        max_combined_per_share_paise=6_000,
        modify_cooldown_ns=0,
    )
    sync_s_cfg = replace(pc_s_cfg, premium_roll=sync_cfg)
    sync_runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), sync_s_cfg, costs, RiskConfig()),
        master,
        PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0)),
        JsonStateStore(tmp_path / "sync_react.json"),
    )
    _, s_pair = _resting_pair(master, sync_cfg, ce_limit=4_500, pe_limit=4_500)
    sync_runner._roll_state = s_pair
    sync_runner._state = StrangleState(
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=4_500,
            entry_filled_qty=20,
            entry_order_id="CE_1",
        ),
        pe_leg=LegPosition(
            contract=pe,
            qty=20,
            status=LegStatus.ENTRY_PENDING,
            entry_order_id="PE_1",
        ),
    )
    sync_runner._sync_roll_pair_with_state((), allow_repairs=True)
    assert sync_runner._roll_state is not None
    assert sync_runner._roll_state.rem_budget_paise == 1_500
    assert sync_runner._roll_state.pe_watch.cancel_intent is RollCancelIntent.REPRICE_MATCH

    # 6. HIGH: dynamic_buy_stop retired OIDs polled, late fill halts, freeze guard, entry_ts_ns.
    dp_cfg = DynamicPairConfig(
        entry=DynamicEntryConfig(
            rebound_bps=500, buy_limit_buffer_bps=200, min_entry_price_paise=500
        ),
        cancel_confirm_timeout_sec=7,
    )
    dp_s_cfg = StrategyConfig(
        entry_mode="dynamic_buy_stop",
        dynamic_pair=dp_cfg,
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        max_order_qty=20,
    )
    dp_runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), dp_s_cfg, costs, RiskConfig()),
        master,
        PaperBroker(costs),
        JsonStateStore(tmp_path / "dp_audit.json"),
    )
    dp_runner._start_dynamic_pair_entry(ce, pe, 2, ce_q, pe_q, spot_q)
    assert dp_runner._pair_state is None
    assert any("DYNAMIC_ENTRY_QTY_EXCEEDS_FREEZE" in a for a in dp_runner.health.alerts)
    dp_runner._pair_state = DynamicPairState(
        status=PairStatus.WATCHING,
        ce_watch=LegEntryWatch(
            contract=ce,
            qty=20,
            status=WatchStatus.ORDER_RESTING,
            order_id="DCE_2",
            retired_order_ids=("DCE_1",),
        ),
        pe_watch=LegEntryWatch(
            contract=pe,
            qty=20,
            status=WatchStatus.ORDER_RESTING,
            order_id="DPE_1",
        ),
    )
    tracked = dp_runner._collect_tracked_order_ids()
    assert "DCE_2" in tracked and "DCE_1" in tracked and "DPE_1" in tracked
    dp_runner._handle_pair_update(
        OrderUpdate("DCE_1", "C3", OrderStatus.COMPLETE, 20, 4_165, t1 + 100)
    )
    assert dp_runner._state.phase is StranglePhase.HALTED
    assert dp_runner._state.halt_reason == "STALE_RETIRED_ORDER_FILL"

    # 7. HIGH: non-mapping cancelOrder reply raises classified BrokerAmbiguousOrderError.
    class _CorruptCancelClient:
        def cancelOrder(self, order_id: str, variety: str) -> object:
            del order_id, variety
            return "corrupt-html-502"

    sb_cancel = SmartAPIBroker(
        b_cfg,
        RiskConfig(require_static_ip_for_live=False),
        TokenBucketRateLimiter(8),
        SmartAPIDeps(_CorruptCancelClient(), lambda _s: "123456", lambda: "203.0.113.1"),
    )
    with pytest.raises(BrokerAmbiguousOrderError):
        sb_cancel._cancel_and_verify(cancel_int)

    # 8. HIGH: _handle_startup_kill_switch halts IDLE state even with no open intents.
    kill_path = tmp_path / "KILL_SWITCH"
    kill_path.write_text("STOP", encoding="utf-8")
    ks_runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            pc_s_cfg,
            costs,
            RiskConfig(kill_switch_file=str(kill_path)),
        ),
        master,
        PaperBroker(costs),
        JsonStateStore(tmp_path / "ks_idle.json"),
    )
    assert cli._handle_startup_kill_switch(ks_runner, threading.Event()) is True
    assert ks_runner.state.phase is StranglePhase.HALTED
    assert ks_runner.state.halt_reason == ExitReason.KILL_SWITCH

    # 9. Quick-win validations: sl_pct >= 1.0, auto_exit_ist <= squareoff, max_order_qty < lot_size.
    with pytest.raises(ValueError, match="sl_pct"):
        StrategyConfig(sl_pct=1.0)
    with pytest.raises(ValueError, match="max_order_qty"):
        cli._run_plan_allocation(
            cli.build_parser().parse_args(
                [
                    "plan-allocation",
                    "--capital-inr",
                    "10000",
                    "--ce-price",
                    "49",
                    "--pe-price",
                    "49",
                    "--max-order-qty",
                    "10",
                ]
            )
        )
    bad_auto = cli.build_parser().parse_args(["paper-live", "--auto-exit-ist", "15:00:00"])
    with pytest.raises(ValueError, match="auto-exit-ist"):
        cli._build_session_configs(bad_auto, is_live=False, static_v4=None, static_v6=None)
