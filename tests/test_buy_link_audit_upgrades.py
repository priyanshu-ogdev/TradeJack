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
