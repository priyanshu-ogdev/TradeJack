from __future__ import annotations

import json
from dataclasses import replace
from datetime import date

import pytest

from algotrader.config import parse_ist_time_sec
from algotrader.models import (
    IntentType,
    OptionType,
    OrderStatus,
    OrderUpdate,
    Tick,
)
from algotrader.premium_roll import (
    TargetPremiumRollConfig,
    compute_passive_buy_limit_paise,
    compute_roll_trigger_paise,
    is_confirmed_spike_tick,
    select_closest_match_contract,
    select_next_roll_contract,
)
from algotrader.premium_roll_pair import (
    PremiumRollPairCoordinator,
    RollCancelIntent,
    RollMarketCtx,
    RollPairStatus,
    RollTargetPhase,
    RollWatchStatus,
    roll_pair_from_dict,
    roll_pair_to_dict,
)
from algotrader.scrip_master import SensexScripMaster


def _make_chain_master() -> SensexScripMaster:
    rows: list[dict[str, object]] = []
    for tok_i, strike in enumerate((83_900, 84_000, 84_100, 84_200, 84_300, 84_400), start=1):
        rows.append(
            {
                "token": f"C{tok_i}",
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
    for tok_i, strike in enumerate((80_600, 80_700, 80_800, 80_900, 81_000, 81_100), start=1):
        rows.append(
            {
                "token": f"P{tok_i}",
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
    now_ist_sec: int,
    now_ns: int,
    entry_end_sec: int = 41_400,
    require_bid_ask_quotes: bool = False,
) -> RollMarketCtx:
    return RollMarketCtx(
        master=master,
        expiry=date(2026, 12, 31),
        spot_paise=8_250_000,
        quotes_by_token=quotes,
        now_ist_sec=now_ist_sec,
        now_ns=now_ns,
        max_age_ns=10_000_000_000,
        min_option_premium_paise=500,
        max_spread_bps=1_000,
        entry_end_sec=entry_end_sec,
        require_bid_ask_quotes=require_bid_ask_quotes,
    )


def _make_resting_pair(
    master: SensexScripMaster,
    cfg: TargetPremiumRollConfig,
    *,
    qty: int = 20,
    ce_limit: int = 5_000,
    pe_limit: int = 5_000,
    now_ist_sec: int = 40_200,
    now_ns: int = 1_000_000_000,
):
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_410_000, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(8_080_000, OptionType.PE)]
    coord = PremiumRollPairCoordinator(cfg)
    pair = coord.start_pair(
        "2026-12-28",
        ce,
        pe,
        qty,
        qty,
        4_200,
        4_100,
        ce_limit,
        pe_limit,
        now_ist_sec=now_ist_sec,
        now_ns=now_ns,
    )
    pair = coord.attach_order_id(
        pair, OptionType.CE, "CE_1", now_ist_sec=now_ist_sec, now_ns=now_ns
    )
    pair = coord.attach_order_id(
        pair, OptionType.PE, "PE_1", now_ist_sec=now_ist_sec, now_ns=now_ns
    )
    return coord, pair


def test_passive_limit_and_trigger_modes() -> None:
    capped = TargetPremiumRollConfig(limit_mode="capped")
    assert compute_passive_buy_limit_paise(4_190, 5, capped) == 5_000
    assert compute_passive_buy_limit_paise(4_950, 5, capped) == 5_000

    step = TargetPremiumRollConfig(limit_mode="step_down", passive_step_paise=500)
    assert compute_passive_buy_limit_paise(4_100, 5, step) == 4_000
    assert compute_passive_buy_limit_paise(4_300, 5, step) == 4_000
    assert compute_passive_buy_limit_paise(3_800, 5, step) == 3_500
    assert compute_passive_buy_limit_paise(4_000, 5, step) == 4_000
    assert compute_passive_buy_limit_paise(400, 5, step, min_option_premium_paise=500) is None

    disc = TargetPremiumRollConfig(limit_mode="pct_discount", passive_discount_bps=1_000)
    assert compute_passive_buy_limit_paise(4_100, 5, disc) == 3_690
    assert compute_passive_buy_limit_paise(4_000, 5, disc) == 3_600
    assert compute_passive_buy_limit_paise(500, 5, disc, min_option_premium_paise=500) is None

    # Trigger modes anchor to max(entry_limit_cap_paise, initial_ref_paise)
    assert (
        compute_roll_trigger_paise(4_000, TargetPremiumRollConfig(roll_trigger_mode="abs")) == 6_000
    )
    pct_cfg = TargetPremiumRollConfig(roll_trigger_mode="pct", roll_spike_pct_bps=2_000)
    assert compute_roll_trigger_paise(4_000, pct_cfg) == 6_000
    assert compute_roll_trigger_paise(5_200, pct_cfg) == 6_240
    either_cfg = TargetPremiumRollConfig(
        roll_trigger_mode="either",
        roll_max_buy_limit_paise=5_700,
        roll_trigger_paise=5_800,
        roll_spike_pct_bps=2_000,
    )
    assert compute_roll_trigger_paise(4_000, either_cfg) == 5_800

    with pytest.raises(ValueError, match="chase_after_sec"):
        TargetPremiumRollConfig(chase_after_sec=120, pair_fill_timeout_sec=120)


def test_spike_filter_and_roll_selector_strict_quote_guards() -> None:
    master = _make_chain_master()
    exp = date(2026, 12, 31)
    cfg = TargetPremiumRollConfig()
    cur_ce = master._contracts_by_expiry[exp][(8_410_000, OptionType.CE)]

    # REST fallback and wide spoofed ask must NOT confirm a spike
    assert not is_confirmed_spike_tick(
        Tick("C3", 6_500, 6_400, 6_600, 10, 40_000, is_rest_fallback=True), 6_000
    )
    assert not is_confirmed_spike_tick(
        Tick("C3", 5_500, 4_000, 6_500, 10, 40_000), 6_000, max_spread_bps=500
    )
    assert is_confirmed_spike_tick(
        Tick("C3", 5_900, 5_980, 6_020, 10, 40_000), 6_000, max_spread_bps=500
    )
    assert is_confirmed_spike_tick(Tick("C3", 6_000, 0, 0, 10, 40_000), 6_000)

    # HIGH-3: require_bid_ask_quotes, is_rest_fallback, and ltp < min_option_premium_paise rejected
    quotes = {
        "C4": Tick("C4", 4_200, 4_180, 4_220, 100, 40_000, is_rest_fallback=True),
        "C5": Tick("C5", 4_100, 0, 0, 100, 40_000),
        "C6": Tick("C6", 300, 520, 540, 100, 40_000),
    }
    picked = select_next_roll_contract(
        master,
        exp,
        cur_ce,
        8_250_000,
        quotes,
        now_ns=200,
        max_age_ns=10_000,
        min_option_premium_paise=500,
        max_spread_bps=1_000,
        cfg=cfg,
        require_bid_ask_quotes=True,
    )
    assert picked is None

    # Closest-match selector prefers contract nearest Leg 1 fill within distance skew
    match_quotes = {
        "P1": Tick("P1", 3_500, 3_480, 3_520, 100, 40_000),
        "P2": Tick("P2", 4_050, 4_020, 4_080, 100, 40_000),
        "P3": Tick("P3", 4_700, 4_680, 4_720, 100, 40_000),
    }
    matched = select_closest_match_contract(
        master,
        exp,
        OptionType.PE,
        4_000,
        8_410_000,
        8_250_000,
        match_quotes,
        now_ns=200,
        max_age_ns=10_000,
        min_option_premium_paise=500,
        max_spread_bps=1_000,
        cfg=cfg,
        require_bid_ask_quotes=True,
    )
    assert matched is not None and matched[0].strike_paise == 8_070_000


def test_zero_double_fill_and_retired_and_wrong_token_firewalls() -> None:
    master = _make_chain_master()
    cfg = TargetPremiumRollConfig(modify_cooldown_ns=500_000_000)
    ist = parse_ist_time_sec("11:10:00")
    t1 = 1_000_000_000
    coord, pair = _make_resting_pair(master, cfg, now_ist_sec=ist, now_ns=t1)
    quotes = {
        "C4": Tick("C4", 4_200, 4_180, 4_220, t1 + 600_000_000, ist),
        "C3": Tick("C3", 6_000, 5_980, 6_020, t1 + 600_000_000, ist),
    }
    ctx = _ctx(master, quotes, now_ist_sec=ist, now_ns=t1 + 600_000_000)

    # Spike emits CANCEL_ORDER ONLY (never PLACE_ENTRY while old order active!)
    pair, ints = coord.on_option_tick(pair, quotes["C3"], ctx)
    assert len(ints) == 1 and ints[0].intent_type is IntentType.CANCEL_ORDER
    assert pair.ce_watch.status is RollWatchStatus.CANCEL_PENDING
    assert pair.ce_watch.active_order_id == "CE_1"

    # Wrong-token update dropped cleanly
    wrong_tok, w_ints, w_newly, w_halt = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", "WRONG", OrderStatus.CANCELLED, 0, 0, t1 + 700_000_000),
        ist,
        t1 + 700_000_000,
    )
    assert wrong_tok == pair and w_ints == () and w_newly == () and w_halt == ""

    # Confirmed CANCELLED(0) transitions CE_1 -> retired, status -> ROLLING
    pair, r_ints, r_newly, r_halt = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", "C3", OrderStatus.CANCELLED, 0, 0, t1 + 700_000_000),
        ist,
        t1 + 700_000_000,
    )
    assert r_ints == () and r_newly == () and r_halt == ""
    assert pair.ce_watch.status is RollWatchStatus.ROLLING
    assert pair.ce_watch.roll_attempts == 1
    assert "CE_1" in pair.ce_watch.retired_order_ids
    assert OptionType.CE in coord.rolling_sides(pair)

    # Late zero-fill duplicate on retired OID ignored; late fill HALTS!
    same_p, _, _, halt0 = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", "C3", OrderStatus.CANCELLED, 0, 0, t1 + 800_000_000),
        ist,
        t1 + 800_000_000,
    )
    assert same_p == pair and halt0 == ""
    _, _, _, halt1 = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", "C3", OrderStatus.COMPLETE, 20, 4_900, t1 + 800_000_000),
        ist,
        t1 + 800_000_000,
    )
    assert halt1 == "STALE_RETIRED_ORDER_FILL"

    # Cooldown honored, then plan_rolling_places emits PLACE_ENTRY for 84200CE
    ctx_early = _ctx(master, quotes, now_ist_sec=ist + 1, now_ns=t1 + 900_000_000)
    _, early_ints = coord.plan_rolling_places(pair, ctx_early)
    assert early_ints == ()
    ctx_ok = _ctx(master, quotes, now_ist_sec=ist + 1, now_ns=t1 + 1_300_000_000)
    pair, place_ints = coord.plan_rolling_places(pair, ctx_ok)
    assert len(place_ints) == 1
    assert place_ints[0].intent_type is IntentType.PLACE_ENTRY
    assert place_ints[0].contract.strike_paise == 8_420_000
    assert pair.ce_watch.contract.strike_paise == 8_420_000


def test_partial_fill_spike_stop_and_cancel_race_fill() -> None:
    master = _make_chain_master()
    cfg = TargetPremiumRollConfig()
    ist = parse_ist_time_sec("11:10:00")
    t1 = 1_000_000_000
    coord, pair = _make_resting_pair(master, cfg, qty=40, now_ist_sec=ist, now_ns=t1)

    pair, _, newly, halt = coord.on_order_update(
        pair, OrderUpdate("CE_1", "C3", OrderStatus.OPEN, 20, 4_800, t1 + 100), ist, t1 + 100
    )
    assert halt == "" and newly == ()
    assert pair.ce_watch.status is RollWatchStatus.PARTIAL_FILL
    assert pair.status is RollPairStatus.ONE_FILLED_WAITING

    # Spike cancels remainder with PARTIAL_STOP_REMAINDER (never rolls!)
    ctx = _ctx(
        master,
        {"C3": Tick("C3", 6_100, 6_080, 6_120, t1 + 200, ist)},
        now_ist_sec=ist,
        now_ns=t1 + 200,
    )
    pair, ints = coord.on_option_tick(pair, Tick("C3", 6_100, 6_080, 6_120, t1 + 200, ist), ctx)
    assert len(ints) == 1 and ints[0].intent_type is IntentType.CANCEL_ORDER
    assert pair.ce_watch.cancel_intent is RollCancelIntent.PARTIAL_STOP_REMAINDER

    # CANCELLED(filled=20) promotes FILLED(20) and hands off
    pair, _, newly2, halt2 = coord.on_order_update(
        pair, OrderUpdate("CE_1", "C3", OrderStatus.CANCELLED, 20, 4_800, t1 + 300), ist, t1 + 300
    )
    assert halt2 == "" and newly2 == (OptionType.CE,)
    assert pair.ce_watch.status is RollWatchStatus.FILLED
    assert pair.ce_watch.filled_qty == 20


def test_one_filled_rematch_chase_and_timeout_and_exhausted() -> None:
    master = _make_chain_master()
    cfg = TargetPremiumRollConfig(
        limit_mode="step_down",
        passive_step_paise=500,
        max_match_skew_paise=400,
        match_direction="symmetric_legacy",
        chase_after_sec=30,
        pair_fill_timeout_sec=120,
        max_rolls_per_leg=2,
        modify_cooldown_ns=0,
    )
    ist = parse_ist_time_sec("11:10:00")
    t1 = 1_000_000_000
    coord, pair = _make_resting_pair(
        master, cfg, ce_limit=4_000, pe_limit=3_500, now_ist_sec=ist, now_ns=t1
    )

    # CE fills at Rs 40.50 -> PE limit 35.00 differs from want 40.00 by 500 > 400 -> REPRICE_MATCH.
    pair, ints, newly, _ = coord.on_order_update(
        pair, OrderUpdate("CE_1", "C3", OrderStatus.COMPLETE, 20, 4_050, t1 + 100), ist, t1 + 100
    )
    assert newly == (OptionType.CE,)
    assert pair.status is RollPairStatus.ONE_FILLED_WAITING
    assert len(ints) == 1 and ints[0].intent_type is IntentType.CANCEL_ORDER
    assert pair.pe_watch.cancel_intent is RollCancelIntent.REPRICE_MATCH

    # Confirm cancel -> ROLLING -> chase timer fires after 30s once resting again
    pair, _, _, _ = coord.on_order_update(
        pair, OrderUpdate("PE_1", "P3", OrderStatus.CANCELLED, 0, 0, t1 + 200), ist, t1 + 200
    )
    quotes = {"P3": Tick("P3", 4_100, 4_080, 4_120, t1 + 300, ist)}
    ctx = _ctx(master, quotes, now_ist_sec=ist, now_ns=t1 + 300)
    pair, p_ints = coord.plan_rolling_places(pair, ctx)
    assert len(p_ints) == 1 and p_ints[0].reason == "PREMIUM_ROLL_MATCH"
    pair = coord.attach_order_id(pair, OptionType.PE, "PE_2", now_ist_sec=ist, now_ns=t1 + 300)

    # After 30s, chase cancels PE_2 to escalate to CHASE_MARKETABLE
    pair, c_ints = coord.check_timeouts(pair, ist + 31, t1 + 31_000_000_000, ist + 1_800)
    assert len(c_ints) == 1 and pair.pe_watch.cancel_intent is RollCancelIntent.CHASE_MARKETABLE
    pair, _, _, _ = coord.on_order_update(
        pair,
        OrderUpdate("PE_2", "P3", OrderStatus.CANCELLED, 0, 0, t1 + 32_000_000_000),
        ist + 32,
        t1 + 32_000_000_000,
    )
    assert pair.pe_watch.target_phase is RollTargetPhase.CHASE_MARKETABLE
    pair = coord.attach_order_id(
        pair, OptionType.PE, "PE_3", now_ist_sec=ist + 32, now_ns=t1 + 32_000_000_000
    )

    # After 120s from first fill -> UNWINDING_ORPHAN cancelling PE_3
    pair, t_ints = coord.check_timeouts(pair, ist + 121, t1 + 121_000_000_000, ist + 1_800)
    assert pair.status is RollPairStatus.UNWINDING_ORPHAN
    assert len(t_ints) == 1 and t_ints[0].order_id == "PE_3"


def test_max_rolls_exhausted_and_entry_end_sweep() -> None:
    master = _make_chain_master()
    cfg = TargetPremiumRollConfig(max_rolls_per_leg=0, modify_cooldown_ns=0)
    ist = parse_ist_time_sec("11:10:00")
    t1 = 1_000_000_000
    coord, pair = _make_resting_pair(master, cfg, now_ist_sec=ist, now_ns=t1)
    ctx = _ctx(
        master,
        {"C3": Tick("C3", 6_000, 5_980, 6_020, t1 + 100, ist)},
        now_ist_sec=ist,
        now_ns=t1 + 100,
    )
    pair, ints = coord.on_option_tick(pair, Tick("C3", 6_000, 5_980, 6_020, t1 + 100, ist), ctx)
    assert len(ints) == 2
    assert pair.abort_reason == "MAX_ROLLS_EXHAUSTED"

    # entry_end_sec sweeps both resting orders with EXPIRED flag
    coord2, pair2 = _make_resting_pair(
        master, TargetPremiumRollConfig(), now_ist_sec=ist, now_ns=t1
    )
    pair2, exp_ints = coord2.check_timeouts(pair2, ist + 600, t1 + 600_000_000_000, ist + 600)
    assert len(exp_ints) == 2
    assert pair2.ce_watch.cancel_is_expiry and pair2.pe_watch.cancel_is_expiry


def test_roll_pair_json_roundtrip_and_strict_validation() -> None:
    master = _make_chain_master()
    cfg = TargetPremiumRollConfig()
    coord, pair = _make_resting_pair(master, cfg)
    pair = replace(
        pair,
        ce_watch=replace(pair.ce_watch, retired_order_ids=("CE_0",), roll_attempts=1),
    )
    raw = json.loads(json.dumps(roll_pair_to_dict(pair), allow_nan=False))
    loaded = roll_pair_from_dict(raw)
    assert loaded == pair

    reset = coord.reset_monotonic_timers(loaded)
    assert reset.first_fill_ts_ns == -1
    assert reset.ce_watch.phase_entered_ts_ns == -1
    assert reset.ce_watch.cancel_sent_ns == -1
    assert reset.ce_watch.last_action_ts_ns == -1

    bad_ver = dict(raw, schema_version=2)
    with pytest.raises(ValueError, match="schema_version"):
        roll_pair_from_dict(bad_ver)

    bad_bool = json.loads(json.dumps(raw))
    bad_bool["ce_watch"]["qty"] = True
    with pytest.raises(ValueError, match="qty"):
        roll_pair_from_dict(bad_bool)

    bad_oid = json.loads(json.dumps(raw))
    bad_oid["ce_watch"]["retired_order_ids"] = ["CE_1"]
    with pytest.raises(ValueError, match="retired_order_ids"):
        roll_pair_from_dict(bad_oid)

    bad_dup = json.loads(json.dumps(raw))
    bad_dup["pe_watch"]["active_order_id"] = "CE_1"
    with pytest.raises(ValueError, match="share active_order_id"):
        roll_pair_from_dict(bad_dup)

    bad_filled = json.loads(json.dumps(raw))
    bad_filled["ce_watch"]["status"] = "FILLED"
    with pytest.raises(ValueError, match="FILLED watch"):
        roll_pair_from_dict(bad_filled)

    bad_null_tag = json.loads(json.dumps(raw))
    bad_null_tag["ce_watch"]["pending_place_tag"] = None
    with pytest.raises(ValueError, match="pending_place_tag"):
        roll_pair_from_dict(bad_null_tag)

    bad_bool_str = json.loads(json.dumps(raw))
    bad_bool_str["ce_watch"]["ambiguous_place"] = "false"
    with pytest.raises(ValueError, match="ambiguous_place"):
        roll_pair_from_dict(bad_bool_str)

    # MED-1: CHASE_MARKETABLE rejects stale/REST/wide quotes
    chase_pair = replace(
        pair,
        ce_watch=replace(
            pair.ce_watch,
            status=RollWatchStatus.ROLLING,
            active_order_id=None,
            cancel_intent=RollCancelIntent.CHASE_MARKETABLE,
            target_phase=RollTargetPhase.CHASE_MARKETABLE,
        ),
    )
    stale_ctx = _ctx(
        master,
        {"C3": Tick("C3", 4_500, 4_480, 4_520, 1, 40_200)},
        now_ist_sec=40_200,
        now_ns=20_000_000_000,
        require_bid_ask_quotes=True,
    )
    _, chase_ints = coord.plan_rolling_places(chase_pair, stale_ctx)
    assert chase_ints == ()


def test_pct_discount_15pct_does_not_double_discount_matched_sibling() -> None:
    """When Leg 1 fills at Rs 41.65 (-15% of 49), sibling at 41.65 must not reprice to 35.40."""
    master = _make_chain_master()
    cfg = TargetPremiumRollConfig(
        target_premium_paise=4_900,
        target_min_paise=4_400,
        entry_limit_cap_paise=5_200,
        roll_trigger_paise=6_000,
        roll_max_buy_limit_paise=5_800,
        limit_mode="pct_discount",
        passive_discount_bps=1_500,
        max_match_skew_paise=500,
        pair_fill_timeout_sec=1_200,
        chase_after_sec=900,
        modify_cooldown_ns=0,
    )
    assert compute_passive_buy_limit_paise(4_900, 5, cfg) == 4_165
    ist = parse_ist_time_sec("09:20:00")
    t1 = 1_000_000_000
    coord, pair = _make_resting_pair(
        master, cfg, ce_limit=4_165, pe_limit=4_165, now_ist_sec=ist, now_ns=t1
    )
    nxt, ints, newly, halt = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", "C3", OrderStatus.COMPLETE, 20, 4_165, t1 + 100),
        ist + 10,
        t1 + 100,
    )
    assert halt == "" and newly == (OptionType.CE,)
    # Previously computed 4165*0.85=3540 (diff 625 > 500) and falsely cancelled PE_1!
    assert ints == ()
    assert nxt.pe_watch.status is RollWatchStatus.ORDER_RESTING
    assert nxt.pe_watch.passive_limit_paise == 4_165

    # If PE rested higher (Rs 49.00) and reprices, target matches Rs 41.65 (not 35.40).
    _, pair_hi = _make_resting_pair(
        master, cfg, ce_limit=4_165, pe_limit=4_900, now_ist_sec=ist, now_ns=t1
    )
    nxt_hi, hi_ints, _, _ = coord.on_order_update(
        pair_hi,
        OrderUpdate("CE_1", "C3", OrderStatus.COMPLETE, 20, 4_165, t1 + 100),
        ist + 10,
        t1 + 100,
    )
    assert len(hi_ints) == 1 and nxt_hi.pe_watch.cancel_intent is RollCancelIntent.REPRICE_MATCH
    rolled_hi, _, _, _ = coord.on_order_update(
        nxt_hi,
        OrderUpdate("PE_1", "P3", OrderStatus.CANCELLED, 0, 0, t1 + 200),
        ist + 11,
        t1 + 200,
    )
    quotes = {"P3": Tick("P3", 4_400, 4_380, 4_420, t1 + 300, ist + 11)}
    _, place_ints = coord.plan_rolling_places(
        rolled_hi, _ctx(master, quotes, now_ist_sec=ist + 11, now_ns=t1 + 300)
    )
    assert len(place_ints) == 1 and place_ints[0].price_paise == 4_165
