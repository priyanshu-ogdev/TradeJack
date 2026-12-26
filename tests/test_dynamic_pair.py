from __future__ import annotations

import json

import pytest
from conftest import make_test_contracts

from algotrader.config import parse_ist_time_sec
from algotrader.dynamic_entry import (
    DynamicBuyWatchEngine,
    DynamicEntryConfig,
    WatchStatus,
    watch_from_dict,
    watch_to_dict,
)
from algotrader.dynamic_pair import (
    DynamicPairConfig,
    DynamicPairCoordinator,
    PairStatus,
    pair_from_dict,
    pair_to_dict,
)
from algotrader.models import (
    IntentType,
    OptionType,
    OrderStatus,
    OrderUpdate,
    Tick,
)


def _pair_config(
    *,
    entry_end: str = "09:30:00",
    pair_fill_timeout_sec: int = 120,
    max_bid_ask_spread_bps: int = 500,
    min_entry_price_paise: int = 1_000,
    max_entry_price_paise: int = 8_000,
    step_ticks: int = 4,
    modify_cooldown_ns: int = 500_000_000,
) -> DynamicPairConfig:
    return DynamicPairConfig(
        entry=DynamicEntryConfig(
            rebound_bps=500,
            min_rebound_ticks=2,
            buy_limit_buffer_bps=200,
            buy_limit_min_ticks=2,
            max_entry_price_paise=max_entry_price_paise,
            min_entry_price_paise=min_entry_price_paise,
            step_ticks=step_ticks,
            modify_cooldown_ns=modify_cooldown_ns,
            entry_end_sec=parse_ist_time_sec(entry_end),
        ),
        pair_fill_timeout_sec=pair_fill_timeout_sec,
        cancel_confirm_timeout_sec=5,
        max_bid_ask_spread_bps=max_bid_ask_spread_bps,
    )


def test_both_legs_dip_ratchet_and_fill_with_single_handoff_signal() -> None:
    ce, pe = make_test_contracts()
    coord = DynamicPairCoordinator(_pair_config())
    t0 = parse_ist_time_sec("09:21:00")
    pair = coord.start_pair(ce, pe, 40, 40, ce_ltp_paise=6_500, pe_ltp_paise=6_400)

    # Initial ticks place both BUY STOPLOSS_LIMIT orders
    pair, ce_place = coord.on_option_tick(
        pair, Tick(ce.token, 6_500, 6_490, 6_510, 1_000_000_000, t0)
    )
    pair, pe_place = coord.on_option_tick(
        pair, Tick(pe.token, 6_400, 6_390, 6_410, 1_000_000_000, t0)
    )
    assert len(ce_place) == 1 and ce_place[0].intent_type is IntentType.PLACE_ENTRY
    assert len(pe_place) == 1 and pe_place[0].intent_type is IntentType.PLACE_ENTRY
    pair = coord.attach_order_id(pair, OptionType.CE, "CE_1")
    pair = coord.attach_order_id(pair, OptionType.PE, "PE_1")

    # Both dip after cooldown -> ratchet triggers downward
    pair, ce_mod = coord.on_option_tick(
        pair, Tick(ce.token, 5_500, 5_490, 5_510, 2_000_000_000, t0 + 1)
    )
    pair, pe_mod = coord.on_option_tick(
        pair, Tick(pe.token, 5_400, 5_390, 5_410, 2_000_000_000, t0 + 1)
    )
    assert len(ce_mod) == 1 and ce_mod[0].intent_type is IntentType.MODIFY_ENTRY
    assert len(pe_mod) == 1 and pe_mod[0].intent_type is IntentType.MODIFY_ENTRY

    # CE fills -> ONE_FILLED_WAITING, newly_filled=(CE,)
    pair, intents, newly = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", ce.token, OrderStatus.COMPLETE, 40, 5_780, 3_000_000_000),
        t0 + 2,
        3_000_000_000,
    )
    assert pair.status is PairStatus.ONE_FILLED_WAITING
    assert intents == ()
    assert newly == (OptionType.CE,)
    assert pair.first_fill_ist_sec == t0 + 2
    pair = coord.mark_handed_off(pair, OptionType.CE)

    # Duplicate CE COMPLETE does NOT emit CE again
    pair, intents, newly = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", ce.token, OrderStatus.COMPLETE, 40, 5_780, 3_100_000_000),
        t0 + 2,
        3_100_000_000,
    )
    assert intents == () and newly == ()

    # PE fills -> BOTH_FILLED, newly_filled=(PE,)
    pair, intents, newly = coord.on_order_update(
        pair,
        OrderUpdate("PE_1", pe.token, OrderStatus.COMPLETE, 40, 5_680, 4_000_000_000),
        t0 + 3,
        4_000_000_000,
    )
    assert pair.status is PairStatus.BOTH_FILLED
    assert intents == ()
    assert newly == (OptionType.PE,)
    assert pair.abort_reason == ""
    pair = coord.mark_handed_off(pair, OptionType.PE)
    assert pair.ce_handed_off is True and pair.pe_handed_off is True


def test_ce_fills_pe_hits_floor_cancels_then_unwinding_orphan() -> None:
    ce, pe = make_test_contracts()
    coord = DynamicPairCoordinator(_pair_config(min_entry_price_paise=1_000))
    t0 = parse_ist_time_sec("09:21:00")
    pair = coord.start_pair(ce, pe, 20, 20)
    pair, _ = coord.on_option_tick(pair, Tick(ce.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    pair, _ = coord.on_option_tick(pair, Tick(pe.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    pair = coord.attach_order_id(pair, OptionType.CE, "CE_1")
    pair = coord.attach_order_id(pair, OptionType.PE, "PE_1")

    pair, _, newly = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", ce.token, OrderStatus.COMPLETE, 20, 6_300, 2_000_000_000),
        t0 + 1,
        2_000_000_000,
    )
    assert newly == (OptionType.CE,) and pair.status is PairStatus.ONE_FILLED_WAITING
    pair = coord.mark_handed_off(pair, OptionType.CE)

    # PE breaches floor -> CANCEL_PENDING, emits CANCEL_ORDER, not abandoned yet
    pair, flr_intents = coord.on_option_tick(
        pair, Tick(pe.token, 800, 790, 810, 3_000_000_000, t0 + 2)
    )
    assert pair.pe_watch.status is WatchStatus.CANCEL_PENDING
    assert len(flr_intents) == 1 and flr_intents[0].intent_type is IntentType.CANCEL_ORDER
    assert pair.status is PairStatus.ONE_FILLED_WAITING

    # Broker confirms PE cancelled with 0 fills -> UNWINDING_ORPHAN
    pair, _, newly = coord.on_order_update(
        pair,
        OrderUpdate("PE_1", pe.token, OrderStatus.CANCELLED, 0, 0, 3_500_000_000),
        t0 + 3,
        3_500_000_000,
    )
    assert newly == ()
    assert pair.pe_watch.status is WatchStatus.CANCELLED
    assert pair.pe_watch.order_id is None
    assert pair.status is PairStatus.UNWINDING_ORPHAN
    assert pair.abort_reason == "BELOW_MIN_PREMIUM_FLOOR"


def test_orphan_sibling_cancelled_sets_exact_reason_and_cancels_active_sibling() -> None:
    ce, pe = make_test_contracts()
    coord = DynamicPairCoordinator(_pair_config())
    t0 = parse_ist_time_sec("09:21:00")
    pair = coord.start_pair(ce, pe, 20, 20)
    pair, _ = coord.on_option_tick(pair, Tick(ce.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    pair, _ = coord.on_option_tick(pair, Tick(pe.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    pair = coord.attach_order_id(pair, OptionType.CE, "CE_1")
    pair = coord.attach_order_id(pair, OptionType.PE, "PE_1")

    # CE fills, then broker unexpectedly cancels PE -> exact ORPHAN_SIBLING_CANCELLED
    pair, _, _ = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", ce.token, OrderStatus.COMPLETE, 20, 6_300, 2_000_000_000),
        t0 + 1,
        2_000_000_000,
    )
    pair, _, _ = coord.on_order_update(
        pair,
        OrderUpdate("PE_1", pe.token, OrderStatus.CANCELLED, 0, 0, 2_500_000_000),
        t0 + 2,
        2_500_000_000,
    )
    assert pair.status is PairStatus.UNWINDING_ORPHAN
    assert pair.abort_reason == "ORPHAN_SIBLING_CANCELLED"

    # Unfilled pair: CE broker-rejected -> cancels PE into CANCEL_PENDING -> PE confirms -> ABORTED
    p2 = coord.start_pair(ce, pe, 20, 20)
    p2, _ = coord.on_option_tick(p2, Tick(ce.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    p2, _ = coord.on_option_tick(p2, Tick(pe.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    p2 = coord.attach_order_id(p2, OptionType.CE, "CE_2")
    p2 = coord.attach_order_id(p2, OptionType.PE, "PE_2")
    p2, sib_ints, _ = coord.on_order_update(
        p2,
        OrderUpdate("CE_2", ce.token, OrderStatus.REJECTED, 0, 0, 2_000_000_000),
        t0 + 1,
        2_000_000_000,
    )
    assert len(sib_ints) == 1 and sib_ints[0].order_id == "PE_2"
    assert p2.pe_watch.status is WatchStatus.CANCEL_PENDING
    assert p2.status is PairStatus.WATCHING
    p2, _, _ = coord.on_order_update(
        p2,
        OrderUpdate("PE_2", pe.token, OrderStatus.CANCELLED, 0, 0, 2_100_000_000),
        t0 + 2,
        2_100_000_000,
    )
    assert p2.status is PairStatus.ABORTED


def test_silent_feed_pair_timeout_cancels_pe_and_late_fill_upgrades_to_both_filled() -> None:
    ce, pe = make_test_contracts()
    coord = DynamicPairCoordinator(_pair_config(pair_fill_timeout_sec=120))
    t0 = parse_ist_time_sec("09:21:00")
    pair = coord.start_pair(ce, pe, 20, 20)
    pair, _ = coord.on_option_tick(pair, Tick(ce.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    pair, _ = coord.on_option_tick(pair, Tick(pe.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    pair = coord.attach_order_id(pair, OptionType.CE, "CE_1")
    pair = coord.attach_order_id(pair, OptionType.PE, "PE_1")

    pair, _, _ = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", ce.token, OrderStatus.COMPLETE, 20, 6_300, 2_000_000_000),
        t0 + 1,
        2_000_000_000,
    )
    # Before timeout: no cancel
    pair, ints = coord.check_timeouts(pair, t0 + 120, 121_000_000_000)
    assert ints == () and pair.pe_watch.status is WatchStatus.ORDER_RESTING

    # At timeout: PE enters CANCEL_PENDING (cancel_is_expiry=True)
    pair, ints = coord.check_timeouts(pair, t0 + 121, 122_000_000_000)
    assert len(ints) == 1 and ints[0].reason == "PAIR_FILL_TIMEOUT"
    assert pair.pe_watch.status is WatchStatus.CANCEL_PENDING
    assert pair.pe_watch.cancel_is_expiry is True
    assert pair.status is PairStatus.ONE_FILLED_WAITING

    # Late PE COMPLETE before cancel completes -> upgrades cleanly to BOTH_FILLED!
    pair_both, _, newly = coord.on_order_update(
        pair,
        OrderUpdate("PE_1", pe.token, OrderStatus.COMPLETE, 20, 6_250, 122_500_000_000),
        t0 + 122,
        122_500_000_000,
    )
    assert pair_both.status is PairStatus.BOTH_FILLED
    assert newly == (OptionType.PE,)
    assert pair_both.abort_reason == ""

    # Confirming expiry on the non-late branch marks PE EXPIRED & pair UNWINDING_ORPHAN
    pair_exp, _, _ = coord.on_order_update(
        pair,
        OrderUpdate("PE_1", pe.token, OrderStatus.CANCELLED, 0, 0, 122_500_000_000),
        t0 + 122,
        122_500_000_000,
    )
    assert pair_exp.pe_watch.status is WatchStatus.EXPIRED
    assert pair_exp.status is PairStatus.UNWINDING_ORPHAN

    # Monotonic rollback after restart does not misfire timeout; IST clock still catches it
    short_coord = DynamicPairCoordinator(_pair_config(pair_fill_timeout_sec=10))
    restarted = short_coord.start_pair(ce, pe, 20, 20)
    restarted, _ = short_coord.on_option_tick(
        restarted, Tick(ce.token, 6_000, 5_990, 6_010, 5_000_000_000, t0)
    )
    restarted = short_coord.attach_order_id(restarted, OptionType.CE, "CE_R")
    restarted, _, _ = short_coord.on_order_update(
        restarted,
        OrderUpdate("CE_R", ce.token, OrderStatus.COMPLETE, 20, 6_100, 6_000_000_000),
        t0 + 1,
        6_000_000_000,
    )
    restarted = short_coord.reset_monotonic_timers(restarted)
    assert restarted.first_fill_ts_ns == -1
    assert restarted.ce_watch.last_modify_ts_ns == -1
    restarted, t_ints = short_coord.check_timeouts(restarted, t0 + 121, 1_000_000)
    assert restarted.status is PairStatus.UNWINDING_ORPHAN and t_ints == ()

    # Entry window expiry on silent feed cancels both resting watches with cancel_is_expiry=True
    exp_pair = coord.start_pair(ce, pe, 20, 20)
    exp_pair, _ = coord.on_option_tick(
        exp_pair, Tick(ce.token, 6_000, 5_990, 6_010, 1_000_000_000, t0)
    )
    exp_pair, _ = coord.on_option_tick(
        exp_pair, Tick(pe.token, 6_000, 5_990, 6_010, 1_000_000_000, t0)
    )
    exp_pair = coord.attach_order_id(exp_pair, OptionType.CE, "CE_E")
    exp_pair = coord.attach_order_id(exp_pair, OptionType.PE, "PE_E")
    exp_pair, exp_ints = coord.check_timeouts(
        exp_pair, parse_ist_time_sec("09:30:00"), 200_000_000_000
    )
    assert len(exp_ints) == 2
    assert exp_pair.ce_watch.status is WatchStatus.CANCEL_PENDING
    assert exp_pair.pe_watch.status is WatchStatus.CANCEL_PENDING
    assert exp_pair.ce_watch.cancel_is_expiry is True
    assert exp_pair.pe_watch.cancel_is_expiry is True
    exp_pair, _, _ = coord.on_order_update(
        exp_pair,
        OrderUpdate("CE_E", ce.token, OrderStatus.CANCELLED, 0, 0, 201_000_000_000),
        parse_ist_time_sec("09:30:01"),
        201_000_000_000,
    )
    exp_pair, _, _ = coord.on_order_update(
        exp_pair,
        OrderUpdate("PE_E", pe.token, OrderStatus.CANCELLED, 0, 0, 202_000_000_000),
        parse_ist_time_sec("09:30:02"),
        202_000_000_000,
    )
    assert exp_pair.ce_watch.status is WatchStatus.EXPIRED
    assert exp_pair.pe_watch.status is WatchStatus.EXPIRED
    assert exp_pair.status is PairStatus.ABORTED


def test_partial_open_fill_and_zero_price_guards() -> None:
    ce, pe = make_test_contracts()
    coord = DynamicPairCoordinator(_pair_config())
    t0 = parse_ist_time_sec("09:21:00")
    pair = coord.start_pair(ce, pe, 40, 40)
    pair, _ = coord.on_option_tick(pair, Tick(ce.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    pair, _ = coord.on_option_tick(pair, Tick(pe.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    pair = coord.attach_order_id(pair, OptionType.CE, "CE_1")
    pair = coord.attach_order_id(pair, OptionType.PE, "PE_1")

    # Partial OPEN fill on PE records filled_qty and filled_value_paise
    pair, _, newly = coord.on_order_update(
        pair,
        OrderUpdate("PE_1", pe.token, OrderStatus.OPEN, 20, 6_200, 2_000_000_000),
        t0 + 1,
        2_000_000_000,
    )
    assert newly == ()
    assert pair.pe_watch.order_triggered is True
    assert pair.pe_watch.filled_qty == 20
    assert pair.pe_watch.filled_value_paise == 124_000

    # Stale CANCELLED with filled_qty=0 MUST refuse to abandon live partial fill!
    pair_after, _, _ = coord.on_order_update(
        pair,
        OrderUpdate("PE_1", pe.token, OrderStatus.CANCELLED, 0, 0, 2_500_000_000),
        t0 + 2,
        2_500_000_000,
    )
    assert pair_after.pe_watch.status is WatchStatus.ORDER_RESTING
    assert pair_after.pe_watch.order_id == "PE_1"
    assert pair_after.pe_watch.filled_qty == 20

    # avg_price_paise=0 with filled_qty>0 holds state until real avg price arrives
    pair_zero, _, newly_zero = coord.on_order_update(
        pair,
        OrderUpdate("PE_1", pe.token, OrderStatus.COMPLETE, 40, 0, 2_600_000_000),
        t0 + 3,
        2_600_000_000,
    )
    assert pair_zero == pair and newly_zero == ()

    # Real price resolves CANCELLED-with-partial to FILLED
    pair_done, _, newly_done = coord.on_order_update(
        pair,
        OrderUpdate("PE_1", pe.token, OrderStatus.CANCELLED, 20, 6_250, 2_700_000_000),
        t0 + 4,
        2_700_000_000,
    )
    assert pair_done.pe_watch.status is WatchStatus.FILLED
    assert pair_done.pe_watch.filled_qty == 20
    assert pair_done.pe_watch.avg_fill_paise == 6_250
    assert pair_done.pe_watch.filled_value_paise == 125_000
    assert newly_done == (OptionType.PE,)


def test_rest_fallback_wide_spread_and_order_id_none_cancel_pending() -> None:
    ce, pe = make_test_contracts()
    coord = DynamicPairCoordinator(_pair_config(max_bid_ask_spread_bps=500))
    t0 = parse_ist_time_sec("09:21:00")
    pair = coord.start_pair(ce, pe, 20, 20)

    # REST fallback tick is ignored completely (both pair coordinator and direct engine)
    eng = DynamicBuyWatchEngine(DynamicEntryConfig())
    w_direct = eng.start_watch(ce, 20, initial_ltp_paise=6_000)
    assert eng.on_tick(w_direct, 5_500, 1_000_000_000, t0, is_rest_fallback=True) == (w_direct, ())
    pair, ints = coord.on_option_tick(
        pair,
        Tick(ce.token, 6_000, 5_990, 6_010, 1_000_000_000, t0, is_rest_fallback=True),
    )
    assert ints == () and pair.ce_watch.status is WatchStatus.WATCHING

    # Wide spread (>500 bps): bid=5000, ask=5600 -> spread 600/5300 = 1132 bps
    pair, ints = coord.on_option_tick(pair, Tick(ce.token, 5_300, 5_000, 5_600, 1_500_000_000, t0))
    assert ints == () and pair.ce_watch.status is WatchStatus.WATCHING

    # Crossed quote (ask < bid) is skipped too
    pair, ints = coord.on_option_tick(pair, Tick(ce.token, 5_300, 5_400, 5_300, 1_600_000_000, t0))
    assert ints == () and pair.ce_watch.status is WatchStatus.WATCHING

    # Tight spread places order (order_id still None!)
    pair, ints = coord.on_option_tick(pair, Tick(ce.token, 6_000, 5_980, 6_020, 2_000_000_000, t0))
    assert len(ints) == 1 and pair.ce_watch.status is WatchStatus.ORDER_RESTING
    assert pair.ce_watch.order_id is None

    # force_cancel_pair with order_id=None MUST stay CANCEL_PENDING (reconcile first!)
    pair, c_ints = coord.force_cancel_pair(pair, reason="KILL_SWITCH")
    assert c_ints == ()
    assert pair.ce_watch.status is WatchStatus.CANCEL_PENDING
    assert pair.ce_watch.pending_cancel_reason == "KILL_SWITCH"
    assert pair.pe_watch.status is WatchStatus.CANCELLED  # was WATCHING, no exchange order
    assert pair.status is PairStatus.WATCHING  # not ABORTED until CE confirms!

    # Late attach_order_id keeps CANCEL_PENDING intact so reconciler knows which id to cancel
    pair = coord.attach_order_id(pair, OptionType.CE, "CE_LATE")
    assert pair.ce_watch.order_id == "CE_LATE"
    assert pair.ce_watch.status is WatchStatus.CANCEL_PENDING

    # Confirming CE cancel finishes transition to ABORTED
    pair, _, _ = coord.on_order_update(
        pair,
        OrderUpdate("CE_LATE", ce.token, OrderStatus.CANCELLED, 0, 0, 2_500_000_000),
        t0 + 1,
        2_500_000_000,
    )
    assert pair.status is PairStatus.ABORTED
    assert pair.abort_reason == "KILL_SWITCH"


def test_rollback_place_and_rollback_modify_preserve_low_and_cooldown() -> None:
    ce, pe = make_test_contracts()
    coord = DynamicPairCoordinator(_pair_config(modify_cooldown_ns=500_000_000))
    t0 = parse_ist_time_sec("09:21:00")
    pair = coord.start_pair(ce, pe, 20, 20)

    # Place fails before order_id attach -> rollback_place restores WATCHING, keeps low & cooldown
    pair, place = coord.on_option_tick(pair, Tick(ce.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    assert len(place) == 1
    pair = coord.rollback_place(pair, OptionType.CE, failed_ts_ns=1_200_000_000)
    assert pair.ce_watch.status is WatchStatus.WATCHING
    assert pair.ce_watch.trigger_paise == 0 and pair.ce_watch.limit_paise == 0
    assert pair.ce_watch.order_id is None and pair.ce_watch.order_triggered is False
    assert pair.ce_watch.lowest_ltp_paise == 6_000
    assert pair.ce_watch.last_modify_ts_ns == 1_200_000_000

    # Place succeeds, then modify fails -> rollback_modify preserves old trigger, new low, cooldown
    pair, _ = coord.on_option_tick(pair, Tick(ce.token, 5_800, 5_790, 5_810, 2_000_000_000, t0 + 1))
    pair = coord.attach_order_id(pair, OptionType.CE, "CE_1")
    prev_watch = pair.ce_watch
    pair, mod = coord.on_option_tick(
        pair, Tick(ce.token, 5_200, 5_190, 5_210, 3_000_000_000, t0 + 2)
    )
    assert len(mod) == 1
    pair = coord.rollback_modify(
        pair, OptionType.CE, prev_watch, pair.ce_watch.lowest_ltp_paise, failed_ts_ns=3_400_000_000
    )
    assert pair.ce_watch.trigger_paise == prev_watch.trigger_paise
    assert pair.ce_watch.lowest_ltp_paise == 5_200
    assert pair.ce_watch.last_modify_ts_ns == 3_400_000_000


def test_watch_and_pair_dict_round_trip_and_validation() -> None:
    ce, pe = make_test_contracts()
    coord = DynamicPairCoordinator(_pair_config())
    t0 = parse_ist_time_sec("09:21:00")
    pair = coord.start_pair(ce, pe, 20, 20)
    pair, _ = coord.on_option_tick(pair, Tick(ce.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    pair = coord.attach_order_id(pair, OptionType.CE, "CE_1")
    pair, _, _ = coord.on_order_update(
        pair,
        OrderUpdate("CE_1", ce.token, OrderStatus.COMPLETE, 20, 6_300, 2_000_000_000),
        t0 + 1,
        2_000_000_000,
    )
    pair = coord.mark_handed_off(pair, OptionType.CE)

    raw_json = json.dumps(pair_to_dict(pair))
    loaded = pair_from_dict(json.loads(raw_json))
    assert loaded == pair

    # Standalone watch round-trip
    eng = DynamicBuyWatchEngine(DynamicEntryConfig())
    w = eng.start_watch(ce, 20, initial_ltp_paise=5_000)
    assert watch_from_dict(json.loads(json.dumps(watch_to_dict(w)))) == w

    # Invalid FILLED watch (zero avg price) rejected
    bad_watch = watch_to_dict(pair.ce_watch)
    bad_watch["avg_fill_paise"] = 0
    with pytest.raises(ValueError, match="FILLED"):
        watch_from_dict(bad_watch)

    # Invalid pair with swapped option types rejected
    bad_pair = pair_to_dict(pair)
    bad_pair["ce_watch"] = watch_to_dict(pair.pe_watch)
    with pytest.raises(ValueError, match="OptionType.CE"):
        pair_from_dict(bad_pair)
