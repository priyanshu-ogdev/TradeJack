from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from algotrader.broker import PaperBroker
from algotrader.cli import _build_session_configs, build_parser
from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.models import LegStatus, OptionType, OrderType, Side, Tick
from algotrader.paper_sim import PaperSimConfig
from algotrader.premium_roll import (
    TargetPremiumRollConfig,
    compute_match_buy_limit_paise,
    compute_passive_buy_limit_paise,
)
from algotrader.premium_roll_pair import (
    RollLegWatch,
    RollMarketCtx,
    RollPairState,
    RollTargetPhase,
    RollWatchStatus,
)
from algotrader.roll_pair_policy import compute_roll_order_limit, should_reanchor_down
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.scrip_master import SensexScripMaster
from algotrader.state_store import JsonStateStore


def _make_chain_master() -> SensexScripMaster:
    rows: list[dict[str, object]] = []
    for tok_i, strike in enumerate((83_200, 83_300, 83_400, 83_500, 83_600), start=1):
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
    for tok_i, strike in enumerate((81_400, 81_500, 81_600, 81_700, 81_800), start=1):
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


def _fixed_cfg(**overrides: object) -> TargetPremiumRollConfig:
    base = TargetPremiumRollConfig(
        target_min_paise=8_000,
        target_premium_paise=9_000,
        entry_limit_cap_paise=10_000,
        roll_max_buy_limit_paise=10_000,
        roll_trigger_paise=12_000,
        limit_mode="fixed_passive",
        fixed_buy_limit_paise=6_000,
        modify_cooldown_ns=0,
    )
    return replace(base, **overrides) if overrides else base


def test_fixed_passive_config_validation() -> None:
    cfg = _fixed_cfg()
    assert cfg.limit_mode == "fixed_passive"
    assert cfg.fixed_buy_limit_paise == 6_000

    with pytest.raises(ValueError, match="fixed_buy_limit_paise"):
        _fixed_cfg(fixed_buy_limit_paise=0)

    with pytest.raises(ValueError, match="fixed_buy_limit_paise"):
        _fixed_cfg(fixed_buy_limit_paise=10_005)

    with pytest.raises(ValueError, match="fixed_buy_limit_paise"):
        TargetPremiumRollConfig(limit_mode="capped", fixed_buy_limit_paise=-5)


def test_compute_passive_buy_limit_fixed_passive() -> None:
    cfg = _fixed_cfg()
    assert compute_passive_buy_limit_paise(8_000, 5, cfg) == 6_000
    assert compute_passive_buy_limit_paise(8_950, 5, cfg) == 6_000
    assert compute_passive_buy_limit_paise(9_995, 5, cfg) == 6_000
    assert (
        compute_passive_buy_limit_paise(9_000, 5, _fixed_cfg(fixed_buy_limit_paise=6_003)) == 6_000
    )
    assert (
        compute_passive_buy_limit_paise(
            9_000, 5, _fixed_cfg(fixed_buy_limit_paise=400), min_option_premium_paise=500
        )
        is None
    )
    assert compute_passive_buy_limit_paise(400, 5, cfg, min_option_premium_paise=500) is None
    # Chasing falls back to capped marketable logic above Rs 60.00.
    chased = compute_passive_buy_limit_paise(9_000, 5, cfg, chase_marketable=True)
    assert chased == 10_000
    assert (
        compute_passive_buy_limit_paise(
            10_500, 5, _fixed_cfg(roll_max_buy_limit_paise=11_000), chase_marketable=True
        )
        == 10_710
    )


def test_compute_match_buy_limit_fixed_passive() -> None:
    cfg = _fixed_cfg()
    assert compute_match_buy_limit_paise(6_000, 5, cfg, ref_px_paise=8_500) == 6_000
    assert compute_match_buy_limit_paise(6_000, 5, cfg, is_rolled=True, ref_px_paise=8_500) == 6_000
    # Lower live ask caps match price at buffered ask, never overpaying above ask.
    assert compute_match_buy_limit_paise(6_000, 5, cfg, ref_px_paise=5_000) == 5_100
    assert (
        compute_match_buy_limit_paise(
            6_000, 5, cfg, ref_px_paise=8_500, strict_budget_cap_paise=5_500
        )
        == 5_500
    )


def test_should_reanchor_down_disabled_for_fixed_passive() -> None:
    master = _make_chain_master()
    ce = master._contracts_by_expiry[date(2026, 12, 31)][(8_330_000, OptionType.CE)]
    cfg = _fixed_cfg(reanchor_down_bps=1_000)
    watch = RollLegWatch(
        contract=ce,
        qty=20,
        status=RollWatchStatus.ORDER_RESTING,
        active_order_id="CE_1",
        initial_ref_paise=9_500,
        passive_limit_paise=6_000,
        roll_trigger_paise=12_000,
        target_phase=RollTargetPhase.PASSIVE_LIMIT,
    )
    assert should_reanchor_down(watch, 7_500, cfg, min_option_premium_paise=500) is None


def test_runner_fixed_passive_places_60_and_locks_pe_on_ce_fill(tmp_path: Path) -> None:
    master = _make_chain_master()
    exp = date(2026, 12, 31)
    r_cfg = _fixed_cfg(
        reanchor_down_bps=1_000,
        max_match_skew_paise=500,
        chase_after_sec=0,
    )
    s_cfg = StrategyConfig(
        lots=1,
        entry_start_ist="09:15:00",
        entry_end_ist="09:45:00",
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        entry_mode="target_premium_roll",
        premium_roll=r_cfg,
    )
    costs = CostConfig.for_trade_date(date(2026, 12, 28))
    pb = PaperBroker(costs, sim_config=PaperSimConfig(cancel_latency_ns=0, order_latency_ns=0))
    store = JsonStateStore(tmp_path / "fixed_passive_state.json")
    runner = TradingSessionRunner(
        SessionConfig(
            trade_date=date(2026, 12, 28),
            strategy=s_cfg,
            costs=costs,
            risk=RiskConfig(
                max_combined_premium_paise=2_000_000,
                kill_switch_file=str(tmp_path / "KILL_SWITCH"),
            ),
            enforce_market_hours=True,
        ),
        master,
        pb,
        store,
    )

    ist = parse_ist_time_sec("09:15:00")
    t1 = 1_000_000_000
    # Seed symmetric CE/PE in [Rs 80, Rs 100]; both rest BUY LIMIT @ Rs 60.00.
    runner.process_tick(Tick("C3", 8_950, 8_900, 9_000, t1, ist))
    runner.process_tick(Tick("P3", 8_450, 8_400, 8_500, t1, ist))
    runner.process_tick(Tick("99919000", 8_250_000, 8_250_000, 8_250_000, t1, ist))

    assert runner._roll_state is not None
    ce_w = runner._roll_state.ce_watch
    pe_w = runner._roll_state.pe_watch
    assert ce_w.contract.token == "C3"
    assert pe_w.contract.token == "P3"
    assert ce_w.status is RollWatchStatus.ORDER_RESTING
    assert pe_w.status is RollWatchStatus.ORDER_RESTING
    assert ce_w.passive_limit_paise == 6_000
    assert pe_w.passive_limit_paise == 6_000
    assert ce_w.qty == 20 and pe_w.qty == 20
    ce_oid = ce_w.active_order_id
    pe_oid = pe_w.active_order_id
    assert ce_oid and pe_oid
    ce_lim = pb._open_limits[ce_oid]
    pe_lim = pb._open_limits[pe_oid]
    assert ce_lim.intent.order_type is OrderType.LIMIT
    assert pe_lim.intent.order_type is OrderType.LIMIT
    assert ce_lim.intent.transaction_type is Side.BUY
    assert pe_lim.intent.transaction_type is Side.BUY
    assert ce_lim.intent.price_paise == 6_000
    assert pe_lim.intent.price_paise == 6_000
    assert ce_lim.remaining_qty == 20 and pe_lim.remaining_qty == 20

    # PE drops to Rs 75 (still above Rs 60): must NOT reanchor downward below Rs 60.
    t2 = t1 + 1_000_000_000
    runner.process_tick(Tick("P3", 7_450, 7_400, 7_500, t2, ist + 1))
    assert runner._roll_state.pe_watch.active_order_id == pe_oid
    assert runner._roll_state.pe_watch.passive_limit_paise == 6_000

    # CE drops to Rs 60 and fills; PE stays at Rs 85, locked to qty=20 and capped <= Rs 60.
    t3 = t2 + 1_000_000_000
    runner.process_tick(Tick("P3", 8_450, 8_400, 8_500, t3, ist + 2))
    runner.process_tick(Tick("C3", 6_000, 5_980, 6_000, t3, ist + 2))

    assert runner._state.ce_leg is not None and runner._state.ce_leg.status is LegStatus.OPEN
    assert runner._state.ce_leg.entry_price_paise == 6_000
    assert runner._state.pe_leg is not None
    assert runner._state.pe_leg.status is LegStatus.ENTRY_PENDING
    assert runner._roll_state is not None
    pe_after = runner._roll_state.pe_watch
    assert pe_after.active_order_id == pe_oid
    assert pe_after.qty == runner._state.ce_leg.entry_filled_qty == 20
    assert pe_after.passive_limit_paise <= 6_000
    assert runner._roll_state.matched_ref_paise == 6_000

    # Verify roll-order limit math after CE fill also caps PE <= Rs 60 when PE ask is Rs 85.
    pe_ctx = RollMarketCtx(
        master=master,
        expiry=exp,
        spot_paise=8_250_000,
        quotes_by_token={"P3": Tick("P3", 8_450, 8_400, 8_500, t3, ist + 2)},
        now_ist_sec=ist + 2,
        now_ns=t3,
        max_age_ns=10_000_000_000,
        min_option_premium_paise=500,
        max_spread_bps=1_000,
        entry_end_sec=parse_ist_time_sec("09:45:00"),
    )
    pair_after: RollPairState = runner._roll_state
    assert (
        compute_roll_order_limit(
            pair_after, pe_after, pe_after.contract, 8_500, pe_ctx, r_cfg, is_rolled=True
        )
        == 6_000
    )


def test_fixed_passive_high_fixes_no_cross_above_ask_reservation_and_cli() -> None:
    from algotrader.runner import CapitalSizingConfig

    cfg = TargetPremiumRollConfig(
        target_min_paise=8_000,
        target_premium_paise=10_000,
        entry_limit_cap_paise=10_000,
        roll_max_buy_limit_paise=10_000,
        roll_trigger_paise=12_000,
        limit_mode="fixed_passive",
        fixed_buy_limit_paise=6_000,
        max_rolls_per_leg=3,
        chase_after_sec=0,
    )
    # Never emit a marketable BUY LIMIT above or equal to live ask (initial or rolled).
    assert compute_passive_buy_limit_paise(6_000, 5, cfg, is_rolled=False) is None
    assert compute_passive_buy_limit_paise(5_500, 5, cfg, is_rolled=False) is None
    assert compute_passive_buy_limit_paise(5_500, 5, cfg, is_rolled=True) is None
    assert compute_passive_buy_limit_paise(6_005, 5, cfg, is_rolled=False) == 6_000

    # _reservation_prices reserves Rs 60 (not Rs 100) when chase_after_sec=0 -> 4L on Rs 10k Dec!
    master = _make_chain_master()
    costs = CostConfig.for_trade_date(date(2026, 12, 31))
    s_cfg = StrategyConfig(
        entry_mode="target_premium_roll",
        premium_roll=cfg,
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
    )
    runner = TradingSessionRunner(
        SessionConfig(
            trade_date=date(2026, 12, 31),
            strategy=s_cfg,
            costs=costs,
            risk=RiskConfig(max_combined_premium_paise=2_000_000),
            sizing=CapitalSizingConfig(mode="capital", capital_paise=1_000_000),
        ),
        master,
        PaperBroker(costs),
    )
    assert runner._reservation_prices(6_000, 6_000) == (6_000, 6_000)
    exp = date(2026, 12, 31)
    ce = master._contracts_by_expiry[exp][(8_340_000, OptionType.CE)]
    pe = master._contracts_by_expiry[exp][(8_160_000, OptionType.PE)]
    assert runner._resolve_entry_lots(ce, pe, 6_000, 6_000) == 4

    # With chase_after_sec > 0, reserves roll_max_buy_limit_paise (Rs 100) -> 2L!
    cfg_chase = replace(cfg, chase_after_sec=30)
    r_chase = TradingSessionRunner(
        SessionConfig(
            trade_date=date(2026, 12, 31),
            strategy=replace(s_cfg, premium_roll=cfg_chase),
            costs=costs,
            risk=RiskConfig(max_combined_premium_paise=2_000_000),
            sizing=CapitalSizingConfig(mode="capital", capital_paise=1_000_000),
        ),
        master,
        PaperBroker(costs),
    )
    assert r_chase._reservation_prices(6_000, 6_000) == (10_000, 10_000)
    assert r_chase._resolve_entry_lots(ce, pe, 10_000, 10_000) == 2

    # CLI validation rejects mismatched mode, negative value, and < min option premium Rs 5.
    parser = build_parser()
    for bad_argv in (
        ["paper-live", "--entry-mode", "target_premium_roll", "--roll-fixed-buy-limit-inr", "60"],
        ["paper-live", "--roll-fixed-buy-limit-inr", "-5"],
        [
            "paper-live",
            "--entry-mode",
            "target_premium_roll",
            "--roll-limit-mode",
            "fixed_passive",
            "--roll-fixed-buy-limit-inr",
            "1",
        ],
    ):
        with pytest.raises(ValueError, match="roll-fixed-buy-limit-inr"):
            _build_session_configs(
                parser.parse_args(bad_argv), is_live=False, static_v4=None, static_v6=None
            )


def test_fixed_passive_prefill_roll_skips_candidates_at_or_below_limit() -> None:
    from algotrader.roll_pair_models import RollCancelIntent, RollPairStatus
    from algotrader.roll_pair_policy import pick_roll_or_match_contract

    master = _make_chain_master()
    exp = date(2026, 12, 31)
    c2 = master._contracts_by_expiry[exp][(8_330_000, OptionType.CE)]
    p3 = master._contracts_by_expiry[exp][(8_160_000, OptionType.PE)]
    cfg = TargetPremiumRollConfig(
        target_min_paise=6_205,
        target_premium_paise=6_800,
        entry_limit_cap_paise=7_500,
        roll_max_buy_limit_paise=7_500,
        roll_trigger_paise=8_500,
        limit_mode="fixed_passive",
        fixed_buy_limit_paise=6_200,
        max_rolls_per_leg=5,
        chase_after_sec=0,
    )
    pair = RollPairState(
        trade_date="2026-12-29",
        status=RollPairStatus.WATCHING,
        ce_watch=RollLegWatch(
            contract=c2,
            qty=60,
            status=RollWatchStatus.ROLLING,
            initial_ref_paise=6_940,
            passive_limit_paise=6_200,
            roll_trigger_paise=8_500,
            cancel_intent=RollCancelIntent.ROLL_NEXT,
        ),
        pe_watch=RollLegWatch(
            contract=p3,
            qty=60,
            status=RollWatchStatus.ORDER_RESTING,
            initial_ref_paise=6_740,
            passive_limit_paise=6_200,
            roll_trigger_paise=8_500,
            active_order_id="PE_1",
        ),
    )
    now_ns = 1_000_000_000
    ist = parse_ist_time_sec("10:32:00")
    # C3 (83400CE) asks Rs 62.00 (== fixed limit -> MUST skip); C4 (83500CE) asks Rs 65.00 -> pick!
    ctx = RollMarketCtx(
        master=master,
        expiry=exp,
        spot_paise=8_243_500,
        quotes_by_token={
            "C3": Tick("C3", 6_180, 6_160, 6_200, now_ns, ist),
            "C4": Tick("C4", 6_480, 6_460, 6_500, now_ns, ist),
        },
        now_ist_sec=ist,
        now_ns=now_ns,
        max_age_ns=10_000_000_000,
        min_option_premium_paise=500,
        max_spread_bps=1_000,
        entry_end_sec=parse_ist_time_sec("11:55:00"),
    )
    picked = pick_roll_or_match_contract(pair, OptionType.CE, ctx, cfg)
    assert picked is not None and picked[0].token == "C4"
    assert (
        compute_roll_order_limit(pair, pair.ce_watch, picked[0], 6_500, ctx, cfg, is_rolled=True)
        == 6_200
    )
    # If ONLY C3 (<= 62.00) is available before Leg 1 fills, returns None cleanly.
    ctx_only_low = RollMarketCtx(
        master=master,
        expiry=exp,
        spot_paise=8_243_500,
        quotes_by_token={"C3": Tick("C3", 6_180, 6_160, 6_200, now_ns, ist)},
        now_ist_sec=ist,
        now_ns=now_ns,
        max_age_ns=10_000_000_000,
        min_option_premium_paise=500,
        max_spread_bps=1_000,
        entry_end_sec=parse_ist_time_sec("11:55:00"),
    )
    assert pick_roll_or_match_contract(pair, OptionType.CE, ctx_only_low, cfg) is None


def test_cli_parses_fixed_passive_roll_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "paper-live",
            "--entry-mode",
            "target_premium_roll",
            "--target-min-inr",
            "80",
            "--target-premium-inr",
            "90",
            "--entry-limit-cap-inr",
            "100",
            "--roll-max-limit-inr",
            "100",
            "--roll-trigger-inr",
            "120",
            "--roll-limit-mode",
            "fixed_passive",
            "--roll-fixed-buy-limit-inr",
            "60",
        ]
    )
    s_cfg, _, _, _ = _build_session_configs(args, is_live=False, static_v4=None, static_v6=None)
    assert s_cfg.premium_roll is not None
    assert s_cfg.premium_roll.limit_mode == "fixed_passive"
    assert s_cfg.premium_roll.fixed_buy_limit_paise == 6_000

    bad_args = parser.parse_args(
        [
            "paper-live",
            "--entry-mode",
            "target_premium_roll",
            "--roll-limit-mode",
            "fixed_passive",
            "--roll-fixed-buy-limit-inr",
            "nan",
        ]
    )
    with pytest.raises(ValueError, match="--roll-fixed-buy-limit-inr"):
        _build_session_configs(bad_args, is_live=False, static_v4=None, static_v6=None)
