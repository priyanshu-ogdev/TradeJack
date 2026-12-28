from __future__ import annotations

import subprocess
import sys
from datetime import date

import pytest
from conftest import make_test_contracts

from algotrader.cli import _build_session_configs, build_parser
from algotrader.config import CostConfig, StrategyConfig, parse_ist_time_sec
from algotrader.costs import (
    compute_net_breakeven_exit_paise,
    compute_order_charges_paise,
)
from algotrader.models import (
    EntryQuotes,
    ExitReason,
    IntentType,
    LegStatus,
    OptionType,
    OrderSlot,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    StranglePhase,
    Tick,
)
from algotrader.strategy import StrangleEngine


def _finalized_sell_cfg(**overrides: object) -> StrategyConfig:
    base: dict[str, object] = {
        "lots": 5,
        "sl_pct": 0.35,
        "sl_limit_buffer_bps": 500,
        "tp_multiplier": 6.0,
        "tp_confirm_on_bid": True,
        "close_loser_on_winner_tp": True,
        "trail_activation_mode": "net_breakeven",
        "trail_distance_pct": 0.10,
        "trail_step_ticks": 10,
        "trail_modify_cooldown_ns": 1_000_000_000,
        "sl_trigger_basis": "bid",
        "move_to_cost_mode": "net_breakeven",
        "entry_order_type": "LIMIT",
        "exit_order_type": "LIMIT",
        "allow_raw_market_orders": False,
    }
    base.update(overrides)
    return StrategyConfig(**base)  # type: ignore[arg-type]


def _enter_and_fill_both(
    engine: StrangleEngine,
    ce_entry_paise: int = 4_165,
    pe_entry_paise: int = 4_165,
) -> tuple[object, object, object, int]:
    ce, pe = make_test_contracts()
    t_entry = parse_ist_time_sec("09:22:00")
    st = engine.initial_state("2026-12-31")
    quotes = EntryQuotes(
        ce,
        pe,
        Tick(ce.token, ce_entry_paise, ce_entry_paise - 10, ce_entry_paise + 10, 1_000, t_entry),
        Tick(pe.token, pe_entry_paise, pe_entry_paise - 10, pe_entry_paise + 10, 1_000, t_entry),
        8_000_000,
    )
    st, _ = engine.request_entry(st, quotes)
    st = engine.attach_order_id(st, OptionType.CE, "E_CE", OrderSlot.ENTRY)
    st = engine.attach_order_id(st, OptionType.PE, "E_PE", OrderSlot.ENTRY)
    qty = engine._cfg.lots * ce.lot_size  # noqa: SLF001
    st, _ = engine.on_order_update(
        st, OrderUpdate("E_CE", ce.token, OrderStatus.COMPLETE, qty, ce_entry_paise, 2_000)
    )
    st = engine.attach_order_id(st, OptionType.CE, "SL_CE", OrderSlot.SL)
    st, _ = engine.on_order_update(
        st, OrderUpdate("E_PE", pe.token, OrderStatus.COMPLETE, qty, pe_entry_paise, 3_000)
    )
    st = engine.attach_order_id(st, OptionType.PE, "SL_PE", OrderSlot.SL)
    return st, ce, pe, t_entry


def test_net_breakeven_helper_dec2026_jan2027_and_multi_order() -> None:
    dec_costs = CostConfig.for_trade_date(date(2026, 12, 31))
    jan_costs = CostConfig.for_trade_date(date(2027, 1, 7))
    assert compute_net_breakeven_exit_paise(100, 4_165, 100, 4_165, 100 * 2_705, dec_costs) == 5_740
    assert compute_net_breakeven_exit_paise(100, 4_165, 100, 4_165, 100 * 2_570, dec_costs) == 5_875
    assert compute_net_breakeven_exit_paise(100, 4_165, 100, 4_165, 100 * 2_705, jan_costs) == 5_740
    # Adding Rs 200 net profit cushion lifts trigger by ~Rs 2.00 on 100 qty.
    with_buf = compute_net_breakeven_exit_paise(
        100, 4_165, 100, 4_165, 100 * 2_705, dec_costs, min_net_profit_paise=20_000
    )
    assert with_buf >= 5_940
    # Extra slice order adds brokerage + 18% GST.
    sliced = compute_net_breakeven_exit_paise(
        100, 4_165, 100, 4_165, 100 * 2_705, dec_costs, winner_buy_orders=2
    )
    assert sliced > 5_740
    assert compute_net_breakeven_exit_paise(0, 4_165, 100, 4_165, 0, dec_costs) == 0


def test_finalized_sell_net_be_retry_bid_guard_cooldown_and_10pct_trail() -> None:
    costs = CostConfig.for_trade_date(date(2026, 12, 31))
    engine = StrangleEngine(_finalized_sell_cfg(), costs)
    st, ce, pe, t_entry = _enter_and_fill_both(engine)
    assert st.ce_leg is not None and st.pe_leg is not None
    assert st.ce_leg.sl_trigger_paise == 2_705
    assert st.ce_leg.sl_limit_paise == 2_570

    # Winner is at Rs 50 (< net-BE Rs 57.40) when loser stops out at Rs 27.05 -> no move yet.
    st, _ = engine.on_option_tick(st, Tick(ce.token, 5_000, 4_980, 5_020, 10_000_000, t_entry + 10))
    st, mod_on_close = engine.on_order_update(
        st,
        OrderUpdate(
            "SL_PE", pe.token, OrderStatus.COMPLETE, 100, 2_705, 20_000_000, OrderVariety.STOPLOSS
        ),
    )
    assert mod_on_close == ()
    assert st.phase is StranglePhase.PE_STOPPED_CE_ACTIVE

    # Wide spread (ltp=59, bid=55 < 57.40) blocks premature MODIFY_SL under sl_trigger_basis="bid".
    st, ints_wide = engine.on_option_tick(
        st, Tick(ce.token, 5_900, 5_500, 5_920, 1_000_000_000, t_entry + 20)
    )
    assert ints_wide == ()

    # REST fallback (bid=0) also refuses blind MODIFY_SL.
    st, ints_rest = engine.on_option_tick(
        st,
        Tick(ce.token, 5_950, 0, 0, 2_000_000_000, t_entry + 21, is_rest_fallback=True),
    )
    assert ints_rest == ()

    # Live bid clears Rs 57.40 -> continuous retry jumps SL straight to Rs 57.40 (MOVE_TO_NET_BE).
    st, ints_be = engine.on_option_tick(
        st, Tick(ce.token, 5_900, 5_880, 5_920, 3_000_000_000, t_entry + 25)
    )
    assert len(ints_be) == 1
    assert ints_be[0].intent_type is IntentType.MODIFY_SL
    assert ints_be[0].trigger_paise == 5_740
    assert ints_be[0].reason == "MOVE_TO_NET_BE"
    assert st.ce_leg is not None and st.ce_leg.sl_trigger_paise == 5_740

    # HWM=63.80 -> 0.90*63.80 = 57.40 (holds net-BE floor, zero churn).
    st, ints_hold = engine.on_option_tick(
        st, Tick(ce.token, 6_400, 6_380, 6_420, 4_500_000_000, t_entry + 30)
    )
    assert ints_hold == ()

    # HWM=64.40 (bid=64.40) -> 0.90*64.40 = 57.95 (>= 57.40 + 0.50 step) -> TRAILING_SL!
    st, ints_tr = engine.on_option_tick(
        st, Tick(ce.token, 6_460, 6_440, 6_480, 6_000_000_000, t_entry + 35)
    )
    assert len(ints_tr) == 1
    assert ints_tr[0].trigger_paise == 5_795
    assert ints_tr[0].reason is ExitReason.TRAILING_SL

    # Cooldown (1000ms) blocks rapid MODIFY_SL churn.
    st, ints_cd = engine.on_option_tick(
        st, Tick(ce.token, 6_620, 6_600, 6_640, 6_500_000_000, t_entry + 36)
    )
    assert ints_cd == ()

    # After cooldown, advances to 0.90 * 66.00 = 59.40; subsequent pullback never lowers SL.
    st, ints_adv = engine.on_option_tick(
        st, Tick(ce.token, 6_620, 6_600, 6_640, 7_200_000_000, t_entry + 37)
    )
    assert len(ints_adv) == 1 and ints_adv[0].trigger_paise == 5_940
    st, ints_pb = engine.on_option_tick(
        st, Tick(ce.token, 6_200, 6_180, 6_220, 8_500_000_000, t_entry + 40)
    )
    assert ints_pb == ()
    assert st.ce_leg is not None and st.ce_leg.sl_trigger_paise == 5_940

    # Confirm net P&L at Rs 57.40 exit (initial net-BE lock) is >= Rs 0 after ALL charges!
    tot_chg = (
        2 * compute_order_charges_paise(Side.BUY, 100 * 4_165, costs)
        + compute_order_charges_paise(Side.SELL, 100 * 2_705, costs)
        + compute_order_charges_paise(Side.SELL, 100 * 5_740, costs)
    )
    gross = 100 * ((5_740 - 4_165) + (2_705 - 4_165))
    assert gross - tot_chg >= 0


def test_open_loser_uses_conservative_sl_limit_and_6x_tp_bid_closes_loser() -> None:
    costs = CostConfig.for_trade_date(date(2026, 12, 31))
    engine = StrangleEngine(_finalized_sell_cfg(), costs)
    st, ce, pe, t_entry = _enter_and_fill_both(engine)

    # Loser still OPEN (sl_limit=25.70) -> winner net-BE is Rs 58.75 (conservative!).
    st, ints_open = engine.on_option_tick(
        st, Tick(ce.token, 5_950, 5_930, 5_970, 5_000_000_000, t_entry + 15)
    )
    assert len(ints_open) == 1
    assert ints_open[0].trigger_paise == 5_875
    assert ints_open[0].reason == "MOVE_TO_NET_BE"

    # Outlier LTP >= 6x (249.90) with bid=230.00 must NOT trigger TP when tp_confirm_on_bid=True,
    # and under sl_trigger_basis="bid" trails from bid (207.00), not outlier LTP (225.00).
    st, ints_fake = engine.on_option_tick(
        st, Tick(ce.token, 25_000, 23_000, 25_100, 6_500_000_000, t_entry + 60)
    )
    assert st.ce_leg is not None and st.ce_leg.status is LegStatus.OPEN
    assert all(i.reason is not ExitReason.TARGET_PROFIT for i in ints_fake)
    assert len(ints_fake) == 1 and ints_fake[0].trigger_paise == 20_700

    # Live bid >= 249.90 triggers BFO-safe LIMIT TP exit on CE AND closes open PE loser!
    st, ints_tp = engine.on_option_tick(
        st, Tick(ce.token, 25_050, 24_990, 25_100, 7_500_000_000, t_entry + 61)
    )
    assert st.ce_leg is not None and st.ce_leg.status is LegStatus.EXIT_PENDING
    assert st.pe_leg is not None and st.pe_leg.status is LegStatus.EXIT_PENDING
    assert [i.leg_side for i in ints_tp] == [
        OptionType.CE,
        OptionType.CE,
        OptionType.PE,
        OptionType.PE,
    ]
    assert [i.intent_type for i in ints_tp] == [
        IntentType.CANCEL_ORDER,
        IntentType.EXIT_MARKET,
        IntentType.CANCEL_ORDER,
        IntentType.EXIT_MARKET,
    ]
    assert ints_tp[1].order_type is OrderType.LIMIT and ints_tp[3].order_type is OrderType.LIMIT
    assert ints_tp[1].reason == ExitReason.TARGET_PROFIT
    assert ints_tp[3].reason == ExitReason.TARGET_PROFIT


def test_standalone_net_be_retry_without_trailing_and_cli_script_wiring() -> None:
    costs = CostConfig.for_trade_date(date(2026, 12, 31))
    engine = StrangleEngine(
        _finalized_sell_cfg(trail_activation_mode="pct", trail_activate_pct=None), costs
    )
    st, ce, pe, t_entry = _enter_and_fill_both(engine)
    st, _ = engine.on_order_update(
        st,
        OrderUpdate(
            "SL_PE",
            pe.token,
            OrderStatus.COMPLETE,
            100,
            2_705,
            2_000_000_000,
            OrderVariety.STOPLOSS,
        ),
    )
    # Later tick clears Rs 57.40 -> retries MOVE_TO_NET_BE even without trailing armed.
    st, ints_be = engine.on_option_tick(
        st, Tick(ce.token, 5_900, 5_880, 5_920, 4_000_000_000, t_entry + 30)
    )
    assert len(ints_be) == 1
    assert ints_be[0].trigger_paise == 5_740
    assert ints_be[0].reason == "MOVE_TO_NET_BE"

    parser = build_parser()
    args = parser.parse_args(
        [
            "paper-live",
            "--sl-pct",
            "0.35",
            "--tp-multiplier",
            "6.0",
            "--tp-confirm-on-bid",
            "--close-loser-on-winner-tp",
            "--trail-activation-mode",
            "net_breakeven",
            "--trail-distance-pct",
            "0.10",
            "--trail-step-ticks",
            "10",
            "--trail-modify-cooldown-ms",
            "1000",
            "--sl-trigger-basis",
            "bid",
            "--move-to-cost-mode",
            "net_breakeven",
            "--min-net-profit-inr",
            "200",
        ]
    )
    s_cfg, _, _, _ = _build_session_configs(args, is_live=False, static_v4=None, static_v6=None)
    assert s_cfg.trail_activation_mode == "net_breakeven"
    assert s_cfg.trail_distance_pct == 0.10
    assert s_cfg.trail_step_ticks == 10
    assert s_cfg.trail_modify_cooldown_ns == 1_000_000_000
    assert s_cfg.tp_confirm_on_bid is True
    assert s_cfg.close_loser_on_winner_tp is True
    assert s_cfg.sl_trigger_basis == "bid"
    assert s_cfg.move_to_cost_mode == "net_breakeven"
    assert s_cfg.min_net_profit_paise == 20_000

    bad = parser.parse_args(["paper-live", "--min-net-profit-inr", "-10"])
    with pytest.raises(ValueError, match="min-net-profit-inr"):
        _build_session_configs(bad, is_live=False, static_v4=None, static_v6=None)

    res = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "scripts/calc_midtrade_payoff.py",
            "--ce-entry",
            "41.65",
            "--pe-entry",
            "41.65",
            "--ce-mark",
            "60.0",
            "--pe-mark",
            "27.05",
            "--qty",
            "100",
            "--lot-size",
            "20",
            "--sl-pct",
            "0.35",
            "--trail-distance-pct",
            "0.10",
            "--trade-date",
            "2026-12-31",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "net_be_winner_if_loser_sl_trig=57.40/57.40" in res.stdout
    assert "net_be_if_loser_sl_lim=58.75/58.75" in res.stdout
    assert "trail_locks_be_at_hwm=63.80/63.80" in res.stdout


def test_step_ladder_loser_tighten_near_5x_post_entry_low_and_persistence(
    tmp_path: object,
) -> None:
    from pathlib import Path

    from algotrader.state_store import JsonStateStore

    assert isinstance(tmp_path, Path)
    costs = CostConfig.for_trade_date(date(2026, 12, 31))
    cfg = StrategyConfig(
        lots=5,
        sl_pct=0.25,
        sl_limit_buffer_bps=500,
        tp_multiplier=5.0,
        tp_anchor="post_entry_low",
        tp_near_bps=300,
        tp_confirm_on_bid=True,
        close_loser_on_winner_tp=True,
        trail_mode="step_ladder",
        trail_modify_cooldown_ns=1_000_000_000,
        loser_tighten_on_winner_rung=True,
        loser_tighten_drop_bps=1000,
        sl_trigger_basis="bid",
        move_to_cost_mode="net_breakeven",
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
    )
    engine = StrangleEngine(cfg, costs)
    st, ce, pe, t_entry = _enter_and_fill_both(engine)
    assert st.ce_leg is not None and st.pe_leg is not None
    assert st.ce_leg.sl_trigger_paise == 3_120 and st.ce_leg.sl_limit_paise == 2_960
    assert st.ce_leg.lowest_ltp_paise == 4_165

    # Seed PE live quote at bid=36.00, then CE dips post-entry to 35.00 (above -25% hard SL 31.20).
    st, _ = engine.on_option_tick(
        st, Tick(pe.token, 3_620, 3_600, 3_640, 1_000_000_000, t_entry + 5)
    )
    st, ints_dip = engine.on_option_tick(
        st, Tick(ce.token, 3_500, 3_480, 3_520, 1_500_000_000, t_entry + 6)
    )
    assert ints_dip == ()
    assert st.ce_leg is not None and st.ce_leg.lowest_ltp_paise == 3_500

    # Below +20% (49.98), CE stays on hard -25% SL (31.20); PE stays untouched.
    st, ints_pre = engine.on_option_tick(
        st, Tick(ce.token, 4_900, 4_880, 4_920, 2_500_000_000, t_entry + 10)
    )
    assert ints_pre == ()
    assert st.pe_leg is not None and not st.pe_leg.loser_tighten_active

    # CE bid hits +20% (50.00): Rung 1 locks CE at +10% (45.80) AND tightens PE to 0.90*36=32.40!
    st, ints_r1 = engine.on_option_tick(
        st, Tick(ce.token, 5_020, 5_000, 5_040, 3_500_000_000, t_entry + 15)
    )
    assert len(ints_r1) == 2
    assert ints_r1[0].leg_side is OptionType.CE and ints_r1[0].trigger_paise == 4_580
    assert ints_r1[0].reason is ExitReason.TRAILING_SL
    assert ints_r1[1].leg_side is OptionType.PE and ints_r1[1].trigger_paise == 3_240
    assert ints_r1[1].reason == "LOSER_TIGHTEN"
    assert st.pe_leg is not None and st.pe_leg.loser_tighten_active is True

    # Verify rollback_modify_sl reverts loser_tighten_active & loser_ref_paise on failed MODIFY_SL.
    prev_pe = _enter_and_fill_both(StrangleEngine(cfg, costs))[0].pe_leg
    assert prev_pe is not None
    rolled = engine.rollback_modify_sl(st, OptionType.PE, prev_pe)
    assert rolled.pe_leg is not None and not rolled.pe_leg.loser_tighten_active

    # PE bounces to bid=38.00 -> dynamic tighten moves PE SL up to 0.90*38 = 34.20!
    st, ints_pe_up = engine.on_option_tick(
        st, Tick(pe.token, 3_820, 3_800, 3_840, 5_000_000_000, t_entry + 20)
    )
    assert len(ints_pe_up) == 1
    assert ints_pe_up[0].leg_side is OptionType.PE and ints_pe_up[0].trigger_paise == 3_420
    assert ints_pe_up[0].reason == "LOSER_TIGHTEN"

    # PE drops to bid=35.00 -> SL stays monotonically at 34.20.
    st, ints_pe_dn = engine.on_option_tick(
        st, Tick(pe.token, 3_520, 3_500, 3_540, 6_500_000_000, t_entry + 22)
    )
    assert ints_pe_dn == ()
    assert st.pe_leg is not None and st.pe_leg.sl_trigger_paise == 3_420

    # Persistence round-trip preserves lowest_ltp_paise, loser_tighten_active, loser_ref_paise.
    store = JsonStateStore(tmp_path / "ladder_state.json")
    store.save(st)
    reloaded = store.load()
    assert reloaded is not None and reloaded.ce_leg is not None and reloaded.pe_leg is not None
    assert reloaded.ce_leg.lowest_ltp_paise == 3_500
    assert reloaded.pe_leg.loser_tighten_active is True
    assert reloaded.pe_leg.loser_ref_paise == 3_800

    # Rung 1 lifts to dynamic net-BE from tightened PE SL-limit (32.45 -> 52.00)!
    st, ints_be = engine.on_option_tick(
        st, Tick(ce.token, 5_600, 5_580, 5_620, 8_000_000_000, t_entry + 25)
    )
    assert len(ints_be) == 1 and ints_be[0].reason == "MOVE_TO_NET_BE"
    assert ints_be[0].trigger_paise == 5_200

    # Rung 2 (+70% = 70.81): locks +50% = 62.45!
    st, ints_r2 = engine.on_option_tick(
        st, Tick(ce.token, 7_120, 7_100, 7_140, 9_500_000_000, t_entry + 30)
    )
    assert len(ints_r2) == 1 and ints_r2[0].trigger_paise == 6_245
    assert ints_r2[0].reason is ExitReason.TRAILING_SL

    # Rung 3 (+120% = 91.63): locks +100% = 83.30!
    st, ints_r3 = engine.on_option_tick(
        st, Tick(ce.token, 9_220, 9_200, 9_240, 11_000_000_000, t_entry + 35)
    )
    assert len(ints_r3) == 1 and ints_r3[0].trigger_paise == 8_330

    # Near-5x TP anchored to post_entry_low=35.00 -> 5*35=175.00, 97%=169.75!
    # Below 169.75 (bid=169.50) does NOT fire TP; at bid=169.75 fires TP + closes open PE!
    st, ints_no_tp = engine.on_option_tick(
        st, Tick(ce.token, 17_000, 16_950, 17_050, 12_500_000_000, t_entry + 40)
    )
    assert all(i.reason is not ExitReason.TARGET_PROFIT for i in ints_no_tp)
    st, ints_tp = engine.on_option_tick(
        st, Tick(ce.token, 17_020, 16_975, 17_060, 14_000_000_000, t_entry + 45)
    )
    assert [i.leg_side for i in ints_tp] == [
        OptionType.CE,
        OptionType.CE,
        OptionType.PE,
        OptionType.PE,
    ]
    assert ints_tp[1].reason is ExitReason.TARGET_PROFIT
    assert ints_tp[3].reason is ExitReason.TARGET_PROFIT

    # CLI flags & validation + calc_midtrade_payoff near_tp output.
    parser = build_parser()
    args = parser.parse_args(
        [
            "paper-live",
            "--sl-pct",
            "0.25",
            "--tp-multiplier",
            "5.0",
            "--tp-anchor",
            "post_entry_low",
            "--tp-near-bps",
            "300",
            "--tp-confirm-on-bid",
            "--close-loser-on-winner-tp",
            "--trail-mode",
            "step_ladder",
            "--trail-modify-cooldown-ms",
            "1000",
            "--loser-tighten-on-winner-rung",
            "--loser-tighten-drop-bps",
            "1000",
            "--sl-trigger-basis",
            "bid",
            "--move-to-cost-mode",
            "net_breakeven",
        ]
    )
    s_cfg, _, _, _ = _build_session_configs(args, is_live=False, static_v4=None, static_v6=None)
    assert s_cfg.trail_mode == "step_ladder"
    assert s_cfg.tp_anchor == "post_entry_low"
    assert s_cfg.tp_near_bps == 300
    assert s_cfg.loser_tighten_on_winner_rung is True
    assert s_cfg.loser_tighten_drop_bps == 1000

    with pytest.raises(ValueError, match="tp-near-bps"):
        _build_session_configs(
            parser.parse_args(["paper-live", "--tp-near-bps", "6000"]),
            is_live=False,
            static_v4=None,
            static_v6=None,
        )

    res = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "scripts/calc_midtrade_payoff.py",
            "--ce-entry",
            "41.65",
            "--pe-entry",
            "41.65",
            "--ce-mark",
            "50.0",
            "--pe-mark",
            "36.0",
            "--ce-low",
            "35.0",
            "--qty",
            "100",
            "--lot-size",
            "20",
            "--sl-pct",
            "0.25",
            "--tp-multiplier",
            "5.0",
            "--tp-anchor",
            "post_entry_low",
            "--tp-near-bps",
            "300",
            "--trade-date",
            "2026-12-31",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "near_tp(post_entry_low,-300bps)=169.75/" in res.stdout
    assert "rungs_ce=+20->+10(45.80)/+70->+50(62.45)/+120->+100(83.30)" in res.stdout
