"""Unit tests for BFO-14 marketable LIMIT escalation ladder."""

from __future__ import annotations

import pytest

from algotrader.limit_ladder import (
    LimitLadderConfig,
    compute_marketable_limit_paise,
    is_urgent_exit_reason,
    next_escalation_step,
    resolve_reference_price_paise,
    select_ladder_price_paise,
    should_escalate_resting_limit,
)
from algotrader.models import ExitReason, OrderType, Side


class TestLimitLadderConfig:
    def test_defaults(self) -> None:
        cfg = LimitLadderConfig()
        assert cfg.buffer_steps_bps == (100, 300, 600, 1200)
        assert cfg.min_ticks == 2
        assert cfg.step_timeout_ns == 1_500_000_000
        assert cfg.urgent_step_timeout_ns == 750_000_000
        assert cfg.entry_buffer_steps_bps == (50, 150, 300)
        assert cfg.entry_step_timeout_ns == 2_000_000_000
        assert cfg.allow_raw_market_fallback is False

    def test_allows_equal_non_decreasing_steps_and_zero_timeouts(self) -> None:
        cfg = LimitLadderConfig(
            buffer_steps_bps=(0, 100, 100, 9999),
            entry_buffer_steps_bps=(0, 0),
            step_timeout_ns=0,
            urgent_step_timeout_ns=0,
            entry_step_timeout_ns=0,
        )
        assert cfg.buffer_steps_bps == (0, 100, 100, 9999)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"buffer_steps_bps": ()},
            {"entry_buffer_steps_bps": ()},
            {"buffer_steps_bps": (300, 100)},
            {"entry_buffer_steps_bps": (150, 50)},
            {"buffer_steps_bps": (-1, 100)},
            {"buffer_steps_bps": (100, 10_000)},
            {"entry_buffer_steps_bps": (10_000,)},
            {"buffer_steps_bps": (True, 100)},
            {"buffer_steps_bps": [100, 200]},
            {"min_ticks": 0},
            {"min_ticks": -2},
            {"step_timeout_ns": -1},
            {"urgent_step_timeout_ns": -1},
            {"entry_step_timeout_ns": -1},
        ],
    )
    def test_invalid_config_rejected(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            LimitLadderConfig(**kwargs)  # type: ignore[arg-type]


class TestComputeMarketableLimitPaise:
    def test_buy_and_sell_bps_and_tick_rounding(self) -> None:
        # 10,000 paise (Rs 100.00), 100 bps = 100 paise (20 ticks)
        assert compute_marketable_limit_paise(Side.BUY, 10_000, 100, 2, 5) == 10_100
        assert compute_marketable_limit_paise(Side.SELL, 10_000, 100, 2, 5) == 9_900

        # Off-tick ref: BUY rounds up, SELL rounds down
        assert compute_marketable_limit_paise(Side.BUY, 10_003, 100, 2, 5) == 10_105
        assert compute_marketable_limit_paise(Side.SELL, 10_003, 100, 2, 5) == 9_900

        # BUY adds odd paise buffer -> rounds UP to next 5-paise tick
        assert compute_marketable_limit_paise(Side.BUY, 1_000, 123, 1, 5) == 1_015
        # SELL subtracts odd paise buffer -> rounds DOWN to lower 5-paise tick
        assert compute_marketable_limit_paise(Side.SELL, 1_000, 123, 1, 5) == 985

    def test_min_ticks_floor_on_penny_premium(self) -> None:
        # Rs 0.50 (50 paise), 100 bps = 0 paise -> min_ticks=2 (10 paise) applies
        assert compute_marketable_limit_paise(Side.BUY, 50, 100, 2, 5) == 60
        assert compute_marketable_limit_paise(Side.SELL, 50, 100, 2, 5) == 40

        # Buffer of 0 bps still crosses by min_ticks
        assert compute_marketable_limit_paise(Side.BUY, 50, 0, 2, 5) == 60
        assert compute_marketable_limit_paise(Side.SELL, 50, 0, 2, 5) == 40

        # Never returns <= 0 even when ref - raw_buf <= 0
        assert compute_marketable_limit_paise(Side.SELL, 10, 1200, 2, 5) == 5
        assert compute_marketable_limit_paise(Side.SELL, 5, 5000, 5, 5) == 5

    def test_circuit_clamping_aligns_inside_band(self) -> None:
        # Upper circuit 10_053 rounds DOWN to 10_050 tick
        px_buy = compute_marketable_limit_paise(
            Side.BUY, 10_000, 600, 2, 5, upper_circuit_paise=10_053
        )
        assert px_buy == 10_050

        # Lower circuit 9_952 rounds UP to 9_955 tick
        px_sell = compute_marketable_limit_paise(
            Side.SELL, 10_000, 600, 2, 5, lower_circuit_paise=9_952
        )
        assert px_sell == 9_955

        # Lower circuit below tick size floors at tick_size_paise
        px_floor = compute_marketable_limit_paise(Side.SELL, 10, 5000, 2, 5, lower_circuit_paise=2)
        assert px_floor == 5

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="ref_price_paise"):
            compute_marketable_limit_paise(Side.BUY, 0, 100, 2, 5)
        with pytest.raises(ValueError, match="tick_size_paise"):
            compute_marketable_limit_paise(Side.BUY, 100, 100, 2, 0)
        with pytest.raises(ValueError, match="min_ticks"):
            compute_marketable_limit_paise(Side.BUY, 100, 100, 0, 5)
        with pytest.raises(ValueError, match="buffer_bps"):
            compute_marketable_limit_paise(Side.BUY, 100, 10_000, 2, 5)
        with pytest.raises(ValueError, match="buffer_bps"):
            compute_marketable_limit_paise(Side.BUY, 100, -5, 2, 5)
        with pytest.raises(ValueError, match="circuit limits"):
            compute_marketable_limit_paise(Side.BUY, 100, 100, 2, 5, lower_circuit_paise=-1)
        with pytest.raises(ValueError, match="lower_circuit_paise"):
            compute_marketable_limit_paise(
                Side.BUY, 100, 100, 2, 5, lower_circuit_paise=200, upper_circuit_paise=150
            )


class TestSelectLadderPricePaise:
    def test_clamps_steps_and_keeps_limit_without_fallback(self) -> None:
        cfg = LimitLadderConfig(allow_raw_market_fallback=False)
        assert select_ladder_price_paise(Side.SELL, 10_000, -3, 5, cfg) == (
            OrderType.LIMIT,
            9_900,
        )
        assert select_ladder_price_paise(Side.SELL, 10_000, 0, 5, cfg) == (
            OrderType.LIMIT,
            9_900,
        )
        assert select_ladder_price_paise(Side.SELL, 10_000, 3, 5, cfg) == (
            OrderType.LIMIT,
            8_800,
        )
        # Exhausted without fallback stays at final widest LIMIT step
        assert select_ladder_price_paise(Side.SELL, 10_000, 4, 5, cfg) == (
            OrderType.LIMIT,
            8_800,
        )
        assert select_ladder_price_paise(Side.SELL, 10_000, 99, 5, cfg) == (
            OrderType.LIMIT,
            8_800,
        )

    def test_exhaustion_with_raw_market_fallback_for_exits_only(self) -> None:
        cfg = LimitLadderConfig(allow_raw_market_fallback=True)
        # Final valid LIMIT step still uses widest buffer
        assert select_ladder_price_paise(Side.SELL, 10_000, 3, 5, cfg) == (
            OrderType.LIMIT,
            8_800,
        )
        # Beyond final step falls back to MARKET (even if ref_price_paise is 0)
        assert select_ladder_price_paise(Side.SELL, 10_000, 4, 5, cfg) == (
            OrderType.MARKET,
            0,
        )
        assert select_ladder_price_paise(Side.SELL, 0, 4, 5, cfg) == (
            OrderType.MARKET,
            0,
        )
        # Entries NEVER fall back to raw MARKET
        assert select_ladder_price_paise(Side.BUY, 10_000, 0, 5, cfg, is_entry=True) == (
            OrderType.LIMIT,
            10_050,
        )
        assert select_ladder_price_paise(Side.BUY, 10_000, 3, 5, cfg, is_entry=True) == (
            OrderType.LIMIT,
            10_300,
        )


class TestReferencePriceResolution:
    def test_sell_prefers_bid_then_ltp_never_ask(self) -> None:
        assert (
            resolve_reference_price_paise(Side.SELL, bid_paise=950, ask_paise=1200, ltp_paise=1000)
            == 950
        )
        assert (
            resolve_reference_price_paise(Side.SELL, bid_paise=0, ask_paise=1200, ltp_paise=1000)
            == 1000
        )
        assert (
            resolve_reference_price_paise(Side.SELL, bid_paise=-5, ask_paise=1200, ltp_paise=0) == 0
        )

    def test_buy_prefers_ask_then_ltp_never_bid(self) -> None:
        assert (
            resolve_reference_price_paise(Side.BUY, bid_paise=950, ask_paise=1200, ltp_paise=1000)
            == 1200
        )
        assert (
            resolve_reference_price_paise(Side.BUY, bid_paise=950, ask_paise=0, ltp_paise=1000)
            == 1000
        )
        assert (
            resolve_reference_price_paise(Side.BUY, bid_paise=950, ask_paise=0, ltp_paise=-1) == 0
        )


class TestEscalationTimingAndSteps:
    def test_urgent_exit_reasons(self) -> None:
        urgent = {
            ExitReason.KILL_SWITCH,
            ExitReason.GAP_ESCALATION,
            ExitReason.TIME_SQUAREOFF,
            ExitReason.COMBINED_SL,
            ExitReason.MAX_HOLD_EXIT,
            ExitReason.ORPHAN_UNWIND,
            ExitReason.SL_REJECTED_EXIT,
        }
        for reason in ExitReason:
            assert is_urgent_exit_reason(reason) is (reason in urgent)
        assert is_urgent_exit_reason(None) is False

    def test_timeouts_for_normal_urgent_and_entry(self) -> None:
        cfg = LimitLadderConfig()
        t0 = 10_000_000_000
        # Normal exit: 1.5s
        assert not should_escalate_resting_limit(
            sent_ts_ns=t0, now_ns=t0 + 1_499_999_999, step_index=0, cfg=cfg
        )
        assert should_escalate_resting_limit(
            sent_ts_ns=t0, now_ns=t0 + 1_500_000_000, step_index=0, cfg=cfg
        )
        # Urgent exit: 0.75s
        assert not should_escalate_resting_limit(
            sent_ts_ns=t0, now_ns=t0 + 749_999_999, step_index=0, cfg=cfg, urgent=True
        )
        assert should_escalate_resting_limit(
            sent_ts_ns=t0, now_ns=t0 + 750_000_000, step_index=0, cfg=cfg, urgent=True
        )
        # Entry: 2.0s (ignores urgent flag)
        assert not should_escalate_resting_limit(
            sent_ts_ns=t0,
            now_ns=t0 + 1_999_999_999,
            step_index=0,
            cfg=cfg,
            urgent=True,
            is_entry=True,
        )
        assert should_escalate_resting_limit(
            sent_ts_ns=t0,
            now_ns=t0 + 2_000_000_000,
            step_index=0,
            cfg=cfg,
            urgent=True,
            is_entry=True,
        )

    def test_monotonic_rollback_and_negative_sentinels(self) -> None:
        cfg = LimitLadderConfig()
        assert not should_escalate_resting_limit(
            sent_ts_ns=-1, now_ns=10_000_000_000, step_index=0, cfg=cfg
        )
        assert not should_escalate_resting_limit(
            sent_ts_ns=10_000_000_000, now_ns=9_999_999_999, step_index=0, cfg=cfg
        )
        assert not should_escalate_resting_limit(
            sent_ts_ns=10_000_000_000, now_ns=20_000_000_000, step_index=-1, cfg=cfg
        )

    def test_exhaustion_bounds_and_next_step(self) -> None:
        cfg_limit = LimitLadderConfig(allow_raw_market_fallback=False)
        cfg_mkt = LimitLadderConfig(allow_raw_market_fallback=True)
        t0 = 1_000_000_000
        t1 = t0 + 10_000_000_000

        # Exits without fallback stop at index 3
        assert should_escalate_resting_limit(sent_ts_ns=t0, now_ns=t1, step_index=2, cfg=cfg_limit)
        assert not should_escalate_resting_limit(
            sent_ts_ns=t0, now_ns=t1, step_index=3, cfg=cfg_limit
        )
        assert next_escalation_step(-2, cfg_limit) == 0
        assert next_escalation_step(0, cfg_limit) == 1
        assert next_escalation_step(2, cfg_limit) == 3
        assert next_escalation_step(3, cfg_limit) == 3

        # Exits with fallback allow one extra step to index 4 (MARKET)
        assert should_escalate_resting_limit(sent_ts_ns=t0, now_ns=t1, step_index=3, cfg=cfg_mkt)
        assert not should_escalate_resting_limit(
            sent_ts_ns=t0, now_ns=t1, step_index=4, cfg=cfg_mkt
        )
        assert next_escalation_step(3, cfg_mkt) == 4
        assert next_escalation_step(4, cfg_mkt) == 4

        # Entries always stop at len(entry_buffer_steps_bps) - 1 == 2
        assert should_escalate_resting_limit(
            sent_ts_ns=t0, now_ns=t1, step_index=1, cfg=cfg_mkt, is_entry=True
        )
        assert not should_escalate_resting_limit(
            sent_ts_ns=t0, now_ns=t1, step_index=2, cfg=cfg_mkt, is_entry=True
        )
        assert next_escalation_step(1, cfg_mkt, is_entry=True) == 2
        assert next_escalation_step(2, cfg_mkt, is_entry=True) == 2
