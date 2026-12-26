from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader import cli
from algotrader.broker import PaperBroker
from algotrader.broker_errors import BrokerRejectedError
from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.dynamic_entry import DynamicEntryConfig, WatchStatus
from algotrader.dynamic_pair import DynamicPairConfig
from algotrader.limit_ladder import LimitLadderConfig
from algotrader.models import (
    DepthLevel,
    ExitReason,
    IntentType,
    LegStatus,
    OptionType,
    OrderIntent,
    OrderStatus,
    OrderType,
    OrderVariety,
    Side,
    StranglePhase,
    Tick,
)
from algotrader.paper_sim import PaperSimConfig
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.state_store import JsonStateStore


def test_bfo14_full_limit_ladder_never_emits_market_under_reject_market_sim(
    tmp_path: Path,
) -> None:
    ce, pe = make_test_contracts()
    sim = PaperSimConfig(
        order_latency_ns=0,
        cancel_latency_ns=0,
        depth_book_enabled=True,
        require_trade_through_for_limit=True,
        validate_bfo_rules=True,
        reject_market_orders=True,
    )
    broker = PaperBroker(CostConfig(), sim_config=sim)
    # Direct raw MARKET order is rejected like BSE 'Market Order Out Of Range'.
    with pytest.raises(BrokerRejectedError, match="Market Order Out Of Range"):
        broker.submit_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                ce,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.MARKET,
                20,
            ),
            ts_ns=1_000,
        )

    ladder = LimitLadderConfig(
        buffer_steps_bps=(50, 200, 500, 1000),
        min_ticks=2,
        step_timeout_ns=1_000_000_000,
        urgent_step_timeout_ns=500_000_000,
        allow_raw_market_fallback=False,
    )
    cfg = StrategyConfig(
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
        limit_ladder=ladder,
        max_exit_retries=1,
    )
    kill_path = tmp_path / "KILL"
    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 15),
            cfg,
            CostConfig(),
            RiskConfig(kill_switch_file=str(kill_path)),
        ),
        make_test_master(),
        broker,
        JsonStateStore(tmp_path / "state.json"),
    )
    t0 = parse_ist_time_sec("09:21:00")
    runner.process_tick(Tick(ce.token, 10_000, 9_990, 10_010, 1_000_000_000, t0))
    runner.process_tick(Tick(pe.token, 10_000, 9_990, 10_010, 1_000_000_000, t0))
    runner.process_tick(Tick("99919000", 8_000_000, 0, 0, 1_000_000_000, t0))
    assert runner.state.phase is StranglePhase.ACTIVE_BOTH

    # Thin bid book @ 80.00 leaves marketable LIMIT exits resting unfilled on KILL_SWITCH.
    broker.update_depth(pe.token, (DepthLevel(8_000, 20),), ())
    kill_path.write_text("STOP\n", encoding="utf-8")
    runner.process_tick(
        Tick(ce.token, 10_000, 9_990, 10_010, 2_000_000_000, t0 + 1, bids=(DepthLevel(8_000, 20),))
    )
    assert runner.state.phase is StranglePhase.HALTED
    assert runner.state.ce_leg is not None and runner.state.ce_leg.exit_order_is_limit is True
    assert runner.state.ce_leg.status is LegStatus.EXIT_PENDING
    assert runner.state.ce_leg.exit_ladder_step == 0
    assert runner.state.ce_leg.exit_order_sent_ns == 2_000_000_000

    # Escalate step 0 -> 1 -> 2 -> 3 via cancel-replace WITHOUT hitting max_exit_retries=1!
    for step in (1, 2, 3):
        now_ns = 2_000_000_000 + step * 600_000_000
        st, esc = runner._engine.check_limit_order_escalations(runner.state, now_ns)
        assert len(esc) == 2 and all(i.intent_type is IntentType.CANCEL_ORDER for i in esc)
        runner._state = st
        runner._dispatch_resilient(st, esc, now_ns)
        assert runner.state.phase is StranglePhase.HALTED
        assert runner.state.ce_leg is not None
        assert runner.state.ce_leg.status is LegStatus.EXIT_PENDING
        assert runner.state.ce_leg.exit_ladder_step == step
        assert runner.state.ce_leg.exit_retries == 0

    # Provide executable bids at step 3 (10% buffer) -> both legs close cleanly!
    runner.process_tick(
        Tick(ce.token, 9_500, 9_500, 9_520, 4_500_000_000, t0 + 3, bids=(DepthLevel(9_500, 20),))
    )
    runner.process_tick(
        Tick(pe.token, 9_500, 9_500, 9_520, 4_500_000_000, t0 + 3, bids=(DepthLevel(9_500, 20),))
    )
    assert runner.state.ce_leg is not None and runner.state.ce_leg.status is LegStatus.CLOSED
    assert runner.state.pe_leg is not None and runner.state.pe_leg.status is LegStatus.CLOSED
    assert runner.state.ce_leg.exit_reason is ExitReason.KILL_SWITCH


def test_dynamic_buy_stop_pair_both_fill_and_orphan_unwind(tmp_path: Path) -> None:
    ce, pe = make_test_contracts()
    t0 = parse_ist_time_sec("09:21:00")
    pair_cfg = DynamicPairConfig(
        entry=DynamicEntryConfig(
            rebound_bps=500,
            buy_limit_buffer_bps=200,
            max_entry_price_paise=7_500,
            min_entry_price_paise=1_000,
            step_ticks=4,
            modify_cooldown_ns=0,
            entry_end_sec=parse_ist_time_sec("09:30:00"),
        ),
        pair_fill_timeout_sec=10,
    )
    cfg = StrategyConfig(entry_mode="dynamic_buy_stop", dynamic_pair=pair_cfg)
    store = JsonStateStore(tmp_path / "dyn_state.json")
    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 15),
            cfg,
            CostConfig(),
            RiskConfig(kill_switch_file=str(tmp_path / "KILL")),
        ),
        make_test_master(),
        PaperBroker(CostConfig(), sim_config=PaperSimConfig(validate_bfo_rules=True)),
        store,
    )
    # (a) Start dynamic pair -> both legs place BUY STOPLOSS_LIMIT below ceiling 75.00
    runner.process_tick(Tick(ce.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    runner.process_tick(Tick(pe.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    runner.process_tick(Tick("99919000", 8_000_000, 0, 0, 1_000_000_000, t0))
    assert runner.state.phase is StranglePhase.ENTERING
    assert runner._pair_state is not None
    assert runner._pair_state.ce_watch.status is WatchStatus.ORDER_RESTING
    assert runner._pair_state.pe_watch.status is WatchStatus.ORDER_RESTING

    # CE triggers at 63.00 and fills -> CE immediately gets protective SELL SL!
    runner.process_tick(Tick(ce.token, 6_350, 6_340, 6_360, 2_000_000_000, t0 + 1))
    assert runner.state.ce_leg is not None
    assert runner.state.ce_leg.status is LegStatus.OPEN
    assert runner.state.ce_leg.sl_order_id is not None

    # PE never fills -> pair_fill_timeout_sec=10 elapses -> PE cancels & CE ORPHAN_UNWINDS!
    runner.drain_queue(now_ist_sec=t0 + 15)
    assert runner.state.phase is StranglePhase.CLOSED
    assert runner.state.last_exit_reason is ExitReason.ORPHAN_UNWIND

    # (b) Second runner: both legs fill -> ACTIVE_BOTH
    r2 = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 15),
            cfg,
            CostConfig(),
            RiskConfig(kill_switch_file=str(tmp_path / "KILL2")),
        ),
        make_test_master(),
        PaperBroker(CostConfig(), sim_config=PaperSimConfig(validate_bfo_rules=True)),
        JsonStateStore(tmp_path / "dyn_state2.json"),
    )
    r2.process_tick(Tick(ce.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    r2.process_tick(Tick(pe.token, 6_000, 5_990, 6_010, 1_000_000_000, t0))
    r2.process_tick(Tick("99919000", 8_000_000, 0, 0, 1_000_000_000, t0))
    r2.process_tick(Tick(ce.token, 6_350, 6_340, 6_360, 2_000_000_000, t0 + 1))
    r2.process_tick(Tick(pe.token, 6_350, 6_340, 6_360, 2_500_000_000, t0 + 2))
    assert r2.state.phase is StranglePhase.ACTIVE_BOTH
    assert r2.state.ce_leg is not None and r2.state.ce_leg.sl_order_id is not None
    assert r2.state.pe_leg is not None and r2.state.pe_leg.sl_order_id is not None
    assert r2._pair_state is None


def test_cli_bfo_safe_limits_and_dynamic_buy_stop_flags() -> None:
    with pytest.raises(ValueError, match="allow_raw_market_orders=False"):
        StrategyConfig(allow_raw_market_orders=False)
    with pytest.raises(ValueError, match="dynamic_pair"):
        StrategyConfig(entry_mode="dynamic_buy_stop")

    args = cli.build_parser().parse_args(
        [
            "paper-live",
            "--bfo-safe-limits",
            "--sim-reject-market",
            "--entry-mode",
            "dynamic_buy_stop",
            "--dyn-max-entry-price-inr",
            "70",
            "--dyn-pair-fill-timeout-sec",
            "90",
        ]
    )
    s_cfg, _risk, _sizing, _mg = cli._build_session_configs(
        args, is_live=False, static_v4=None, static_v6=None
    )
    assert s_cfg.allow_raw_market_orders is False
    assert s_cfg.entry_order_type == "LIMIT" and s_cfg.exit_order_type == "LIMIT"
    assert s_cfg.entry_mode == "dynamic_buy_stop"
    assert s_cfg.dynamic_pair is not None
    assert s_cfg.dynamic_pair.entry.max_entry_price_paise == 7_000
    assert s_cfg.dynamic_pair.pair_fill_timeout_sec == 90
    assert OrderStatus.COMPLETE
