from __future__ import annotations

import importlib.util
import threading
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader import cli
from algotrader.broker import PaperBroker
from algotrader.broker_errors import BrokerTransientError
from algotrader.config import CostConfig, RiskConfig, StrategyConfig
from algotrader.decision_math import (
    compute_dynamic_buy_stop_preview,
    compute_midtrade_snapshot,
    compute_strangle_decision_card,
)
from algotrader.dynamic_entry import DynamicEntryConfig, WatchStatus
from algotrader.dynamic_pair import DynamicPairConfig, DynamicPairCoordinator, PairStatus
from algotrader.models import (
    ExitReason,
    IntentType,
    LegPosition,
    LegStatus,
    OptionType,
    OrderIntent,
    OrderType,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.reconcile import reconcile_full_broker_snapshot
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.state_store import reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str) -> ModuleType:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_startup_kill_switch_refuses_blind_squareoff_when_reconcile_needed(tmp_path: Path) -> None:
    ce, _ = make_test_contracts()
    kill_path = tmp_path / "KILL_SWITCH"
    kill_path.write_text("STOP", encoding="utf-8")
    brk = PaperBroker(CostConfig())
    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(),
            CostConfig(),
            RiskConfig(kill_switch_file=str(kill_path)),
        ),
        make_test_master(),
        brk,
    )
    runner._state = StrangleState(  # noqa: SLF001
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce, qty=20, status=LegStatus.OPEN, entry_price_paise=10_000, sl_order_id="SL1"
        ),
    )
    runner._reconcile_needed = True  # noqa: SLF001
    handled = cli._handle_startup_kill_switch(runner, threading.Event())  # noqa: SLF001
    assert handled is True
    assert runner.state.ce_leg is not None and runner.state.ce_leg.status is LegStatus.OPEN
    assert any("STARTUP_KILL_SWITCH_RECONCILE_NEEDED" in a for a in runner.health.alerts)


def test_dynamic_buy_stop_cancel_variety_restart_sync_and_cancel_retry() -> None:
    ce, pe = make_test_contracts()
    d_pair = DynamicPairConfig(
        entry=DynamicEntryConfig(
            rebound_bps=500, buy_limit_buffer_bps=200, min_entry_price_paise=500
        )
    )
    cfg = StrategyConfig(
        entry_mode="dynamic_buy_stop",
        dynamic_pair=d_pair,
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
    )
    # 1. StrangleEngine._squareoff_leg uses STOPLOSS / STOPLOSS_LIMIT for dynamic_buy_stop
    eng = StrangleEngine(cfg, CostConfig())
    st = StrangleState(
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce, qty=20, status=LegStatus.ENTRY_PENDING, entry_order_id="CE_BSL"
        ),
    )
    _, intents = eng.force_squareoff(st, ExitReason.KILL_SWITCH)
    assert len(intents) == 1
    assert intents[0].variety is OrderVariety.STOPLOSS
    assert intents[0].order_type is OrderType.STOPLOSS_LIMIT

    # 2. Failed CANCEL_ORDER in _handle_pair_write_error sets pending_cancel + enqueues retry
    runner = TradingSessionRunner(
        SessionConfig(date(2026, 12, 28), cfg, CostConfig(), RiskConfig()),
        make_test_master(),
        PaperBroker(CostConfig()),
    )
    coord = DynamicPairCoordinator(d_pair)
    pair = coord.start_pair(ce, pe, 20, 20, ce_ltp_paise=10_000, pe_ltp_paise=10_000)
    pair = coord.attach_order_id(pair, OptionType.CE, "CE_BSL")
    pair = coord.attach_order_id(pair, OptionType.PE, "PE_BSL")
    runner._pair_state = pair  # noqa: SLF001
    runner._state = StrangleState(  # noqa: SLF001
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce, qty=20, status=LegStatus.ENTRY_PENDING, entry_order_id="CE_BSL"
        ),
        pe_leg=LegPosition(
            contract=pe, qty=20, status=LegStatus.ENTRY_PENDING, entry_order_id="PE_BSL"
        ),
    )
    cancel_int = OrderIntent(
        IntentType.CANCEL_ORDER,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.STOPLOSS,
        OrderType.STOPLOSS_LIMIT,
        20,
        order_id="CE_BSL",
    )
    runner._handle_pair_write_error(  # noqa: SLF001
        cancel_int, BrokerTransientError("timeout"), 1_000_000, pair
    )
    assert runner._reconcile_needed is True  # noqa: SLF001
    assert runner.state.ce_leg is not None
    assert runner.state.ce_leg.pending_cancel_order_id == "CE_BSL"
    assert len(runner._pending) == 1  # noqa: SLF001

    # 3. _sync_pair_order_ids_from_state syncs filled CE leg into watch (ONE_FILLED_WAITING)
    runner._state = StrangleState(  # noqa: SLF001
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=10_000,
            entry_filled_qty=20,
            entry_order_id="CE_BSL",
        ),
        pe_leg=LegPosition(
            contract=pe, qty=20, status=LegStatus.ENTRY_PENDING, entry_order_id="PE_BSL"
        ),
    )
    runner._sync_pair_order_ids_from_state()  # noqa: SLF001
    assert runner._pair_state is not None  # noqa: SLF001
    assert runner._pair_state.status is PairStatus.ONE_FILLED_WAITING  # noqa: SLF001
    assert runner._pair_state.ce_watch.status is WatchStatus.FILLED  # noqa: SLF001
    assert runner._pair_state.ce_handed_off is True  # noqa: SLF001


def test_restart_clears_stuck_pending_cancel_and_drain_queue_drains_on_kill(
    tmp_path: Path,
) -> None:
    ce, pe = make_test_contracts()
    cfg = StrategyConfig(
        entry_order_type="LIMIT",
        exit_order_type="LIMIT",
        allow_raw_market_orders=False,
    )
    st = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-28",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.EXIT_PENDING,
            entry_price_paise=10_000,
            sl_order_id="SL1",
            pending_cancel_order_id="SL1",
            pending_cancel_sent_ns=12345,
        ),
    )
    rec, intents = reconcile_with_broker_snapshot(
        st,
        [{"orderid": "SL1", "status": "trigger pending", "filledshares": "0", "averageprice": "0"}],
        cfg,
        CostConfig(),
        reset_monotonic_timers=True,
    )
    assert rec.ce_leg is not None
    assert rec.ce_leg.pending_cancel_order_id is None
    assert any(i.intent_type is IntentType.CANCEL_ORDER and i.order_id == "SL1" for i in intents)

    # Flat-position reconcile preserves sl_order_id into closed exit_order_id
    flat_st = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-28",
        trades_today=1,
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=10_000,
            sl_order_id="SL_DONE",
            sl_tag="TJSL1",
        ),
    )
    flat_rec, _ = reconcile_full_broker_snapshot(
        flat_st,
        [
            {
                "orderid": "SL_DONE",
                "symboltoken": ce.token,
                "exchange": "BFO",
                "producttype": "INTRADAY",
                "transactiontype": "SELL",
                "status": "complete",
                "filledshares": "20",
                "averageprice": "90.00",
                "ordertag": "TJSL1",
            }
        ],
        [],
        [{"symboltoken": ce.token, "exchange": "BFO", "producttype": "INTRADAY", "netqty": "0"}],
        strategy_config=cfg,
        cost_config=CostConfig(),
        product_type="INTRADAY",
    )
    assert flat_rec.ce_leg is not None and flat_rec.ce_leg.exit_order_id == "SL_DONE"

    # drain_queue drains self._queue even while KILL_SWITCH is active
    kill_path = tmp_path / "KILL_SWITCH"
    kill_path.write_text("STOP", encoding="utf-8")
    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            cfg,
            CostConfig(),
            RiskConfig(kill_switch_file=str(kill_path)),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
    )
    runner.push_tick(Tick(pe.token, 11_111, 11_100, 11_120, 5_000_000_000, 34_000))
    runner.drain_queue(now_ist_sec=34_000)
    assert runner.tick_queue.empty()
    assert runner._quotes[pe.token].ltp_paise == 11_111  # noqa: SLF001


def test_wave_l_dynamic_preview_and_math_polish(tmp_path: Path) -> None:
    # Below-floor dip must not mutate lowest_seen or re-arm invalid stop
    cfg_hold = DynamicEntryConfig(
        min_entry_price_paise=800,
        cancel_on_floor_breach=False,
        rebound_bps=500,
        min_rebound_ticks=2,
    )
    steps_hold = compute_dynamic_buy_stop_preview(1_000, cfg_hold, dip_pcts=(0.0, 30.0, 10.0))
    assert steps_hold[1].low_ltp_paise == 1_000
    assert steps_hold[1].status == "HELD_BELOW_FLOOR"
    assert steps_hold[2].trigger_paise is not None and steps_hold[2].trigger_paise > 900

    cfg_cancel = DynamicEntryConfig(
        min_entry_price_paise=850,
        cancel_on_floor_breach=True,
        rebound_bps=500,
        min_rebound_ticks=2,
    )
    steps_unarmed = compute_dynamic_buy_stop_preview(1_000, cfg_cancel, dip_pcts=(20.0, 10.0))
    assert steps_unarmed[0].status == "BELOW_FLOOR"
    # Matches live dynamic_entry.py: unarmed floor breach stays WATCHING and arms on recovery.
    assert steps_unarmed[1].status == "ARMED" and steps_unarmed[1].trigger_paise is not None

    steps_armed = compute_dynamic_buy_stop_preview(1_000, cfg_cancel, dip_pcts=(0.0, 20.0, 10.0))
    assert steps_armed[0].status == "ARMED"
    assert steps_armed[1].status == "BELOW_FLOOR"
    assert steps_armed[2].status == "CANCELLED" and steps_armed[2].trigger_paise is None

    # Sub-1-bps sl_pct and trail_activate_pct rejected
    with pytest.raises(ValueError, match=r"\[1, 9999\] bps"):
        compute_strangle_decision_card(
            date(2026, 12, 28),
            8_000_000,
            8_050_000,
            7_950_000,
            20_000,
            20_000,
            1,
            20,
            CostConfig(),
            sl_pct=0.00004,
        )
    with pytest.raises(ValueError, match="1 bps"):
        compute_midtrade_snapshot(
            date(2026, 12, 28),
            20_000,
            20_000,
            20_000,
            20_000,
            20,
            20,
            CostConfig(),
            trail_activate_pct=0.00004,
        )

    # triage_log_scan still counts generic ALERT after a specific alert
    log_p = tmp_path / "t.log"
    log_p.write_text(
        "2026-12-28 09:20:00 WARNING r: ALERT MTM_STALE_QUOTE foo\n"
        "2026-12-28 09:21:00 WARNING r: ALERT CUSTOM_NOTE bar\n",
        encoding="utf-8",
    )
    triage_mod = _load_script("scripts/triage_log_scan.py")
    counts, _ = triage_mod.scan_log_alerts(log_p)
    assert counts["MTM_STALE_QUOTE"] == 1
    assert counts["ALERT"] == 1
