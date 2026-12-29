from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader import cli
from algotrader import runner as runner_mod
from algotrader.broker import PaperBroker, _redact_text, validate_bfo_order_intent
from algotrader.broker_errors import (
    BrokerAuthError,
    BrokerStaticIpError,
    BrokerTransientError,
    classify_broker_exception,
    classify_smartapi_response,
)
from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.dynamic_entry import DynamicBuyWatchEngine, DynamicEntryConfig, WatchStatus
from algotrader.models import (
    EntryQuotes,
    IntentType,
    OptionType,
    OrderIntent,
    OrderSlot,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    StranglePhase,
    Tick,
)
from algotrader.runner import MoveGateConfig, SessionConfig, TradingSessionRunner
from algotrader.runtime import install_signal_handlers, prevent_windows_sleep

_IST = timezone(timedelta(hours=5, minutes=30))


def test_bfo_validation_and_secret_redaction_expansion() -> None:
    ce, _ = make_test_contracts()
    with pytest.raises(ValueError, match="trigger=0"):
        validate_bfo_order_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                ce,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.MARKET,
                20,
                trigger_paise=5_000,
            )
        )
    with pytest.raises(ValueError, match="trigger_paise=0"):
        validate_bfo_order_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                ce,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.LIMIT,
                20,
                price_paise=5_000,
                trigger_paise=4_900,
            )
        )
    bad_sym = type(ce)(
        symbol="SENSEX26DEC80000PE",
        token=ce.token,
        expiry=ce.expiry,
        strike_paise=ce.strike_paise,
        option_type=OptionType.CE,
        lot_size=ce.lot_size,
        tick_size_paise=ce.tick_size_paise,
        exchange=ce.exchange,
        freeze_qty=ce.freeze_qty,
    )
    with pytest.raises(ValueError, match="mismatches option_type"):
        validate_bfo_order_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                bad_sym,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.MARKET,
                20,
            )
        )

    assert "secret123" not in _redact_text("Authorization: Basic secret123")
    assert "my secret key" not in _redact_text('api_key="my secret key"')
    assert "sid=abc" not in _redact_text("Set-Cookie: sid=abc; HttpOnly")
    assert "tok999" not in _redact_text("Bearer tok999")

    err_resp = classify_smartapi_response(
        {"errorcode": "AB1010", "message": "Authorization: Bearer superjwt pin=9876"},
        "orderBook",
    )
    assert "superjwt" not in str(err_resp) and "9876" not in str(err_resp)
    err_exc = classify_broker_exception(
        RuntimeError("api_key='TOP SECRET'"), "fetch", is_write=False
    )
    assert "TOP SECRET" not in str(err_exc)


def test_dynamic_entry_freeze_qty_and_terminal_attach_guard() -> None:
    ce, _ = make_test_contracts()
    eng = DynamicBuyWatchEngine(DynamicEntryConfig())
    with pytest.raises(ValueError, match="freeze_qty"):
        eng.start_watch(ce, ce.freeze_qty + ce.lot_size, initial_ltp_paise=5_000)

    w = eng.start_watch(ce, ce.lot_size, initial_ltp_paise=5_000)
    w_cancel, _ = eng.force_cancel(w)
    assert w_cancel.status is WatchStatus.CANCELLED
    assert eng.attach_order_id(w_cancel, "LATE_OID") == w_cancel

    w_exp, _ = eng.force_cancel(w, expired=True)
    assert w_exp.status is WatchStatus.EXPIRED
    assert eng.attach_order_id(w_exp, "LATE_OID") == w_exp


def test_strategy_zero_bid_rest_fallback_gap_guard_and_cost_rounds_up() -> None:
    ce, pe = make_test_contracts()
    t0 = parse_ist_time_sec("09:21:00")
    cfg = StrategyConfig(sl_fill_grace_ns=5_000_000_000, move_winner_sl_to_cost=True)
    eng = __import__("algotrader.strategy", fromlist=["StrangleEngine"]).StrangleEngine(
        cfg, CostConfig()
    )
    st = eng.initial_state("2026-12-28")
    st, _ = eng.request_entry(
        st,
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 10_002, 10_000, 10_005, 1_000, t0),
            Tick(pe.token, 10_002, 10_000, 10_005, 1_000, t0),
            8_000_000,
        ),
    )
    st = eng.attach_order_id(st, OptionType.CE, "E1")
    st = eng.attach_order_id(st, OptionType.PE, "E2")
    st, _ = eng.on_order_update(
        st, OrderUpdate("E1", ce.token, OrderStatus.COMPLETE, 20, 10_002, 2_000)
    )
    st, _ = eng.on_order_update(
        st, OrderUpdate("E2", pe.token, OrderStatus.COMPLETE, 20, 10_002, 2_000)
    )
    st = eng.attach_order_id(st, OptionType.CE, "SL1", OrderSlot.SL)
    st = eng.attach_order_id(st, OptionType.PE, "SL2", OrderSlot.SL)
    eng.record_tick_ltp(pe.token, 15_000)

    # Crash arms sl_breached_ts_ns
    st, _ = eng.on_option_tick(st, Tick(ce.token, 4_500, 4_400, 4_600, 10_000_000, t0 + 1))
    assert st.ce_leg is not None and st.ce_leg.sl_breached_ts_ns == 10_000_000

    # Zero-bid tick must NOT clear armed breach timer
    st, _ = eng.on_option_tick(st, Tick(ce.token, 6_000, 0, 6_050, 11_000_000, t0 + 2))
    assert st.ce_leg is not None and st.ce_leg.sl_breached_ts_ns == 10_000_000

    # REST fallback tick must NOT clear armed breach timer
    st, _ = eng.on_option_tick(
        st, Tick(ce.token, 6_000, 5_900, 6_100, 12_000_000, t0 + 3, is_rest_fallback=True)
    )
    assert st.ce_leg is not None and st.ce_leg.sl_breached_ts_ns == 10_000_000

    # Live positive bid recovery clears breach timer
    st, _ = eng.on_option_tick(st, Tick(ce.token, 6_000, 5_900, 6_100, 13_000_000, t0 + 4))
    assert st.ce_leg is not None and st.ce_leg.sl_breached_ts_ns == -1

    # BFO-20: CE closes -> PE move-to-cost rounds 10_002 UP to 10_005 (never down to 10_000!)
    st, ints = eng.on_order_update(
        st,
        OrderUpdate(
            "SL1", ce.token, OrderStatus.COMPLETE, 20, 5_000, 14_000_000, OrderVariety.STOPLOSS
        ),
    )
    assert ints and ints[0].intent_type is IntentType.MODIFY_SL
    assert ints[0].trigger_paise == 10_005


def test_signal_handler_async_safe_and_prevent_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes
    import types

    calls: list[int] = []
    if hasattr(ctypes, "windll"):
        monkeypatch.setattr(
            ctypes.windll.kernel32,
            "SetThreadExecutionState",
            lambda flags: (calls.append(int(flags)), 1)[1],
        )
    else:
        fake_k32 = types.SimpleNamespace(
            SetThreadExecutionState=lambda flags: (calls.append(int(flags)), 1)[1]
        )
        monkeypatch.setattr(
            ctypes, "windll", types.SimpleNamespace(kernel32=fake_k32), raising=False
        )
    with prevent_windows_sleep():
        pass
    assert len(calls) in (0, 2)

    logged: list[str] = []
    monkeypatch.setattr(logging.getLogger("algotrader.runtime"), "warning", logged.append)
    ev = threading.Event()
    restore = install_signal_handlers(ev)
    try:
        import signal

        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        handler(signal.SIGINT, None)
        assert ev.is_set()
        assert logged == []
    finally:
        restore()


def test_runner_drain_static_ip_and_move_gate_score_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ce, _ = make_test_contracts()
    calls: list[str] = []

    class _StaticFailBroker(PaperBroker):
        def submit_intent(self, intent: OrderIntent, ts_ns: int) -> list[OrderUpdate]:
            calls.append(intent.intent_type.value)
            raise BrokerStaticIpError("IP mismatch")

    r = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 28),
            StrategyConfig(),
            CostConfig(),
            RiskConfig(kill_switch_file=str(tmp_path / "KILL")),
        ),
        make_test_master(),
        _StaticFailBroker(CostConfig()),
    )
    sl_intent = OrderIntent(
        IntentType.PLACE_SL,
        OptionType.CE,
        ce,
        Side.SELL,
        OrderVariety.STOPLOSS,
        OrderType.STOPLOSS_LIMIT,
        20,
        price_paise=4_500,
        trigger_paise=5_000,
    )
    r._pending.enqueue(sl_intent, 0)
    # No leg open -> skipped cleanly without sending PLACE_SL
    r._drain_pending_intents(now_ns=10_000_000_000)
    assert calls == [] and len(r._pending) == 0

    # With an OPEN leg lacking SL, BrokerStaticIpError must NOT be re-enqueued
    st = r._state
    st = r._engine.initial_state("2026-12-28")
    _, pe = make_test_contracts()
    t0 = parse_ist_time_sec("09:21:00")
    st, _ = r._engine.request_entry(
        st,
        EntryQuotes(
            ce,
            pe,
            Tick(ce.token, 10_000, 9_990, 10_010, 1, t0),
            Tick(pe.token, 10_000, 9_990, 10_010, 1, t0),
            8_000_000,
        ),
    )
    st = r._engine.attach_order_id(st, OptionType.CE, "E1")
    st = r._engine.attach_order_id(st, OptionType.PE, "E2")
    st, _ = r._engine.on_order_update(
        st, OrderUpdate("E1", ce.token, OrderStatus.COMPLETE, 20, 10_000, 2)
    )
    st, _ = r._engine.on_order_update(
        st, OrderUpdate("E2", pe.token, OrderStatus.COMPLETE, 20, 10_000, 2)
    )
    r._state = st
    r._pending.enqueue(sl_intent, 0)
    r._drain_pending_intents(now_ns=10_000_000_000)
    assert calls == ["PLACE_SL"] and len(r._pending) == 0

    # SCORE_FAILED path in MoveGate
    hist_csv = tmp_path / "sensex_5m.csv"
    lines = ["timestamp,open,high,low,close,volume"]
    start = date(2025, 1, 6)
    for off in range(420):
        d = start + timedelta(days=off)
        if d.weekday() >= 5:
            continue
        for k in range(75):
            hh, mm = divmod(9 * 60 + 15 + k * 5, 60)
            ts = datetime(d.year, d.month, d.day, hh, mm, tzinfo=_IST).isoformat()
            lines.append(f"{ts},80000,80100,79900,80050,0")
    hist_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise ValueError("synthetic score boom")

    monkeypatch.setattr(runner_mod, "score_prepared_gate", _boom)
    r2 = TradingSessionRunner(
        SessionConfig(
            date(2026, 3, 2),
            StrategyConfig(),
            CostConfig(),
            RiskConfig(kill_switch_file=str(tmp_path / "KILL2")),
            move_gate=MoveGateConfig(
                history_csv=str(hist_csv), fail_open=False, or5_max_tick_gap_sec=300
            ),
        ),
        make_test_master(),
        PaperBroker(CostConfig()),
    )
    r2.process_tick(Tick("99919000", 8_000_000, 0, 0, 1_000, parse_ist_time_sec("09:15:02")))
    r2.process_tick(Tick("99919000", 8_003_000, 0, 0, 1_500, parse_ist_time_sec("09:16:30")))
    r2.process_tick(Tick("99919000", 8_005_000, 0, 0, 2_000, parse_ist_time_sec("09:20:05")))
    assert r2.gate_decision is not None
    assert r2.gate_decision.reason == "SCORE_FAILED"
    assert r2.gate_decision.allow_trade is False
    assert r2.state.phase is StranglePhase.IDLE


def test_cli_fetch_ltp_retry_static_ip_and_scheduler_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"ltp": 0, "refresh": 0}

    class _FakeFeed:
        def fetch_ltp_paise(self, _e: str, _s: str, _t: str) -> int:
            calls["ltp"] += 1
            if calls["ltp"] == 1:
                raise BrokerAuthError("expired")
            if calls["ltp"] == 2:
                raise BrokerTransientError("502")
            return 8_200_000

        def refresh_session(self) -> bool:
            calls["refresh"] += 1
            raise RuntimeError("refresh blip")

    ev = threading.Event()
    orig_wait = ev.wait
    ev.wait = lambda _timeout=None: False  # type: ignore[method-assign]
    assert (
        cli._fetch_ltp_with_retry(cast(Any, _FakeFeed()), "BSE", "SENSEX", "99919000", ev)
        == 8_200_000
    )
    assert calls == {"ltp": 3, "refresh": 1}
    ev.wait = orig_wait  # type: ignore[method-assign]

    class _StaticIpFeed:
        def __init__(self) -> None:
            self.n = 0

        def fetch_ltp_paise(self, _e: str, _s: str, _t: str) -> int:
            self.n += 1
            raise BrokerStaticIpError("wrong ip")

    sf = _StaticIpFeed()
    with pytest.raises(BrokerStaticIpError):
        cli._fetch_ltp_with_retry(cast(Any, sf), "BSE", "SENSEX", "99919000", threading.Event())
    assert sf.n == 1

    # PowerShell scheduler rejects invalid 24h time (25:99)
    repo_root = Path(__file__).resolve().parent.parent
    ps_exe = shutil.which("powershell")
    assert ps_exe is not None
    ps_res = subprocess.run(  # noqa: S603 — fixed PowerShell executable and local script path
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(repo_root / "scripts" / "setup-laptop-scheduler.ps1"),
            "-PreflightTime",
            "25:99",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ps_res.returncode != 0

    # fetch_sensex_history refuses empty overwrite of non-empty CSV
    monkeypatch.syspath_prepend(str(repo_root / "scripts"))
    import fetch_sensex_history as fsh

    existing = tmp_path / "hist.csv"
    existing.write_text(
        "timestamp,open,high,low,close,volume\n2026-01-01T09:15:00+05:30,1,2,1,2,0\n",
        encoding="utf-8",
    )
    loaded = fsh._load_existing_rows(existing)
    assert len(loaded) == 1
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        fsh._write_history_csv_atomic(existing, {})
