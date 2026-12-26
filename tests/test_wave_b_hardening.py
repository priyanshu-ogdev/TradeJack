from __future__ import annotations

import threading
import time
from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest
from conftest import make_test_contracts, make_test_master

from algotrader import cli
from algotrader.broker import SmartAPIBroker, SmartAPIDeps
from algotrader.broker_errors import BrokerAmbiguousOrderError, BrokerAuthError
from algotrader.config import BrokerConfig, CostConfig, RiskConfig, StrategyConfig
from algotrader.models import (
    ExitReason,
    IntentType,
    LegPosition,
    LegStatus,
    OptionType,
    OrderIntent,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.reconcile import reconcile_full_broker_snapshot
from algotrader.risk_guard import (
    DailyRiskGuard,
    TokenBucketRateLimiter,
    verify_static_ip,
    verify_static_ipv6,
)
from algotrader.runner import SessionConfig, TradingSessionRunner
from algotrader.state_store import reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine


def test_sec_04_05_16_global_ip_refresh_static_ip_and_ws_allowlist() -> None:
    with pytest.raises(PermissionError, match="globally routable"):
        verify_static_ip("127.0.0.1", "127.0.0.1", require_for_live=True)
    with pytest.raises(PermissionError, match="globally routable"):
        verify_static_ipv6("::1", "::1", require_for_live=True)

    ip_now = ["203.0.113.10"]

    class _LoginClient:
        logins = 0

        def generateSession(self, *_args: object) -> dict[str, object]:
            self.logins += 1
            return {"status": True, "data": {"jwtToken": "JWT", "refreshToken": "REF"}}

        def getfeedToken(self) -> str:
            return "FEED"

    cli_obj = _LoginClient()
    broker = SmartAPIBroker(
        BrokerConfig(api_key="k", client_code="c", pin="1", totp_secret="s"),
        RiskConfig(expected_static_ipv4="203.0.113.10", require_static_ip_for_live=True),
        TokenBucketRateLimiter(8),
        deps=SmartAPIDeps(
            smart_client=cast(Any, cli_obj),
            totp_provider=lambda _s: "123456",
            ip_fetcher=lambda: ip_now[0],
        ),
    )
    broker.connect()
    # SEC-04: refresh_session must re-check static IP before transmitting credentials!
    ip_now[0] = "198.51.100.99"
    with pytest.raises(PermissionError):
        broker.refresh_session(force=True)
    assert cli_obj.logins == 1

    # SEC-05: reject untrusted WS hostname and CRLF header values.
    class _BadHostWs:
        ROOT_URI = "wss://evil.example.com/smart-stream"
        HEART_BEAT_INTERVAL = 10

    with pytest.raises(ValueError, match="untrusted WebSocket"):
        broker._connect_verified_ws(cast(Any, _BadHostWs()))

    bad_hdr_broker = SmartAPIBroker(
        BrokerConfig(api_key="k\r\ninjected", client_code="c", pin="1", totp_secret="s"),
        RiskConfig(require_static_ip_for_live=False),
        TokenBucketRateLimiter(8),
    )
    bad_hdr_broker._jwt_token = "J"
    bad_hdr_broker._feed_token = "F"  # noqa: S105

    class _OkHostWs:
        ROOT_URI = "wss://smartapisocket.angelone.in/smart-stream"
        HEART_BEAT_INTERVAL = 10

    with pytest.raises(ValueError, match="control characters"):
        bad_hdr_broker._connect_verified_ws(cast(Any, _OkHostWs()))


def test_sec_09_kill_switch_atomic_write_and_bfo_10_11_13(tmp_path: Path) -> None:
    kill_path = tmp_path / "KILL_SWITCH"
    guard = DailyRiskGuard(RiskConfig(kill_switch_file=str(kill_path)))
    guard.trigger_kill_switch()
    assert kill_path.read_text(encoding="utf-8") == "STOP\n"
    assert guard.is_kill_switch_active(force=True)

    ce, pe = make_test_contracts()
    engine = StrangleEngine(StrategyConfig(), CostConfig())

    # BFO-11: stale filled_qty=0 CANCELLED entry must NOT abandon entry_filled_qty=20 live leg.
    entry_state = StrangleState(
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=40,
            status=LegStatus.ENTRY_PENDING,
            entry_order_id="E1",
            entry_filled_qty=20,
            entry_filled_value_paise=100_000,
        ),
        pe_leg=LegPosition(contract=pe, qty=40, status=LegStatus.OPEN, sl_order_id="SL2"),
    )
    out, intents = engine.on_order_update(
        entry_state, OrderUpdate("E1", ce.token, OrderStatus.CANCELLED, 0, 0, 1_000)
    )
    assert out.ce_leg is not None and out.ce_leg.status is LegStatus.OPEN
    assert out.ce_leg.qty == 20
    assert any(i.intent_type is IntentType.PLACE_SL and i.qty == 20 for i in intents)

    # BFO-13: force_squareoff keeps ambiguous ENTRY_PENDING (entry_order_id=None) open for sync.
    amb_state = StrangleState(
        phase=StranglePhase.ENTERING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(contract=ce, qty=20, status=LegStatus.ENTRY_PENDING),
        pe_leg=LegPosition(contract=pe, qty=20, status=LegStatus.CLOSED),
    )
    sq_out, _ = engine.force_squareoff(amb_state, ExitReason.TIME_SQUAREOFF)
    assert sq_out.ce_leg is not None and sq_out.ce_leg.status is LegStatus.ENTRY_PENDING
    assert sq_out.ce_leg.exit_reason is ExitReason.TIME_SQUAREOFF

    # BFO-10: partial COMPLETE with remaining qty immediately emits PLACE_SL (or EXIT_MARKET).
    open_state = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=40,
            status=LegStatus.OPEN,
            entry_price_paise=5_000,
            sl_order_id="SL1",
            sl_trigger_paise=2_500,
            sl_limit_paise=2_250,
        ),
        pe_leg=LegPosition(contract=pe, qty=40, status=LegStatus.OPEN, sl_order_id="SL2"),
    )
    rem_state, rem_intents = engine.on_order_update(
        open_state, OrderUpdate("SL1", ce.token, OrderStatus.COMPLETE, 20, 4_000, 2_000)
    )
    assert rem_state.ce_leg is not None and rem_state.ce_leg.qty == 20
    assert any(i.intent_type is IntentType.PLACE_SL and i.qty == 20 for i in rem_intents)


def test_res_10_11_12_19_reconcile_timers_flat_cancel_and_sl_correlation() -> None:
    ce, pe = make_test_contracts()
    st = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.EXIT_PENDING,
            entry_price_paise=5_000,
            sl_order_id="SL1",
            exit_order_id="EX1",
            exit_order_is_limit=True,
            pending_cancel_order_id="SL1",
            pending_cancel_sent_ns=123_456,
            sl_breached_ts_ns=999_000,
            exit_reason=ExitReason.MANUAL,
        ),
        pe_leg=LegPosition(
            contract=pe,
            qty=20,
            status=LegStatus.OPEN,
            entry_price_paise=5_000,
            sl_order_id="SL2",
        ),
        entry_ts_ns=50_000,
    )
    # RES-10: periodic reconcile preserves monotonic timers when reset_monotonic_timers=False.
    rec, _ = reconcile_with_broker_snapshot(st, [], reset_monotonic_timers=False)
    assert rec.entry_ts_ns == 50_000
    assert rec.ce_leg is not None and rec.ce_leg.pending_cancel_sent_ns == 123_456
    assert rec.ce_leg.sl_breached_ts_ns == 999_000

    # RES-11: flat CE still emits CANCEL_ORDER for SL1 + LIMIT EX1 even when PE halts!
    halted, flat_intents = reconcile_full_broker_snapshot(
        st,
        [
            {
                "orderid": "M1",
                "symboltoken": ce.token,
                "transactiontype": "SELL",
                "status": "complete",
                "filledshares": "20",
                "averageprice": "60.00",
            }
        ],
        [],
        [
            {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": ce.token, "netqty": "0"},
            {"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": pe.token, "netqty": "10"},
        ],
    )
    assert halted.phase is StranglePhase.HALTED
    assert {i.order_id for i in flat_intents} == {"SL1", "EX1"}

    # RES-12: correlate missing sl_order_id even while leg is EXIT_PENDING.
    ex_no_sl = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.EXIT_PENDING,
            sl_tag="TJ15CS1",
            entry_price_paise=5_000,
        ),
        pe_leg=LegPosition(contract=pe, qty=20, status=LegStatus.CLOSED),
    )
    _, rep = reconcile_full_broker_snapshot(
        ex_no_sl,
        [
            {
                "orderid": "ORPHAN_SL",
                "symboltoken": ce.token,
                "transactiontype": "SELL",
                "variety": "STOPLOSS",
                "ordertag": "TJ15CS1",
                "status": "trigger pending",
                "filledshares": "0",
            }
        ],
        [],
        [{"exchange": "BFO", "producttype": "INTRADAY", "symboltoken": ce.token, "netqty": "20"}],
    )
    assert any(i.intent_type is IntentType.CANCEL_ORDER and i.order_id == "ORPHAN_SL" for i in rep)


def test_bfo_12_and_lnk_02_03_05_cli_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ce, pe = make_test_contracts()
    master = make_test_master()

    class _DummyBroker:
        is_connected = True
        last_order_id = None

        def connect(self) -> None:
            return None

        def disconnect(self) -> None:
            return None

        def on_tick(self, tick: Tick) -> list[OrderUpdate]:
            return []

        def submit_intent(self, intent: OrderIntent, ts_ns: int = 0) -> list[OrderUpdate]:
            raise BrokerAmbiguousOrderError("timeout on modify")

        def fetch_order_book(self) -> list[dict[str, object]]:
            return []

        def poll_order_updates(self, order_ids: Any) -> list[OrderUpdate]:
            return []

    runner = TradingSessionRunner(
        SessionConfig(
            trade_date=date(2026, 12, 15),
            strategy=StrategyConfig(),
            costs=CostConfig(),
            risk=RiskConfig(kill_switch_file=str(tmp_path / "k")),
            enforce_market_hours=False,
        ),
        master,
        cast(Any, _DummyBroker()),
    )
    prev_ce = LegPosition(
        contract=ce, qty=20, status=LegStatus.OPEN, sl_order_id="SL1", sl_trigger_paise=2_500
    )
    cur_state = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce, qty=20, status=LegStatus.OPEN, sl_order_id="SL1", sl_trigger_paise=3_000
        ),
        pe_leg=LegPosition(contract=pe, qty=20, status=LegStatus.OPEN, sl_order_id="SL2"),
    )
    runner._handle_dispatch_failure(
        OrderIntent(
            IntentType.MODIFY_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=2_700,
            trigger_paise=3_000,
            order_id="SL1",
        ),
        BrokerAmbiguousOrderError("timeout"),
        1_000,
        {OptionType.CE: prev_ce},
    )
    assert runner._reconcile_needed is True
    assert runner.health.ambiguous_orders == 1

    # Auth error on MODIFY_SL refreshes auth & keeps runner alive.
    runner._state = cur_state
    runner._handle_dispatch_failure(
        OrderIntent(
            IntentType.MODIFY_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=2_700,
            trigger_paise=3_000,
            order_id="SL1",
        ),
        BrokerAuthError("AG8001"),
        2_000,
        {OptionType.CE: prev_ce},
    )
    assert runner.state.ce_leg is not None and runner.state.ce_leg.sl_trigger_paise == 2_500

    # LNK-03 & LNK-05: CLI rejects --allow-reentry with --max-trades 1, negative/mutex capital.
    base_args = cli.build_parser().parse_args(
        ["trade", "--mode", "paper", "--allow-reentry", "--max-trades", "1"]
    )
    with pytest.raises(ValueError, match="max-trades >= 2"):
        cli._build_session_configs(base_args, is_live=False, static_v4=None, static_v6=None)

    neg_cap = cli.build_parser().parse_args(["trade", "--mode", "paper", "--capital-inr", "-100"])
    with pytest.raises(ValueError, match="capital-inr"):
        cli._build_session_configs(neg_cap, is_live=False, static_v4=None, static_v6=None)

    both_cap = cli.build_parser().parse_args(
        ["trade", "--mode", "paper", "--capital-inr", "10000", "--use-rms-cash"]
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        cli._build_session_configs(both_cap, is_live=False, static_v4=None, static_v6=None)

    # LNK-02: _run_status handles ConnectionError from fetch_public_ipv4 without crashing.
    for key in (
        "ANGEL_API_KEY",
        "ANGEL_CLIENT_CODE",
        "ANGEL_PIN",
        "ANGEL_TOTP_SECRET",
        "ANGEL_STATIC_IPV4",
        "ANGEL_STATIC_IPV6",
        "ANGEL_USE_IPV6_ENDPOINT",
    ):
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / "t.env"
    env_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(cli, "fetch_public_ipv4", lambda: (_ for _ in ()).throw(ConnectionError()))
    monkeypatch.setattr(cli, "fetch_public_ipv6", lambda: None)
    assert cli.main(["status", "--env-file", str(env_file)]) == 1
    out_status = capsys.readouterr().out
    assert "ipv4=NONE" in out_status and "status=INCOMPLETE" in out_status

    # RES-17: _drain_exit_pending_grace uses time.sleep instead of instant stop_event.wait().
    sleeps: list[float] = []
    fake_t = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: fake_t[0])

    def _fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        fake_t[0] += sec

    monkeypatch.setattr(time, "sleep", _fake_sleep)
    stop = threading.Event()
    stop.set()
    monkeypatch.setattr(cli, "_EXIT_PENDING_GRACE_SEC", 0.25)
    runner._state = StrangleState(
        phase=StranglePhase.EXITING,
        trade_date="2026-12-15",
        ce_leg=LegPosition(contract=ce, qty=20, status=LegStatus.EXIT_PENDING, exit_order_id="EX1"),
        pe_leg=LegPosition(contract=pe, qty=20, status=LegStatus.CLOSED),
    )
    cli._drain_exit_pending_grace(runner, stop)
    assert sleeps and all(s == 0.2 for s in sleeps)
