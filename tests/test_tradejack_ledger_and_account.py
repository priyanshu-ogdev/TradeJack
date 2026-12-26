from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_test_contracts

from algotrader import cli
from algotrader.broker import SmartAPIBroker, SmartAPIDeps
from algotrader.config import BrokerConfig, CostConfig, RiskConfig
from algotrader.costs import compute_order_charges_breakdown
from algotrader.ledger import TradeLedger, indian_financial_year
from algotrader.models import (
    ExitReason,
    LegPosition,
    LegStatus,
    Side,
    StranglePhase,
    StrangleState,
)
from algotrader.risk_guard import TokenBucketRateLimiter


def test_charge_breakdown_matches_itemized_sum() -> None:
    cfg = CostConfig()
    buy_bd = compute_order_charges_breakdown(Side.BUY, turnover_paise=1_000_000, config=cfg)
    sell_bd = compute_order_charges_breakdown(Side.SELL, turnover_paise=1_000_000, config=cfg)

    assert buy_bd.stt_paise == 0
    assert buy_bd.stamp_duty_paise > 0
    assert sell_bd.stt_paise > 0
    assert sell_bd.stamp_duty_paise == 0
    assert buy_bd.total_paise == (
        buy_bd.brokerage_paise
        + buy_bd.stt_paise
        + buy_bd.exchange_fee_paise
        + buy_bd.sebi_fee_paise
        + buy_bd.stamp_duty_paise
        + buy_bd.gst_paise
    )
    assert sell_bd.total_paise > buy_bd.total_paise


def test_indian_financial_year_helper() -> None:
    assert indian_financial_year("2026-12-25") == "FY2026-27"
    assert indian_financial_year("2027-03-31") == "FY2026-27"
    assert indian_financial_year("2027-04-01") == "FY2027-28"
    assert indian_financial_year("2026-01-15") == "FY2025-26"


def test_trade_ledger_icai_turnover_and_csv_export(tmp_path: Path) -> None:
    ce, pe = make_test_contracts()
    ledger_path = tmp_path / "tradejack_ledger.jsonl"
    ledger = TradeLedger(ledger_path)
    costs = CostConfig()

    # Day 1: CE lost Rs 1,000 (-100,000p), PE gained Rs 3,000 (+300,000p)
    state = StrangleState(
        phase=StranglePhase.CLOSED,
        trade_date="2026-12-25",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.CLOSED,
            entry_order_id="E1",
            exit_order_id="SL1",
            entry_price_paise=10_000,
            exit_price_paise=5_000,
            exit_reason=ExitReason.STOP_LOSS,
        ),
        pe_leg=LegPosition(
            contract=pe,
            qty=20,
            status=LegStatus.CLOSED,
            entry_order_id="E2",
            exit_order_id="TP2",
            entry_price_paise=10_000,
            exit_price_paise=25_000,
            exit_reason=ExitReason.TARGET_PROFIT,
        ),
    )
    recorded = ledger.record_strangle_state(state, costs, mode="PAPER", strategy_tag="TJ_STRANGLE")
    assert len(recorded) == 2

    summary = ledger.summarize_fy("FY2026-27")
    assert summary.total_legs == 2
    assert summary.gross_pnl_paise == 200_000  # +300k - 100k
    assert summary.abs_pnl_turnover_paise == 400_000  # |300k| + |-100k|
    assert summary.option_sell_premium_paise == 600_000  # 20*5000 + 20*25000
    assert summary.total_charges_paise > 0
    assert summary.net_pnl_paise == summary.gross_pnl_paise - summary.total_charges_paise

    csv_path = tmp_path / "fy26_27.csv"
    ledger.export_csv(csv_path, fy="FY2026-27")
    text = csv_path.read_text(encoding="utf-8")
    assert "abs_pnl_turnover_paise" in text
    assert "SENSEX26D1780500CE" in text
    assert "TJ_STRANGLE" in text


def test_smartapi_account_funds_positions_and_holdings() -> None:
    class _AccountFakeClient:
        def generateSession(self, client_code: str, pin: str, totp: str) -> dict[str, object]:
            del client_code, pin, totp
            return {"status": True, "data": {"jwtToken": "JWT", "refreshToken": "REF"}}

        def getfeedToken(self) -> str:
            return "FEED"

        def placeOrder(self, params: dict[str, str]) -> str:
            del params
            return "ORD_1"

        def modifyOrder(self, params: dict[str, str]) -> dict[str, object]:
            del params
            return {"status": True}

        def cancelOrder(self, order_id: str, variety: str) -> dict[str, object]:
            del order_id, variety
            return {"status": True}

        def orderBook(self) -> dict[str, object]:
            return {"status": True, "data": [{"orderid": "ORD_1", "status": "complete"}]}

        def tradeBook(self) -> dict[str, object]:
            return {"status": True, "data": [{"tradeid": "T_1"}]}

        def rmsLimit(self) -> dict[str, object]:
            return {
                "status": True,
                "data": {
                    "net": "25000.50",
                    "availablecash": "20000.25",
                    "utiliseddebits": "5000.00",
                },
            }

        def position(self) -> dict[str, object]:
            return {"status": True, "data": [{"tradingsymbol": "SENSEX26D2482000CE"}]}

        def holding(self) -> dict[str, object]:
            return {"status": True, "data": [{"tradingsymbol": "TATAPOWER-EQ"}]}

        def ltpData(self, exchange: str, tradingsymbol: str, symboltoken: str) -> dict[str, object]:
            del exchange, tradingsymbol, symboltoken
            return {"status": True, "data": {"ltp": 82179.20}}

        def terminateSession(self, client_code: str) -> dict[str, object]:
            del client_code
            return {"status": True}

    cfg = BrokerConfig(api_key="KEY", client_code="TJDEMO01", pin="1234", totp_secret="SECRET")
    risk = RiskConfig(expected_static_ipv4="203.0.113.10", require_static_ip_for_live=True)
    broker = SmartAPIBroker(
        cfg,
        risk,
        TokenBucketRateLimiter(8),
        SmartAPIDeps(_AccountFakeClient(), lambda _s: "123456", lambda: "203.0.113.10"),
    )
    broker.connect()

    funds = broker.fetch_funds()
    assert funds.net_available_paise == 2_500_050
    assert funds.available_cash_paise == 2_000_025
    assert funds.utilized_margin_paise == 500_000
    assert len(broker.fetch_positions()) == 1
    assert len(broker.fetch_holdings()) == 1
    assert len(broker.fetch_trade_book()) == 1
    ok, ip = broker.check_static_ip_status()
    assert ok is True and ip == "203.0.113.10"


def test_dual_stack_ipv6_validation_and_env_loader(tmp_path: Path) -> None:
    from algotrader.config import load_broker_config_from_env, load_static_ips_from_env
    from algotrader.risk_guard import verify_static_ipv6

    v6 = "2606:2800:220:1:248:1893:25c8:1946"
    verify_static_ipv6(v6, v6, require_for_live=True)
    with pytest.raises(PermissionError, match="Static IPv6 mismatch"):
        verify_static_ipv6(v6, "2606:2800:220:1:248:1893:25c8:1", require_for_live=True)
    with pytest.raises(PermissionError, match="No public IPv6"):
        verify_static_ipv6(v6, None, require_for_live=True)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "ANGEL_API_KEY=k",
                "ANGEL_CLIENT_CODE=C1",
                "ANGEL_PIN=1234",
                "ANGEL_TOTP_SECRET=SECRET",
                "ANGEL_STATIC_IPV4=203.0.113.10",
                f"ANGEL_STATIC_IPV6={v6}",
                "ANGEL_USE_IPV6_ENDPOINT=true",
            ]
        ),
        encoding="utf-8",
    )
    b_cfg, v4 = load_broker_config_from_env(env_file)
    s4, s6 = load_static_ips_from_env(env_file)
    assert b_cfg.use_ipv6_endpoint is True
    assert v4 == "203.0.113.10" and s4 == "203.0.113.10" and s6 == v6


def test_cli_tax_report_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    export_path = tmp_path / "tax.csv"
    ledger = TradeLedger(ledger_path)
    ce, pe = make_test_contracts()
    state = StrangleState(
        phase=StranglePhase.CLOSED,
        trade_date="2026-12-25",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.CLOSED,
            entry_price_paise=10_000,
            exit_price_paise=5_000,
            exit_reason=ExitReason.STOP_LOSS,
        ),
        pe_leg=LegPosition(
            contract=pe,
            qty=20,
            status=LegStatus.CLOSED,
            entry_price_paise=10_000,
            exit_price_paise=10_000,
            exit_reason=ExitReason.TIME_SQUAREOFF,
        ),
    )
    ledger.record_strangle_state(state, CostConfig(), mode="PAPER")

    rc_refused = cli.main(
        [
            "tax-report",
            "--ledger",
            str(ledger_path),
            "--fy",
            "FY2026-27",
            "--export-csv",
            str(export_path),
        ]
    )
    assert rc_refused == 2
    assert not export_path.exists()
    capsys.readouterr()

    rc = cli.main(
        [
            "tax-report",
            "--ledger",
            str(ledger_path),
            "--fy",
            "FY2026-27",
            "--mode",
            "PAPER",
            "--export-csv",
            str(export_path),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "FY2026-27" in out
    assert "turnover_abs_inr=1000.00" in out
    assert export_path.exists()
