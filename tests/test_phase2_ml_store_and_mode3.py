from __future__ import annotations

import importlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import pytest
from conftest import make_test_master

from algotrader import cli
from algotrader.broker import PaperBroker, parse_ws_quote
from algotrader.config import CostConfig, RiskConfig, StrategyConfig, parse_ist_time_sec
from algotrader.ml_store import (
    MarketDailyRecord,
    MlFeatureStore,
    OptionSnapshotRecord,
    TradeOutcomeRecord,
)
from algotrader.models import Tick
from algotrader.move_gate import FEATURE_NAMES, Bar5m, PreparedMoveGate
from algotrader.runner import MoveGateConfig, SessionConfig, TradingSessionRunner
from algotrader.state_store import JsonStateStore
from algotrader.vix_features import (
    build_vix_or5_log_map,
    enrich_samples_with_vix_and_nifty_expiry,
    is_nifty_weekly_expiry_day,
)

_IST = timezone(timedelta(hours=5, minutes=30))


def test_parse_ws_quote_extracts_mode3_oi_vol_vwap_and_totals() -> None:
    msg = {
        "token": "821906",
        "last_traded_price": 6250,
        "exchange_timestamp": int(datetime(2026, 12, 29, 10, 30, tzinfo=_IST).timestamp() * 1000),
        "best_5_buy_data": [{"price": 6200, "quantity": 100}],
        "best_5_sell_data": [{"price": 6300, "quantity": 120}],
        "open_interest": 145_000,
        "volume_trade_for_the_day": 88_400,
        "average_traded_price": 6410,
        "total_buy_quantity": 25000.0,
        "total_sell_quantity": 19500.0,
    }
    tick = parse_ws_quote(msg, ts_ns=1_000, ist_sec=37_800)
    assert tick is not None
    assert (tick.open_interest, tick.volume, tick.vwap_paise) == (145_000, 88_400, 6410)
    assert (tick.total_buy_qty, tick.total_sell_qty) == (25_000, 19_500)

    minimal = parse_ws_quote({"token": "99919000", "last_traded_price": 8_250_000}, 1_000, 37_800)
    assert minimal is not None
    assert minimal.open_interest == 0 and minimal.volume == 0 and minimal.vwap_paise == 0


def test_ml_feature_store_writes_jsonl_and_logs_skip_days(tmp_path: Path) -> None:
    store = MlFeatureStore(tmp_path / "ml_store")
    store.append_daily_features(
        MarketDailyRecord(
            trade_date="2026-12-29",
            session_id="abcd",
            or5_open=82689.33,
            or5_high=82690.42,
            or5_low=82398.28,
            or5_close=82435.17,
            or5_ws_count=300,
            or5_rest_count=0,
            or5_max_gap_sec=2,
            threshold_bps=70,
            cutoff=0.50,
            p_move=0.325,
            expected_excursion_bps=68.0,
            q50_excursion_bps=61.0,
            q90_excursion_bps=110.0,
            allow_trade=False,
            reason="GATE_BELOW_CUTOFF",
        )
    )
    store.append_option_snapshot(
        OptionSnapshotRecord(
            ts_ist="2026-12-29T09:20:00+05:30",
            trade_date="2026-12-29",
            snapshot_tag="09:20",
            symbol="SENSEX26DEC83400CE",
            token="821906",
            expiry="2026-12-31",
            strike_paise=8_340_000,
            option_type="CE",
            spot_paise=8_243_517,
            ltp_paise=6250,
            bid_paise=6200,
            ask_paise=6300,
            open_interest=100_000,
            volume=50_000,
            vwap_paise=6400,
            total_buy_qty=10_000,
            total_sell_qty=9_000,
        )
    )
    store.append_trade_outcome(
        TradeOutcomeRecord(
            trade_date="2026-12-29",
            session_id="abcd",
            mode="PAPER",
            entered=False,
            skip_reason="GATE_BELOW_CUTOFF",
        )
    )
    for name in (
        "market_daily_features.jsonl",
        "option_chain_snapshots.jsonl",
        "trade_outcomes.jsonl",
    ):
        lines = (tmp_path / "ml_store" / name).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        obj = json.loads(lines[0])
        assert obj["schema_version"] == 1

    # End-to-end: runner logs MarketDailyRecord even when gate returns GATE_BELOW_CUTOFF.
    ml_dir = tmp_path / "runner_ml"
    costs = CostConfig()
    runner = TradingSessionRunner(
        SessionConfig(
            date(2026, 12, 29),
            StrategyConfig(entry_start_ist="09:20:00", entry_end_ist="10:00:00"),
            costs,
            RiskConfig(),
            move_gate=MoveGateConfig(history_csv=str(tmp_path / "x.csv"), or5_max_tick_gap_sec=120),
            ml_store_dir=str(ml_dir),
        ),
        make_test_master(),
        PaperBroker(costs),
        JsonStateStore(tmp_path / "rs.json"),
    )
    runner._gate_history_loaded = True  # noqa: SLF001
    runner._prepared_gate = PreparedMoveGate(  # noqa: SLF001
        date(2026, 12, 29),
        70,
        0.50,
        (),
        300,
        (0.0,) * len(FEATURE_NAMES),
        (1.0,) * len(FEATURE_NAMES),
        -2.0,  # p_move ~ 0.12 < 0.50 -> SKIP
        (0.0,) * len(FEATURE_NAMES),
        4.0,
        (0.0,) * len(FEATURE_NAMES),
        ((82500.0, 82600.0, 82400.0, 82500.0, 24.0),) * 20,
    )
    for sec in range(0, 301, 60):
        runner.process_tick(
            Tick(
                "99919000",
                8_250_000 + sec * 10,
                0,
                0,
                1_000 + sec,
                parse_ist_time_sec("09:15:00") + sec,
            )
        )
    assert runner.gate_decision is not None and runner.gate_decision.reason == "GATE_BELOW_CUTOFF"
    logged = (ml_dir / "market_daily_features.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(logged) == 1
    row = json.loads(logged[0])
    assert row["allow_trade"] is False and row["reason"] == "GATE_BELOW_CUTOFF"


def test_fetch_history_parameterized_exchange_token_and_cli_ml_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.syspath_prepend(str(repo_root / "scripts"))
    fsh = importlib.import_module("fetch_sensex_history")
    seen: list[dict[str, str]] = []

    class _CapClient:
        def getCandleData(self, payload: dict[str, str], /) -> object:
            seen.append(dict(payload))
            return {"status": True, "data": []}

    fsh._fetch_chunk(  # noqa: SLF001
        cast(Any, _CapClient()),
        date(2026, 12, 1),
        date(2026, 12, 2),
        "FIVE_MINUTE",
        0.0,
        exchange="NSE",
        symboltoken="99926017",
    )
    assert seen[0]["exchange"] == "NSE" and seen[0]["symboltoken"] == "99926017"
    args = cli.build_parser().parse_args(["paper-live", "--ml-store-dir", "data/ml_store"])
    assert args.ml_store_dir == "data/ml_store"


def test_vix_and_nifty_expiry_enrichment_drops_missing_without_zero_impute() -> None:
    import math

    from algotrader.move_gate import DaySample

    assert is_nifty_weekly_expiry_day(date(2026, 12, 29)) is True  # Tuesday post-Sep 2025
    assert is_nifty_weekly_expiry_day(date(2026, 12, 31)) is False  # Thursday = Sensex now
    assert is_nifty_weekly_expiry_day(date(2025, 8, 28)) is True  # Thursday pre-Sep 2025
    assert is_nifty_weekly_expiry_day(date(2025, 8, 26)) is False

    vix_map = build_vix_or5_log_map(
        [
            Bar5m(datetime(2026, 12, 29, 9, 15, tzinfo=_IST), 13.0, 13.2, 12.9, 13.1),
            Bar5m(datetime(2026, 12, 29, 9, 20, tzinfo=_IST), 13.1, 13.5, 13.0, 13.4),
        ]
    )
    assert math.isclose(vix_map[date(2026, 12, 29)], math.log(13.1), rel_tol=1e-9)

    s_hit = DaySample(date(2026, 12, 29), 1, 82500.0, (1.0,) * 12, 80.0, 90.0, 50.0, (2.0,) * 14)
    s_miss = DaySample(date(2026, 12, 30), 2, 82500.0, (1.0,) * 12, 80.0, 90.0, 50.0, (2.0,) * 14)
    out = enrich_samples_with_vix_and_nifty_expiry([s_hit, s_miss], vix_map)
    assert len(out) == 1
    assert len(out[0].features) == 14 and out[0].features[-1] == 1.0
    assert len(out[0].reg_features) == 15
