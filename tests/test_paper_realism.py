from __future__ import annotations

import pytest
from conftest import make_test_contracts

from algotrader.broker import PaperBroker, extract_ws_depth
from algotrader.config import CostConfig, parse_ist_time_sec
from algotrader.models import (
    IntentType,
    OptionType,
    OrderIntent,
    OrderStatus,
    OrderType,
    OrderVariety,
    Side,
    Tick,
)
from algotrader.paper_sim import DepthLevel, PaperSimConfig, walk_order_book


def test_walk_order_book_vwap_partial_and_residual_sweep() -> None:
    asks = (
        DepthLevel(5_000, 20),
        DepthLevel(5_100, 20),
        DepthLevel(5_300, 20),
    )
    # Market buy of 80: 20@50 + 20@51 + 20@53 + 20@(53 + 1% sweep = 53.53); BUY ceiling-rounds.
    qty, vwap = walk_order_book(asks, 80, Side.BUY, limit_paise=0, residual_sweep_bps=100)
    assert qty == 80
    raw_val = 20 * 5000 + 20 * 5100 + 20 * 5300 + 20 * 5353
    assert vwap == (raw_val + 80 - 1) // 80

    # Limit buy of 80 capped at 51.00 -> partial fill of ONLY 40 (20@50 + 20@51)
    p_qty, p_vwap = walk_order_book(asks, 80, Side.BUY, limit_paise=5_100)
    assert p_qty == 40 and p_vwap == 5_050

    # WebSocket 5-level depth extraction
    extracted = extract_ws_depth(
        {
            "token": "821841",
            "best_5_buy_data": [{"price": 4990, "quantity": 40}],
            "best_5_sell_data": [{"price": 5010, "quantity": 60}],
        }
    )
    assert extracted == ("821841", (DepthLevel(4990, 40),), (DepthLevel(5010, 60),))


def test_paper_realistic_latency_cancel_race_partial_and_fallback_spread() -> None:
    ce, _ = make_test_contracts()
    sim = PaperSimConfig.realistic_live(latency_ms=350, cancel_latency_ms=300, id_prefix="RUN1_")
    pb = PaperBroker(CostConfig(), sim_config=sim)
    t0 = parse_ist_time_sec("09:21:00")

    # LTP-only tick (no bid/ask) applies realistic 1.5% fallback half-spread (no free spread!)
    pb.on_tick(Tick(ce.token, 5_000, 0, 0, 1_000_000_000, t0))
    buy_intent = OrderIntent(
        IntentType.PLACE_ENTRY,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.MARKET,
        20,
    )
    # 350ms latency: NOT filled at submit time!
    assert pb.submit_intent(buy_intent, ts_ns=1_000_000_000) == []
    assert pb.last_order_id is not None and pb.last_order_id.startswith("RUN1_PAPER_")

    # At +200ms still in flight -> no fill
    assert pb.on_tick(Tick(ce.token, 5_200, 0, 0, 1_200_000_000, t0)) == []
    # At +400ms price jumped to 54.00 -> fills at 54.00 + fallback half-spread (> 54.00)!
    fills = pb.on_tick(Tick(ce.token, 5_400, 0, 0, 1_400_000_000, t0 + 1))
    assert len(fills) == 1 and fills[0].status is OrderStatus.COMPLETE
    assert fills[0].avg_price_paise > 5_400
    assert pb.stats.avg_latency_ms >= 399.0

    # Cancel-vs-SL latency race: cancel sent at t=2.0s (300ms RTT -> 2.3s), stop hits at 2.15s!
    pb.submit_intent(
        OrderIntent(
            IntentType.PLACE_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=4_000,
            trigger_paise=4_500,
        ),
        ts_ns=1_500_000_000,
    )
    sl_id = pb.last_order_id
    assert sl_id is not None
    assert (
        pb.submit_intent(
            OrderIntent(
                IntentType.CANCEL_ORDER,
                OptionType.CE,
                ce,
                Side.SELL,
                OrderVariety.STOPLOSS,
                OrderType.STOPLOSS_LIMIT,
                20,
                order_id=sl_id,
            ),
            ts_ns=2_000_000_000,
        )
        == []
    )
    race = pb.on_tick(Tick(ce.token, 4_400, 4_390, 4_410, 2_150_000_000, t0 + 2))
    assert len(race) == 1 and race[0].order_id == sl_id and race[0].status is OrderStatus.COMPLETE
    # Post-trigger slippage pushed fill strictly below 43.90 (down 2 ticks = 43.80)
    assert race[0].avg_price_paise == 4_380
    # At 2.35s cancel matures and records cancel_races_lost == 1
    pb.on_tick(Tick(ce.token, 4_350, 4_340, 4_360, 2_350_000_000, t0 + 3))
    assert pb.stats.cancel_races_lost == 1


def test_paper_realistic_bfo_validation_queue_priority_and_partial_depth() -> None:
    ce, _ = make_test_contracts()
    sim = PaperSimConfig.realistic_live(latency_ms=0, cancel_latency_ms=0)
    pb = PaperBroker(CostConfig(), sim_config=sim)
    t0 = parse_ist_time_sec("09:21:00")

    # Rejects bad lot multiple & over-freeze qty just like SmartAPIBroker!
    with pytest.raises(ValueError, match="lot_size"):
        pb.submit_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                ce,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.MARKET,
                15,
            ),
            ts_ns=1_000,
        )
    with pytest.raises(ValueError, match="freeze_qty"):
        pb.submit_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                ce,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.MARKET,
                1020,
            ),
            ts_ns=1_000,
        )

    # Queue priority: LIMIT BUY @ 50.00 does NOT fill when ask == 50.00
    pb.on_tick(Tick(ce.token, 5_000, 4_990, 5_000, 1_000, t0))
    assert (
        pb.submit_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                ce,
                Side.BUY,
                OrderVariety.NORMAL,
                OrderType.LIMIT,
                40,
                price_paise=5_000,
            ),
            ts_ns=2_000,
        )
        == []
    )

    # Ask drops to 49.95 with only 20 qty visible -> realistic PARTIAL fill (20 of 40)!
    pb.update_depth(ce.token, (), (DepthLevel(4_995, 20),))
    part = pb.on_tick(Tick(ce.token, 4_995, 4_985, 4_995, 3_000, t0 + 1))
    assert len(part) == 1 and part[0].status is OrderStatus.OPEN and part[0].filled_qty == 20
    assert pb.stats.partial_fills == 1

    # Another 20 qty shows up at 49.90 -> completes remaining 20!
    pb.update_depth(ce.token, (), (DepthLevel(4_990, 20),))
    done = pb.on_tick(Tick(ce.token, 4_990, 4_980, 4_990, 4_000, t0 + 2))
    assert len(done) == 1 and done[0].status is OrderStatus.COMPLETE and done[0].filled_qty == 40

    # Order book upserts a single cumulative row (no duplicate partial rows)
    rows = pb.fetch_order_book()
    assert len(rows) == 1
    assert rows[0]["status"] == "complete"
    assert rows[0]["filledshares"] == "40"
    assert rows[0]["averageprice"] == "49.92"


def test_paper_stop_latency_pending_modify_depth_partial_and_gap_episodes() -> None:
    ce, _ = make_test_contracts()
    sim = PaperSimConfig.realistic_live(latency_ms=350, cancel_latency_ms=300)
    pb = PaperBroker(CostConfig(), sim_config=sim)
    t0 = parse_ist_time_sec("09:21:00")

    # Place SELL SL-L for 40 qty at t=1.0s (activates at t=1.35s)
    pb.submit_intent(
        OrderIntent(
            IntentType.PLACE_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            40,
            price_paise=4_000,
            trigger_paise=4_500,
        ),
        ts_ns=1_000_000_000,
    )
    sl_id = pb.last_order_id
    assert sl_id is not None

    # Price touches 44.50 at t=1.1s while SL placement is still in flight -> no trigger!
    assert pb.on_tick(Tick(ce.token, 4_450, 4_440, 4_460, 1_100_000_000, t0)) == []

    # Price rallies to 49.00 at t=1.9s, then modify untriggered SL up to 48.00/42.00 (lands 2.35s).
    assert pb.on_tick(Tick(ce.token, 4_900, 4_890, 4_910, 1_900_000_000, t0 + 2)) == []
    pb.submit_intent(
        OrderIntent(
            IntentType.MODIFY_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            40,
            price_paise=4_200,
            trigger_paise=4_800,
            order_id=sl_id,
        ),
        ts_ns=2_000_000_000,
    )
    # At t=2.1s, price is 47.00 (below new 48.00, above old 45.00) -> old trigger still live!
    assert pb.on_tick(Tick(ce.token, 4_700, 4_690, 4_710, 2_100_000_000, t0 + 3)) == []

    # At t=2.4s modify has landed; thin 20-qty bid book -> partial stop fill (20 of 40)
    pb.update_depth(ce.token, (DepthLevel(4_680, 20), DepthLevel(4_100, 20)), ())
    part = pb.on_tick(Tick(ce.token, 4_700, 4_680, 4_720, 2_400_000_000, t0 + 4))
    assert len(part) == 1 and part[0].status is OrderStatus.OPEN and part[0].filled_qty == 20
    assert part[0].avg_price_paise == 4_680
    book = pb.fetch_order_book()
    assert len(book) == 1 and book[0]["status"] == "open" and book[0]["filledshares"] == "20"

    # Remaining 20 fills at 46.50 -> complete cumulative row (40 @ avg 46.65)
    pb.update_depth(ce.token, (DepthLevel(4_650, 40),), ())
    done = pb.on_tick(Tick(ce.token, 4_660, 4_650, 4_670, 2_500_000_000, t0 + 5))
    assert len(done) == 1 and done[0].status is OrderStatus.COMPLETE and done[0].filled_qty == 40
    book = pb.fetch_order_book()
    assert len(book) == 1
    assert book[0]["status"] == "complete"
    assert book[0]["filledshares"] == "40"
    assert book[0]["averageprice"] == "46.65"
    assert pb.stats.avg_latency_ms == 0.0  # Resting stop fills do not dilute RTT latency stats

    # Separate stop tests consecutive gap ticks below limit counting as ONE distinct gap episode.
    pb.submit_intent(
        OrderIntent(
            IntentType.PLACE_SL,
            OptionType.CE,
            ce,
            Side.SELL,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=4_000,
            trigger_paise=4_500,
        ),
        ts_ns=3_000_000_000,
    )
    pb.update_depth(ce.token, (), ())
    trig = pb.on_tick(Tick(ce.token, 3_900, 3_890, 3_910, 3_400_000_000, t0 + 6))
    assert len(trig) == 1 and trig[0].status is OrderStatus.OPEN and trig[0].filled_qty == 0
    assert pb.on_tick(Tick(ce.token, 3_850, 3_840, 3_860, 3_500_000_000, t0 + 7)) == []
    assert pb.stats.gap_skips == 1
