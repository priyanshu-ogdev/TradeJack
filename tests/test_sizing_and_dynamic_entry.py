from __future__ import annotations

from datetime import date

import pytest
from conftest import make_test_contracts

from algotrader import cli
from algotrader.broker import PaperBroker, SmartAPIBroker, SmartAPIDeps
from algotrader.config import BrokerConfig, CostConfig, RiskConfig, parse_ist_time_sec
from algotrader.dynamic_entry import (
    DynamicBuyWatchEngine,
    DynamicEntryConfig,
    WatchStatus,
)
from algotrader.models import (
    IntentType,
    OptionContract,
    OptionType,
    OrderIntent,
    OrderStatus,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    Tick,
)
from algotrader.risk_guard import TokenBucketRateLimiter
from algotrader.scrip_master import SensexScripMaster
from algotrader.sizing import (
    allocate_strangle_lots,
    compute_order_slices,
    compute_total_buy_cost_paise,
    slice_intent,
)


def _contract(opt_type: OptionType, lot_size: int = 20, freeze_qty: int = 1000) -> OptionContract:
    return OptionContract(
        symbol=f"SENSEX26DEC80000{opt_type.value}",
        token="101" if opt_type is OptionType.CE else "102",
        expiry="2026-12-31",
        strike_paise=8_100_000 if opt_type is OptionType.CE else 7_900_000,
        option_type=opt_type,
        lot_size=lot_size,
        tick_size_paise=5,
        exchange="BFO",
        freeze_qty=freeze_qty,
    )


def test_compute_order_slices_exact_and_adversarial() -> None:
    assert compute_order_slices(1000, 20, 1000) == (1000,)
    assert compute_order_slices(2400, 20, 1000) == (1000, 1000, 400)
    assert compute_order_slices(2250, 25, 1000) == (1000, 1000, 250)
    # Non-dividing lot size: floor(1000/30)*30 = 990, NEVER 1000!
    assert compute_order_slices(1020, 30, 1000) == (990, 30)

    with pytest.raises(ValueError, match="multiple"):
        compute_order_slices(50, 20, 1000)
    with pytest.raises(ValueError, match="freeze_qty"):
        compute_order_slices(20, 20, 10)
    with pytest.raises(ValueError, match="> 0"):
        compute_order_slices(0, 20, 1000)


def test_allocate_strangle_lots_10k_50_to_70_and_low_funds() -> None:
    costs = CostConfig()
    ce20, pe20 = _contract(OptionType.CE, 20), _contract(OptionType.PE, 20)
    ce25, pe25 = _contract(OptionType.CE, 25), _contract(OptionType.PE, 25)

    # Rs 10,000 @ Rs 50 / Rs 50 (lot 20, 2% buffer -> Rs 4,900/leg -> 4 lots each)
    r50 = allocate_strangle_lots(1_000_000, ce20, pe20, 5_000, 5_000, costs)
    assert r50.can_enter is True
    assert r50.ce_lots == 4 and r50.pe_lots == 4
    assert r50.ce_qty == 80 and r50.pe_qty == 80
    assert r50.total_estimated_cost_paise + r50.remaining_cash_paise == 1_000_000
    assert r50.total_estimated_cost_paise <= 1_000_000

    # Zero buffer boundary: 5 lots * 1000 = Rs 5,000 + fees > Rs 5,000 -> MUST stay at 4 lots!
    r_exact = allocate_strangle_lots(
        1_000_000, ce20, pe20, 5_000, 5_000, costs, safety_buffer_bps=0
    )
    assert r_exact.ce_lots == 4 and r_exact.pe_lots == 4

    # Rs 10,000 @ Rs 70 / Rs 70 (lot 20 -> 3 lots; Jan 2027 lot 25 -> 2 lots)
    r70_20 = allocate_strangle_lots(1_000_000, ce20, pe20, 7_000, 7_000, costs)
    r70_25 = allocate_strangle_lots(1_000_000, ce25, pe25, 7_000, 7_000, costs)
    assert r70_20.ce_lots == 3 and r70_20.pe_lots == 3 and r70_20.ce_qty == 60
    assert r70_25.ce_lots == 2 and r70_25.pe_lots == 2 and r70_25.ce_qty == 50

    # Asymmetric Rs 50 / Rs 70: default equal-lots binary search fits (4, 4); unequal gives (4, 3)
    r_asym = allocate_strangle_lots(
        1_000_000, ce20, pe20, 5_000, 7_000, costs, require_equal_lots=False
    )
    r_eq = allocate_strangle_lots(
        1_000_000, ce20, pe20, 5_000, 7_000, costs, require_equal_lots=True
    )
    assert (r_asym.ce_lots, r_asym.pe_lots) == (4, 3)
    assert (r_eq.ce_lots, r_eq.pe_lots) == (4, 4)
    assert r_eq.total_estimated_cost_paise <= r_eq.usable_capital_paise

    # Target lots > affordable -> caps cleanly
    r_cap = allocate_strangle_lots(1_000_000, ce20, pe20, 5_000, 5_000, costs, target_lots=10)
    assert r_cap.can_enter is True and r_cap.capped_by_capital is True
    assert r_cap.ce_lots == 4 and r_cap.reason == "OK_CAPPED_BY_CAPITAL"

    # Insufficient funds (Rs 1,500 @ Rs 50) -> refuses orphan single leg!
    r_low = allocate_strangle_lots(150_000, ce20, pe20, 5_000, 5_000, costs)
    assert r_low.can_enter is False and r_low.reason == "INSUFFICIENT_CAPITAL_FOR_BOTH_LEGS"
    assert r_low.ce_lots == 0 and r_low.pe_lots == 0

    # Multi-slice fee accounting: Rs 1,00,000 @ Rs 30 charges 2x brokerage on >1000 qty leg!
    r_big = allocate_strangle_lots(10_000_000, ce20, pe20, 3_000, 3_000, costs)
    assert len(r_big.ce_slices) == 2 and sum(r_big.ce_slices) == r_big.ce_qty
    _, exp_chg = compute_total_buy_cost_paise(r_big.ce_qty, 3_000, 20, 1000, costs)
    assert r_big.ce_buy_charges_paise == exp_chg
    assert r_big.ce_buy_charges_paise > 4_000  # 2x Rs 20 brokerage + taxes + GST


def test_dynamic_buy_watch_engine_dip_ratchet_ceiling_rollback_and_expiry() -> None:
    ce = _contract(OptionType.CE, 20)
    t_open = parse_ist_time_sec("09:21:00")
    t_exp = parse_ist_time_sec("09:30:00")
    cfg = DynamicEntryConfig(
        rebound_bps=500,
        min_rebound_ticks=2,
        buy_limit_buffer_bps=200,
        buy_limit_min_ticks=2,
        max_entry_price_paise=7_000,
        min_entry_price_paise=1_000,
        step_ticks=4,
        modify_cooldown_ns=500_000_000,
        entry_end_sec=t_exp,
    )
    eng = DynamicBuyWatchEngine(cfg)
    w = eng.start_watch(ce, 40, initial_ltp_paise=7_000)

    # At ceiling Rs 70, trigger would be Rs 73.50 > Rs 70 -> stays WATCHING!
    w, intents = eng.on_tick(w, 7_000, 1_000_000_000, t_open)
    assert w.status is WatchStatus.WATCHING and intents == ()

    # Drops to Rs 65 -> trigger 68.25, limit 69.65 <= Rs 70 -> places BUY STOPLOSS_LIMIT!
    w, intents = eng.on_tick(w, 6_500, 2_000_000_000, t_open + 1)
    assert len(intents) == 1
    assert intents[0].intent_type is IntentType.PLACE_ENTRY
    assert intents[0].variety is OrderVariety.STOPLOSS
    assert intents[0].order_type is OrderType.STOPLOSS_LIMIT
    assert intents[0].transaction_type is Side.BUY
    assert intents[0].trigger_paise == 6_825 and intents[0].price_paise == 6_965
    w = eng.attach_order_id(w, "BSL_1")

    # Fast crash inside cooldown retains lowest low without spamming exchange
    w_cool, cool_intents = eng.on_tick(w, 5_500, 2_100_000_000, t_open + 2)
    assert w_cool.lowest_ltp_paise == 5_500 and cool_intents == ()

    # After cooldown expires, ratchets downward cleanly (MODIFY_ENTRY)
    w_mod, mod_intents = eng.on_tick(w_cool, 5_400, 2_600_000_000, t_open + 3)
    assert len(mod_intents) == 1 and mod_intents[0].intent_type is IntentType.MODIFY_ENTRY
    assert mod_intents[0].trigger_paise == 5_670  # 5400 * 1.05
    assert mod_intents[0].trigger_paise > 5_400

    # Rollback on exchange whipsaw preserves old trigger while retaining new low 5400
    w_rb = eng.rollback_modify(w_cool, w_mod.lowest_ltp_paise)
    assert w_rb.trigger_paise == 6_825 and w_rb.lowest_ltp_paise == 5_400

    # Floor breach cancels resting order
    w_flr, flr_intents = eng.on_tick(w_mod, 800, 3_500_000_000, t_open + 4)
    assert w_flr.status is WatchStatus.CANCELLED
    assert flr_intents[0].intent_type is IntentType.CANCEL_ORDER

    # Late fill after cancel still resolves to FILLED (never orphaned!)
    w_fill = eng.on_order_update(
        w_flr, OrderUpdate("BSL_1", ce.token, OrderStatus.COMPLETE, 40, 5_680, 3_600_000_000)
    )
    assert w_fill.status is WatchStatus.FILLED and w_fill.filled_qty == 40

    # Entry window expiry cancels resting watch
    w2 = eng.attach_order_id(eng.on_tick(eng.start_watch(ce, 40), 6_000, 100, t_open)[0], "BSL_2")
    w2, exp_intents = eng.on_tick(w2, 6_000, 200, t_exp)
    assert (
        w2.status is WatchStatus.EXPIRED and exp_intents[0].intent_type is IntentType.CANCEL_ORDER
    )


def test_paper_broker_buy_stop_limit_and_broker_sliced_submission() -> None:
    ce, _ = make_test_contracts()
    pb = PaperBroker(CostConfig())
    t0 = parse_ist_time_sec("09:21:00")
    pb.on_tick(Tick(ce.token, 6_000, 5_990, 6_010, 1_000, t0))
    assert (
        pb.submit_intent(
            OrderIntent(
                IntentType.PLACE_ENTRY,
                OptionType.CE,
                ce,
                Side.BUY,
                OrderVariety.STOPLOSS,
                OrderType.STOPLOSS_LIMIT,
                20,
                price_paise=6_500,
                trigger_paise=6_300,
            ),
            ts_ns=2_000,
        )
        == []
    )
    oid = pb.last_order_id
    assert oid is not None

    # Lower trigger dynamically -> 5800..6000
    pb.submit_intent(
        OrderIntent(
            IntentType.MODIFY_ENTRY,
            OptionType.CE,
            ce,
            Side.BUY,
            OrderVariety.STOPLOSS,
            OrderType.STOPLOSS_LIMIT,
            20,
            price_paise=6_000,
            trigger_paise=5_800,
            order_id=oid,
        ),
        ts_ns=3_000,
    )
    # Below trigger -> no fill
    assert pb.on_tick(Tick(ce.token, 5_600, 5_590, 5_610, 4_000, t0 + 1)) == []
    # Gap above limit -> emits OPEN 0-fill (triggered), no fill
    gap_b = pb.on_tick(Tick(ce.token, 6_200, 6_190, 6_210, 5_000, t0 + 2))
    assert len(gap_b) == 1 and gap_b[0].status is OrderStatus.OPEN and gap_b[0].filled_qty == 0
    # Inside [5800, 6000] -> fills!
    fills = pb.on_tick(Tick(ce.token, 5_850, 5_840, 5_860, 6_000, t0 + 3))
    assert len(fills) == 1 and fills[0].avg_price_paise == 5_860

    # Sliced submission splits 2400 -> [1000, 1000, 400] and surfaces partial-slice failure
    class _SliceFakeClient:
        def __init__(self) -> None:
            self.placed: list[dict[str, str]] = []

        def generateSession(self, c: str, p: str, t: str) -> dict[str, object]:
            del c, p, t
            return {"status": True, "data": {"jwtToken": "J", "refreshToken": "R"}}

        def getfeedToken(self) -> str:
            return "F"

        def placeOrder(self, params: dict[str, str]) -> str:
            if len(self.placed) == 2:
                raise RuntimeError("RMS margin shortfall on slice 3")
            self.placed.append(dict(params))
            return f"SLICE_{len(self.placed)}"

        def modifyOrder(self, params: dict[str, str]) -> dict[str, object]:
            del params
            return {"status": True}

        def cancelOrder(self, oid: str, var: str) -> dict[str, object]:
            del oid, var
            return {"status": True}

        def orderBook(self) -> dict[str, object]:
            return {"status": True, "data": []}

        def tradeBook(self) -> dict[str, object]:
            return {"status": True, "data": []}

        def rmsLimit(self) -> dict[str, object]:
            return {
                "status": True,
                "data": {"net": "0", "availablecash": "0", "utiliseddebits": "0"},
            }

        def position(self) -> dict[str, object]:
            return {"status": True, "data": []}

        def holding(self) -> dict[str, object]:
            return {"status": True, "data": []}

        def ltpData(self, e: str, s: str, t: str) -> dict[str, object]:
            del e, s, t
            return {"status": True, "data": {"ltp": 80000}}

        def terminateSession(self, c: str) -> dict[str, object]:
            del c
            return {"status": True}

    fake = _SliceFakeClient()
    broker = SmartAPIBroker(
        BrokerConfig(api_key="K", client_code="C1", pin="1", totp_secret="S"),
        RiskConfig(require_static_ip_for_live=False),
        TokenBucketRateLimiter(8),
        SmartAPIDeps(fake, lambda _s: "123456", lambda: "203.0.113.1"),
    )
    broker.connect()
    big = OrderIntent(
        IntentType.PLACE_ENTRY,
        OptionType.CE,
        ce,
        Side.BUY,
        OrderVariety.NORMAL,
        OrderType.MARKET,
        2400,
    )
    assert [i.qty for i in slice_intent(big)] == [1000, 1000, 400]
    res = broker.submit_sliced_intent(big, ts_ns=1_000)
    assert res.order_ids == ("SLICE_1", "SLICE_2")
    assert res.submitted_qty == 2000 and res.ambiguous_qty == 400 and res.failed_qty == 0
    assert res.error_type == "BrokerAmbiguousOrderError"
    assert res.error is not None and "slice 3" in res.error


def test_symmetric_target_premium_selection_and_cli_plan(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [
        {
            "token": "1",
            "symbol": "SENSEX26DEC81500CE",
            "name": "SENSEX",
            "expiry": "31DEC2026",
            "strike": "8150000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
        {
            "token": "2",
            "symbol": "SENSEX26DEC82000CE",
            "name": "SENSEX",
            "expiry": "31DEC2026",
            "strike": "8200000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
        {
            "token": "3",
            "symbol": "SENSEX26DEC78500PE",
            "name": "SENSEX",
            "expiry": "31DEC2026",
            "strike": "7850000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
        {
            "token": "4",
            "symbol": "SENSEX26DEC78000PE",
            "name": "SENSEX",
            "expiry": "31DEC2026",
            "strike": "7800000.000000",
            "lotsize": "20",
            "instrumenttype": "OPTIDX",
            "exch_seg": "BFO",
            "tick_size": "5.000000",
        },
    ]
    master = SensexScripMaster.from_records(rows)
    ce, pe = master.select_symmetric_target_premium_contracts(
        date(2026, 12, 31),
        spot_paise=8_000_000,
        target_min_paise=5_000,
        target_max_paise=7_000,
        ltp_by_token={"1": 12_000, "2": 6_200, "3": 11_000, "4": 5_800},
    )
    assert ce.symbol == "SENSEX26DEC82000CE" and pe.symbol == "SENSEX26DEC78000PE"

    rc = cli.main(
        [
            "plan-allocation",
            "--capital-inr",
            "10000",
            "--ce-price",
            "50",
            "--pe-price",
            "70",
            "--lot-size",
            "20",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0 and "ce_lots=4" in out and "pe_lots=4" in out

    rc_un = cli.main(
        [
            "plan-allocation",
            "--capital-inr",
            "10000",
            "--ce-price",
            "50",
            "--pe-price",
            "70",
            "--lot-size",
            "20",
            "--allow-unequal-lots",
        ]
    )
    out_un = capsys.readouterr().out
    assert rc_un == 0 and "ce_lots=4" in out_un and "pe_lots=3" in out_un
