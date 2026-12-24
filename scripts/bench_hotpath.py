from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from algotrader.config import CostConfig, StrategyConfig, parse_ist_time_sec
from algotrader.models import (
    LegPosition,
    LegStatus,
    OptionContract,
    OptionType,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.strategy import StrangleEngine


def run_benchmark(iterations: int = 500_000) -> tuple[float, float]:
    ce = OptionContract("SENSEX26D1780500CE", "802", "2026-12-17", 8_050_000, OptionType.CE, 20, 5)
    pe = OptionContract("SENSEX26D1779500PE", "803", "2026-12-17", 7_950_000, OptionType.PE, 20, 5)
    cfg = StrategyConfig(sl_pct=0.50, tp_multiplier=4.0, trail_activate_pct=1.0)
    engine = StrangleEngine(cfg, CostConfig())

    state = StrangleState(
        phase=StranglePhase.ACTIVE_BOTH,
        trade_date="2026-12-15",
        ce_leg=LegPosition(
            contract=ce,
            qty=20,
            status=LegStatus.OPEN,
            entry_order_id="E1",
            entry_price_paise=10_000,
            highest_ltp_paise=10_000,
            sl_order_id="SL1",
            sl_trigger_paise=5_000,
            sl_limit_paise=4_750,
        ),
        pe_leg=LegPosition(
            contract=pe,
            qty=20,
            status=LegStatus.OPEN,
            entry_order_id="E2",
            entry_price_paise=10_000,
            highest_ltp_paise=10_000,
            sl_order_id="SL2",
            sl_trigger_paise=5_000,
            sl_limit_paise=4_750,
        ),
        spot_at_entry_paise=8_000_000,
        trades_today=1,
    )

    ist_sec = parse_ist_time_sec("10:30:00")
    on_tick = engine.on_option_tick
    ticks = tuple(Tick("802", 9_800 + i, 9_780, 9_820, i, ist_sec) for i in range(32))

    # Warmup
    for i in range(10_000):
        on_tick(state, ticks[i & 31])

    start_ns = time.perf_counter_ns()
    for i in range(iterations):
        on_tick(state, ticks[i & 31])
    elapsed_ns = time.perf_counter_ns() - start_ns

    avg_ns = elapsed_ns / iterations
    ticks_per_sec = iterations / (elapsed_ns / 1_000_000_000.0)
    return avg_ns, ticks_per_sec


if __name__ == "__main__":
    avg_ns, tps = run_benchmark()
    print(
        f"on_option_tick: avg={avg_ns:.1f} ns ({avg_ns / 1000:.3f} us) | "
        f"throughput={tps:,.0f} ticks/sec"
    )
