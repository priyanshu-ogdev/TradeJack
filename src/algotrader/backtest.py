from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from algotrader.broker import PaperBroker, dispatch_intents
from algotrader.config import CostConfig, StrategyConfig, parse_ist_time_sec
from algotrader.costs import compute_order_charges_paise
from algotrader.models import (
    EntryQuotes,
    ExitReason,
    LegStatus,
    OptionContract,
    OptionType,
    Side,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.move_gate import is_sensex_weekly_expiry_day
from algotrader.paper_sim import PaperSimConfig
from algotrader.scrip_master import SensexScripMaster
from algotrader.strategy import StrangleEngine


@dataclass(frozen=True, slots=True)
class HistoricalTickRow:
    trade_date: str
    ist_time: str
    spot_paise: int
    ce_ltp_paise: int
    pe_ltp_paise: int
    ce_bid_paise: int = 0
    ce_ask_paise: int = 0
    pe_bid_paise: int = 0
    pe_ask_paise: int = 0


@dataclass(frozen=True, slots=True)
class DailyTradeResult:
    trade_date: str
    gross_pnl_paise: int
    charges_paise: int
    net_pnl_paise: int
    ce_exit_reason: ExitReason | None
    pe_exit_reason: ExitReason | None


@dataclass(frozen=True, slots=True)
class BacktestReport:
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    gross_pnl_paise: int
    total_charges_paise: int
    net_pnl_paise: int
    expectancy_paise: int
    profit_factor: float
    max_drawdown_paise: int
    max_losing_streak: int
    trades: tuple[DailyTradeResult, ...]
    breakeven_trades: int = 0


def _validate_tick_row(row: HistoricalTickRow, row_idx: int) -> HistoricalTickRow:
    if row.spot_paise <= 0 or row.ce_ltp_paise <= 0 or row.pe_ltp_paise <= 0:
        raise ValueError(f"Row {row_idx} ({row.trade_date} {row.ist_time}) has non-positive price")
    if row.ce_bid_paise < 0 or row.ce_ask_paise < 0 or row.pe_bid_paise < 0 or row.pe_ask_paise < 0:
        raise ValueError(f"Row {row_idx} ({row.trade_date} {row.ist_time}) has negative bid/ask")
    if row.ce_bid_paise > 0 and row.ce_ask_paise > 0 and row.ce_ask_paise < row.ce_bid_paise:
        raise ValueError(f"Row {row_idx} ({row.trade_date} {row.ist_time}) has crossed CE quote")
    if row.pe_bid_paise > 0 and row.pe_ask_paise > 0 and row.pe_ask_paise < row.pe_bid_paise:
        raise ValueError(f"Row {row_idx} ({row.trade_date} {row.ist_time}) has crossed PE quote")
    return row


def load_historical_csv(path: str | Path) -> list[HistoricalTickRow]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            _validate_tick_row(
                HistoricalTickRow(
                    trade_date=rec["trade_date"].strip(),
                    ist_time=rec["ist_time"].strip(),
                    spot_paise=int(rec["spot_paise"]),
                    ce_ltp_paise=int(rec["ce_ltp_paise"]),
                    pe_ltp_paise=int(rec["pe_ltp_paise"]),
                    ce_bid_paise=int(rec.get("ce_bid_paise") or 0),
                    ce_ask_paise=int(rec.get("ce_ask_paise") or 0),
                    pe_bid_paise=int(rec.get("pe_bid_paise") or 0),
                    pe_ask_paise=int(rec.get("pe_ask_paise") or 0),
                ),
                idx,
            )
            for idx, rec in enumerate(csv.DictReader(handle), start=2)
        ]


def _row_to_ticks(
    row: HistoricalTickRow,
    ce_token: str,
    pe_token: str,
    ist_sec: int,
    ts_ns: int,
) -> tuple[Tick, Tick]:
    return (
        Tick(
            ce_token,
            row.ce_ltp_paise,
            row.ce_bid_paise,
            row.ce_ask_paise,
            ts_ns,
            ist_sec,
        ),
        Tick(
            pe_token,
            row.pe_ltp_paise,
            row.pe_bid_paise,
            row.pe_ask_paise,
            ts_ns,
            ist_sec,
        ),
    )


class Backtester:
    """Fast historical replay engine sharing the live StrangleEngine & PaperBroker."""

    def __init__(
        self,
        strategy_config: StrategyConfig,
        cost_config: CostConfig,
        scrip_master: SensexScripMaster,
        sim_config: PaperSimConfig | None = None,
    ) -> None:
        self._cfg = strategy_config
        self._costs = cost_config
        self._master = scrip_master
        self._sim_cfg = sim_config

    def run(self, rows: Iterable[HistoricalTickRow]) -> BacktestReport:
        by_day: dict[date, list[HistoricalTickRow]] = {}
        for row in rows:
            d = date.fromisoformat(row.trade_date)
            by_day.setdefault(d, []).append(row)

        results: list[DailyTradeResult] = []
        for trade_d in sorted(by_day.keys()):
            ordered = sorted(by_day[trade_d], key=lambda r: parse_ist_time_sec(r.ist_time))
            results.extend(self._run_day(trade_d, ordered))
        return self._summarize(results)

    @staticmethod
    def _record_closed_trade(
        results: list[DailyTradeResult],
        day_str: str,
        state: StrangleState,
        prev_realized: int,
        prev_charges: int,
    ) -> tuple[int, int]:
        gross = state.realized_pnl_paise - prev_realized
        chg = state.charges_paise - prev_charges
        results.append(
            DailyTradeResult(
                trade_date=day_str,
                gross_pnl_paise=gross,
                charges_paise=chg,
                net_pnl_paise=gross - chg,
                ce_exit_reason=state.ce_leg.exit_reason if state.ce_leg else None,
                pe_exit_reason=state.pe_leg.exit_reason if state.pe_leg else None,
            )
        )
        return state.realized_pnl_paise, state.charges_paise

    def _is_expiry_day(self, trade_d: date) -> bool:
        try:
            exp = self._master.select_expiry(trade_d, self._cfg.min_dte, self._cfg.max_dte)
            return exp == trade_d
        except LookupError:
            return is_sensex_weekly_expiry_day(trade_d)

    def _flush_open_legs_eod(
        self,
        engine: StrangleEngine,
        broker: PaperBroker,
        state: StrangleState,
        last_ts_ns: int,
        last_row: HistoricalTickRow | None,
    ) -> StrangleState:
        lat_ns = self._sim_cfg.order_latency_ns if self._sim_cfg is not None else 0
        flush_ns = last_ts_ns + max(lat_ns, 0) + 1_000_000_000
        last_ist_sec = parse_ist_time_sec(last_row.ist_time) if last_row is not None else 55_200
        for leg in (state.ce_leg, state.pe_leg):
            if leg is None or leg.status is LegStatus.CLOSED:
                continue
            if last_row is not None:
                is_ce = leg.contract.option_type is OptionType.CE
                last_ltp = last_row.ce_ltp_paise if is_ce else last_row.pe_ltp_paise
                last_bid = last_row.ce_bid_paise if is_ce else last_row.pe_bid_paise
                last_ask = last_row.ce_ask_paise if is_ce else last_row.pe_ask_paise
            else:
                last_ltp = engine._last_ltp_by_token.get(leg.contract.token, 0)
                last_bid = engine._last_bid_by_token.get(leg.contract.token, 0)
                last_ask = 0
            if last_ltp <= 0:
                continue
            eff_bid = last_bid if last_bid > 0 else last_ltp
            eff_ask = last_ask if last_ask > 0 else last_ltp
            flush_tick = Tick(
                leg.contract.token, last_ltp, eff_bid, eff_ask, flush_ns, last_ist_sec
            )
            for upd in broker.on_tick(flush_tick):
                state, follow = engine.on_order_update(state, upd)
                if follow:
                    state = dispatch_intents(engine, broker, state, follow, flush_ns)
        return state

    @staticmethod
    def _settle_unclosed_legs_eod(
        state: StrangleState,
        engine: StrangleEngine,
        last_row: HistoricalTickRow | None,
        day_costs: CostConfig,
    ) -> StrangleState:
        """Mark remaining open legs at final bar bid/LTP so EOD P&L is never dropped as zero."""
        for is_ce, leg in ((True, state.ce_leg), (False, state.pe_leg)):
            if leg is None or leg.status is LegStatus.CLOSED or leg.qty <= 0:
                continue
            if leg.status is LegStatus.ENTRY_PENDING and leg.entry_filled_qty <= 0:
                continue
            settle_qty = leg.entry_filled_qty if leg.status is LegStatus.ENTRY_PENDING else leg.qty
            if settle_qty <= 0 or leg.entry_price_paise <= 0:
                continue
            if last_row is not None:
                bid = last_row.ce_bid_paise if is_ce else last_row.pe_bid_paise
                ltp = last_row.ce_ltp_paise if is_ce else last_row.pe_ltp_paise
            else:
                bid = engine._last_bid_by_token.get(leg.contract.token, 0)
                ltp = engine._last_ltp_by_token.get(leg.contract.token, 0)
            settle_px = bid if bid > 0 else ltp
            if settle_px <= 0:
                continue
            val = settle_qty * settle_px
            chg = compute_order_charges_paise(Side.SELL, val, day_costs)
            pnl = val - settle_qty * leg.entry_price_paise
            cum_qty = leg.closed_exit_qty + settle_qty
            cum_val = leg.closed_exit_value_paise + val
            closed_leg = replace(
                leg,
                qty=cum_qty,
                status=LegStatus.CLOSED,
                exit_price_paise=cum_val // cum_qty if cum_qty > 0 else settle_px,
                exit_reason=leg.exit_reason or ExitReason.TIME_SQUAREOFF,
                sl_order_id=None,
                exit_order_id=None,
                closed_exit_qty=cum_qty,
                closed_exit_value_paise=cum_val,
                sell_order_count=leg.sell_order_count + 1,
            )
            state = replace(
                state,
                ce_leg=closed_leg if is_ce else state.ce_leg,
                pe_leg=state.pe_leg if is_ce else closed_leg,
                realized_pnl_paise=state.realized_pnl_paise + pnl,
                charges_paise=state.charges_paise + chg,
            )
        return state

    def _finalize_day(
        self,
        engine: StrangleEngine,
        broker: PaperBroker,
        state: StrangleState,
        day_results: list[DailyTradeResult],
        day_str: str,
        last_ts_ns: int,
        last_row: HistoricalTickRow | None,
        day_costs: CostConfig,
        base_realized: int,
        base_charges: int,
    ) -> list[DailyTradeResult]:
        if state.trades_today == 0:
            return day_results
        if state.phase not in (StranglePhase.CLOSED, StranglePhase.HALTED):
            state, sq_intents = engine.force_squareoff(state, ExitReason.TIME_SQUAREOFF)
            if sq_intents:
                state = dispatch_intents(engine, broker, state, sq_intents, last_ts_ns)
            if state.phase not in (StranglePhase.CLOSED, StranglePhase.HALTED):
                state = self._flush_open_legs_eod(engine, broker, state, last_ts_ns, last_row)
            if state.phase not in (StranglePhase.CLOSED, StranglePhase.HALTED):
                state = self._settle_unclosed_legs_eod(state, engine, last_row, day_costs)
            self._record_closed_trade(day_results, day_str, state, base_realized, base_charges)
        elif state.trades_today > len(day_results):
            has_fill = any(
                leg is not None and (leg.entry_filled_qty > 0 or leg.closed_exit_qty > 0)
                for leg in (state.ce_leg, state.pe_leg)
            )
            if has_fill:
                self._record_closed_trade(day_results, day_str, state, base_realized, base_charges)
        return day_results

    def _run_day(self, trade_d: date, day_rows: list[HistoricalTickRow]) -> list[DailyTradeResult]:
        day_str = trade_d.isoformat()
        day_costs = self._costs.for_date(trade_d)
        engine = StrangleEngine(self._cfg, day_costs)
        broker = PaperBroker(day_costs, sim_config=self._sim_cfg)
        state = engine.initial_state(day_str, is_expiry_day=self._is_expiry_day(trade_d))
        ce_contract: OptionContract | None = None
        pe_contract: OptionContract | None = None
        last_ts_ns = 0
        last_row: HistoricalTickRow | None = None
        day_results: list[DailyTradeResult] = []
        base_realized = 0
        base_charges = 0

        for row in day_rows:
            ist_sec = parse_ist_time_sec(row.ist_time)
            ts_ns = ist_sec * 1_000_000_000
            last_ts_ns = ts_ns
            last_row = row

            if state.phase is StranglePhase.IDLE or (
                state.phase is StranglePhase.CLOSED and self._cfg.allow_reentry
            ):
                prev_trades = state.trades_today
                state, ce_contract, pe_contract = self._try_day_entry(
                    engine, broker, state, trade_d, row, ist_sec, ts_ns
                )
                if state.trades_today > prev_trades and state.phase is StranglePhase.CLOSED:
                    state = replace(state, last_closed_ist_sec=ist_sec)
                    base_realized, base_charges = self._record_closed_trade(
                        day_results, day_str, state, base_realized, base_charges
                    )
                continue

            if state.phase in (StranglePhase.CLOSED, StranglePhase.HALTED):
                break

            if ce_contract is None or pe_contract is None:
                raise RuntimeError("Missing active contracts during backtest replay")
            prev_phase = state.phase
            state = self._step_active_row(
                engine, broker, state, row, ce_contract.token, pe_contract.token, ist_sec, ts_ns
            )
            if state.phase is StranglePhase.CLOSED and prev_phase is not StranglePhase.CLOSED:
                state = replace(state, last_closed_ist_sec=ist_sec)
                base_realized, base_charges = self._record_closed_trade(
                    day_results, day_str, state, base_realized, base_charges
                )

        return self._finalize_day(
            engine,
            broker,
            state,
            day_results,
            day_str,
            last_ts_ns,
            last_row,
            day_costs,
            base_realized,
            base_charges,
        )

    def _try_day_entry(
        self,
        engine: StrangleEngine,
        broker: PaperBroker,
        state: StrangleState,
        trade_d: date,
        row: HistoricalTickRow,
        ist_sec: int,
        ts_ns: int,
    ) -> tuple[StrangleState, OptionContract | None, OptionContract | None]:
        if not (self._cfg.entry_start_sec <= ist_sec <= self._cfg.entry_end_sec):
            return state, None, None
        if self._cfg.balance_premium_max_steps > 0:
            raise ValueError(
                "Backtester row-only CSV lacks option-chain LTPs required for "
                "balance_premium_max_steps > 0"
            )
        try:
            expiry = self._master.select_expiry(trade_d, self._cfg.min_dte, self._cfg.max_dte)
            ce, pe = self._master.select_strangle_contracts(
                expiry, row.spot_paise, self._cfg.otm_offset_mode, self._cfg.otm_offset_value
            )
            ce_tick, pe_tick = _row_to_ticks(row, ce.token, pe.token, ist_sec, ts_ns)
            broker.on_tick(ce_tick)
            broker.on_tick(pe_tick)
            state, intents = engine.request_entry(
                state, EntryQuotes(ce, pe, ce_tick, pe_tick, row.spot_paise)
            )
            return dispatch_intents(engine, broker, state, intents, ts_ns), ce, pe
        except (LookupError, ValueError):
            return state, None, None

    @staticmethod
    def _step_active_row(
        engine: StrangleEngine,
        broker: PaperBroker,
        state: StrangleState,
        row: HistoricalTickRow,
        ce_token: str,
        pe_token: str,
        ist_sec: int,
        ts_ns: int,
    ) -> StrangleState:
        ce_tick, pe_tick = _row_to_ticks(row, ce_token, pe_token, ist_sec, ts_ns)
        # Refresh both leg LTP/bids and broker quotes before order updates (prevents stale t-1 SL).
        engine.record_tick_ltp(
            ce_tick.token, ce_tick.ltp_paise, bid_paise=ce_tick.bid_paise, ts_ns=ce_tick.ts_ns
        )
        engine.record_tick_ltp(
            pe_tick.token, pe_tick.ltp_paise, bid_paise=pe_tick.bid_paise, ts_ns=pe_tick.ts_ns
        )
        broker_updates = broker.on_tick(ce_tick) + broker.on_tick(pe_tick)
        for upd in broker_updates:
            state, followups = engine.on_order_update(state, upd)
            if followups:
                state = dispatch_intents(engine, broker, state, followups, ts_ns)

        for tick in (ce_tick, pe_tick):
            state, tick_intents = engine.on_option_tick(state, tick)
            if tick_intents:
                state = dispatch_intents(engine, broker, state, tick_intents, ts_ns)

        state, gap_intents = engine.check_gap_escalation_timeouts(state, ts_ns)
        if gap_intents:
            state = dispatch_intents(engine, broker, state, gap_intents, ts_ns)

        spot_tick = Tick(
            "SENSEX_SPOT", row.spot_paise, row.spot_paise, row.spot_paise, ts_ns, ist_sec
        )
        state, spot_intents = engine.on_spot_tick(state, spot_tick)
        if spot_intents:
            state = dispatch_intents(engine, broker, state, spot_intents, ts_ns)
        return state

    @staticmethod
    def _summarize(results: list[DailyTradeResult]) -> BacktestReport:
        total = len(results)
        if total == 0:
            return BacktestReport(0, 0, 0, 0.0, 0, 0, 0, 0, 0.0, 0, 0, ())

        wins = losses = breakevens = gross_wins = gross_losses = 0
        gross_pnl = charges = net_pnl = equity = peak = max_dd = cur_streak = max_streak = 0

        for r in results:
            gross_pnl += r.gross_pnl_paise
            charges += r.charges_paise
            net_pnl += r.net_pnl_paise
            equity += r.net_pnl_paise
            peak = max(peak, equity)
            max_dd = max(max_dd, peak - equity)

            if r.net_pnl_paise > 0:
                wins += 1
                gross_wins += r.net_pnl_paise
                cur_streak = 0
            elif r.net_pnl_paise < 0:
                losses += 1
                gross_losses += -r.net_pnl_paise
                cur_streak += 1
                max_streak = max(max_streak, cur_streak)
            else:
                breakevens += 1
                cur_streak = 0

        pf = (
            float(gross_wins) / float(gross_losses)
            if gross_losses > 0
            else (float("inf") if gross_wins > 0 else 0.0)
        )
        return BacktestReport(
            total_trades=total,
            winning_trades=wins,
            losing_trades=losses,
            win_rate=wins / total,
            gross_pnl_paise=gross_pnl,
            total_charges_paise=charges,
            net_pnl_paise=net_pnl,
            expectancy_paise=net_pnl // total,
            profit_factor=pf,
            max_drawdown_paise=max_dd,
            max_losing_streak=max_streak,
            trades=tuple(results),
            breakeven_trades=breakevens,
        )
