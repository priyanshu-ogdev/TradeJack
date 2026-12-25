from __future__ import annotations

import logging
import queue
import time
from dataclasses import dataclass
from datetime import date

from algotrader.broker import BrokerAdapter, dispatch_intents
from algotrader.config import CostConfig, RiskConfig, StrategyConfig
from algotrader.ledger import LedgerMode, TradeLedger
from algotrader.models import (
    EntryQuotes,
    ExitReason,
    IntentType,
    LegPosition,
    LegStatus,
    OptionType,
    OrderIntent,
    OrderType,
    OrderUpdate,
    OrderVariety,
    Side,
    StranglePhase,
    StrangleState,
    Tick,
)
from algotrader.risk_guard import DailyRiskGuard
from algotrader.scrip_master import SensexScripMaster
from algotrader.state_store import JsonStateStore, reconcile_with_broker_snapshot
from algotrader.strategy import StrangleEngine

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SessionConfig:
    trade_date: date
    strategy: StrategyConfig
    costs: CostConfig
    risk: RiskConfig
    spot_token: str = "SENSEX_SPOT"  # noqa: S105
    order_poll_interval_sec: float = 1.5
    ledger_mode: LedgerMode = "PAPER"


class TradingSessionRunner:
    """Orchestrates lock-free tick queue -> StrangleEngine -> RiskGuard -> BrokerAdapter."""

    def __init__(
        self,
        session_config: SessionConfig,
        scrip_master: SensexScripMaster,
        broker: BrokerAdapter,
        state_store: JsonStateStore | None = None,
        ledger: TradeLedger | None = None,
    ) -> None:
        self._trade_date = session_config.trade_date
        self._cfg = session_config.strategy
        self._costs = session_config.costs
        self._risk_cfg = session_config.risk
        self._spot_token = session_config.spot_token
        self._order_poll_interval_ns = round(
            max(0.1, session_config.order_poll_interval_sec) * 1_000_000_000
        )
        self._ledger_mode = session_config.ledger_mode
        self._master = scrip_master
        self._broker = broker
        self._store = state_store
        self._ledger = ledger
        self._risk = DailyRiskGuard(session_config.risk)
        self._engine = StrangleEngine(session_config.strategy, session_config.costs)
        self._queue: queue.SimpleQueue[Tick] = queue.SimpleQueue()
        self._quotes: dict[str, Tick] = {}
        self._last_poll_ns = 0
        self._state = self._restore_and_reconcile()

    def _restore_and_reconcile(self) -> StrangleState:
        loaded = self._store.load() if self._store is not None else None
        if loaded is None or loaded.trade_date != self._trade_date.isoformat():
            is_exp = self._is_trade_date_expiry()
            return self._engine.initial_state(self._trade_date.isoformat(), is_expiry_day=is_exp)

        order_book = self._broker.fetch_order_book()
        reconciled, repair_intents = reconcile_with_broker_snapshot(
            loaded, order_book, self._cfg, self._costs
        )
        if repair_intents:
            reconciled = dispatch_intents(
                self._engine,
                self._broker,
                reconciled,
                repair_intents,
                on_state_step=self._save_state,
            )
        if reconciled is not loaded:
            self._save_state(reconciled)
        if self._ledger is not None:
            self._ledger.record_strangle_state(reconciled, self._costs, mode=self._ledger_mode)
        return reconciled

    def _is_trade_date_expiry(self) -> bool:
        if self._trade_date.weekday() == 3:
            return True
        try:
            expiry = self._master.select_expiry(
                self._trade_date, self._cfg.min_dte, self._cfg.max_dte
            )
            return expiry == self._trade_date
        except LookupError:
            return False

    def _save_state(self, state: StrangleState) -> None:
        if self._store is not None:
            self._store.save(state)

    @property
    def state(self) -> StrangleState:
        return self._state

    @property
    def tick_queue(self) -> queue.SimpleQueue[Tick]:
        return self._queue

    def push_tick(self, tick: Tick) -> None:
        self._queue.put(tick)

    def poll_open_orders(self) -> None:
        tracked: list[str] = []
        for leg in (self._state.ce_leg, self._state.pe_leg):
            if leg is None or leg.status is LegStatus.CLOSED:
                continue
            tracked.extend(
                oid for oid in (leg.entry_order_id, leg.sl_order_id, leg.exit_order_id) if oid
            )
        prev_state = self._state
        if tracked:
            for upd in self._broker.poll_order_updates(tracked):
                self._apply_order_update(upd)
        self._repair_missing_exchange_sls()
        self._persist_structural_change(prev_state)

    def _repair_missing_exchange_sls(self) -> None:
        now_ns = time.monotonic_ns()
        for leg_side, leg in (
            (OptionType.CE, self._state.ce_leg),
            (OptionType.PE, self._state.pe_leg),
        ):
            if (
                leg is None
                or leg.status is not LegStatus.OPEN
                or leg.sl_order_id is not None
                or leg.sl_trigger_paise <= 0
                or leg.qty <= 0
            ):
                continue
            quote = self._quotes.get(leg.contract.token)
            if quote is not None and 0 < quote.ltp_paise <= leg.sl_trigger_paise:
                logger.error(
                    "Missing SL on %s and LTP %d <= trigger %d; exiting at market",
                    leg.contract.symbol,
                    quote.ltp_paise,
                    leg.sl_trigger_paise,
                )
                intent = OrderIntent(
                    intent_type=IntentType.EXIT_MARKET,
                    leg_side=leg_side,
                    contract=leg.contract,
                    transaction_type=Side.SELL,
                    variety=OrderVariety.NORMAL,
                    order_type=OrderType.MARKET,
                    qty=leg.qty,
                    reason=ExitReason.SL_REJECTED_EXIT,
                )
            else:
                logger.error("Repairing missing exchange SL for open leg %s", leg.contract.symbol)
                intent = OrderIntent(
                    intent_type=IntentType.PLACE_SL,
                    leg_side=leg_side,
                    contract=leg.contract,
                    transaction_type=Side.SELL,
                    variety=OrderVariety.STOPLOSS,
                    order_type=OrderType.STOPLOSS_LIMIT,
                    qty=leg.qty,
                    price_paise=leg.sl_limit_paise,
                    trigger_paise=leg.sl_trigger_paise,
                    reason="REPAIR_MISSING_SL",
                )
            try:
                self._state = dispatch_intents(
                    self._engine, self._broker, self._state, (intent,), now_ns, self._save_state
                )
            except (OSError, RuntimeError, ValueError) as exc:
                logger.error("Failed missing-SL repair for %s: %s", leg.contract.symbol, exc)

    def _dispatch_with_sl_rollback(
        self,
        prev_state: StrangleState,
        intents: tuple[OrderIntent, ...],
        ts_ns: int,
    ) -> None:
        only_modify_sl = all(i.intent_type is IntentType.MODIFY_SL for i in intents)
        try:
            self._state = dispatch_intents(
                self._engine, self._broker, self._state, intents, ts_ns, self._save_state
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if only_modify_sl:
                logger.warning("MODIFY_SL failed (%s); keeping prior exchange SL state", exc)
                self._state = prev_state
                return
            raise

    def drain_queue(self, now_ist_sec: int | None = None) -> None:
        prev_state = self._state
        now_ns = time.monotonic_ns()

        if self._risk.is_kill_switch_active(force=True):
            self._state, intents = self._engine.force_squareoff(self._state, ExitReason.KILL_SWITCH)
            if intents:
                self._state = dispatch_intents(
                    self._engine, self._broker, self._state, intents, now_ns, self._save_state
                )
            self._persist_structural_change(prev_state)
        elif now_ist_sec is not None:
            sq_sec = self._cfg.effective_squareoff_sec(self._state.is_expiry_day)
            if now_ist_sec >= sq_sec and self._state.phase not in (
                StranglePhase.IDLE,
                StranglePhase.CLOSED,
                StranglePhase.HALTED,
            ):
                self._state, intents = self._engine.force_squareoff(
                    self._state, ExitReason.TIME_SQUAREOFF
                )
                if intents:
                    self._state = dispatch_intents(
                        self._engine, self._broker, self._state, intents, now_ns, self._save_state
                    )
                self._persist_structural_change(prev_state)

        while True:
            try:
                tick = self._queue.get_nowait()
            except queue.Empty:
                break
            self.process_tick(tick)

        if self._last_poll_ns == 0 or (now_ns - self._last_poll_ns) >= self._order_poll_interval_ns:
            self._last_poll_ns = now_ns
            self.poll_open_orders()

    def _compute_unrealized_pnl_paise(self) -> int:
        unrealized = 0
        for leg in (self._state.ce_leg, self._state.pe_leg):
            if leg is None or leg.status is not LegStatus.OPEN:
                continue
            quote = self._quotes.get(leg.contract.token)
            if quote is not None and quote.ltp_paise > 0:
                unrealized += (quote.ltp_paise - leg.entry_price_paise) * leg.qty
        return unrealized

    def _check_mtm_daily_loss(self, ts_ns: int) -> None:
        if self._state.phase not in (
            StranglePhase.ACTIVE_BOTH,
            StranglePhase.CE_STOPPED_PE_ACTIVE,
            StranglePhase.PE_STOPPED_CE_ACTIVE,
        ):
            return
        net_realized = self._state.realized_pnl_paise - self._state.charges_paise
        unrealized = self._compute_unrealized_pnl_paise()
        if not self._risk.is_daily_loss_breached(net_realized, unrealized):
            return
        self._state, breach_intents = self._engine.force_squareoff(
            self._state, ExitReason.KILL_SWITCH
        )
        if breach_intents:
            self._state = dispatch_intents(
                self._engine,
                self._broker,
                self._state,
                breach_intents,
                ts_ns,
                self._save_state,
            )

    def process_tick(self, tick: Tick) -> None:
        if tick.ltp_paise <= 0:
            return
        self._quotes[tick.token] = tick
        prev_state = self._state

        if self._risk.is_kill_switch_active():
            self._state, intents = self._engine.force_squareoff(self._state, ExitReason.KILL_SWITCH)
            if intents:
                self._state = dispatch_intents(
                    self._engine, self._broker, self._state, intents, tick.ts_ns, self._save_state
                )
            self._persist_structural_change(prev_state)
            return

        if tick.token == self._spot_token:
            self._state, spot_intents = self._engine.on_spot_tick(self._state, tick)
            if spot_intents:
                self._state = dispatch_intents(
                    self._engine,
                    self._broker,
                    self._state,
                    spot_intents,
                    tick.ts_ns,
                    self._save_state,
                )
            else:
                self._handle_spot_tick(tick)
        else:
            for upd in self._broker.on_tick(tick):
                self._apply_order_update(upd)
            self._state, intents = self._engine.on_option_tick(self._state, tick)
            if intents:
                self._dispatch_with_sl_rollback(prev_state, intents, tick.ts_ns)

        self._check_mtm_daily_loss(tick.ts_ns)
        self._persist_structural_change(prev_state)

    def _handle_spot_tick(self, tick: Tick) -> None:
        if self._state.phase not in (StranglePhase.IDLE, StranglePhase.CLOSED):
            return
        if not (self._cfg.entry_start_sec <= tick.ist_sec_of_day <= self._cfg.entry_end_sec):
            return

        try:
            expiry = self._master.select_expiry(
                self._trade_date, self._cfg.min_dte, self._cfg.max_dte
            )
            ltp_map = {
                tok: q.ltp_paise
                for tok, q in self._quotes.items()
                if not self._is_quote_stale(tick.ts_ns, q.ts_ns)
            }
            ce, pe = self._master.select_balanced_strangle_contracts(
                expiry=expiry,
                spot_paise=tick.ltp_paise,
                offset_mode=self._cfg.otm_offset_mode,
                offset_value=self._cfg.otm_offset_value,
                ltp_by_token=ltp_map,
                max_adjust_steps=self._cfg.balance_premium_max_steps,
                max_skew_bps=self._cfg.balance_premium_max_skew_bps,
                min_option_premium_paise=self._cfg.min_option_premium_paise,
            )
            ce_q = self._quotes.get(ce.token)
            pe_q = self._quotes.get(pe.token)
            if ce_q is None or pe_q is None:
                return
            if self._is_quote_stale(tick.ts_ns, ce_q.ts_ns) or self._is_quote_stale(
                tick.ts_ns, pe_q.ts_ns
            ):
                return

            ce_px = ce_q.ask_paise or ce_q.ltp_paise
            pe_px = pe_q.ask_paise or pe_q.ltp_paise
            combined_premium = (ce_px * ce.lot_size + pe_px * pe.lot_size) * self._cfg.lots
            net_pnl = self._state.realized_pnl_paise - self._state.charges_paise
            if not self._risk.can_open_trade(net_pnl, self._state.trades_today, combined_premium):
                return

            quotes = EntryQuotes(ce, pe, ce_q, pe_q, tick.ltp_paise)
            self._state, intents = self._engine.request_entry(self._state, quotes)
        except (LookupError, ValueError) as exc:
            logger.warning("Entry skipped on tick: %s", exc)
            return

        if intents:
            self._state = dispatch_intents(
                self._engine, self._broker, self._state, intents, tick.ts_ns, self._save_state
            )

    def _is_quote_stale(self, now_ns: int, quote_ts_ns: int) -> bool:
        return (
            now_ns > 0
            and quote_ts_ns > 0
            and (now_ns - quote_ts_ns) > self._risk_cfg.quote_max_age_ns
        )

    def _apply_order_update(self, update: OrderUpdate) -> None:
        prev_state = self._state
        self._state, followups = self._engine.on_order_update(self._state, update)
        if followups:
            self._dispatch_with_sl_rollback(prev_state, followups, update.ts_ns)

    def _persist_structural_change(self, prev_state: StrangleState) -> None:
        if self._state is prev_state:
            return
        stag_crossed = (
            prev_state.max_spot_move_bps < self._cfg.stagnation_min_spot_move_bps
            and self._state.max_spot_move_bps >= self._cfg.stagnation_min_spot_move_bps
        )
        structural = (
            self._state.phase is not prev_state.phase
            or self._state.trades_today != prev_state.trades_today
            or self._state.realized_pnl_paise != prev_state.realized_pnl_paise
            or stag_crossed
            or _leg_sig(self._state.ce_leg) != _leg_sig(prev_state.ce_leg)
            or _leg_sig(self._state.pe_leg) != _leg_sig(prev_state.pe_leg)
        )
        if structural:
            if self._store is not None:
                self._store.save(self._state)
            has_closed_leg = (
                self._state.ce_leg is not None and self._state.ce_leg.status is LegStatus.CLOSED
            ) or (self._state.pe_leg is not None and self._state.pe_leg.status is LegStatus.CLOSED)
            if self._ledger is not None and has_closed_leg:
                self._ledger.record_strangle_state(self._state, self._costs, mode=self._ledger_mode)


def _leg_sig(leg: LegPosition | None) -> tuple[object, ...]:
    if leg is None:
        return ()
    return (
        leg.status,
        leg.entry_order_id,
        leg.sl_order_id,
        leg.sl_trigger_paise,
        leg.exit_order_id,
    )
