# TradeJack Blueprint — Architecture, Compliance & Tax Readiness

## 1. System Architecture

| Module | Responsibility |
|---|---|
| `src/algotrader/config.py` | Immutable configs (`StrategyConfig`, `CostConfig`, `RiskConfig`, `BrokerConfig`), env loader (`.env`), IST time parsing |
| `src/algotrader/models.py` | Slotted frozen integer-paise domain models (`OptionContract`, `Tick`, `EntryQuotes`, `LegPosition`, `OrderIntent`, `StrangleState`) |
| `src/algotrader/costs.py` | Exact integer-paise BSE F&O charge breakdown (brokerage, STT, exchange txn, SEBI fee, stamp duty, GST), slippage & tick rounding |
| `src/algotrader/scrip_master.py` | Dynamic Angel One `OpenAPIScripMaster` parser (`BFO` `SENSEX` `OPTIDX`), auto lot-size (`20 -> 25` from Jan 2027), premium-balanced strike selection |
| `src/algotrader/strategy.py` | Zero-allocation neutral-tick state machine (`StrangleEngine`): SL-L, trailing SL, move-to-cost, fixed TP, gap escalation, Thursday/0-DTE 12:00 PM exit, early stagnation exit |
| `src/algotrader/risk_guard.py` | Thread-safe `< 10 OPS` 1-second sliding-window limiter, proxy-bypassed IPv4/IPv6 checks, daily net/MTM loss breaker & disk `KILL_SWITCH` |
| `src/algotrader/broker_errors.py` | Typed SmartAPI error taxonomy separating transient, auth, rate-limit, static-IP, rejected, and ambiguous write failures |
| `src/algotrader/broker.py` | `PaperBroker`, `SmartAPIBroker` (`TOTP`, `placeOrderFullResponse` with `producttype=INTRADAY` & `<=19`-char `TJ...` `ordertag`, `modifyOrder`, `cancelOrder`, `orderBook`, `tradeBook`, `rmsLimit`, `position`, `holding`, `ltpData`, verified-TLS `SmartWebSocketV2`, proxy/CA fail-closed, handler-level secret redaction), `dispatch_intents_safe` |
| `src/algotrader/limit_ladder.py` | BFO-safe marketable `LIMIT` escalation ladder (`LimitLadderConfig`, bid/ask reference pricing, step escalation incl. under `HALTED`/`KILL_SWITCH`) |
| `src/algotrader/paper_sim.py` | Realistic paper simulation (RTT latency, depleting 5-level depth VWAP, residual sweep, size impact, cancel-vs-SL race) |
| `src/algotrader/sizing.py` | O(1)/O(log N) 50/50 capital-to-lot allocator (`require_equal_lots=True` default) & BFO `freeze_qty` order slicing |
| `src/algotrader/dynamic_entry.py` | Downward-ratcheting `BUY STOPLOSS_LIMIT` dip-trailing engine (persisted watch state, cooldown, zero-price guards) |
| `src/algotrader/dynamic_pair.py` | Paired CE/PE `DynamicPairCoordinator` wired into `runner.py` (`--entry-mode dynamic_buy_stop`, persisted in `*_pair.json`) |
| `src/algotrader/decision_math.py` | Pure-stdlib Black-76 pricing/IV/Greeks (analytical calendar theta), post-charge breakevens, pre-trade Decision Card, mid-trade payoff snapshot, and dynamic buy-stop dip preview |
| `src/algotrader/move_gate.py` | Causal 09:20 OR5 volatility gate, verified BSE 2026–H1 2027 holiday-shifted expiry calendar, Duan-smeared Ridge excursion model, nested OOS cutoff selector, and live `compute_strangle_breakeven_metrics()` |
| `src/algotrader/runtime.py` | IST clock, sleep inhibitor, signal handlers, `build_order_tag`, `PendingIntentQueue`, `SessionHealthStats` |
| `src/algotrader/reconcile.py` | Triple-source broker reconciliation (`orderBook` + `tradeBook` + `position`) |
| `src/algotrader/state_store.py` | Atomic `fsync` + `os.replace` JSON state persistence & order-book reconciliation |
| `src/algotrader/ledger.py` | Append-only JSONL audit & tax ledger (`TradeLedger`, defaulting to `data/paper_ledger.jsonl` for paper and `data/tradejack_ledger.jsonl` for live) with Indian FY grouping, ICAI F&O turnover, and CSV export |
| `src/algotrader/runner.py` | Lock-free `SimpleQueue` resilient `09:00-15:30 IST` orchestrator for live/paper sessions |
| `src/algotrader/backtest.py` | Multi-day historical CSV replay engine sharing the live state machine |
| `src/algotrader/cli.py` | `tradejack` / `algotrader` CLI (`status`, `trade`, `paper-live`, `plan-allocation`, `move-gate`, `backtest`, `sweep`, `tax-report`) |

## 2. Strategy Rules Encoded

- **Strike Selection:** Symmetric distance from Sensex spot (`points` or `percent`), with optional adjacent-strike nudge (`balance_premium_max_steps`, `balance_premium_max_skew_bps`) to keep CE and PE premiums balanced.
- **Trading Days:** All trading days (`0–7 DTE` default window), strictly **intraday only** (`producttype="INTRADAY"` by default, configurable to `"CARRYFORWARD"`).
- **Mandatory Time Exits:**
  - **Thursday / 0-DTE expiry:** Hard square-off at **12:00 PM IST** (`expiry_day_squareoff_ist`).
  - **Non-expiry days:** Hard square-off at **15:10 PM IST** (`squareoff_ist`).
- **Stagnation Exit:** Early exit of both legs if spot stays inside `stagnation_min_spot_move_bps` after `stagnation_check_sec` and combined PnL sits within the small-loss/small-profit band.
- **Phone Monitoring:** All SmartAPI orders hit the same Angel One client account and appear immediately in the **Angel One mobile app** (**Orders** / **Positions**) for live monitoring and manual override.

## 3. Angel One SmartAPI Compliance Checklist (2026)

1. **SmartAPI App:** Created at `https://smartapi.angelone.in/new/apps` under your own Client ID as a **Tech-savvy Retail Investor** running self-developed code.
2. **Static IPv4 / IPv6 (mandatory for live orders since 01-Apr-2026):** Dynamic home broadband IPs fail when rotated. Defaults to IPv4 `apiconnect.angelone.in` (`ANGEL_STATIC_IPV4`); optionally set `ANGEL_USE_IPV6_ENDPOINT=true` with `ANGEL_STATIC_IPV6` for dual-stack `apiconnect-v2.angelone.in`. See [NETWORK_AND_STATIC_IP.md](NETWORK_AND_STATIC_IP.md) for static-IP options.
3. **Order Rate Cap:** `RiskConfig.max_ops <= 9` enforces staying strictly below the **10 OPS** retail threshold.
4. **Exchange-Side Stops:** `BFO` uses `variety="STOPLOSS"`, `ordertype="STOPLOSS_LIMIT"` (never `ROBO`).
5. **Secrets Hygiene:** Store `ANGEL_API_KEY`, `ANGEL_CLIENT_CODE`, `ANGEL_PIN`, `ANGEL_TOTP_SECRET`, and `ANGEL_STATIC_IPV4` only in local `.env` / OS environment variables.

## 4. Structuring & Taxation Notes for TradeJack (Consult a CA)

> *Informational summary only — confirm entity choice, GST/audit requirements, and RBI NBFC rules with a Chartered Accountant before incorporating.*

- **F&O Classification:** Under Indian Income Tax law, Futures & Options trading is treated as **Non-Speculative Business Income** (not capital gains).
- **Tax-Deductible Business Expenses:** Brokerage, STT, BSE transaction charges, SEBI fees, stamp duty, GST on fees, data/VPS/software subscriptions, proportionate internet/electricity, and hardware depreciation.
- **Loss Carry-Forward:** Net F&O losses can be carried forward for up to **8 assessment years** if ITR is filed on or before the due date.
- **ICAI F&O Turnover (for Section 44AB tax audit check):**
  - `TradeLedger` exports **both** `abs_pnl_turnover_paise` (`sum(|profit| + |loss|)`) and `option_sell_premium_paise` (`sum(exit_turnover)` on long options) for CA reconciliation.
  - With >=95% digital transactions (standard for online brokers), the statutory tax audit turnover threshold is ₹10 crore (check current FY applicability and presumptive taxation caveats with your CA).
- **Entity Comparison (General Trade-offs):**
  - **Sole Proprietorship:** Lowest setup/compliance cost, individual slab rates, unlimited liability.
  - **LLP:** Limited liability, moderate ROC compliance, flat 30% + surcharge/cess tax rate.
  - **Private Limited Company:** Limited liability, concessional corporate rate (~25.168% under Section 115BAA incl. surcharge/cess), highest audit/ROC compliance. **Important:** Verify with a CA whether a pure trading company triggers RBI's NBFC 50-50 financial-asset/income principal-business test before registering a Pvt. Ltd.
