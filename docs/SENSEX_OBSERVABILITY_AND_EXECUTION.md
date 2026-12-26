# Sensex Real-Time Observability, Order Mechanics & Execution Reference

SmartAPI endpoint reference for Angel One (`v1` IPv4 `https://apiconnect.angelone.in` by default; dual-stack `v2` IPv6 `https://apiconnect-v2.angelone.in` verified live when `ANGEL_USE_IPV6_ENDPOINT=true`, SDK `smartapi-python 1.5.5`), **`data/scrip_master_bfo.json`**, and **TradeJack** source code.

---

## 1. Sensex Contract & Identifier Matrix (Verified Live)

| Instrument | Exchange Segment | WebSocket `exchangeType` | Token / Symbol | Key Specs |
|---|---|---|---|---|
| **Sensex Spot Index** | `BSE` (Cash) | `3` (`BSE_CM`) | Token `99919000`, symbol `SENSEX` | Cash index (no volume, OI, or depth) |
| **Sensex Options (CE/PE)** | `BFO` (BSE F&O) | `4` (`BSE_FO`) | Dynamic from `OpenAPIScripMaster.json` (`3,862` contracts cached) | `instrumenttype="OPTIDX"`, `name="SENSEX"` |

**Live Contract Specs (from `data/scrip_master_bfo.json`):**
- **Expiries:** Weekly every **Thursday** (holiday-shifted backward — verified BSE 2026–2027 calendar in `move_gate.BSE_TRADING_HOLIDAYS_2026_2027`, e.g. `2026-03-25`, `2026-05-27`, `2027-04-13`). Cached nearest expiries: `24DEC2026`, `31DEC2026`, `07JAN2027`, `14JAN2027`, `21JAN2027`, `04FEB2027`, `25FEB2027`, `25MAR2027`, `24JUN2027`.
- **Lot Size Rollover:**
  - `24DEC2026`, `31DEC2026` → **`20`** qty/lot
  - **`07JAN2027` onward** → **`25`** qty/lot *(auto-read dynamically from ScripMaster — never hardcode)*
- **Tick Size:** **`5` paise (`₹0.05`)** across all Sensex option strikes.
- **Freeze Quantity:** **`1000`** qty per single order (`50` lots at size 20; `40` lots at size 25). Standalone slicing helpers exist in `sizing.compute_order_slices()` / `SmartAPIBroker.submit_sliced_intent()`; live `StrangleEngine` / `TradingSessionRunner` currently caps execution at **1 freeze-qty order per leg**.

---

## 2. All Real-Time Data Available for Sensex & Options

### A. REST `getMarketData(mode="FULL", ...)` — Live Snapshot Fields

| Field | `BSE` Spot (`99919000`) | `BFO` Option (`CE`/`PE`) | Meaning / Notes |
|---|---|---|---|
| `ltp` | `82179.2` (₹) | `328.9` / `303.0` (₹) | Last traded price (always in **rupees** on REST) |
| `open`, `high`, `low`, `close` | Live values | Live values | Intraday OHLC + previous session close |
| `netChange`, `percentChange` | `-786.13`, `-0.95%` | Live values | Change vs previous close |
| `exchFeedTime`, `exchTradeTime` | Feed time (`tradeTime` epoch 0) | Both populated | Exchange freshness timestamps |
| `lastTradeQty` | `0` | Live qty (e.g. `60`, `20`) | Contracts in last print |
| `avgPrice` | `0.0` | Live VWAP (e.g. `261.75`) | Day's volume-weighted average price |
| `tradeVolume` | `0` | Live contracts | Day's traded volume |
| `opnInterest` | `0` | Live OI (e.g. `125440`) | Open interest (contracts) |
| `lowerCircuit`, `upperCircuit` | `0.0` | `0.05` .. `1368.25` | Dynamic price bands for options |
| `52WeekLow`, `52WeekHigh` | `0.0` | Populated | Contract lifetime high/low |
| `totBuyQuan`, `totSellQuan` | `0` | Populated during market hrs | Aggregate bid/ask qty (`0` after close) |
| `depth.buy[0..4]`, `depth.sell[0..4]` | Zeros | 5-level `{price, quantity, orders}` | Live best 5 bid/ask (`0` after close) |

### B. `SmartWebSocketV2` (`wss://smartapisocket.angelone.in/smart-stream`) — Streaming Fields

TradeJack subscribes in **`mode=3` (`SNAP_QUOTE`, 379-byte little-endian binary packet)** with verified TLS (`CERT_REQUIRED`, TLS 1.2+):

- **Mode 1 (`LTP`):** `subscription_mode`, `exchange_type`, `token`, `sequence_number`, `exchange_timestamp`, `last_traded_price` (**integer paise**).
- **Mode 2 (`QUOTE`) adds:** `last_traded_quantity`, `average_traded_price`, `volume_trade_for_the_day`, `total_buy_quantity`, `total_sell_quantity`, `open_price_of_the_day`, `high_price_of_the_day`, `low_price_of_the_day`, `closed_price`.
- **Mode 3 (`SNAP_QUOTE`) adds:** `last_traded_timestamp`, `open_interest`, `open_interest_change_percentage` *(treat with caution — can carry raw/placeholder values on some feeds)*, `upper_circuit_limit`, `lower_circuit_limit`, `52_week_high_price`, `52_week_low_price`, `best_5_buy_data[0..4]`, `best_5_sell_data[0..4]` (each `{flag, quantity, price, no of orders}`).
  - **SDK Quirk (`smartapi-python 1.5.5`, lines 379–380):** The SDK intentionally swaps `best_5_buy_data` and `best_5_sell_data` after checking `flag == 0`. Verify best bid `<` best ask once market opens.
- **Mode 4 (`DEPTH`):** 20-level `depth_20_buy_data` / `depth_20_sell_data` — **NSE_CM (`exchangeType=1`) only** in `smartapi-python 1.5.5` (raises `ValueError` for `BSE_FO` `exchangeType=4`).
- **TradeJack hot-path (`parse_ws_quote`):** Extracts `token`, `ltp_paise`, `bid_paise` (`best_5_buy_data[0]`), `ask_paise` (`best_5_sell_data[0]`), `ts_ns`, `ist_sec_of_day` (derived from `exchange_timestamp` when present), `bids`/`asks` (5-level depth tuples), `exchange_ts_ms`, and `is_rest_fallback`. Extend a separate analytics record if you want live OI, VWAP, and volume logging.

### C. Historical Candles & Analytics Endpoints (Live Tested)

| Endpoint | Works for BSE Sensex? | Notes |
|---|---|---|
| `getCandleData` (`BSE`, `99919000`, `FIVE_MINUTE`) | **Yes** | Returns `[timestamp_ist, open, high, low, close, volume]` (`volume=0` for index) |
| `getMarginApi` (`BFO`, `orderType` required) | **Yes** | Live test: 1 lot `82700CE @ 303.00` + `81700PE @ 328.90` = **`₹12,638.00`** exact premium |
| `estimateCharges` (`BFO`) | **Yes** | Returns per-order & summary fee breakup (see discrepancy note in §5) |
| `optionGreek` (`SENSEX`, `31DEC2026`) | **No (`AB9019`)** | Returns `"No Data Available"` — compute IV/Delta/Gamma/Theta/Vega locally (Black-76) if needed |
| `putCallRatio()` | **No (0 matches)** | 223 rows returned, NSE/NFO only — compute Sensex PCR locally from BFO `opnInterest` (`∑PE OI / ∑CE OI`) |

---

## 3. Order Types — Buying at an Exact Trigger Price & Stop-Loss Mechanics

### What Is "Buy the Moment It Touches That Price" Called?

| Order Goal | SmartAPI `variety` | `ordertype` | `transactiontype` | Price Rule | Behavior on BSE `BFO` |
|---|---|---|---|---|---|
| **Buy now** | `NORMAL` | `MARKET` | `BUY` | `price="0"` | Immediate fill at ask (slippage risk on wide spreads) |
| **Buy on dip / at-or-below price** | `NORMAL` | `LIMIT` | `BUY` | `price <= ask` | Sits in book until seller offers `<= price`. *(Warning: placing `LIMIT` BUY **above** LTP fills immediately!)* |
| **Buy on breakout the moment price touches X** *(Buy Stop-Limit)* | **`STOPLOSS`** | **`STOPLOSS_LIMIT`** | **`BUY`** | **`0 < trigger <= price`** | **Waits** until option touches/rises to `triggerprice`, then fires a `LIMIT` buy up to `price` (buffer above trigger prevents missed fills) |
| **Protective Stop-Loss on long option** *(Sell Stop-Limit)* | **`STOPLOSS`** | **`STOPLOSS_LIMIT`** | **`SELL`** | **`0 < price <= trigger`** | **Waits** until option drops to `triggerprice`, then sells down to `price` (buffer below trigger) |
| **Stop-Loss Market (`SL-M`)** | `STOPLOSS` | `STOPLOSS_MARKET` | `BUY`/`SELL` | `price="0"` | **BLOCKED on BSE F&O (`BFO`).** Rejected by exchange to prevent freak trades |
| **Bracket / `ROBO` order** | `ROBO` | — | — | — | **Not supported on `BFO`** — use separate entry + `STOPLOSS_LIMIT` |

**TradeJack Status:**
- **Implemented:** `PLACE_ENTRY` (`MARKET`, `LIMIT`, or dynamic `BUY STOPLOSS_LIMIT` via `--entry-mode dynamic_buy_stop`), `PLACE_SL` (`SELL STOPLOSS_LIMIT`), `MODIFY_SL` (trailing SL / move-to-cost), `CANCEL_ORDER` (verified terminal via `orderBook` before exit), `EXIT_MARKET` / `EMERGENCY_UNWIND`, and marketable `LIMIT` escalation ladder (`limit_ladder.py` via `--bfo-safe-limits`, escalating even under `HALTED`/`KILL_SWITCH`).
- **Order Submission & Product Type:** Uses `placeOrderFullResponse` (preserving SmartAPI rejection error codes). Defaults to **`INTRADAY`** (`BrokerConfig.product_type`, configurable via `ANGEL_PRODUCT_TYPE=INTRADAY|CARRYFORWARD`), giving broker RMS auto-squareoff as a last-resort intraday backstop. Every order carries a deterministic **`<= 19`-char** **`ordertag`** (`TJ...`, respecting SmartAPI's `< 20` `AB4008` limit via `runtime.build_order_tag()`) for crash/timeout reconciliation.

---

## 4. Option Legs, Order Slots (`OrderSlot`), & Capital Allotment

Each strangle state (`StrangleState`) holds two independent legs — **`ce_leg`** (OTM Call) and **`pe_leg`** (OTM Put) — and **three explicit order slots per leg** (`OrderSlot` in `src/algotrader/models.py`):

| Slot | Field on `LegPosition` | Purpose | Lifecycle |
|---|---|---|---|
| `OrderSlot.ENTRY` | `entry_order_id` | Initial `BUY` order (`NORMAL` / `MARKET` or `LIMIT`) | Attached immediately on submit; settled on `COMPLETE` or partial `CANCELLED`/`REJECTED` |
| `OrderSlot.SL` | `sl_order_id` | Exchange-side protective `SELL STOPLOSS_LIMIT` | Placed immediately after entry fill; updated via `MODIFY_SL` on trail / move-to-cost; cancelled & verified before manual/TP/time exit |
| `OrderSlot.EXIT` | `exit_order_id` | Closing `SELL` (`TP`, `GAP_ESCALATION`, `STAGNATION_EXIT`, `TIME_SQUAREOFF`, `KILL_SWITCH`, `SL_REJECTED_EXIT`) | Stores the winning exit order ID — **including SL / trailing-SL fills** — for audit & tax ledger reconciliation |

**State-Machine Phases (`StranglePhase`):**
`IDLE` → `ENTERING` → `ACTIVE_BOTH` → (`CE_STOPPED_PE_ACTIVE` | `PE_STOPPED_CE_ACTIVE`) → `EXITING` → `CLOSED` (or `HALTED` on kill switch / double-fill / retries exhausted).

**Risk & Slot Allotments (`StrategyConfig` / `RiskConfig`):**
- `lots` (multiplied by dynamic `lot_size` `20` or `25`), `max_combined_premium_paise` (default `₹20,000`), `max_trades_per_day` (default `1`), `max_daily_loss_paise` (default `₹5,000` **realized + unrealized MTM**), `max_ops <= 9` (strict 1-second sliding window below SEBI's 10 OPS cap), `quote_max_age_ns = 5s`.
- **Mandatory Time Exits:** `12:00:00 IST` on Thursday / 0-DTE expiry day; `15:10:00 IST` on non-expiry days.

---

## 5. Profit & Loss (P&L) Marking, Charges & Tax Fields

All calculations use **exact integer paise** (`₹1 = 100 paise`) — zero floating-point drift:

| Metric | Exact Formula in Code | Module |
|---|---|---|
| **Realized Gross P&L (per leg)** | `(exit_price_paise - entry_price_paise) * filled_qty` | `strategy.py`, `state_store.py`, `ledger.py` |
| **Unrealized MTM P&L (live)** | `∑ ((bid_or_ltp_paise - entry_price_paise) * qty - est_exit_chg)` over fresh open/partial-entry legs | `runner.py` |
| **Net P&L** | `realized_pnl_paise - charges_paise` | `runner.py`, `backtest.py`, `ledger.py` |
| **ICAI F&O Turnover** | `abs_pnl_turnover_paise = ∑ |gross_pnl|` *(revised ICAI note)*; `option_sell_premium_paise = ∑ (exit_px * qty)` also saved for CA | `ledger.py` |

**Statutory & Brokerage Charges (`CostConfig` vs Live `estimateCharges`):**

| Charge | `CostConfig` Rate | Verified Live / Official Status |
|---|---|---|
| Brokerage | `₹20.00` / executed order (`2000` paise) | Matches Angel One `estimateCharges` (`₹40` round-trip) |
| **STT** (sell side only) | **`0.15%` (`1500` ppm)** *(updated)* | Matches Budget 2026 (eff. 01-Apr-2026) & live `estimateCharges` (`₹150` on `₹1L` sell) |
| **BSE Exchange Txn** | **`0.0325%` (`325` ppm)** (`355` ppm from `2027-01-01` via `CostConfig.for_trade_date`) | Scheduled BSE hike to **`0.0355%` (`355` ppm) on 01-Jan-2027**. *(Note: Angel One `estimateCharges` returned `0.005%` — verify against your first real contract note!)* |
| SEBI Turnover Fee | `0.0001%` (`1` ppm = ₹10/cr) | Matches live `estimateCharges` (`₹0.10` per `₹1L`) |
| Stamp Duty (buy side only) | `0.003%` (`30` ppm) | Matches live `estimateCharges` (`₹3.00` on `₹1L` buy) |
| GST | `18%` (`1800` bps) on Brokerage + Exch + SEBI | Matches live `estimateCharges` formula |

---

## 6. Live Pre-Market Observability Checklist

Run `.\scripts\preflight.ps1` before `09:15 IST`, then validate live market-hours quotes with `tradejack paper-live`:
1. Confirm active endpoint matches `.env` (`v1(IPv4)` default, or `v2(IPv6)` when `ANGEL_USE_IPV6_ENDPOINT=true`), static IP check passes, `status=CONNECTED`, and no `KILL_SWITCH`.
2. Verify `best_5_buy_data[0]["price"] < best_5_sell_data[0]["price"]` on live `SmartWebSocketV2` ticks (confirms SDK depth orientation).
3. Monitor `SENSEX` spot (`99919000`), selected CE/PE LTP, bid-ask spread (`<= max_bid_ask_spread_bps`), volume, and OI.
4. Watch orders & exchange-side `STOPLOSS_LIMIT` triggers in the **Angel One mobile app** (**Orders** / **Positions**).
5. After your first real trade, compare **actual contract note** charges (especially BSE txn fee `325` vs `355` ppm, rupee rounding on STT/stamp duty, and multi-order partial-exit brokerage if one leg fills across separate `SL` + `EXIT` orders) against `data/tradejack_ledger.jsonl`.
6. **Scope boundary (Options vs. Cash Equity Stocks):** TradeJack is deliberately locked to **`BFO` Sensex `OPTIDX`**. Accidental `NSE`/`BSE` stock orders are rejected pre-flight (`exchange != "BFO"`), because cash equity uses different `lot_size` (`1`), `producttype` (`DELIVERY`/`INTRADAY`), brokerage (`₹0` delivery), STT (`0.1%` buy+sell delivery / `0.025%` sell intraday), and stamp duty (`0.015%` delivery).

---

## 7. Dynamic Dip-Trailing Buy-Stop, 50/50 Capital Allocation & Slicing

Implemented in `src/algotrader/sizing.py` (CLI preview: `tradejack plan-allocation`), `src/algotrader/dynamic_entry.py`, and `src/algotrader/dynamic_pair.py` (wired into `runner.py` and `cli.py` via `--entry-mode dynamic_buy_stop`, persisted in `*_pair.json`).

### A. Dynamic Downward-Ratcheting `BUY STOPLOSS_LIMIT` (`DynamicBuyWatchEngine`)
- Tracks `lowest_ltp_paise` monotonically downward per leg.
- Computes `trigger = ceil_tick(lowest * (1 + rebound_bps))` (strictly `> current_ltp` — required by BSE `BFO`) and `limit = ceil_tick(trigger * (1 + buy_limit_buffer_bps))` (`limit >= trigger`).
- If `max_entry_price_paise` ceiling is set (e.g., `₹70`), stays in `WATCHING` until price dips far enough for a legal `trigger <= limit <= ceiling`.
- As price drops fast, lowers the resting exchange `BUY STOPLOSS_LIMIT` via `MODIFY_ENTRY`, gated by `step_ticks` and `modify_cooldown_ns` (`500ms`) to stay strictly below `< 10 OPS`. If a sudden whipsaw rejects `modifyOrder`, `rollback_modify()` restores the prior exchange trigger while preserving the newer low.
- Cancels cleanly on `entry_end_sec` expiry or breach below `min_entry_price_paise` (default `₹5`).

### B. 50% CE / 50% PE Lot Allocation (`allocate_strangle_lots`)
- Reserves `safety_buffer_bps` (default `200` bps = `2%`), optimizes equal lots against combined `usable_paise` by default (`require_equal_lots=True`; strict `usable // 2` per leg applies only with `--allow-unequal-lots`), and checks **exact integer-paise BUY cost including per-slice brokerage (`₹20 × num_slices`) + exchange txn + SEBI + stamp duty + 18% GST**.
- Always uses dynamic `contract.lot_size` (`20` through `31DEC2026`, **`25` from `07JAN2027` onward**).
- If available capital cannot buy at least `1` lot on **both** legs, returns `can_enter=False` (`INSUFFICIENT_CAPITAL_FOR_BOTH_LEGS`) — never enters a 1-leg orphan.
- Use `tradejack plan-allocation --capital-inr 10000 --ce-price 50 --pe-price 70 --lot-size 20` to preview exact quantities, slices, charges, and remaining cash.

### C. BFO `freeze_qty` Order Slicing (`compute_order_slices` / `submit_sliced_intent`)
- Computes `max_slice_qty = (freeze_qty // lot_size) * lot_size` (so every child order is `<= freeze_qty` AND a strict multiple of `lot_size` — e.g., `2400` qty @ lot `20` → `[1000, 1000, 400]`; `1020` qty @ lot `30` → `[990, 30]`).
- `SmartAPIBroker.submit_sliced_intent()` paces child orders across the strict 1-second sliding-window limiter (`max_ops <= 9`) and reports exact `(order_ids, requested_qty, submitted_qty, failed_qty, ambiguous_qty, error, error_type)` so partial-slice failures are never hidden. *(Note: standalone helper — live `runner.py` currently submits 1 order per leg capped at `freeze_qty`.)*

