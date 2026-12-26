# TradeJack Internal Instructions — Live & Paper Operations Guide

Internal run instructions for supervising **TradeJack** (`BFO` `SENSEX` `OPTIDX` Long Strangle) across pre-market, intraday, emergency, and post-market workflows.

---

## 1. Execution Model & Responsibility Boundary (Half Algorithm, Half Manual)

- **Deal:** TradeJack operates **half algorithm, half manual** — you and the AI co-pilot **collaborate on every session** (live spot/chain context, exact parameter selection, Python/config refinements between runs, anomaly triage, and explicit go/no-go), while the deterministic Python **`TradingSessionRunner`** ([runner.py](../src/algotrader/runner.py)) executes the continuous tick loop, WebSocket/REST fallback, exchange-side `SELL STOPLOSS_LIMIT` triggers, trailing SL, marketable `LIMIT` escalation (`LimitLadderConfig`), `DynamicPairCoordinator`, daily MTM kill switch, and triple-source reconciliation (`orderBook` + `tradeBook` + `position`).
- **Workspace auto-config:** Every future session in `d:\AlgoTrader` loads [AGENTS.md](../AGENTS.md) automatically and uses 4 focused skills under `.agents/skills/`: `tradejack-premarket-entry`, `tradejack-intraday-manage`, `tradejack-incident-triage`, and `tradejack-postmarket-audit` (backed by deterministic calculators in `src/algotrader/decision_math.py` and `scripts/`).
- **Why Python owns the tick loop:** Even when we sit together live, an AI chat turn has latency/pause/reconnect gaps — letting Python hold the live WebSocket and exchange-side `STOPLOSS_LIMIT` ensures open positions stay protected continuously.
- **Safe mid-day code/parameter changes:** Edit freely before entry or while flat, always run the full `ruff`/`ty`/`pytest` gate before relaunching, and **never** assume edits hot-reload inside a running open-position process.
- **Operator / AI agent responsibilities:**
  1. Run pre-market checks (`preflight.ps1`, `tradejack status`, ScripMaster refresh, expiry/lot check, `move-gate`).
  2. Build a **Parameter Decision Card** (`plan-allocation`, exact rupee fees, `be_ratio`, worst-case loss) and wait for explicit user approval before any `--mode live` order.
  3. Launch/monitor the `paper-live` or `live` session alongside the owner's Angel One mobile app.
  4. Apply requested Python/parameter changes cleanly (flat -> edit -> verify -> relaunch), run post-market reconciliation, verify contract-note charges, review `entry_iv_vs_gate`, and export FY tax CSVs.
  5. Trigger `KILL_SWITCH` immediately on any anomaly — never override broker reconciliation or bypass safety flags.
- **Not financial advice:** Live capital sizing, strategy rules, and `--confirm-live` authorization remain strictly the account owner's decision.

---

## 2. Hard Security & Compliance Rules (Non-Negotiable)

1. **Secrets boundary:** Never read, print, paste, commit, or log `.env`, `ANGEL_*` credentials, JWT/feed/refresh tokens, TOTP secrets, `data/` state/ledgers, or raw `logs/` containing unverified external lines.
2. **Branch discipline:** All code/doc commits go to **`production`** only; leave `origin/main` untouched. Never push with `Co-Authored-By` trailers.
3. **Static IP & proxy hygiene:** Live orders must exit strictly from the single whitelisted static IP (`ANGEL_STATIC_IPV4` or `ANGEL_STATIC_IPV6` with `ANGEL_USE_IPV6_ENDPOINT=true`). Never run live trading through proxy/custom-CA overrides or shared VPN/WARP pools.
4. **Separate ledgers by default:**
   - Paper/paper-live writes to `data/paper_ledger.jsonl` (state: `data/paper_state.json`).
   - Live writes to `data/tradejack_ledger.jsonl` (state: `data/live_state.json`).
   - Always pass `--mode LIVE` when exporting tax reports for CA filing.
5. **Kill-switch latch:** Once `D:\AlgoTrader\KILL_SWITCH` exists, `DailyRiskGuard` latches halted in memory for the rest of the process lifetime. After resolving the incident and confirming zero open positions in the Angel One mobile app, delete `KILL_SWITCH` and **restart** the process before the next session.

---

## 3. Exact Go-Live Readiness Gate (Before Any Real Money)

Do **not** run `--mode live` until **all** items below pass during live BSE market hours (`09:15–15:30 IST`):

- [ ] `.\scripts\preflight.ps1 -Strict` exits `0` (AC power, battery not discharging, IST timezone, `.env` keys present, static IP matches, TOTP login works, `rmsLimit` readable, ScripMaster `< 24h` old, no `KILL_SWITCH`). Without `-Strict`, stale ScripMaster/battery/TZ warn only.
- [ ] At least 1 clean full-day **`paper-live`** session completes (`09:00–15:30 IST`) with:
  - Live `SmartWebSocketV2` Mode 3 depth orientation verified (`best_5_buy_data[0]["price"] < best_5_sell_data[0]["price"]`).
  - Zero unhandled exceptions, zero `HALTED` states, zero unrecovered `AMBIGUOUS_*` alerts.
  - `placeOrderFullResponse` v2 schema verified on a 1-lot smoke test only when the owner explicitly approves live testing.
  - `entry_iv_vs_gate` logs collected (`combined_prem_bps`, `exp_exc_bps`, `be_ratio`, `p_move`).
- [ ] First real contract note compared line-by-line against `data/tradejack_ledger.jsonl` (especially BSE exchange txn fee `325` ppm vs `355` ppm from `2027-01-01`, STT `1500` ppm, rupee rounding, and split-exit brokerage).
- [ ] Software gate passes after any code change: `ruff format --check`, `ruff check`, strict complexity check, `ty check src`, `python -m pytest -v`, PowerShell AST parse.

---

## 4. Standard Daily Commands (Windows PowerShell)

### Pre-Market (`08:55 – 09:10 IST`)
```powershell
.\scripts\preflight.ps1
tradejack status
```
Check ScripMaster rollover (`20` qty/lot through `31DEC2026`, **`25` qty/lot from `07JAN2027`** onward) and note holiday-shifted weekly expiries in `BSE_TRADING_HOLIDAYS_2026_2027`:
- `2026-03-26` (Thu, Ram Navami) → expiry **Wed `2026-03-25`**
- `2026-05-28` (Thu, Bakri Id) → expiry **Wed `2026-05-27`**
- `2027-04-14` (Wed, Ambedkar Jayanti) & `2027-04-15` (Thu, Ram Navami) → expiry **Tue `2027-04-13`**

### Paper-Live Session (Default Validation — Zero Real Orders)
```powershell
tradejack paper-live --refresh-scrip-master --bfo-safe-limits --offset-value 500 --sl-pct 0.50 --stagnation-sec 1800
```
Optional dynamic dip-trailing `BUY STOPLOSS_LIMIT` entry:
```powershell
tradejack paper-live --refresh-scrip-master --bfo-safe-limits --entry-mode dynamic_buy_stop --offset-value 500 --sl-pct 0.50
```
Optional causal 09:20 OR5 move-gate (volatility-regime filter; **not** a standalone profit predictor):
```powershell
tradejack paper-live --refresh-scrip-master --bfo-safe-limits --move-gate-csv data/history/sensex_5m.csv --move-gate-threshold-bps 50 --move-gate-cutoff 0.60
```

### Live Session (Explicit Owner Confirmation Required)
```powershell
tradejack trade --mode live --confirm-live I_UNDERSTAND_LIVE_ORDERS --refresh-scrip-master --bfo-safe-limits --offset-value 500 --sl-pct 0.50 --stagnation-sec 1800 --lots 1
```
- **Hard time exits:** `12:00:00 IST` on weekly expiry / 0-DTE; `15:10:00 IST` on non-expiry days.
- **Monitoring:** Owner watches live orders and exchange-side `STOPLOSS_LIMIT` triggers in the **Angel One mobile app** (**Orders** / **Positions**).
- **Safe sizing cap:** Current live runner places 1 order per leg capped at BFO `freeze_qty` (`1000`); do not exceed 1 lot until paper-live and contract-note checks pass.

### Emergency Halt (`KILL_SWITCH`)
```powershell
New-Item -Path D:\AlgoTrader\KILL_SWITCH -ItemType File -Force
```
1. Cancels pending entries/SLs and squares off open legs on the next cycle (even during a quiet tick stream).
2. Immediately verify **zero open positions and zero resting orders** in the Angel One mobile app.
3. Review the incident before deleting `KILL_SWITCH` and restarting.

### Post-Market (`15:35 IST`)
```powershell
tradejack status
tradejack tax-report --mode LIVE --fy FY2026-27 --export-csv data/tradejack_fy2026_27.csv
```
Inspect alerts in `logs/tradejack.log` for `AMBIGUOUS_`, `HALTED:`, `DOUBLE_FILL_DETECTED`, `MTM_STALE_QUOTE`, `MOVE_GATE_`, and `entry_iv_vs_gate`.

---

## 5. Incident Triage Playbook

| Symptom / Alert | Action |
|---|---|
| `Static IP mismatch` / `BrokerStaticIpError` | Stop retrying orders; confirm ISP/WireGuard egress matches `ANGEL_STATIC_IPV4` (or `ANGEL_STATIC_IPV6`) registered in SmartAPI dashboard (1 update/week limit). |
| `AMBIGUOUS_*` / `AB1000` / `AB2001` / HTTP `408`/`5xx` on write | **Never blindly resubmit.** Runner sets `_reconcile_needed=True` and reconciles `orderBook` + `tradeBook` + `position` before any repair/retry. Confirm in Angel One app. |
| `DOUBLE_FILL_DETECTED` / `HALTED: EXIT_ORDER_RETRIES_EXHAUSTED` | Trigger `KILL_SWITCH` if not already set; flatten manually in Angel One app if any net qty remains; reconcile ledger before next session. |
| `MTM_STALE_QUOTE` / WS silence | Watchdog automatically polls REST fallback after `rest_fallback_after_sec`; exchange-side `STOPLOSS_LIMIT` remains live on BSE. Confirm broadband/power. |
| `MOVE_GATE_NO_OR5_DATA` / `DEGRADED_OR5_DATA` | Fail-closed by default (skips entry unless `--move-gate-fail-open` is explicitly passed); never override casually on late start. |
| Corrupt ledger line (`CORRUPT_LEDGER_LINES`) | `tax-report` exits `2` and refuses to overwrite CSV; fix/inspect backup manually before exporting for CA. |
