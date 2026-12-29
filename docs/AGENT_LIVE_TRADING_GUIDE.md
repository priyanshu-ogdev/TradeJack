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

## 4. Standard Daily Commands (Windows PowerShell 5.1)

### Pre-Market & Pre-Open Gap Audit (`08:55 – 09:14:45 IST`)
```powershell
.\scripts\preflight.ps1
tradejack status
python scripts/capture_preopen_gap.py
```
`capture_preopen_gap.py` performs a read-only BSE Sensex auction poll (`getMarketData("FULL")` with LTP fallback; default `--interval-sec 2.0 --until-ist 09:14:45`, or pass `--duration-sec` / `--max-samples`) to audit the `09:00–09:07/09:15 IST` pre-open gap before entry. Never read, print, or touch `.env`, `ANGEL_*`, `data/`, or raw `logs/`.

**Contract rollover & fee schedule:**
- Lot size: **`20`** qty/lot through `31DEC2026` (`325` ppm BSE txn) → **`25`** qty/lot from **`07JAN2027`** onward (`355` ppm BSE txn effective `2027-01-01`).
- Holiday-shifted weekly expiries (`BSE_TRADING_HOLIDAYS_2026_2027`):
  - `2026-03-26` (Thu, Ram Navami) → expiry **Wed `2026-03-25`**
  - `2026-05-28` (Thu, Bakri Id) → expiry **Wed `2026-05-27`**
  - `2027-04-14` (Wed, Ambedkar Jayanti) & `2027-04-15` (Thu, Ram Navami) → expiry **Tue `2027-04-13`**

### Opening Paper-Live Play (`09:15 IST` — `₹80–₹100 → Fixed ₹60 LIMIT` + Finalized Sell Side `fe712f3`)
Zero real orders. Selects symmetric CE/PE in `₹80–₹100`, rests passive `BUY LIMIT` at `₹60`, and applies the finalized sell side (`fe712f3`):
- **Hard SL on fill:** `-25%` exchange-side `SELL STOPLOSS_LIMIT` (`5%` buffer, `--sl-trigger-basis bid`).
- **Step-ladder trail:** `+20%→+10%`, `+70%→+50%`, `+120%→+100%` … `+420%→+400%` with dynamic `net_breakeven` auto-lift (`--trail-modify-cooldown-ms 1000`).
- **Opposite-leg dynamic tighten:** `-10%` monotonic tighten on winner rung (`--loser-tighten-drop-bps 1000`, clamped `>= -25%` hard SL floor; **no `+5%` upper sell**).
- **Near-`5x` TP:** post-entry-low bid-confirmed TP with `--tp-near-bps 300` (`--close-loser-on-winner-tp` exits open loser).

```powershell
tradejack paper-live --refresh-scrip-master --bfo-safe-limits --entry-mode target_premium_roll --entry-start 09:15:00 --entry-end 09:30:00 --target-min-inr 80 --target-premium-inr 100 --entry-limit-cap-inr 100 --roll-max-limit-inr 100 --roll-trigger-inr 120 --roll-limit-mode fixed_passive --roll-fixed-buy-limit-inr 60 --roll-pair-fill-timeout-sec 120 --roll-max-attempts 3 --sl-pct 0.25 --sl-limit-buffer-bps 500 --tp-multiplier 5.0 --tp-anchor post_entry_low --tp-near-bps 300 --tp-confirm-on-bid --close-loser-on-winner-tp --trail-mode step_ladder --trail-modify-cooldown-ms 1000 --loser-tighten-on-winner-rung --loser-tighten-drop-bps 1000 --sl-trigger-basis bid --move-to-cost-mode net_breakeven
```

> **Adverse-selection warning (`fixed_passive ₹60`):** If one leg drops `₹90 → ₹60` because of a **directional spot move**, the opposite leg jumps **higher** toward `₹120–₹145` (even `₹171` on `0-DTE`) instead of dropping. Both legs fill at `₹60` **only** on IV crush, range decay, or a sharp two-way reversal — keep `--roll-pair-fill-timeout-sec` (orphan guard) and `--roll-max-attempts` (`max_rolls_per_leg`) active. Note: `--roll-max-combined-inr` gates the live **ask sum** at selection time (do not set it to `120` for an `₹80–₹100` band), `--roll-chase-after-sec > 0` can escalate past `₹60` up to `--roll-max-limit-inr`, and `prefer_lowest_combined=True` favors pairs near the lower end of `[₹80, ₹100]`.

Optional variants:
- Baseline immediate entry (legacy `-50%` SL + stagnation): `tradejack paper-live --refresh-scrip-master --bfo-safe-limits --offset-value 500 --sl-pct 0.50 --stagnation-sec 1800`
- Dynamic dip-trailing `BUY STOPLOSS_LIMIT`: `tradejack paper-live --refresh-scrip-master --bfo-safe-limits --entry-mode dynamic_buy_stop --offset-value 500 --sl-pct 0.50`
- Causal 09:20 OR5 move-gate (volatility-regime filter; **not** a standalone profit predictor): append `--move-gate-csv data/history/sensex_5m.csv --move-gate-threshold-bps 70 --move-gate-cutoff 0.50` *(or `--move-gate-cutoff 0.65` for ~74.6% precision / lower trade rate)*

### Honest Fill & `₹10,000` Sizing Reference (Black-76 + Exact Charges)

**Black-76 spot drop vs IV crush for `₹90 → ₹60` (illustrative `F = 80,000`, `r = 6.5%`, `100`-pt strikes):**

| Expiry Horizon | Symmetric Strikes (~`₹90`) | Spot Move to Drop One Leg to `₹60` | Opposite Leg Price at That Spot Move | Flat-Spot IV Crush for Both = `₹60` | Pure Theta (no move/IV) |
|---|---|---|---|---|---|
| `5-DTE` (`13%` IV) | `81300 CE ₹91.1` / `78700 PE ₹86.6` | `-250 pts` (CE→`₹60`) / `+225 pts` (PE→`₹60`) | `₹127.5` PE / `₹129.1` CE | `-1.6 pp` CE / `-1.4 pp` PE | `~28h` |
| `2-DTE` (`14%` IV) | `80700 CE ₹93.1` / `79300 PE ₹91.1` | `-195 pts` (CE→`₹60`) / `+190 pts` (PE→`₹60`) | `₹136.2` PE / `₹137.9` CE | `-2.1 pp` CE / `-2.0 pp` PE | `~14h` |
| `1-DTE` (`14%` IV) | `80400 CE ₹86.7` / `79600 PE ₹85.8` | `-125 pts` (CE→`₹60`) / `+125 pts` (PE→`₹60`) | `₹120.9` PE / `₹122.3` CE | `-2.1 pp` CE / `-2.0 pp` PE | `~7h` |
| `0-DTE` (`18%` IV, `6h`) | `80100 CE ₹105.7` / `79900 PE ₹105.5` | `-140 pts` (CE→`₹60`) / `+140 pts` (PE→`₹60`) | `₹171.0` PE / `₹171.4` CE | `-5.8 pp` CE / `-5.7 pp` PE | `~4h` |

**Exact `₹10,000` budget lot sizing (equal CE+PE lots, `200 bps` default buffer = `₹9,800` usable, incl. `₹20/order` brokerage, `1500 ppm` sell STT, `30 ppm` buy stamp, `1 ppm` SEBI, `18%` GST):**

| Entry Band / Fill | `1L/leg` Cash (Dec `20` / Jan `25`) | `1L` Flat RT Chg (`+BE/sh`) | Max Lots ≤ `₹9,800` (Dec `20, 325 ppm`) | Max Lots ≤ `₹9,800` (Jan `25, 355 ppm`) |
|---|---|---|---|---|
| `₹41` | `₹1,687.84` / `₹2,098.10` | `₹98.10` (`+₹2.45`) / `₹99.20` (`+₹1.98`) | `5L/leg` (`100q`, `₹8,250.56`; `6L` at `0%` buf = `₹9,891.22`) | `4L/leg` (`100q`, `₹8,250.86`) |
| `₹53` | `₹2,168.06` / `₹2,698.36` | `₹99.24` (`+₹2.48`) / `₹100.62` (`+₹2.01`) | `4L/leg` (`80q`, `₹8,530.66`) | `3L/leg` (`75q`, `₹8,000.74`) |
| `₹60` (fill target) | `₹2,448.18` / `₹3,048.52` | `₹99.90` (`+₹2.50`) / `₹101.46` (`+₹2.03`) | `4L/leg` (`80q`, `₹9,651.16`; both `-25%` SL `-₹2,511.92`) | `3L/leg` (`75q`, `₹9,051.20`; both `-25%` SL `-₹2,361.32`) |
| `₹80` | `₹3,248.50` / `₹4,048.98` | `₹101.72` (`+₹2.54`) / `₹103.84` (`+₹2.08`) | `3L/leg` (`60q`, `₹9,651.16`) | `2L/leg` (`50q`, `₹8,050.78`) |
| `₹90` | `₹3,648.66` / `₹4,549.18` | `₹102.62` (`+₹2.57`) / `₹104.98` (`+₹2.10`) | `2L/leg` (`40q`, `₹7,250.16`) | `2L/leg` (`50q`, `₹9,051.20`) |
| `₹100` | `₹4,048.84` / `₹5,049.40` | `₹103.56` (`+₹2.59`) / `₹106.16` (`+₹2.12`) | `2L/leg` (`40q`, `₹8,050.50`) | `1L/leg` (`25q`, `₹5,049.40`) |

*Takeaway:* `1L/leg @ ₹80–₹100` uses `₹3,249–₹5,049` (keeping `~50%–67%` buffer with lower fixed-brokerage % drag than `1L @ ₹41–₹53`), while `₹41–₹53` fits `3–5L/leg` inside `₹10,000`. Always size dynamically from ScripMaster `lot_size` via `tradejack plan-allocation`.

### Live Session (Explicit Same-Session Owner Confirmation Required)
Never run live without explicit same-session approval of the Parameter Decision Card and verbatim `--confirm-live I_UNDERSTAND_LIVE_ORDERS`:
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
