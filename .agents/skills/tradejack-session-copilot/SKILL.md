---
name: tradejack-session-copilot
description: >-
  Interactive half-algorithm, half-manual BSE Sensex Long Strangle trading
  co-pilot procedure for TradeJack. Activate whenever the user asks to prep
  for the trading day, pick or tune live/paper parameters, start or monitor a
  session, adjust code/params mid-day, trigger/clear KILL_SWITCH, or wrap up
  post-market reconciliation and tax export.
---

# TradeJack Session Co-Pilot Procedure

Run TradeJack **together with the user**: present concrete numbers, agree on exact parameters (and any Python edits), let the user give final go/no-go, and let `TradingSessionRunner` execute ticks and exchange-side `STOPLOSS_LIMIT` orders safely.

## Hard Guardrails
- **Never** read, print, paste, or commit `.env`, `ANGEL_*` secrets, `data/` state/ledgers, or unredacted tokens from `logs/`.
- **Never** launch `--mode live --confirm-live I_UNDERSTAND_LIVE_ORDERS` without explicit **same-session** confirmation after showing the Parameter Decision Card below.
- PowerShell 5.1 only (`;`, `$LASTEXITCODE` — never `&&`/`||`).

---

## Phase 1 — Pre-Market Brief (`08:55 – 09:15 IST`)

1. Run readiness checks (do not read `.env` directly):
   ```powershell
   .\scripts\preflight.ps1
   tradejack status
   ```
   Verify: exit code `0`, AC power/battery OK, no `KILL_SWITCH`, active static IP matches dashboard registration, `rmsLimit` cash readable, `positions=0`, and ScripMaster `< 24h` old.
2. Check **contract rollover & holiday-shifted expiry**:
   - Lot size: **`20`** through `31DEC2026`, **`25`** from **`07JAN2027`** onward (auto-read from ScripMaster — confirm before sizing!).
   - Weekly expiry (from `BSE_TRADING_HOLIDAYS_2026_2027` in `src/algotrader/move_gate.py`): Thu normally, shifted backward on holidays (e.g., `2026-03-25`, `2026-05-27`, `2027-04-13`).
   - Hard exit time: **`12:00:00 IST`** on expiry/0-DTE; **`15:10:00 IST`** on non-expiry days.
3. Optional volatility-regime check (when `data/history/sensex_5m.csv` is current):
   ```powershell
   tradejack move-gate --csv data/history/sensex_5m.csv
   ```
   Treat `move-gate` as a **volatility-regime filter**, never a standalone profit predictor. Note `nested_oos_cutoff` and any recent `TP_WHIPSAW` rate.

---

## Phase 2 — Joint Parameter Decision Card (Ask User Before Launching)

Run sizing preview first when capital/prices are known:
```powershell
tradejack plan-allocation --capital-inr <CASH> --ce-price <CE_LTP> --pe-price <PE_LTP> --lot-size <20_OR_25>
```

Always present a concise **Decision Card** and wait for the user's explicit choice:

| Parameter | Recommended / Current Value | Notes |
|---|---|---|
| Mode | `paper-live` *(default)* or `live` | Real orders require explicit user confirmation |
| Entry mode | `immediate` (`--bfo-safe-limits`) or `dynamic_buy_stop` | Dip-trailing `BUY STOPLOSS_LIMIT` uses `--entry-mode dynamic_buy_stop` |
| Strike offset | `--offset-mode points --offset-value 500` *(or `%`)* | Optional balance nudge: `--balance-premium-max-steps` |
| Lots & max cost | `--lots 1` (exact qty = `lots × 20/25`) | Total premium + exact charges + remaining cash |
| Stop-loss & buffer | `--sl-pct 0.50` (`STOPLOSS_LIMIT` on exchange) | Never script-only stops |
| Winner / TP / Trail | `--tp-multiplier` / `--trail-activate-pct` | Define exit before entry |
| Stagnation exit | `--stagnation-sec 1800` | Cuts quiet-day theta decay |
| Move-gate | Optional `--move-gate-csv ... --move-gate-threshold-bps 50 --move-gate-cutoff 0.60` | Fail-closed if OR5 missing |
| Hard time exit | `12:00:00 IST` (expiry) / `15:10:00 IST` (regular) | Auto-enforced by engine |
| Worst-case loss | ₹ `<combined_premium + charges>` (or daily MTM breaker) | Confirm user accepts this exact loss |

---

## Phase 3 — Launch & Co-Pilot Monitoring (`09:15 – 15:30 IST`)

- **Paper-Live (default test):**
  ```powershell
  tradejack paper-live --refresh-scrip-master --bfo-safe-limits --offset-value 500 --sl-pct 0.50 --stagnation-sec 1800
  ```
- **Live (only after explicit confirmation of the Decision Card):**
  ```powershell
  tradejack trade --mode live --confirm-live I_UNDERSTAND_LIVE_ORDERS --refresh-scrip-master --bfo-safe-limits --offset-value 500 --sl-pct 0.50 --stagnation-sec 1800 --lots 1
  ```
- During the session, check `logs/tradejack.log` (never echoing any secret) for `AMBIGUOUS_`, `HALTED:`, `DOUBLE_FILL_DETECTED`, `MTM_STALE_QUOTE`, `MOVE_GATE_`, and `entry_iv_vs_gate` (`combined_prem_bps`, `exp_exc_bps`, `be_ratio`, `p_move`). User monitors live fills & exchange `STOPLOSS_LIMIT` triggers in the **Angel One mobile app**.

---

## Phase 4 — Safe Mid-Day Code / Parameter Changes

1. **Before entry / flat:** Edit Python or flags -> run verification gate:
   ```powershell
   ruff format --check src tests scripts; ruff check src tests scripts; ruff check --select C901,PLR0912,PLR0915,PLC0415 src scripts; ty check src; python -m pytest -v
   ```
   -> re-confirm Decision Card -> launch cleanly.
2. **Position currently OPEN:** Do **not** assume live edits reload. Decide explicitly:
   - Urgent risk change -> adjust/exit in **Angel One mobile app** or trigger `KILL_SWITCH`.
   - Planned code change -> flatten or confirm flat via `tradejack status` + mobile app -> edit -> pass verification gate -> restart cleanly.
   - Do **not** commit untested mid-session hacks to `production`.

---

## Phase 5 — Emergency Halt (`KILL_SWITCH`)

```powershell
New-Item -Path D:\AlgoTrader\KILL_SWITCH -ItemType File -Force
```
1. Cancels pending entries/SLs and squares off open legs on the next cycle.
2. Confirm **zero open positions and zero resting orders** in the Angel One mobile app.
3. Because `DailyRiskGuard` latches halted in memory, delete `KILL_SWITCH` **only after** resolving the incident and **restart** the process before resuming.

---

## Phase 6 — Post-Market Wrap-Up (`15:35 IST`)

1. Confirm flat: `tradejack status` (`positions=0`, no open orders).
2. Scan session logs for anomalies and record `entry_iv_vs_gate` observations (`ML-03` calibration dataset).
3. Export tax ledger (paper uses `data/paper_ledger.jsonl`; live uses `data/tradejack_ledger.jsonl`):
   ```powershell
   tradejack tax-report --mode LIVE --fy FY2026-27 --export-csv data/tradejack_fy2026_27.csv
   ```
   Compare actual contract-note charges (STT `1500` ppm, BSE txn `325` ppm / `355` ppm from `2027-01-01`, rupee rounding, split-exit brokerage) on the first live trades.
4. Commit any approved code/config improvements strictly to `production` (no `Co-Authored-By`, `origin/main` untouched).
