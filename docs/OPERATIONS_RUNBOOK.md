# TradeJack Daily Operations Runbook (Laptop Mode)

Intraday-only BSE Sensex Long Strangle operating guide for **TradeJack** (half algorithm, half manual co-pilot). Always-on workspace rules live in [AGENTS.md](../AGENTS.md), focused interactive skills live under `.agents/skills/` (`tradejack-premarket-entry`, `tradejack-intraday-manage`, `tradejack-incident-triage`, `tradejack-postmarket-audit`), and incident triage / go-live gates live in [AGENT_LIVE_TRADING_GUIDE.md](AGENT_LIVE_TRADING_GUIDE.md).

---

## Pre-Market (08:55 – 09:10 IST, Mon–Fri)

1. **Power & Network:** Laptop plugged into AC power; Windows Sleep disabled during market hours (09:00–15:35 IST).
2. **Kill Switch Clear:** Confirm `D:\AlgoTrader\KILL_SWITCH` does **not** exist.
3. **Run Preflight Check:**
   ```powershell
   .\scripts\preflight.ps1
   ```
   Confirms: `.env` keys present, active endpoint IP (IPv4 or IPv6 v2) matches `.env`, Angel One TOTP login succeeds, margin/cash (`rmsLimit`) readable, and ScripMaster is up to date. Returns non-zero if `KILL_SWITCH` exists or the active static IP mismatches.
4. **Refresh ScripMaster (especially Mondays & Jan 2027 rollover; `preflight.ps1` and `cli.py` warn/refresh past `24h`):**
   ```powershell
   tradejack paper-live --refresh-scrip-master --bfo-safe-limits --duration-sec 5
   ```
   *(Dynamic lot-size check: `20` for Dec 2026 expiries, `25` for Jan 2027 expiries onward. Holiday-shifted expiries — e.g. `2026-03-25`, `2026-05-27`, `2027-04-13` — are baked into `BSE_TRADING_HOLIDAYS_2026_2027`. Live trading requires `tradejack trade --mode live --confirm-live I_UNDERSTAND_LIVE_ORDERS --bfo-safe-limits`.)*

---

## Market Hours (09:15 – 15:30 IST)

- **Entry Window:** `09:20:00` – `09:30:00 IST` (strike distance configurable via `--offset-value`; entry window configured in `StrategyConfig`).
- **Monitoring on Phone:** Watch live orders, fills, and exchange-side `STOPLOSS_LIMIT` orders directly in the **Angel One mobile app** (**Orders** / **Positions**).
- **Mandatory Time Exits:**
  - **Thursday / 0-DTE Expiry Day:** Hard exit at **12:00:00 IST** (never hold past noon on expiry!).
  - **Mon/Tue/Wed/Fri (1–6 DTE):** Hard exit at **15:10:00 IST** (never hold overnight!).
- **Emergency Kill Switch (Instant Halt):**
  ```powershell
  New-Item -Path D:\AlgoTrader\KILL_SWITCH -ItemType File -Force
  ```
  Cancels pending entries/SLs and squares off open legs immediately on the next `drain_queue()` cycle (even if the tick stream is silent). Because `DailyRiskGuard` latches the kill switch in memory, restart the process after deleting the file. Also double-check the **Angel One mobile app** to confirm zero open positions.

---

## Post-Market (15:35 IST)

1. Confirm `tradejack status` shows `positions=0` and no stale open SL orders.
2. Review daily ledger & export periodic tax backup (paper defaults to `data/paper_ledger.jsonl`, live defaults to `data/tradejack_ledger.jsonl`):
   ```powershell
   tradejack tax-report --mode LIVE --fy FY2026-27 --export-csv data/tradejack_fy2026_27.csv
   ```
3. Review `logs/tradejack.log` for `AMBIGUOUS_`, `HALTED:`, `MTM_STALE_QUOTE`, and `entry_iv_vs_gate` lines (records `combined_prem_bps`, `exp_exc_bps`, `be_ratio`, `p_move`).
4. Keep daily logs / CSV backups in a safe folder (e.g. cloud backup of `data/tradejack_ledger.jsonl` — never back up `.env` in plaintext to public repos).

---

## Weekly / Monthly Maintenance

- **Backtest & Sweep:** As real Sensex option CSV data accumulates, run `tradejack sweep` to validate offset, SL %, and stagnation exit thresholds out-of-sample.
- **Software Quality Gate (after any code edit):**
  ```powershell
  ruff format --check src tests scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  ruff check src tests scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  ruff check --select C901,PLR0912,PLR0915,PLC0415 src scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  ty check src scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  python -m pytest -v
  ```
- **Automation (Optional):** Use `.\scripts\setup-laptop-scheduler.ps1` (defaults to `-DryRun`) to preview Windows Task Scheduler jobs for automated 09:00 IST preflight and 15:35 IST tax-ledger snapshot.
