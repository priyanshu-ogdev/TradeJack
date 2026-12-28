---
name: tradejack-intraday-manage
description: >-
  Launching, monitoring, mid-trade payoff calculation (net liquidation P&L,
  SL gap risk, TP, trailing SL, move-to-cost, stagnation band), and safe
  mid-day parameter/code changes during live or paper-live TradeJack sessions.
  Activate when starting a session, deciding whether to hold/trail/cut/exit,
  or modifying Python code around market hours.
---

# TradeJack Intraday Execution & Management Skill

## Hard Guardrails
- Never pass `--mode live --confirm-live I_UNDERSTAND_LIVE_ORDERS` without explicit **same-session** approval of the Decision Card.
- Never assume edits to `src/` hot-reload inside a running open-position Python process.
- Never read/print secrets from `.env`, `data/`, or `logs/`.

## Steps

1. **Launch approved session (PowerShell 5.1):**
   - **Paper-live (default):**
     ```powershell
     tradejack paper-live --refresh-scrip-master --bfo-safe-limits --offset-value 500 --sl-pct 0.50 --sl-limit-buffer-bps 500 --stagnation-sec 1800
     ```
   - **Live (only after explicit confirmation):**
     ```powershell
     tradejack trade --mode live --confirm-live I_UNDERSTAND_LIVE_ORDERS --refresh-scrip-master --bfo-safe-limits --offset-value 500 --sl-pct 0.50 --sl-limit-buffer-bps 500 --stagnation-sec 1800 --lots 1
     ```
   - **Finalized sell-side flags (hard `-25%` exchange SL, step-ladder `+20->+10 / +70->+50 / +120->+100...` + net-BE lift, opposite `-10%` dynamic tighten, near-`5x` post-entry-low bid-confirmed TP):**
     `--sl-pct 0.25 --sl-limit-buffer-bps 500 --tp-multiplier 5.0 --tp-anchor post_entry_low --tp-near-bps 300 --tp-confirm-on-bid --close-loser-on-winner-tp --trail-mode step_ladder --trail-modify-cooldown-ms 1000 --loser-tighten-on-winner-rung --loser-tighten-drop-bps 1000 --sl-trigger-basis bid --move-to-cost-mode net_breakeven`
   - Optional flags available in `cli.py`: `--min-net-profit-inr`, `--trail-activate-pct`, `--max-combined-premium-inr`, `--max-daily-loss-inr`, `--entry-mode dynamic_buy_stop`, `--move-gate-csv data/history/sensex_5m.csv`.
   - User monitors fills and exchange `SELL STOPLOSS_LIMIT` orders in the **Angel One mobile app**.

2. **On-the-spot mid-trade hold / trail / cut / target math:**
   ```powershell
   python scripts/calc_midtrade_payoff.py --ce-entry <CE_E> --pe-entry <PE_E> --ce-mark <CE_BID> --pe-mark <PE_BID> --qty <QTY> --lot-size <20_OR_25> --sl-pct 0.50 --sl-limit-buffer-bps 500 --tp-multiplier <TP> --trail-activate-pct <TR>
   ```
   Review:
   - `net_liq_pnl_inr` (net after estimated round-trip charges: ₹20/order brokerage, sell STT `1500` ppm, BSE txn `325`/`355` ppm, SEBI `1` ppm, buy stamp duty `30` ppm, 18% GST)
   - `ce_sl`/`pe_sl` trigger/limit and `trig_to_lim_inr` exposure *(note: gapping past limit carries unbounded loss down to `₹0`)*
   - `in_stagnation_band` (`±1500` bps — live engine evaluates stagnation on **LTP**, not bid) vs remaining time to `12:00`/`15:10 IST`
   - `move_to_cost` level for surviving winner leg.

3. **Safe mid-day code or parameter changes:**
   - **While flat / before entry:** Edit code or flags -> run full gate:
     ```powershell
     ruff format --check src tests scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
     ruff check src tests scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
     ruff check --select C901,PLR0912,PLR0915,PLC0415 src scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
     ty check src scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
     python -m pytest -v
     ```
     -> re-confirm Decision Card -> restart cleanly.
   - **While position is OPEN:** Manage urgent risk immediately in the **Angel One mobile app** or via `KILL_SWITCH` (see `tradejack-incident-triage`), confirm flat via `tradejack status` + mobile app, then edit -> verify -> restart.
