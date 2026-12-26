---
name: tradejack-postmarket-audit
description: >-
  Post-market flatness verification, FY tax-ledger export, corrupt-line
  handling, Angel One contract-note fee reconciliation, ML-03 entry_iv_vs_gate
  calibration logging, and weekly backtest/sweep analysis for TradeJack.
  Activate after 15:30 IST or when reconciling trades, fees, taxes, or model
  metrics.
---

# TradeJack Post-Market Audit & Calibration Skill

## Hard Guardrails
- Always pass **`--mode LIVE`** when exporting `tax-report` for real CA filing.
- Default ledgers stay separate: paper writes `data/paper_ledger.jsonl`, live writes `data/tradejack_ledger.jsonl`.
- Never commit `data/`, `logs/`, or `.env`.

## Steps

1. **Confirm flat & scan alerts (`15:35 IST`):**
   ```powershell
   tradejack status
   python scripts/triage_log_scan.py --log-file logs/tradejack.log
   ```
   Confirm `positions=0` and zero open SL orders in the Angel One mobile app.

2. **Export FY tax summary (never overwrites CSV if corrupt lines exist):**
   ```powershell
   tradejack tax-report --mode LIVE --fy FY2026-27 --export-csv data/tradejack_fy2026_27.csv
   ```
   If exit code is `2` (`CORRUPT_LEDGER_LINES`), inspect/repair the backup before re-exporting.

3. **Audit real Angel One contract-note charges vs `CostConfig`:**
   ```powershell
   python scripts/audit_contract_note.py --trade-date <YYYY-MM-DD> --buy-turnover-inr <BUY> --sell-turnover-inr <SELL> --buy-orders 2 --sell-orders 2 --actual-brokerage-inr <B> --actual-stt-inr <STT> --actual-exch-inr <EXCH> --actual-sebi-inr <SEBI> --actual-stamp-inr <STAMP> --actual-gst-inr <GST>
   ```
   Specifically verify the known live discrepancy (`estimateCharges` previously returned `0.005%` BSE txn vs `CostConfig` `325` ppm / `355` ppm from `2027-01-01`), day-level rupee rounding, and split-exit brokerage.

4. **Collect `ML-03` option-IV vs move-gate calibration data:**
   ```powershell
   python scripts/summarize_iv_gate_log.py --log-file logs/tradejack.log
   ```
   *(Populated whenever sessions ran with `--move-gate-csv`. Note: logged at entry attempt time with limit-buffered prices, so compare against actual fills on `dynamic_buy_stop` or rejected attempts.)* Compare `be_ratio` (now true OTM strangle breakeven bps including charges!) against realized Sensex intraday excursion before ever enabling a hard IV threshold gate.

5. **Weekly refresh & research (outside market hours):**
   ```powershell
   python scripts/fetch_sensex_history.py --merge
   tradejack sweep --csv <ticks.csv> --scrip-master data/scrip_master_bfo.json
   ```
