---
name: tradejack-premarket-entry
description: >-
  Pre-market readiness, strike picking, Black-76 IV/Greeks/theta math,
  round-trip post-charge breakeven calculation, dynamic buy-stop preview, and
  Parameter Decision Card preparation for TradeJack BSE Sensex Long Strangles.
  Activate for pre-market prep, choosing parameters, move-gate checks, sizing,
  or deciding whether to enter a trade.
---

# TradeJack Pre-Market & Entry Decision Skill

Never guess option math mentally. Use TradeJack's deterministic pure-stdlib scripts so numbers match live execution 1:1.

## Hard Guardrails
- Never read/print/commit `.env`, `ANGEL_*` secrets, `data/` state/ledgers, or unredacted `logs/`.
- Never place `--mode live --confirm-live I_UNDERSTAND_LIVE_ORDERS` without explicit **same-session** user approval of the Decision Card.
- PowerShell 5.1 syntax only (`;`, `$LASTEXITCODE` — never `&&`/`||`).

## Steps

1. **System & broker preflight (`08:55 – 09:15 IST`):**
   ```powershell
   .\scripts\preflight.ps1 -Strict
   tradejack status
   ```
   Note: `preflight.ps1 -Strict` fails on AC power/battery, `KILL_SWITCH`, timezone, stale/missing ScripMaster (`>24h`), static IP, login, and `rmsLimit` (without `-Strict`, battery/TZ/ScripMaster age warn only). `tradejack status` checks IP, margin, positions, and holdings only.

2. **History freshness & volatility-regime check:**
   ```powershell
   python scripts/fetch_sensex_history.py --merge
   tradejack move-gate --csv data/history/sensex_5m.csv --threshold-bps 70 --cutoff 0.50
   ```
   *(With `--merge` and no `--start`, defaults to `latest CSV bar - 2d` and interval-matched `--out` so daily sync is 1 fast chunk and never mixes `1m` into `sensex_5m.csv`.)* Treat `move-gate` as a **volatility-regime filter**, never a standalone profit predictor. Default threshold is **`70 bps` (`0.70%`)** at cutoff **`0.50`** (`F0.5`/accuracy peak; use **`0.65`** for ~74.6% precision / lower trade rate). Record `expected_excursion_bps` and `nested_oos_cutoff`.

3. **Contract rollover & expiry check:**
   - Lot size: **`20`** through `31DEC2026`, **`25`** from **`07JAN2027`** onward (`calc_strangle_card.py` and `plan-allocation` auto-select by `--expiry-date`, or `--trade-date` when `--expiry-date` is omitted).
   - Holiday-shifted weekly expiries (`BSE_TRADING_HOLIDAYS_2026_2027`): `2026-01-14` (`2026-01-15` BMC elections), `2026-03-25`, `2026-05-27`, `2027-04-13`. *(H2 2027 has no full-day weekday holidays; `DEFAULT_BSE_TRADING_HOLIDAYS` also includes verified 2024–2025 expiry-shifting dates.)*
   - Hard exit: **`12:00:00 IST`** on expiry/0-DTE; **`15:10:00 IST`** on non-expiry days.

4. **On-the-spot 50/50 sizing & exact post-charge Decision Card:**
   ```powershell
   tradejack plan-allocation --capital-inr <CASH> --ce-price <CE> --pe-price <PE>
   python scripts/calc_strangle_card.py --spot <SPOT> --ce-strike <K_CE> --pe-strike <K_PE> --ce-price <CE> --pe-price <PE> --lots <LOTS> --sl-pct 0.50 --sl-limit-buffer-bps 500 --dte-days <DTE> --expected-exc-bps <EXP_BPS> --max-combined-premium-inr 20000
   ```
   For dip-trailing breakout mode, append `--dyn-rebound-bps 500 --dyn-buy-limit-buffer-bps 200 --dyn-max-entry-price-inr <MAX>`.

5. **Present the Parameter Decision Card & wait for user go/no-go:**
   Show exact values for: `mode` (`paper-live` default vs `live`), `entry_mode` (`immediate` + `--bfo-safe-limits` vs `dynamic_buy_stop`), strike pair & skew, `lots` & `qty` (`20`/`25`), `within_cap` (`total_buy_cost` incl. buy charges vs `--max-combined-premium-inr`, default `20000`), `--max-daily-loss-inr` (`5000` default), `ce_sl`/`pe_sl` (`--sl-pct`, `--sl-limit-buffer-bps`), `both_sl_at_trig` vs `both_sl_at_lim` vs `one_sl_one_cost_trig` vs `full_wipeout`, `upper_be`/`lower_be` (`±bps`), `strangle_be_bps`, `be_ratio`, `ce_iv`/`pe_iv`, `delta`, `gamma`, `vega_1pct_inr`, `theta_15m_inr` / `theta_1h_inr`, `--tp-multiplier`, `--trail-activate-pct` / `--trail-distance-pct`, `--stagnation-sec`, and optional `--move-gate-csv`. *(Note: `entry_iv_vs_gate` logs only when `--move-gate-csv` is passed.)*
