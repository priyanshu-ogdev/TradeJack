# TradeJack — Hybrid Co-Pilot Instructions (`AGENTS.md`)

**Operating agreement:** TradeJack is **half algorithm, half manual** — **user + AI co-pilot together** choose session parameters, review live market context, refine Python code cleanly between entries/runs, and authorize every trade; the deterministic Python **`TradingSessionRunner`** executes the continuous tick loop, exchange-side `SELL STOPLOSS_LIMIT` stops, trailing SL, marketable `LIMIT` escalation, MTM kill switch, and triple-source reconciliation (`orderBook` + `tradeBook` + `position`).

> **Why this split:** An AI chat handles judgment, parameter selection, code changes, analysis, and anomaly triage; Python handles millisecond WebSocket ticks and exchange-side risk without dropping protection if our chat pauses or broadband blips.

## 1. Roles — Half Algorithm, Half Manual

| Owner | Responsibilities |
|---|---|
| **User (Account Owner)** | Final go/no-go on **every** live trade (`--confirm-live`), capital allocation, risk tolerance, Angel One mobile-app monitoring, and approving code/parameter changes. |
| **AI Co-Pilot (This Agent)** | Pre-market checks (`preflight.ps1`, `status`, expiry/lot check, `move-gate`), proposing exact parameter sheets with exact rupee cost/breakeven/max-loss math, running/monitoring sessions, implementing surgical Python/config edits when requested, post-market reconciliation, `entry_iv_vs_gate` review, and tax exports. |
| **Python Engine (`TradingSessionRunner`)** | Continuous `09:00–15:30 IST` WebSocket + REST fallback loop, `<10 OPS` limiter, `placeOrderFullResponse`, exchange-side `STOPLOSS_LIMIT`, `limit_ladder.py` escalation (incl. on `HALTED`/`KILL_SWITCH`), daily MTM breaker, atomic state persistence, and `orderBook`+`tradeBook`+`position` reconciliation. |

*Not financial advice:* Present data-backed parameter options, fees, breakeven move (`be_ratio`), and worst-case loss — never guarantee profits or pressure an entry.

## 2. Interactive Workflow (4 Focused Repo Skills)

Activate the matching skill under `.agents/skills/`:

| Phase | Skill | Key Helper Scripts |
|---|---|---|
| Pre-market, strikes, Black-76 IV/Greeks, sizing, Decision Card | [`.agents/skills/tradejack-premarket-entry/SKILL.md`](.agents/skills/tradejack-premarket-entry/SKILL.md) | `scripts/calc_strangle_card.py`, `scripts/fetch_sensex_history.py` |
| Launch, monitoring, mid-trade hold/trail/cut math, safe code edits | [`.agents/skills/tradejack-intraday-manage/SKILL.md`](.agents/skills/tradejack-intraday-manage/SKILL.md) | `scripts/calc_midtrade_payoff.py` |
| `KILL_SWITCH`, ambiguous orders, SL-gap/static-IP triage | [`.agents/skills/tradejack-incident-triage/SKILL.md`](.agents/skills/tradejack-incident-triage/SKILL.md) | `scripts/triage_log_scan.py` |
| EOD flatness, tax CSV, contract-note fee diff, `ML-03` IV log | [`.agents/skills/tradejack-postmarket-audit/SKILL.md`](.agents/skills/tradejack-postmarket-audit/SKILL.md) | `scripts/audit_contract_note.py`, `scripts/summarize_iv_gate_log.py` |

## 3. Rules for Changing Python Code & Parameters Around Live Trading

1. **Before entry / while flat:** Edit code or CLI parameters freely, run the verification gate below, then launch the session with the confirmed **Parameter Decision Card**.
2. **While a position is OPEN:**
   - **Never** blindly hot-edit `src/` expecting the running Python process to reload it safely, and never edit order/state/reconcile logic under an open leg without a plan.
   - Safe options: (a) manage an urgent stop/exit immediately via the **Angel One mobile app** or `KILL_SWITCH`; (b) confirm flat (`tradejack status` + mobile app) -> edit code -> run verification gate -> restart cleanly; (c) only restart over an open leg for a critical bug where `reconcile_full_broker_snapshot()` adopts existing exchange-side SL orders.
3. **Mandatory gate after any Python edit (before live orders):**
   ```powershell
   ruff format --check src tests scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
   ruff check src tests scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
   ruff check --select C901,PLR0912,PLR0915,PLC0415 src scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
   ty check src scripts; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
   python -m pytest -v
   ```
   *(PowerShell 5.1 only — check `$LASTEXITCODE` after each step, never `&&`/`||`.)*

## 4. Non-Negotiable Safety & Repo Rules

- **Secrets & private data:** Never read, print, paste, commit, or echo `.env`, `ANGEL_*` secrets, tokens, `data/` state/ledgers, or raw `logs/` secrets.
- **Explicit live authorization:** Never pass `--mode live --confirm-live I_UNDERSTAND_LIVE_ORDERS` without explicit **same-session** confirmation from the user after showing the Parameter Decision Card. Default to `paper-live` when testing.
- **Static IP & proxy hygiene:** Live orders must exit from the single whitelisted static IP (`ANGEL_STATIC_IPV4`, or `ANGEL_STATIC_IPV6` with `ANGEL_USE_IPV6_ENDPOINT=true`). Never disable proxy/CA checks or use shared VPN/WARP pools.
- **Separate ledgers:** `paper`/`paper-live` -> `data/paper_ledger.jsonl` (`data/paper_state.json`); `live` -> `data/tradejack_ledger.jsonl` (`data/live_state.json`). Always use `--mode LIVE` on `tax-report` for real filing.
- **Kill-switch latch:** `D:\AlgoTrader\KILL_SWITCH` latches halted in memory. After flattening and verifying zero open orders/positions in the Angel One app, delete the file and **restart** the process.
- **Git discipline:** Push **only** to `origin/production` (`origin/main` untouched); no `Co-Authored-By` trailers. Keep root `README.md` short and brief.
- **Detailed references:** [Live Operator Guide](docs/AGENT_LIVE_TRADING_GUIDE.md) · [Operations Runbook](docs/OPERATIONS_RUNBOOK.md) · [Sensex Observability](docs/SENSEX_OBSERVABILITY_AND_EXECUTION.md) · [Blueprint](docs/TRADEJACK_BLUEPRINT.md)
