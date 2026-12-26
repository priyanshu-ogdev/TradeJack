---
name: tradejack-incident-triage
description: >-
  Emergency halt (KILL_SWITCH), ambiguous order triage (AB1000/AB2001/HTTP
  408/5xx), unfilled/gapped STOPLOSS_LIMIT recovery, static-IP mismatch, and
  redacted log-alert diagnosis for TradeJack. Activate on any error, halt,
  kill-switch request, reconcile mismatch, or stale quote alert.
---

# TradeJack Incident Triage & Emergency Halt Skill

## Hard Guardrails
- **Never blindly resubmit** an order after `AMBIGUOUS_*`, `AB1000`, `AB2001`, or HTTP `408`/`5xx` on a write.
- Always verify real broker state (`orderBook`, `tradeBook`, `position`) and the **Angel One mobile app**.
- Never echo raw secrets/tokens from `logs/` — always use `scripts/triage_log_scan.py`.

## Steps

1. **Immediate emergency halt (when in doubt, halt first):**
   ```powershell
   New-Item -Path D:\AlgoTrader\KILL_SWITCH -ItemType File -Force
   ```
   Cancels pending entries/SLs and squares off open legs on the next cycle (even during a quiet tick stream). Verify **zero open positions and zero resting orders** in the Angel One mobile app immediately.

2. **Scan structured redacted alerts:**
   ```powershell
   python scripts/triage_log_scan.py --log-file logs/tradejack.log --max-recent 20
   ```

3. **Resolve by alert tag:**
   | Alert Tag | Action |
   |---|---|
   | `AMBIGUOUS_ORDER` / `AMBIGUOUS_PAIR_ORDER` | Do **not** retry manually. Wait for triple-source reconcile (`orderBook`+`tradeBook`+`position`) or confirm directly in Angel One app. |
   | `DOUBLE_FILL_DETECTED` / `EXIT_ORDER_RETRIES_EXHAUSTED` | Ensure `KILL_SWITCH` is set; flatten any remaining net qty manually in Angel One app; reconcile ledger before next run. |
   | `BrokerStaticIpError` | Stop order attempts; confirm ISP/WireGuard egress matches registered `ANGEL_STATIC_IPV4` / `ANGEL_STATIC_IPV6` (1 SmartAPI dashboard change/week limit). |
   | `MTM_STALE_QUOTE` | Watchdog switches to REST fallback automatically; exchange `STOPLOSS_LIMIT` remains live on BSE. Check broadband/AC power. |
   | `MOVE_GATE_NO_OR5_DATA` / `DEGRADED_OR5_DATA` | Fail-closed by design (skips entry). Do not force `--move-gate-fail-open` casually on late start. |
   | `LEDGER_WRITE_FAILED` | Check disk space/permissions; reconstruct fills from Angel One trade book before restarting. |

4. **Clearing `KILL_SWITCH` (latch rule):**
   `DailyRiskGuard` latches halted in memory for the lifetime of the running process. Only after confirming **zero open positions & orders** and root-cause resolution:
   ```powershell
   Remove-Item -LiteralPath D:\AlgoTrader\KILL_SWITCH -Force
   ```
   Then **restart** the session process cleanly.
