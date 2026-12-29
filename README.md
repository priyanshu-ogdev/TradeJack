# TradeJack

Intraday BSE Sensex Long Strangle engine and F&O tax ledger for Angel One SmartAPI (`BFO`).

```powershell
pip install -e ".[live]"
.\scripts\preflight.ps1
tradejack status          # verify .env, IPv4/IPv6, margin, positions & holdings
python scripts/capture_preopen_gap.py   # 09:00-09:14:45 IST read-only gap audit
tradejack paper-live --refresh-scrip-master --bfo-safe-limits --entry-mode target_premium_roll --entry-start 09:15:00 --entry-end 09:30:00 --target-min-inr 80 --target-premium-inr 100 --entry-limit-cap-inr 100 --roll-max-limit-inr 100 --roll-trigger-inr 120 --roll-limit-mode fixed_passive --roll-fixed-buy-limit-inr 60 --roll-pair-fill-timeout-sec 120 --roll-max-attempts 3 --sl-pct 0.25 --sl-limit-buffer-bps 500 --tp-multiplier 5.0 --tp-anchor post_entry_low --tp-near-bps 300 --tp-confirm-on-bid --close-loser-on-winner-tp --trail-mode step_ladder --trail-modify-cooldown-ms 1000 --loser-tighten-on-winner-rung --loser-tighten-drop-bps 1000 --sl-trigger-basis bid --move-to-cost-mode net_breakeven
tradejack backtest --csv <ticks.csv> --scrip-master data/scrip_master_bfo.json
tradejack sweep --csv <ticks.csv> --scrip-master data/scrip_master_bfo.json
tradejack move-gate --csv data/history/sensex_5m.csv
tradejack tax-report --mode LIVE --fy FY2026-27 --export-csv data/tradejack_fy2026_27.csv
```

Paper writes to `data/paper_ledger.jsonl`; live writes to `data/tradejack_ledger.jsonl`.

Docs: [Co-Pilot Rules](AGENTS.md) · [Live Operator Guide](docs/AGENT_LIVE_TRADING_GUIDE.md) · [Runbook](docs/OPERATIONS_RUNBOOK.md) · [Sensex Observability & Orders](docs/SENSEX_OBSERVABILITY_AND_EXECUTION.md) · [Blueprint](docs/TRADEJACK_BLUEPRINT.md) · [Network / Static IP](docs/NETWORK_AND_STATIC_IP.md) · [Oracle WireGuard](infra/oracle-wireguard/README.md)
