# TradeJack

Intraday BSE Sensex Long Strangle engine and F&O tax ledger for Angel One SmartAPI (`BFO`).

```powershell
pip install -e ".[live]"
tradejack status          # verify .env, IPv4/IPv6, margin, positions & holdings
tradejack trade --mode paper --refresh-scrip-master --offset-value 500 --sl-pct 0.50 --stagnation-sec 1800
tradejack backtest --csv <ticks.csv> --scrip-master data/scrip_master_bfo.json
tradejack sweep --csv <ticks.csv> --scrip-master data/scrip_master_bfo.json
tradejack move-gate --csv data/history/sensex_5m.csv
tradejack tax-report --fy FY2026-27 --export-csv data/tradejack_fy2026_27.csv
```

Docs: [Sensex Observability & Orders](docs/SENSEX_OBSERVABILITY_AND_EXECUTION.md) · [Blueprint](docs/TRADEJACK_BLUEPRINT.md) · [Network / Static IP](docs/NETWORK_AND_STATIC_IP.md) · [Oracle WireGuard](infra/oracle-wireguard/README.md) · [Runbook](docs/OPERATIONS_RUNBOOK.md)
