<#
.SYNOPSIS
    Registers weekday Windows Task Scheduler jobs for TradeJack preflight & post-market report.
    Defaults to -DryRun so nothing is modified unless -Apply is passed explicitly.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = "D:\AlgoTrader",
    [string]$PreflightTime = "09:00",
    [string]$ReportTime = "15:35",
    [switch]$Apply
)

$ErrorActionPreference = "Stop"
$ResolvedRoot = (Resolve-Path $RepoRoot).Path
$PreflightScript = Join-Path $ResolvedRoot "scripts\preflight.ps1"
$PythonExe = (Get-Command python -ErrorAction Stop).Source

$preflightCmd = "powershell.exe -NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File `"$PreflightScript`""
$reportCmd = "powershell.exe -NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -Command `"Set-Location -LiteralPath '$ResolvedRoot'; & '$PythonExe' -m algotrader.cli tax-report --export-csv 'data\tradejack_fy_latest.csv'`""

Write-Host "Planned Task 1: TradeJack-Preflight (Mon-Fri $PreflightTime IST)" -ForegroundColor Cyan
Write-Host "  Action: $preflightCmd"
Write-Host "Planned Task 2: TradeJack-PostMarketReport (Mon-Fri $ReportTime IST)" -ForegroundColor Cyan
Write-Host "  Action: $reportCmd"

if (-not $Apply) {
    Write-Host "`n[DRY RUN] No tasks created. Re-run with -Apply to register in Windows Task Scheduler." -ForegroundColor Yellow
    exit 0
}

schtasks /Create /TN "TradeJack-Preflight" /TR $preflightCmd /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST $PreflightTime /F
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

schtasks /Create /TN "TradeJack-PostMarketReport" /TR $reportCmd /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST $ReportTime /F
exit $LASTEXITCODE
