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
$TimeRegex = '^([01]\d|2[0-3]):[0-5]\d$'
if ($PreflightTime -notmatch $TimeRegex -or $ReportTime -notmatch $TimeRegex) {
    Write-Error "PreflightTime and ReportTime must match valid 24-hour HH:mm (00:00-23:59 IST)."
    exit 1
}

$tz = (Get-TimeZone).Id
if ($tz -ne "India Standard Time") {
    Write-Warning "System timezone is '$tz' (expected 'India Standard Time')."
}

$ResolvedRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
if ($ResolvedRoot -match '["`$\r\n;&|]') {
    Write-Error "RepoRoot contains unsafe shell characters: $ResolvedRoot"
    exit 1
}
$PreflightScript = Join-Path $ResolvedRoot "scripts\preflight.ps1"
$VenvPy = Join-Path $ResolvedRoot ".venv\Scripts\python.exe"
$PythonExe = if (Test-Path $VenvPy) { $VenvPy } else { (Get-Command python -ErrorAction Stop).Source }
$PsExe = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
$LogDir = Join-Path $ResolvedRoot "logs"
$CsvOut = Join-Path $ResolvedRoot "data\tradejack_fy_latest.csv"

Write-Host "Planned Task 1: TradeJack-Preflight (Mon-Fri $PreflightTime IST)" -ForegroundColor Cyan
Write-Host "  Execute: $PsExe -NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File $PreflightScript"
Write-Host "Planned Task 2: TradeJack-PostMarketReport (Mon-Fri $ReportTime IST)" -ForegroundColor Cyan
Write-Host "  Execute: $PythonExe -m algotrader.cli tax-report --mode LIVE --export-csv $CsvOut"

if (-not $Apply) {
    Write-Host "`n[DRY RUN] No tasks created. Re-run with -Apply to register in Windows Task Scheduler." -ForegroundColor Yellow
    exit 0
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$preAction = New-ScheduledTaskAction -Execute $PsExe `
    -Argument "-NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File `"$PreflightScript`"" `
    -WorkingDirectory $ResolvedRoot
$preTrigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $PreflightTime

$repAction = New-ScheduledTaskAction -Execute $PythonExe `
    -Argument "-m algotrader.cli tax-report --mode LIVE --export-csv `"$CsvOut`"" `
    -WorkingDirectory $ResolvedRoot
$repTrigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $ReportTime

Register-ScheduledTask -TaskName "TradeJack-Preflight" -Action $preAction -Trigger $preTrigger -Force | Out-Null
Register-ScheduledTask -TaskName "TradeJack-PostMarketReport" -Action $repAction -Trigger $repTrigger -Force | Out-Null
Write-Host "[OK] Registered TradeJack-Preflight and TradeJack-PostMarketReport." -ForegroundColor Green
exit 0
