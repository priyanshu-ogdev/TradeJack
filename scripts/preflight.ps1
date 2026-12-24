<#
.SYNOPSIS
    Pre-market read-only health check for TradeJack (zero orders placed).
#>
[CmdletBinding()]
param(
    [string]$EnvFile = ".env",
    [string]$ScripMaster = "data/scrip_master_bfo.json",
    [int]$MaxScripAgeHours = 36
)

$ErrorActionPreference = "Stop"

Write-Host "=== TradeJack Preflight Check ===" -ForegroundColor Cyan

if (Test-Path "KILL_SWITCH") {
    Write-Warning "KILL_SWITCH file exists! Remove it only when ready to trade."
} else {
    Write-Host "[OK] No KILL_SWITCH active." -ForegroundColor Green
}

if (-not (Test-Path $EnvFile)) {
    Write-Error "Missing $EnvFile. Copy .env.example to .env and fill credentials."
    exit 1
}

if (Test-Path $ScripMaster) {
    $ageHours = ((Get-Date) - (Get-Item $ScripMaster).LastWriteTime).TotalHours
    if ($ageHours -gt $MaxScripAgeHours) {
        Write-Warning ("ScripMaster is {0:N1}h old. Refresh with --refresh-scrip-master." -f $ageHours)
    } else {
        Write-Host ("[OK] ScripMaster age: {0:N1}h" -f $ageHours) -ForegroundColor Green
    }
} else {
    Write-Warning "ScripMaster not found at $ScripMaster."
}

tradejack status --env-file $EnvFile
exit $LASTEXITCODE
