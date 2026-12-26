<#
.SYNOPSIS
    Pre-market read-only health check for TradeJack (zero orders placed).
#>
[CmdletBinding()]
param(
    [string]$EnvFile = ".env",
    [string]$ScripMaster = "data/scrip_master_bfo.json",
    [int]$MaxScripAgeHours = 24,
    [switch]$Strict
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    Write-Host "=== TradeJack Preflight Check ===" -ForegroundColor Cyan
    $strictFail = $false

    $killPath = Join-Path $RepoRoot "KILL_SWITCH"
    if (-not $PSBoundParameters.ContainsKey("ScripMaster") -and $env:ALGOTRADER_SCRIP_MASTER) {
        $ScripMaster = $env:ALGOTRADER_SCRIP_MASTER
    }
    $envPath = if ([System.IO.Path]::IsPathRooted($EnvFile)) { $EnvFile } else { Join-Path $RepoRoot $EnvFile }
    $scripPath = if ([System.IO.Path]::IsPathRooted($ScripMaster)) { $ScripMaster } else { Join-Path $RepoRoot $ScripMaster }

    if (Test-Path -LiteralPath $killPath) {
        Write-Warning "KILL_SWITCH file exists at $killPath! Remove it only when ready to trade."
        exit 2
    } else {
        Write-Host "[OK] No KILL_SWITCH active." -ForegroundColor Green
    }

    if (-not (Test-Path -LiteralPath $envPath -PathType Leaf)) {
        Write-Error "Missing $envPath. Copy .env.example to .env and fill credentials."
        exit 1
    }

    if (Test-Path -LiteralPath $scripPath -PathType Leaf) {
        $ageHours = ((Get-Date) - (Get-Item -LiteralPath $scripPath).LastWriteTime).TotalHours
        if ($ageHours -gt $MaxScripAgeHours) {
            Write-Warning ("ScripMaster is {0:N1}h old. Refresh with --refresh-scrip-master." -f $ageHours)
            if ($Strict) { $strictFail = $true }
        } else {
            Write-Host ("[OK] ScripMaster age: {0:N1}h" -f $ageHours) -ForegroundColor Green
        }
    } else {
        Write-Warning "ScripMaster not found at $scripPath."
        if ($Strict) { $strictFail = $true }
    }

    $tz = (Get-TimeZone).Id
    if ($tz -ne "India Standard Time") {
        Write-Warning "System timezone is '$tz' (expected 'India Standard Time' for IST scheduling)."
        if ($Strict) { $strictFail = $true }
    } else {
        Write-Host "[OK] Timezone: $tz" -ForegroundColor Green
    }

    $battery = Get-CimInstance -ClassName Win32_Battery -OperationTimeoutSec 5 -ErrorAction SilentlyContinue
    if ($null -ne $battery -and (@($battery | Where-Object { $_.BatteryStatus -in 1, 4, 5 }).Count -gt 0)) {
        Write-Warning "Laptop is on BATTERY! Plug in AC power before 09:00-15:30 IST live session."
        if ($Strict) { $strictFail = $true }
    } else {
        Write-Host "[OK] Power status ready (AC / desktop)." -ForegroundColor Green
    }

    $venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $venvPy) {
        & $venvPy -m algotrader.cli status --env-file $envPath
    } else {
        python -m algotrader.cli status --env-file $envPath
    }
    $cliCode = $LASTEXITCODE
    if ($cliCode -ne 0) { exit $cliCode }
    if ($strictFail) {
        Write-Error "Strict preflight failed (see warnings above)."
        exit 3
    }
    exit 0
} finally {
    Pop-Location
}
