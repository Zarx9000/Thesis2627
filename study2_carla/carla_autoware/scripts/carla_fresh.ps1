# carla_fresh.ps1 -- stop any CARLA, wait until the process and port 2000 are really gone, start a fresh CARLA.
# Why: a CARLA frozen behind the MSVC assertion dialog (MultiStreamState session assertion) kept port 2000, and the
# next run's start check connected to the frozen server (2026-11-19).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File carla_fresh.ps1 [-Quality Low]
param([string]$Quality = "Low")
Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force
for ($i = 0; $i -lt 30; $i++) {
    $proc = Get-Process CarlaUE4* -ErrorAction SilentlyContinue
    $port = Get-NetTCPConnection -LocalPort 2000 -State Listen -ErrorAction SilentlyContinue
    if (-not $proc -and -not $port) { break }
    Start-Sleep 1
}
Start-Sleep 2
& (Join-Path $PSScriptRoot "start_carla.ps1") -Quality $Quality
