# night1_start.ps1 -- start the night-1 queue unattended. VS Code and Claude Code can be closed afterwards.
# Requirements: laptop on mains power (sleep is "never" on AC, 30 min on battery), stay logged in (locking the screen
# is fine; logging off or a Windows Update restart stops it). The supervisor (night1_supervisor.ps1) runs hidden,
# checks the Autoware container and disk space, removes stale locks, and restarts the queue after an unexpected stop
# (finished steps are skipped). Progress: carla_checks\runs\night1\logs\ (night1.log, night1_supervisor.log)
# Newer queues use the generic queue_start.ps1 / queue_supervisor.ps1 pair instead.
# Usage (repo root): powershell -ExecutionPolicy Bypass -File M05_carla_node_layouts\carla_checks\night1_start.ps1
. (Join-Path $PSScriptRoot "paths.ps1")
$sup = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*-File*night1_supervisor.ps1*" -and $_.CommandLine -notlike "*-Mini*" }
if ($sup) { Write-Host "A night-1 supervisor is already running (PID $($sup.ProcessId)). Not starting a second one."; exit 1 }
if ((Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1).BatteryStatus -eq 1) {
    Write-Host "WARNING: running on battery. Plug in the charger (on battery the PC sleeps after 30 min)."
}
$supervisor = Join-Path $PSScriptRoot "night1_supervisor.ps1"
Start-Process -FilePath "powershell.exe" -ArgumentList "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File $supervisor" -WindowStyle Hidden
Start-Sleep 15
Write-Host "Supervisor started. Last lines:"
if (Test-Path "$Runs\night1\logs\night1_supervisor.log") { Get-Content "$Runs\night1\logs\night1_supervisor.log" -Tail 3 }
if (Test-Path "$Runs\night1\logs\night1.log") { Get-Content "$Runs\night1\logs\night1.log" -Tail 3 }
Write-Host "Follow progress:  Get-Content $Runs\night1\logs\night1.log -Wait"
Write-Host "Stop everything:   Get-CimInstance Win32_Process | ? { `$_.CommandLine -like '*night1*' } | % { Stop-Process -Id `$_.ProcessId -Force }; Get-Process CarlaUE4* | Stop-Process -Force"
