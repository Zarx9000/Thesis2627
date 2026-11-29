# queue_start.ps1 -- start a study queue unattended under queue_supervisor.ps1 (keep-awake, Docker / container
# recovery, restarts). VS Code and Claude Code can be closed afterwards. Stay logged in (locking the screen is fine).
# Usage (repo root):
#   powershell -ExecutionPolicy Bypass -File M05_carla_node_layouts\carla_checks\queue_start.ps1 `
#       -Queue baseline_night.sh -Name baseline1
# -Queue is a script name in carla_checks/ or a full path. -Name names the run folder carla_checks\runs\<Name>\.
# Progress: carla_checks\runs\<Name>\logs\<Name>.log (steps) and <Name>_supervisor.log (preflight, restarts).
# The supervisor removes a queue lock it finds at start: do not start it while another queue runs.
param([Parameter(Mandatory = $true)][string]$Queue, [Parameter(Mandatory = $true)][string]$Name)
. (Join-Path $PSScriptRoot "paths.ps1")
$sup = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*queue_supervisor.ps1*" }
if ($sup) { Write-Host "A queue supervisor is already running (PID $($sup.ProcessId)). Not starting a second one."; exit 1 }
$busy = Get-CimInstance Win32_Process -Filter "Name='bash.exe'" | Where-Object { $_.CommandLine -match 't3_episode.sh|tier3_run' }
if ($busy) { Write-Host "An Autoware run is still active. Wait for it or stop it first."; exit 1 }
if ((Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1).BatteryStatus -eq 1) {
    Write-Host "WARNING: running on battery. Plug in the charger."
}
$supervisor = Join-Path $PSScriptRoot "queue_supervisor.ps1"
$queuePath = Resolve-QueuePath $Queue
Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -ArgumentList "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File $supervisor -Queue $queuePath -Name $Name"
Start-Sleep 20
Write-Host "Supervisor started. Last lines:"
if (Test-Path "$Runs\$Name\logs\${Name}_supervisor.log") { Get-Content "$Runs\$Name\logs\${Name}_supervisor.log" -Tail 4 }
Write-Host "Follow progress:  Get-Content $Runs\$Name\logs\$Name.log -Wait"
