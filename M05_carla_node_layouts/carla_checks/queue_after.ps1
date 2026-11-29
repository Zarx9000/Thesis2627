# queue_after.ps1 -- start a queue once another queue has finished (hidden, unattended; read-only until then).
# Waits until "<After> done" is in the first queue's log (or its supervisor gave up) and no supervisor runs any more,
# then calls queue_start.ps1 for the next queue. Usage (repo root; starts itself hidden):
#   powershell -ExecutionPolicy Bypass -File M05_carla_node_layouts\carla_checks\queue_after.ps1 `
#       -After baseline1 -Queue baseline_night_b.sh -Name baseline1b
param([Parameter(Mandatory = $true)][string]$After, [Parameter(Mandatory = $true)][string]$Queue,
      [Parameter(Mandatory = $true)][string]$Name, [switch]$Waiting)
. (Join-Path $PSScriptRoot "paths.ps1")
$me = $PSCommandPath
if (-not $Waiting) {
    Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -ArgumentList "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File $me -After $After -Queue $Queue -Name $Name -Waiting"
    Write-Host "Waiting in the background for $After to finish; then $Name starts. Log: $Runs\$Name\logs\${Name}_after.log"
    exit
}
New-Item -ItemType Directory -Force "$Runs\$Name\logs" | Out-Null
$alog = "$Runs\$Name\logs\${Name}_after.log"
"[{0}] waiting for {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $After | Out-File $alog -Append -Encoding utf8
$qlog = "$Runs\$After\logs\$After.log"; $slog = "$Runs\$After\logs\${After}_supervisor.log"
while ($true) {
    $done = (Test-Path $qlog) -and (Select-String -Path $qlog -Pattern "$After done" -Quiet)
    $sup = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*queue_supervisor.ps1*" }
    if (-not $sup -and ($done -or ((Test-Path $slog) -and (Select-String -Path $slog -Pattern "supervisor exit" -Quiet)))) { break }
    Start-Sleep 60
}
"[{0}] {1} finished (done: {2}); starting {3}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $After, $done, $Name | Out-File $alog -Append -Encoding utf8
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "queue_start.ps1") -Queue $Queue -Name $Name *>> $alog
