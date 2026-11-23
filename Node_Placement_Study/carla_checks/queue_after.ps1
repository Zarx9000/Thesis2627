# queue_after.ps1 -- start a queue once another queue has finished (hidden, unattended; read-only until then).
# Waits until "<After> done" is in the first queue's log (or its supervisor gave up) and no supervisor runs any more,
# then calls queue_start.ps1 for the next queue. Usage (starts itself hidden):
#   powershell -ExecutionPolicy Bypass -File D:\Uni\Node_Placement_Study\carla_checks\queue_after.ps1 `
#       -After baseline1 -Queue /d/Uni/Node_Placement_Study/carla_checks/baseline_night_b.sh -Name baseline1b
param([Parameter(Mandatory = $true)][string]$After, [Parameter(Mandatory = $true)][string]$Queue,
      [Parameter(Mandatory = $true)][string]$Name, [switch]$Waiting)
$runs = "D:\Uni\Node_Placement_Study\carla_checks\runs"
$me = "D:\Uni\Node_Placement_Study\carla_checks\queue_after.ps1"
if (-not $Waiting) {
    Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -ArgumentList "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File $me -After $After -Queue $Queue -Name $Name -Waiting"
    Write-Host "Waiting in the background for $After to finish; then $Name starts. Log: $runs\$Name\logs\${Name}_after.log"
    exit
}
New-Item -ItemType Directory -Force "$runs\$Name\logs" | Out-Null
$alog = "$runs\$Name\logs\${Name}_after.log"
"[{0}] waiting for {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $After | Out-File $alog -Append -Encoding utf8
$qlog = "$runs\$After\logs\$After.log"; $slog = "$runs\$After\logs\${After}_supervisor.log"
while ($true) {
    $done = (Test-Path $qlog) -and (Select-String -Path $qlog -Pattern "$After done" -Quiet)
    $sup = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*queue_supervisor.ps1*" }
    if (-not $sup -and ($done -or ((Test-Path $slog) -and (Select-String -Path $slog -Pattern "supervisor exit" -Quiet)))) { break }
    Start-Sleep 60
}
"[{0}] {1} finished (done: {2}); starting {3}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $After, $done, $Name | Out-File $alog -Append -Encoding utf8
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "D:\Uni\Node_Placement_Study\carla_checks\queue_start.ps1" -Queue $Queue -Name $Name *>> $alog
