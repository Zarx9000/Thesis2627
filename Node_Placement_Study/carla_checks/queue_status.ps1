# queue_status.ps1 -- progress of a study queue and a rough time left (read-only).
# Usage: powershell -ExecutionPolicy Bypass -File D:\Uni\Node_Placement_Study\carla_checks\queue_status.ps1 [-Name baseline1]
# Time left = remaining runs x the mean duration of finished runs of the same kind (camera runs vs no-camera runs,
# from the queue log, MEASURED); probes, demo and diagnostic count as camera runs (ASSUMED). A rough guide only.
param([string]$Name = "baseline1",
      [string]$Queue = "D:\Uni\Node_Placement_Study\carla_checks\baseline_night.sh")
$logd = "D:\Uni\Node_Placement_Study\carla_checks\runs\$Name\logs"
$qlog = "$logd\$Name.log"
if (-not (Test-Path $qlog)) { Write-Host "No log yet: $qlog"; exit }
$lines = Get-Content $qlog

# planned runs, in order, from the dry run of the queue script
$plan = & "C:\Program Files\Git\bin\bash.exe" -c "DRY=1 bash /d/Uni/Node_Placement_Study/carla_checks/baseline_night.sh 2>/dev/null" |
    Select-String -Pattern "\] (\S+) (would run|done, skipped)" | ForEach-Object { $_.Matches[0].Groups[1].Value }

# start and end times per run from the queue log (end = the "<id> end:" line after rendering)
$start = @{}; $end = @{}
foreach ($l in $lines) {
    if ($l -match '^\[(\d\d:\d\d:\d\d)\] T3 (\S+) start') { $start[$Matches[2]] = [datetime]$Matches[1] }
    elseif ($l -match '^\[(\d\d:\d\d:\d\d)\] (\S+) end: (.*)$') { $end[$Matches[2]] = @([datetime]$Matches[1], $Matches[3]) }
}
$dur = @{ cam = @(); nocam = @() }
Write-Host "`n$Name progress ($(Get-Date -Format 'HH:mm'))`n"
$left = 0.0; $current = $null
foreach ($id in $plan) {
    $kind = if ($id -like "*NOCAM*") { "nocam" } else { "cam" }
    if ($end.ContainsKey($id)) {
        $m = if ($start.ContainsKey($id)) { ($end[$id][0] - $start[$id]).TotalMinutes } else { $null }
        if ($m -ne $null) { if ($m -lt 0) { $m += 1440 }; $dur[$kind] += $m }
        Write-Host ("  done     {0,-32} {1,4} min  {2}" -f $id, $(if ($m -ne $null) { [int]$m } else { "-" }), $end[$id][1])
    } elseif ($start.ContainsKey($id)) {
        $current = $id; $el = ((Get-Date) - $start[$id]).TotalMinutes; if ($el -lt 0) { $el += 1440 }
        Write-Host ("  RUNNING  {0,-32} {1,4} min so far" -f $id, [int]$el)
    } else {
        Write-Host ("  queued   {0}" -f $id)
    }
}
$avg = @{}
foreach ($k in "cam", "nocam") { $avg[$k] = if ($dur[$k].Count) { ($dur[$k] | Measure-Object -Average).Average } else { 60 } }
foreach ($id in $plan) {
    if ($end.ContainsKey($id)) { continue }
    $kind = if ($id -like "*NOCAM*") { "nocam" } else { "cam" }
    if ($id -eq $current) { $el = ((Get-Date) - $start[$id]).TotalMinutes; if ($el -lt 0) { $el += 1440 }; $left += [math]::Max($avg[$kind] - $el, 5) }
    else { $left += $avg[$kind] }
}
Write-Host ("`nMean so far: camera run {0:N0} min, no-camera run {1:N0} min" -f $avg["cam"], $avg["nocam"])
Write-Host ("Rough time left: {0:N1} h, finish around {1:HH:mm} (ESTIMATE)" -f ($left / 60), (Get-Date).AddMinutes($left))
Write-Host "`nSupervisor (restarts, problems):"
if (Test-Path "$logd\${Name}_supervisor.log") { Get-Content "$logd\${Name}_supervisor.log" -Tail 3 | ForEach-Object { "  $_" } }
if ($lines -match "$Name done") { Write-Host "`nQueue finished. Summary: D:\Uni\Node_Placement_Study\carla_checks\runs\$Name\${Name}_summary.md" }
