# night1_start.ps1 -- start the first night queue detached (no Claude process involved, so it survives a closed
# terminal or a memory-pressure stop of Claude Code). Log: carla_checks\runs\night1.log
# Usage: powershell -ExecutionPolicy Bypass -File D:\Uni\Node_Placement_Study\carla_checks\night1_start.ps1
$lock = "D:\Uni\Node_Placement_Study\carla_checks\runs\queue.lock"
if (Test-Path $lock) {
    Write-Host "A queue lock exists ($lock). If no queue is running (check Task Manager for bash.exe / CarlaUE4), delete it and start again."
    exit 1
}
$bash = "C:\Program Files\Git\bin\bash.exe"
Start-Process -FilePath $bash -ArgumentList '-c', '"bash /d/Uni/Node_Placement_Study/carla_checks/night1.sh >> /d/Uni/Node_Placement_Study/carla_checks/runs/night1.log 2>&1"' -WindowStyle Hidden
Start-Sleep 5
Get-Content D:\Uni\Node_Placement_Study\carla_checks\runs\night1.log -Tail 3
Write-Host "Night queue started. Progress: Get-Content D:\Uni\Node_Placement_Study\carla_checks\runs\night1.log -Wait"
