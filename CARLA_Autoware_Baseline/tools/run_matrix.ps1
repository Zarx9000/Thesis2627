# Run the baseline matrix from Windows: restart CARLA before every run (a fresh server per
# run avoids the CARLA crashes seen on world reload), then run one scenario in the container.
# Prerequisite: container "cab" running (see README).
# Usage: D:\Uni\Thesis\CARLA_Autoware_Baseline\tools\run_matrix.ps1 [-Matrix scenarios/matrix.json] [-Only <substring>]
param([string]$Matrix = "scenarios/matrix.json", [string]$Only = "")
$B = "/home/aw/baseline"
$filter = if ($Only) { "--only $Only" } else { "" }
$todo = docker exec -u aw cab bash -lc "cd $B && python3 tools/run_matrix.py $Matrix --list $filter" | Where-Object { $_ -match '\S' }
"{0} runs to do" -f @($todo).Count
$i = 0
foreach ($id in $todo) {
  $i++
  "[{0}/{1}] {2}  {3}" -f $i, @($todo).Count, $id, (Get-Date -Format "HH:mm:ss")
  & "$PSScriptRoot\start_carla.ps1" -Restart | Out-Null
  Start-Sleep 10
  docker exec -u aw cab bash -lc "cd $B && python3 tools/run_matrix.py $Matrix --exact $id" | Select-Object -Last 1
}
& "$PSScriptRoot\start_carla.ps1" -Restart | Out-Null
"done {0}" -f (Get-Date -Format "HH:mm:ss")
