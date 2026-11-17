# Run a scenario matrix from Windows. Before every run CARLA is restarted (a fresh server per
# run avoids CARLA crashes seen when reusing a server), then exactly one run executes inside
# the container. Resumable: runs that already have results/raw/<id>/summary.json are skipped.
#
# Usage: scripts\run_matrix.ps1 [-Matrix scenarios/matrix.json] [-Only <substring>]
# Needs: the container running (scripts/container.sh up, in WSL) and CARLA installed.
param([string]$Matrix = "scenarios/matrix.json", [string]$Only = "")

$root = Split-Path $PSScriptRoot -Parent
$envFile = Join-Path $root ".env"
if (-not (Test-Path $envFile)) { $envFile = Join-Path $root ".env.example" }
$cfg = @{}
Get-Content $envFile | Where-Object { $_ -match '^[A-Z_]+=' } | ForEach-Object {
  $k, $v = $_ -split '=', 2; $cfg[$k] = $v.Trim()
}
$c = $cfg["CONTAINER_NAME"]
$B = "/home/aw/baseline"
$filter = if ($Only) { "--only $Only" } else { "" }

$todo = docker exec -u aw $c bash -lc "cd $B && python3 tools/run_matrix.py $Matrix --list $filter" | Where-Object { $_ -match '\S' }
if ($LASTEXITCODE -ne 0) { "container '$c' not reachable; start it in WSL with scripts/container.sh up"; exit 1 }
"{0} runs to do" -f @($todo).Count
$i = 0
foreach ($id in $todo) {
  $i++
  "[{0}/{1}] {2}  started {3}" -f $i, @($todo).Count, $id, (Get-Date -Format "HH:mm:ss")
  & "$PSScriptRoot\start_carla.ps1" -Restart | Out-Null
  Start-Sleep 10
  docker exec -u aw $c bash -lc "cd $B && python3 tools/run_matrix.py $Matrix --exact $id" | Select-Object -Last 1
}
Get-Process CarlaUE4* -ErrorAction SilentlyContinue | Stop-Process -Force
"done {0}" -f (Get-Date -Format "HH:mm:ss")
