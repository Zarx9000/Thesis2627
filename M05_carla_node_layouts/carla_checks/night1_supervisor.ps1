# night1_supervisor.ps1 -- runs carla_checks/night1.sh unattended and restarts it after an unexpected stop.
# Started hidden by night1_start.ps1; needs neither VS Code nor Claude Code. Needs: the PC awake on mains power,
# the user logged in (Docker Desktop is a user application; locking the screen is fine, logging off is not).
# Per attempt (at most 4): preflight (Autoware container up, D: free space), stale lock removed, night1.sh run to
# its end; the queue resumes where it stopped (finished steps are skipped). Logs: carla_checks\runs\night1\logs\
# (night1.log = steps, night1_supervisor.log = restarts).
# Superseded for new queues by queue_supervisor.ps1 (adds keep-awake and Docker recovery); kept to rerun night 1.
param([switch]$Mini)       # -Mini: one step of every kind (rehearsal), logs night1mini*.log
. (Join-Path $PSScriptRoot "paths.ps1")
$name = if ($Mini) { "night1mini" } else { "night1" }
$logd = "$Runs\$name\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
$slog = "$logd\${name}_supervisor.log"
$qlog = "$logd\$name.log"
$envp = if ($Mini) { "MINI=1 " } else { "" }
function Write-Sup($m) { "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m | Out-File -FilePath $slog -Append -Encoding utf8 }

for ($attempt = 1; $attempt -le 4; $attempt++) {
    Write-Sup "attempt ${attempt}: preflight"
    $free = (Get-PSDrive D).Free / 1GB
    if ($free -lt 30) { Write-Sup ("STOP: only {0:N0} GB free on D:" -f $free); break }
    $up = wsl.exe -e bash -lc "docker ps --filter name=nodeplace --format '{{.Names}}'" 2>$null
    if (-not ($up -match "nodeplace")) {
        Write-Sup "container nodeplace not running: starting it"
        wsl.exe -e bash -lc "cd $StudyWsl/carla_autoware && scripts/container.sh up" 2>&1 | Out-File -FilePath $slog -Append -Encoding utf8
        Start-Sleep 20
    }
    if (Test-Path "$Runs\queue.lock") { Remove-Item "$Runs\queue.lock" -Recurse -Force; Write-Sup "stale lock removed" }
    Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force
    Write-Sup "attempt ${attempt}: night1.sh started"
    & $GitBash -c "${envp}bash $StudyBash/carla_checks/night1.sh >> $StudyBash/carla_checks/runs/$name/logs/$name.log 2>&1"
    $done = Select-String -Path $qlog -Pattern "night1 done" -Quiet
    if ($done) { Write-Sup "night1 finished"; break }
    Write-Sup "attempt ${attempt}: night1.sh stopped before the end; restarting in 60 s"
    Start-Sleep 60
}
Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force
Write-Sup "supervisor exit"
