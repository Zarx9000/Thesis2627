# queue_supervisor.ps1 -- run any study queue script unattended (generalised from night1_supervisor.ps1, 2026-11-22).
# Started hidden by queue_start.ps1; needs neither VS Code nor Claude Code. The user must stay logged in (Docker
# Desktop is a user application; locking the screen is fine, logging off or a Windows Update restart is not).
# Added after two lost runs (2026-11-20 / 22):
#   - keep-awake: SetThreadExecutionState holds off system sleep for as long as this supervisor runs (released at exit)
#   - Docker Desktop is started if it is not running (after a reboot it was off)
#   - the study container is created if it is missing (after one restart the containers were gone) and checked:
#     GPU visible, fusion and monitor overlays mounted
# Per attempt (at most 4): preflight, stale lock removed, the queue script run to its end ("<Name> done" in its log);
# the queue resumes where it stopped (queue scripts skip finished steps). Logs: carla_checks\runs\<Name>\logs\
param([Parameter(Mandatory = $true)][string]$Queue,     # queue script: name in carla_checks/ or a full path
      [Parameter(Mandatory = $true)][string]$Name)
. (Join-Path $PSScriptRoot "paths.ps1")
$Queue = Resolve-QueuePath $Queue
$logd = "$Runs\$Name\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
$slog = "$logd\${Name}_supervisor.log"
$qlog = "$logd\$Name.log"
function Write-Sup($m) { "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m | Out-File -FilePath $slog -Append -Encoding utf8 }

Add-Type -Namespace Study -Name Power -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED: no system sleep while this thread holds it (display may turn off)
[void][Study.Power]::SetThreadExecutionState([uint32]"0x80000041")
Write-Sup "supervisor start (queue $Queue), keep-awake on"

function Test-Docker { wsl.exe -e bash -lc "docker info >/dev/null 2>&1"; return ($LASTEXITCODE -eq 0) }

function Initialize-Stack {
    # Docker Desktop running, nodeplace container up, GPU visible and both writable overlays mounted.
    if (-not (Test-Docker)) {
        Write-Sup "Docker not running: starting Docker Desktop"
        Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
        for ($i = 0; $i -lt 60 -and -not (Test-Docker); $i++) { Start-Sleep 5 }
        if (-not (Test-Docker)) { Write-Sup "STOP: Docker did not come up in 5 min"; return $false }
    }
    $up = wsl.exe -e bash -lc "docker ps --filter name=nodeplace --format '{{.Names}}'" 2>$null
    if (-not ($up -match "nodeplace")) {
        Write-Sup "container nodeplace not running: creating / starting it"
        wsl.exe -e bash "$StudyWsl/carla_checks/wsl/recreate.sh" 2>&1 | Out-File -FilePath $slog -Append -Encoding utf8
        Start-Sleep 10
    }
    $chk = wsl.exe -e bash -lc "docker exec nodeplace bash -c 'nvidia-smi --query-gpu=name --format=csv,noheader; test -w /opt/autoware/autoware_launch/share/autoware_launch/config/system/component_state_monitor/topics.yaml && echo monitor-overlay-ok; test -w /opt/autoware/autoware_launch/share/autoware_launch/config/perception/object_recognition/detection/image_projection_based_fusion/fusion_common.param.yaml && echo fusion-overlay-ok'" 2>$null
    Write-Sup ("container check: " + ($chk -join "; "))
    if (-not (($chk -join " ") -match "RTX") -or -not (($chk -join " ") -match "monitor-overlay-ok") -or -not (($chk -join " ") -match "fusion-overlay-ok")) {
        Write-Sup "STOP: container check failed (GPU or overlays missing)"; return $false
    }
    return $true
}

try {
    for ($attempt = 1; $attempt -le 4; $attempt++) {
        Write-Sup "attempt ${attempt}: preflight"
        $free = (Get-PSDrive D).Free / 1GB
        if ($free -lt 30) { Write-Sup ("STOP: only {0:N0} GB free on D:" -f $free); break }
        if (-not (Initialize-Stack)) { break }
        if (Test-Path "$Runs\queue.lock") { Remove-Item "$Runs\queue.lock" -Recurse -Force; Write-Sup "stale lock removed" }
        Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force
        Write-Sup "attempt ${attempt}: $Queue started"
        & $GitBash -c "bash $Queue >> $StudyBash/carla_checks/runs/$Name/logs/$Name.log 2>&1"
        if ((Test-Path $qlog) -and (Select-String -Path $qlog -Pattern "$Name done" -Quiet)) { Write-Sup "$Name finished"; break }
        Write-Sup "attempt ${attempt}: queue stopped before the end; restarting in 60 s"
        Start-Sleep 60
    }
} finally {
    Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force
    [void][Study.Power]::SetThreadExecutionState([uint32]"0x80000000")
    Write-Sup "supervisor exit, keep-awake off"
}
