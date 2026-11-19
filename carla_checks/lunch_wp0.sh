#!/usr/bin/env bash
# lunch_wp0.sh -- WP0 first look (2026-11-19 lunch, exploratory, one seed): route A with traffic, Autoware
# without cameras (NOCAM) and with the stock 6-camera YOLOX path (REF-real), both with perception_eval.jsonl.
# Usage (Git Bash): bash carla_checks/lunch_wp0.sh > carla_checks/runs/lunch_wp0.log 2>&1
set -u
ROOT=/d/Uni/Node_Placement_Study
cd $ROOT
LOCK=$ROOT/carla_checks/runs/queue.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "another queue holds $LOCK"; exit 1; fi
trap 'rmdir "$LOCK"' EXIT
log() { echo "[$(date '+%H:%M:%S')] $*"; }
t3() {   # id layout mode mapping pacing timeout_min
  local id=$1 lay=$2 mode=$3 map=$4 dt=$5 tmo=$6
  log "T3 $id start"
  powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep 4; & 'D:/Uni/Node_Placement_Study/carla_autoware/scripts/start_carla.ps1' -Quality Low" 2>&1 | tail -1
  MSYS_NO_PATHCONV=1 timeout $((tmo * 60)) wsl.exe -e bash /mnt/d/Uni/Node_Placement_Study/carla_checks/wsl/tier3_run.sh $id $lay $mode $map $dt 20 10 0 A > $ROOT/carla_checks/runs/$id.log 2>&1
  local rc=$?
  [ $rc -eq 124 ] && { log "T3 $id TIMEOUT"; MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "cd /mnt/d/Uni/Node_Placement_Study/carla_autoware && scripts/container.sh exec 'bash tools/stop_stack.sh'" >/dev/null 2>&1; }
  log "T3 $id end rc=$rc: $(tr -d '\n' < $ROOT/carla_autoware/results/raw/$id/summary.json 2>/dev/null | head -c 300)"
}
log "lunch WP0 start"
t3 wp0_NOCAM_A_s0 REF_nuscenes nocam nuscenes_no_cameras 0.25 60
t3 wp0_REFreal_A_s0 REF_nuscenes full nuscenes_800x450 0.40 75
powershell.exe -NoProfile -Command "Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force" >/dev/null 2>&1
log "lunch WP0 done"
