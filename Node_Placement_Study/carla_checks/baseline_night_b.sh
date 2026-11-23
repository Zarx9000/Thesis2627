#!/usr/bin/env bash
# baseline_night_b.sh -- follow-up to baseline_night.sh (2026-11-22 evening): S1E repeats per arm.
# Why: in baseline1 the S1E crossing pedestrian reached Autoware's output 1.9 s after it started walking with cameras
# and 0.95 s without; the 10 Hz trace put this on intermittent CenterPoint (LiDAR-only) detections in that one run
# (FUSION_FIX.md problem 11). Two more runs per arm, same cell and seed, separate chance from a systematic effect.
# Same settings as baseline_night.sh (MONITOR_SCALE 30, lockstep, CenterPoint tiny, REF map at dt 0.40).
# Started after baseline1 by queue_after.ps1 (or by hand with queue_start.ps1 -Name baseline1b). Resumable.
set -u
ROOT=/d/Uni/Node_Placement_Study
cd $ROOT
NAME=${NAME:-baseline1b}
RAW=$ROOT/carla_autoware/results/raw
OUT=/home/aw/carla_checks/runs/$NAME
LOGD=$ROOT/carla_checks/runs/$NAME/logs
mkdir -p $LOGD
PY=D:/Uni/Thesis/many_nodes_study/.venv/Scripts/python.exe
log() { echo "[$(date '+%H:%M:%S')] $*"; }
LOCK=$ROOT/carla_checks/runs/queue.lock
if [ "${DRY:-0}" != 1 ]; then
  while [ -d "$LOCK" ]; do sleep 10; done
  mkdir "$LOCK" || exit 1
  trap 'rmdir "$LOCK" 2>/dev/null' EXIT
fi
REFMAP=nuscenes_1600x900_lidar128
NOCMAP=nuscenes_no_cameras_lidar128
TINY="lidar_detection_model:=centerpoint/centerpoint_tiny"
export MONITOR_SCALE=30 LOCKSTEP=true

# run <id> <mode full|nocam> <episode> <video 0|1>   (as in baseline_night.sh, without observe / stage audit)
run() {
  local id=$1 mode=$2 ep=$3 vid=$4
  if [ -f $RAW/$id/summary.json ]; then log "$id done, skipped"; return; fi
  local map=$NOCMAP dt=0.25; [ $mode = full ] && { map=$REFMAP; dt=0.40; }
  if [ "${DRY:-0}" = 1 ]; then log "$id would run ($mode, $ep, video $vid)"; return; fi
  VIDEO=$vid RUNNER_EXTRA="" AUTOWARE_EXTRA="$TINY" bash carla_checks/t3_episode.sh $id REF_nuscenes $mode $map $dt 120 "$ep"
  powershell.exe -NoProfile -Command "Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force" >/dev/null 2>&1
  if [ $vid = 1 ] && [ -f $RAW/$id/summary.json ]; then
    local r="python3 /home/aw/carla_checks/render_episode_video.py /home/aw/baseline/results/raw/$id"
    [ $mode = full ] && r="python3 /home/aw/carla_checks/render_fusion_video.py /home/aw/baseline/results/raw/$id; $r"
    MSYS_NO_PATHCONV=1 timeout 1800 wsl.exe -e bash -lc "docker exec nodeplace bash -c '$r'" > $LOGD/render_$id.log 2>&1
  fi
  log "$id end: $(grep -o '"outcome": "[a-z_]*"' $RAW/$id/summary.json 2>/dev/null)"
}

log "$NAME start (MONITOR_SCALE $MONITOR_SCALE, LOCKSTEP $LOCKSTEP)"
EP="S1 extra_m=2.5 van=False v_kmh=30"
for k in 2 3; do
  run b1_S1E_REFreal_r$k full "$EP" 1     # recorder data (10 Hz stages) comes with the video flag
  run b1_S1E_NOCAM_r$k nocam "$EP" 1
done
if [ "${DRY:-0}" != 1 ]; then
  $PY carla_checks/baseline_summary.py baseline1 b1 > $ROOT/carla_checks/runs/baseline1/baseline1_summary.md 2>&1
  $PY carla_checks/make_video_index.py > /dev/null 2>&1
fi
log "$NAME done"
