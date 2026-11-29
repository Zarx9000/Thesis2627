#!/usr/bin/env bash
# baseline_night_c.sh -- third baseline queue (2026-11-23), after the baseline1 review (FUSION_FIX.md problem 12).
#   1. S1E with the fixed scenario (pedestrian crosses to the far kerb; bridge stops walkers on the distance actually
#      covered), 3 runs per arm. The recorder now also writes the tracker's confirmed and tentative tracks
#      (publish_tentative_objects overlay, debug output only) and the irregular-object channel, to trace why REF
#      confirms the crossing pedestrian 0.15-0.95 s later than NOCAM.
#   2. The junction diagnostic again, with core dumps of Autoware's processes (CORES=1): the kernel core_pattern
#      (WSL-wide) points to /tmp/cores inside the container for this run only (cores cannot be written to the D:
#      mount, tested 2026-11-23) and is restored afterwards; cores are copied into the run folder for gdb.
# Same settings as baseline_night.sh (MONITOR_SCALE 30, lockstep, CenterPoint tiny, REF map at dt 0.40).
# Start (repo root): powershell -ExecutionPolicy Bypass -File M05_carla_node_layouts\carla_checks\queue_start.ps1 `
#                        -Queue baseline_night_c.sh -Name baseline1c
# Resumable (finished runs are skipped). ESTIMATE about 4 h.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"   # ROOT, ROOT_WIN, ROOT_WSL, PY
cd $ROOT
NAME=${NAME:-baseline1c}
RAW=$ROOT/carla_autoware/results/raw
LOGD=$ROOT/carla_checks/runs/$NAME/logs
mkdir -p $LOGD
log() { echo "[$(date '+%H:%M:%S')] $*"; }
LOCK=$ROOT/carla_checks/runs/queue.lock
CORE_DEFAULT='|/wsl-capture-crash %t %E %p %s'     # WSL default, MEASURED 2026-11-23
restore_cores() { MSYS_NO_PATHCONV=1 wsl.exe -u root -e sh -c "echo '$CORE_DEFAULT' > /proc/sys/kernel/core_pattern" >/dev/null 2>&1; }
if [ "${DRY:-0}" != 1 ]; then
  while [ -d "$LOCK" ]; do sleep 10; done
  mkdir "$LOCK" || exit 1
  trap 'restore_cores; rmdir "$LOCK" 2>/dev/null' EXIT
fi
REFMAP=nuscenes_1600x900_lidar128
NOCMAP=nuscenes_no_cameras_lidar128
TINY="lidar_detection_model:=centerpoint/centerpoint_tiny"
export MONITOR_SCALE=30 LOCKSTEP=true

# run <id> <mode full|nocam> <episode> <video 0|1>   (as in baseline_night_b.sh)
run() {
  local id=$1 mode=$2 ep=$3 vid=$4
  if [ -f $RAW/$id/summary.json ]; then log "$id done, skipped"; return; fi
  local map=$NOCMAP dt=0.25; [ $mode = full ] && { map=$REFMAP; dt=0.40; }
  if [ "${DRY:-0}" = 1 ]; then log "$id would run ($mode, $ep, video $vid, cores ${CORES:-0})"; return; fi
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
# 1. S1E, fixed scenario, 3 runs per arm (recorder data comes with the video flag)
EP="S1 extra_m=2.5 van=False v_kmh=30"
for k in 1 2 3; do
  run b2_S1E_REFreal_r$k full "$EP" 1
  run b2_S1E_NOCAM_r$k nocam "$EP" 1
done
# 2. junction diagnostic with core dumps
ID=b2_diag_junction_REF1600
if [ "${DRY:-0}" = 1 ]; then
  export CORES=1; run $ID full "SDEMO runup_m=120" 1; export CORES=0
elif [ ! -f $RAW/$ID/summary.json ]; then
  MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "docker exec -u root nodeplace sh -c 'mkdir -p /tmp/cores && chmod 777 /tmp/cores && rm -f /tmp/cores/core.*'"
  MSYS_NO_PATHCONV=1 wsl.exe -u root -e sh -c "echo '/tmp/cores/core.%e.%p' > /proc/sys/kernel/core_pattern"
  log "core_pattern: $(MSYS_NO_PATHCONV=1 wsl.exe -e cat /proc/sys/kernel/core_pattern | tr -d '\r')"
  export CORES=1; run $ID full "SDEMO runup_m=120" 1; export CORES=0
  restore_cores
  log "core_pattern restored: $(MSYS_NO_PATHCONV=1 wsl.exe -e cat /proc/sys/kernel/core_pattern | tr -d '\r')"
  mkdir -p $RAW/$ID/cores
  MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "docker exec -u root nodeplace sh -c 'ls -la /tmp/cores; cp /tmp/cores/core.* /home/aw/baseline/results/raw/$ID/cores/ 2>/dev/null; chmod a+r /home/aw/baseline/results/raw/$ID/cores/* 2>/dev/null; true'" >> $LOGD/cores_$ID.log 2>&1
  log "$ID cores: $(ls $RAW/$ID/cores 2>/dev/null | tr '\n' ' ')"
fi
if [ "${DRY:-0}" != 1 ]; then
  $PY carla_checks/baseline_summary.py $NAME b2 > $ROOT/carla_checks/runs/$NAME/${NAME}_summary.md 2>&1
  $PY carla_checks/make_video_index.py > /dev/null 2>&1
fi
log "$NAME done"
