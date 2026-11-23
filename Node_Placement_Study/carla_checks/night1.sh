#!/usr/bin/env bash
# night1.sh -- night 1 (plan 2026-11-19 evening, amendment A13; started by the user, which is the go).
# Resumable: finished steps are skipped on a restart. Single instance (lock runs/queue.lock). Fresh CARLA per step.
#   Block P  detection-range probes with the 128-channel LiDAR (SPROBE, observe only): CenterPoint tiny / full x
#            NOCAM / REF-real / ORACLE-CAM, plus the camera VRU detector on (REF-real, ORACLE-CAM)
#   Block 1  Tier 1 open loop: 7 cells x 4 arms x 2 seeds, then GPU detection (CARLA stopped), metrics, redundancy
#            rescoring (best camera / best pod removed)
#   Block 2  Tier 2 AEB (A8): the same cells x 4 arms x 2 seeds, plus the L3 replication (CPNC-like S1 child at
#            20 / 40 / 60 km/h, 7.72 m/s^2, seed 0)
#   Block 3  compute scaling (GPU benchmark, CARLA stopped), probe report, videos, summary
# Start (PowerShell):  powershell -ExecutionPolicy Bypass -File D:\Uni\Node_Placement_Study\carla_checks\night1_start.ps1
# Dry run (Git Bash):  DRY=1 bash carla_checks/night1.sh
set -u
ROOT=/d/Uni/Node_Placement_Study
PY=/d/Uni/Thesis/many_nodes_study/.venv/Scripts/python.exe
RUN=night1
cd $ROOT
DRY=${DRY:-0}
MINI=${MINI:-0}            # MINI=1: one step of every kind (end-to-end rehearsal), outputs night1mini / n1m*
P=n1p
[ "$MINI" = 1 ] && { RUN=night1mini; P=n1m; }
LOCK=$ROOT/carla_checks/runs/queue.lock
if [ "$DRY" != 1 ]; then
  if ! mkdir "$LOCK" 2>/dev/null; then echo "another queue holds $LOCK; remove it if no queue is running"; exit 1; fi
  trap 'rmdir "$LOCK"' EXIT
fi
log() { echo "[$(date '+%H:%M:%S')] $*"; }
carla_stop() {
  powershell.exe -NoProfile -Command "Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force" >/dev/null 2>&1
}
RAW=$ROOT/carla_autoware/results/raw
LIDAR_NOCAM=${LIDAR_NOCAM:-nuscenes_no_cameras_lidar128}
LIDAR_CAMS=${LIDAR_CAMS:-nuscenes_800x450_lidar128}

# probe <id> <mode> <mapping> <pacing> <oracle 0|1> <autoware extra args>
probe() {
  local id=$1 mode=$2 map=$3 dt=$4 orc=$5 aw=$6
  if [ -f $RAW/$id/summary.json ] && grep -q '"observed"' $RAW/$id/summary.json; then log "probe $id done, skipped"; return; fi
  if [ "$DRY" = 1 ]; then log "probe $id would run ($mode, $map, $aw)"; return; fi
  local o=""; [ "$orc" = 1 ] && o=1
  VIDEO=0 RUNNER_EXTRA="--observe-s 40" AUTOWARE_EXTRA="$aw" bash $ROOT/carla_checks/t3_episode.sh $id REF_nuscenes $mode $map $dt 60 "SPROBE" $o
}
# guarded <timeout_s> <cmd...>: run a CARLA client step with the frozen/dead-CARLA watchdog (two failed checks 30 s
# apart after a 90 s grace, so the step's own CARLA restart is not mistaken for a crash); the step is ended and the
# queue continues; a later restart of the queue re-runs it (--skip-done skips only finished steps)
guarded() {
  local tmo=$1; shift
  timeout $tmo "$@" &
  local pid=$! bad=0 waited=0
  while kill -0 $pid 2>/dev/null; do
    sleep 2; waited=$((waited + 2))
    [ $waited -lt 90 ] && continue
    [ $((waited % 30)) -ne 0 ] && continue
    if ! powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:/Uni/Node_Placement_Study/carla_autoware/scripts/carla_health.ps1 >/dev/null 2>&1; then
      bad=$((bad + 1))
      if [ $bad -ge 2 ] && kill -0 $pid 2>/dev/null; then
        log "watchdog: CARLA dead or frozen, ending this step"
        kill $pid 2>/dev/null; sleep 2; pkill -P $pid 2>/dev/null
        carla_stop
        break
      fi
    else
      bad=0
    fi
  done
  wait $pid 2>/dev/null
}
# t2 <scenario> <arm> <seed> <extra args...>
t2() {
  local sc=$1 arm=$2 seed=$3; shift 3
  log "T2 $sc $arm seed $seed $*"
  [ "$DRY" = 1 ] && return
  guarded 1800 $PY carla_checks/run_aeb.py --scenario $sc --arm $arm --seed $seed "$@" --run $RUN --quality Low --skip-done > $ROOT/carla_checks/runs/night1/logs/night1_step.log 2>&1
  grep -v "^INFO" $ROOT/carla_checks/runs/night1/logs/night1_step.log | tail -1
}
# t1 <scenario> <arm> <seed> <extra args...>
t1() {
  local sc=$1 arm=$2 seed=$3; shift 3
  log "T1 $sc $arm seed $seed $*"
  [ "$DRY" = 1 ] && return
  guarded 2400 $PY carla_checks/run_open_loop.py --scenario $sc --arm $arm --seed $seed "$@" --run $RUN --quality Low --skip-done > $ROOT/carla_checks/runs/night1/logs/night1_step.log 2>&1
  grep -v "^INFO" $ROOT/carla_checks/runs/night1/logs/night1_step.log | tail -1
}
ARMS="REF_nuscenes C90_mixed_native_sides C_mixed Cb_mixed_multicrop"
SEEDS="0 1"; MODELS="tiny full"; L3V="20 40 60"
[ "$MINI" = 1 ] && { ARMS="REF_nuscenes C90_mixed_native_sides"; SEEDS="0"; MODELS="tiny"; L3V="40"; }
# cells: scenario | params (pre-registered seeds 0 and 1)
CELLS=("S1|--param v_kmh=50" "S1|--param v_kmh=50 --param child=True" "S1|--param v_kmh=30 --param extra_m=2.5 --param van=False"
       "S2|--param v_kmh=50" "S2|--param v_kmh=50 --param farside=True" "SFP|--param v_kmh=50" "S10|--param v_kmh=50")
[ "$MINI" = 1 ] && CELLS=("S1|--param v_kmh=30 --param extra_m=2.5 --param van=False")

log "night1 start (DRY=$DRY)"
# ------------------------------------------------------------------ Block P: detection-range probes (128-channel LiDAR)
for m in $MODELS; do
  mdl="lidar_detection_model:=centerpoint/centerpoint"; [ $m = tiny ] && mdl="lidar_detection_model:=centerpoint/centerpoint_tiny"
  probe ${P}_L128_${m}_NOCAM   nocam $LIDAR_NOCAM 0.25 0 "$mdl"
  [ "$MINI" = 1 ] && continue
  probe ${P}_L128_${m}_ORACLE  emu   $LIDAR_NOCAM 0.25 1 "$mdl"
  probe ${P}_L128_${m}_REFreal full  $LIDAR_CAMS  0.40 0 "$mdl"
done
# first node-vs-REF look through stock fusion: C90 emulated ROIs (7 pods) on the same probe scene
probe_c90() {
  local id=$1 aw=$2
  if [ -f $RAW/$id/summary.json ] && grep -q '"observed"' $RAW/$id/summary.json; then log "probe $id done, skipped"; return; fi
  if [ "$DRY" = 1 ]; then log "probe $id would run (emu C90, $aw)"; return; fi
  VIDEO=0 RUNNER_EXTRA="--observe-s 40" AUTOWARE_EXTRA="$aw" bash $ROOT/carla_checks/t3_episode.sh $id C90_mixed_native_sides emu $LIDAR_NOCAM 0.25 60 "SPROBE"
}
if [ "$MINI" != 1 ]; then
probe_c90 n1p_L128_tiny_C90emu "lidar_detection_model:=centerpoint/centerpoint_tiny"
probe_c90 n1p_L128_full_C90emu "lidar_detection_model:=centerpoint/centerpoint"
VRU="use_camera_vru_detector:=true camera_vru_detector_rois_ids:=[0,1,2,3,4,5]"
probe n1p_L128_tiny_VRU_ORACLE  emu  $LIDAR_NOCAM 0.25 1 "lidar_detection_model:=centerpoint/centerpoint_tiny $VRU"
probe n1p_L128_tiny_VRU_REFreal full $LIDAR_CAMS  0.40 0 "lidar_detection_model:=centerpoint/centerpoint_tiny $VRU"
fi
carla_stop
# ------------------------------------------------------------------ Block 1: Tier 1
for seed in $SEEDS; do
  for cell in "${CELLS[@]}"; do
    sc=${cell%%|*}; args=${cell#*|}
    for arm in $ARMS; do t1 $sc $arm $seed $args; done
  done
done
carla_stop
if [ "$DRY" != 1 ]; then
  log "T1 detection (GPU, CARLA stopped)"
  timeout 10800 $PY carla_checks/detect_offline.py carla_checks/runs/$RUN/S*/* --device 0 2>&1 | tail -3
  for ep in carla_checks/runs/$RUN/S*_s[01]; do
    timeout 900 $PY carla_checks/metrics.py $ep 2>&1 | tail -2
    timeout 900 $PY carla_checks/metrics.py $ep --drop-best camera 2>&1 | tail -1
    timeout 900 $PY carla_checks/metrics.py $ep --drop-best pod 2>&1 | tail -1
  done
fi
# ------------------------------------------------------------------ Block 2: Tier 2
for seed in $SEEDS; do
  for cell in "${CELLS[@]}"; do
    sc=${cell%%|*}; args=${cell#*|}
    for arm in $ARMS; do t2 $sc $arm $seed $args; done
  done
done
for v in $L3V; do                                   # L3 replication (CarlaNCAP CPNC-50-like, 7.72 m/s^2)
  for arm in $ARMS; do t2 S1 $arm 0 --param v_kmh=$v --param child=True --decel 7.72; done
done
carla_stop
# ------------------------------------------------------------------ Block 3: offline
if [ "$DRY" != 1 ]; then
  log "compute scaling (GPU benchmark)"; timeout 1800 $PY carla_checks/compute_scaling.py carla_checks/runs/$RUN --bench 2>&1 | tail -12
  log "probe report"; $PY carla_checks/probe_report.py $RAW/${P}_* > carla_checks/runs/$RUN/${RUN}_probe.md 2>&1
  log "videos"
  for ep in carla_checks/runs/$RUN/S*_s0; do timeout 1800 $PY carla_checks/render_scenario_video.py $ep 2>&1 | tail -1; done
  for cell in carla_checks/runs/$RUN/aeb/*_s0; do timeout 900 $PY carla_checks/render_aeb_video.py $cell 2>&1 | tail -1; done
  $PY carla_checks/night1_summary.py 2>&1 | tail -3
fi
log "night1 done"
