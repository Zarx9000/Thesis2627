#!/usr/bin/env bash
# baseline_night.sh -- REF baseline night (plan 2026-11-22, step 4; started by the user, which is the go).
# REF-real (6 x 1600 x 900 cameras + YOLOX, 128-ch LiDAR, CenterPoint tiny, stock camera-LiDAR fusion with the A14/A15
# simulation fixes, lockstep) against NOCAM (LiDAR + radar only) on the Tier 3 test cells, plus the REF probe repeat,
# the camera VRU detector probe and the demo drive. Priority order (most important first); about 10 h (ESTIMATE).
# Resumable: finished runs (summary.json) are skipped. Single instance (lock runs/queue.lock). Fresh CARLA per run.
# Start (PowerShell):
#   powershell -ExecutionPolicy Bypass -File D:\Uni\Node_Placement_Study\carla_checks\queue_start.ps1 `
#       -Queue /d/Uni/Node_Placement_Study/carla_checks/baseline_night.sh -Name baseline1
# Dry run (Git Bash): DRY=1 bash carla_checks/baseline_night.sh
set -u
ROOT=/d/Uni/Node_Placement_Study
cd $ROOT
NAME=${NAME:-baseline1}
P=${PREFIX:-b1}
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

# run <id> <mode full|nocam> <episode> <video 0|1> <observe_s|-> [extra autoware args]
run() {
  local id=$1 mode=$2 ep=$3 vid=$4 obs=$5 extra=${6:-}
  if [ -f $RAW/$id/summary.json ]; then log "$id done, skipped"; return; fi
  local map=$NOCMAP dt=0.25; [ $mode = full ] && { map=$REFMAP; dt=0.40; }
  if [ "${DRY:-0}" = 1 ]; then log "$id would run ($mode, $ep, video $vid, $extra)"; return; fi
  local rx=""; [ "$obs" != "-" ] && rx="--observe-s $obs"
  if [ $mode = full ]; then        # stage audit during REF runs (rates, labels per stage)
    (sleep 480; MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "docker exec nodeplace bash -c 'source /opt/autoware/setup.bash; python3 /home/aw/carla_checks/stage_rates.py --seconds 60 --out $OUT/stages_$id.json'" > $LOGD/stages_$id.log 2>&1) &
  fi
  VIDEO=$vid RUNNER_EXTRA="$rx" AUTOWARE_EXTRA="$TINY $extra" bash carla_checks/t3_episode.sh $id REF_nuscenes $mode $map $dt 120 "$ep"
  wait
  powershell.exe -NoProfile -Command "Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force" >/dev/null 2>&1
  if [ $vid = 1 ] && [ -f $RAW/$id/summary.json ]; then
    local r="python3 /home/aw/carla_checks/render_episode_video.py /home/aw/baseline/results/raw/$id"
    [ $mode = full ] && r="python3 /home/aw/carla_checks/render_fusion_video.py /home/aw/baseline/results/raw/$id; $r"
    MSYS_NO_PATHCONV=1 timeout 1800 wsl.exe -e bash -lc "docker exec nodeplace bash -c '$r'" > $LOGD/render_$id.log 2>&1
  fi
  log "$id end: $(grep -o '"outcome": "[a-z_]*"' $RAW/$id/summary.json 2>/dev/null)"
}

mkdir -p $ROOT/carla_checks/runs/$NAME
log "$NAME start (MONITOR_SCALE $MONITOR_SCALE, LOCKSTEP $LOCKSTEP)"
# test cells, REF then NOCAM per cell
for cell in "S1E|S1 extra_m=2.5 van=False v_kmh=30" "SFP|SFP v_kmh=30" "S2|S2 v_kmh=30" "S1c|S1 child=True v_kmh=30" "S10|S10 v_kmh=30"; do
  IFS='|' read tag ep <<< "$cell"
  run ${P}_${tag}_REFreal full "$ep" 1 -
  run ${P}_${tag}_NOCAM nocam "$ep" 1 -
done
# probes: camera VRU detector, REF repeat (repeatability against rf4_tiny_REF1600)
run ${P}_probe_REF1600_VRU full SPROBE 0 90 "use_camera_vru_detector:=true camera_vru_detector_rois_ids:=[0,1,2,3,4,5]"
run ${P}_probe_REF1600_rep full SPROBE 0 90
# fusion survey start: roi_detected_object_fusion (ROI validator of the LiDAR detections) is only launched with the
# detection-level merger, not with the default multi-channel tracker merger (tier4_perception_launch, 0.52)
run ${P}_probe_REF1600_roidet full SPROBE 0 90 "use_multi_channel_tracker_merger:=false use_roi_detected_object_validator:=true"
# demo drive with a real crossing
run ${P}_demo_REF1600 full "SDEMO" 1 -
# diagnostic: the junction route on which Autoware's behaviour planning crashed twice (full camera stack, lockstep);
# it did not crash with GT or LiDAR-only perception (jc1, jc2, 2026-11-22). Not a test cell.
run ${P}_diag_junction_REF1600 full "SDEMO runup_m=120" 0 -
# summary
if [ "${DRY:-0}" != 1 ]; then
  $PY carla_checks/probe_report.py $RAW/${P}_probe_* $RAW/rf4_tiny_REF1600 > $ROOT/carla_checks/runs/$NAME/${NAME}_probe.md 2>&1
  $PY carla_checks/baseline_summary.py $NAME $P > $ROOT/carla_checks/runs/$NAME/${NAME}_summary.md 2>&1
  $PY carla_checks/make_video_index.py > /dev/null 2>&1
fi
log "$NAME done"
