#!/usr/bin/env bash
# night1.sh -- first night of the CARLA tests (prepared 2026-11-19; started by the user, which is the go).
# Resumable: a finished step (summary.json / outcome.json / meta.json present) is skipped on a restart.
# Single instance (lock runs/queue.lock). Every CARLA step on a fresh CARLA at Low quality. Logs: runs/night1.log.
#   Block 1  WP0 camera value in Autoware: scenario episodes x arms GT, NOCAM, ORACLE-CAM, REF-real, C90-emu (+ video)
#   Block 2  Tier 2 AEB with the A8 crossing prediction: scenario cells x 4 arms
#   Block 3  Tier 1 open loop: scenario cells x 4 arms, then GPU detection and metrics (CARLA stopped)
#   Block 4  videos (Tier 3 render in the container, Tier 1 side-by-side), WP0 table, summary
# Start (PowerShell):  powershell -ExecutionPolicy Bypass -File D:\Uni\Node_Placement_Study\carla_checks\night1_start.ps1
# Dry run (Git Bash):  DRY=1 bash carla_checks/night1.sh
set -u
ROOT=/d/Uni/Node_Placement_Study
PY=/d/Uni/Thesis/many_nodes_study/.venv/Scripts/python.exe
RUN=night1
cd $ROOT
DRY=${DRY:-0}
LOCK=$ROOT/carla_checks/runs/queue.lock
if [ "$DRY" != 1 ]; then
  if ! mkdir "$LOCK" 2>/dev/null; then echo "another queue holds $LOCK; remove it if no queue is running"; exit 1; fi
  trap 'rmdir "$LOCK"' EXIT
fi
log() { echo "[$(date '+%H:%M:%S')] $*"; }
carla_fresh() {
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:/Uni/Node_Placement_Study/carla_autoware/scripts/carla_fresh.ps1 -Quality Low 2>&1 | tail -1
}
carla_stop() {
  powershell.exe -NoProfile -Command "Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force" >/dev/null 2>&1
}
RAW=$ROOT/carla_autoware/results/raw

# t3 <id> <layout> <mode> <mapping> <pacing> <timeout_min> <episode spec> [oracle]
t3() {
  local id=$1 lay=$2 mode=$3 map=$4 dt=$5 tmo=$6 ep=$7 orc=${8:-}
  if [ -f $RAW/$id/summary.json ] && ! grep -q '"setup_failed"' $RAW/$id/summary.json; then log "T3 $id done, skipped"; return; fi
  if [ "$DRY" = 1 ]; then log "T3 $id would run ($mode $lay, '$ep'${orc:+, ORACLE})"; return; fi
  # fresh CARLA, run with video, CARLA watchdog, git commit stamp (carla_checks/t3_episode.sh)
  bash $ROOT/carla_checks/t3_episode.sh $id $lay $mode $map $dt $tmo "$ep" $orc
}
# t2 <scenario> <arm> <params...>
t2() {
  local sc=$1 arm=$2; shift 2
  local pargs="" tag=""
  for p in "$@"; do pargs="$pargs --param $p"; done
  log "T2 $sc $arm $*"
  [ "$DRY" = 1 ] && return
  timeout 1800 $PY carla_checks/run_aeb.py --scenario $sc --arm $arm $pargs --run $RUN --quality Low --skip-done 2>&1 | grep -v "^INFO" | tail -1
}
# t1 <scenario> <arm> <params...>
t1() {
  local sc=$1 arm=$2; shift 2
  local pargs=""
  for p in "$@"; do pargs="$pargs --param $p"; done
  log "T1 $sc $arm $*"
  [ "$DRY" = 1 ] && return
  timeout 2400 $PY carla_checks/run_open_loop.py --scenario $sc --arm $arm $pargs --run $RUN --quality Low --skip-done 2>&1 | grep -v "^INFO" | tail -1
}

log "night1 start (DRY=$DRY)"
# ------------------------------------------------------------------ Block 1: WP0 in Autoware
# cells at 30 km/h (Town01 limit): Autoware accelerates at about 0.4 m/s^2 (MEASURED, smoke S10) and does not reach 50 km/h on Town01 run-ups
WP0_CELLS=("S1 v_kmh=30" "S1 v_kmh=30 extra_m=2.5 van=False" "S1 v_kmh=30 child=True" "S2 v_kmh=30" "SFP v_kmh=30" "S10 v_kmh=30")
for cell in "${WP0_CELLS[@]}"; do
  tag=$(echo "$cell" | tr ' =' '__' | tr -d '.')
  t3 n1_${tag}_GT       REF_nuscenes           gt    nuscenes_no_cameras 0.10 25 "$cell"
  t3 n1_${tag}_NOCAM    REF_nuscenes           nocam nuscenes_no_cameras 0.25 35 "$cell"
  t3 n1_${tag}_ORACLE   REF_nuscenes           emu   nuscenes_no_cameras 0.25 40 "$cell" 1
  t3 n1_${tag}_REFreal  REF_nuscenes           full  nuscenes_800x450    0.40 50 "$cell"
  t3 n1_${tag}_C90emu   C90_mixed_native_sides emu   nuscenes_no_cameras 0.25 40 "$cell"
done
# ------------------------------------------------------------------ Block 2: Tier 2 AEB (A8)
T2_CELLS=("S1 v_kmh=30 extra_m=2.5 van=False" "S1 v_kmh=50" "S1 v_kmh=50 child=True" "S2 v_kmh=50" "S2 v_kmh=50 farside=True" "SFP v_kmh=50")
for cell in "${T2_CELLS[@]}"; do
  for arm in REF_nuscenes C90_mixed_native_sides C_mixed Cb_mixed_multicrop; do
    t2 $(echo $cell | cut -d' ' -f1) $arm $(echo $cell | cut -s -d' ' -f2-)
  done
done
# ------------------------------------------------------------------ Block 3: Tier 1 open loop
T1_CELLS=("S1 v_kmh=50 child=True" "S1 v_kmh=30 extra_m=2.5 van=False" "S2 v_kmh=50" "SFP v_kmh=50")
for cell in "${T1_CELLS[@]}"; do
  for arm in REF_nuscenes C90_mixed_native_sides C_mixed Cb_mixed_multicrop; do
    t1 $(echo $cell | cut -d' ' -f1) $arm $(echo $cell | cut -s -d' ' -f2-)
  done
done
carla_stop
if [ "$DRY" != 1 ]; then
  log "T1 detection (GPU, CARLA stopped)"
  timeout 7200 $PY carla_checks/detect_offline.py carla_checks/runs/$RUN/S*/* --device 0 2>&1 | tail -3
  for ep in carla_checks/runs/$RUN/S*_s0; do timeout 600 $PY carla_checks/metrics.py $ep 2>&1 | tail -2; done
fi
# ------------------------------------------------------------------ Block 4: videos, WP0 table, summary
if [ "$DRY" != 1 ]; then
  log "videos"
  for d in $RAW/n1_*; do
    id=$(basename $d)
    [ -f $d/video_full.mp4 ] && continue
    MSYS_NO_PATHCONV=1 timeout 1800 wsl.exe -e bash -lc "cd /mnt/d/Uni/Node_Placement_Study/carla_autoware && scripts/container.sh exec 'python3 /home/aw/carla_checks/render_episode_video.py /home/aw/baseline/results/raw/$id'" 2>&1 | tail -2
  done
  for ep in carla_checks/runs/$RUN/S*_s0; do timeout 1800 $PY carla_checks/render_scenario_video.py $ep 2>&1 | tail -1; done
  for cell in carla_checks/runs/$RUN/aeb/*_s0; do timeout 900 $PY carla_checks/render_aeb_video.py $cell 2>&1 | tail -1; done
  # multi-view replays (CARLA recorder log): every camera of the arm's own layout, focus on the cameras that see
  # the target; C90 episodes also get the REF view and vice versa for the S1 / S2 cells (direct comparison)
  for d in $RAW/n1_*; do
    id=$(basename $d)
    [ -f $d/carla.log ] || continue
    ls $d/video_multiview_*.mp4 >/dev/null 2>&1 && continue
    timeout 1800 $PY carla_checks/replay_multiview.py carla_autoware/results/raw/$id 2>&1 | grep -v "^INFO" | tail -1
    case $id in *extra_m_25*C90emu|*extra_m_25*REFreal|*SFP*C90emu|*SFP*REFreal) other=$([ "${id%C90emu}" != "$id" ] && echo REF_nuscenes || echo C90_mixed_native_sides)
      timeout 1800 $PY carla_checks/replay_multiview.py carla_autoware/results/raw/$id --layout $other 2>&1 | grep -v "^INFO" | tail -1;; esac
  done
  carla_stop
  log "WP0 table"
  $PY carla_checks/wp0_perception_eval.py $RAW/n1_* > carla_checks/runs/night1_wp0.md 2>&1
  $PY carla_checks/night1_summary.py 2>&1 | tail -3
fi
log "night1 done"
