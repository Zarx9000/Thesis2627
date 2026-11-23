#!/usr/bin/env bash
# night_pilot.sh -- the rest of the PILOT (not the matrix) in one unattended sequence, 2026-11-19.
# Every step gets a fresh CARLA at Low quality; a failed step is logged and the next one starts.
#   A  Tier 3, route A, 20 vehicles + 10 walkers, seed 0: C90-emu, REF-emu, GT, REF-real (stock YOLOX, 800x450)
#   B  Tier 2 AEB, S1 occluded pedestrian at 50 km/h: REF (30 Hz), C90, C, Cb
#   C  Tier 1, S0 empty road at Low quality for REF and C90 (vegetation false positives vs the Epic pilot),
#      offline detection (CARLA stopped first), false-positive analysis
#   D  Tier 1 determinism: S1 REF rendered again, actor poses compared with the pilot render
#   E  summary -> carla_checks/runs/night_pilot_summary.md
# Usage (Git Bash): bash carla_checks/night_pilot.sh > carla_checks/runs/night_pilot.log 2>&1
set -u
ROOT=/d/Uni/Node_Placement_Study
PY=/d/Uni/Thesis/many_nodes_study/.venv/Scripts/python.exe
cd $ROOT
# single instance: stopping the calling shell does not stop this script, and two copies restart CARLA under each other
LOCK=$ROOT/carla_checks/runs/night_pilot.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "another night_pilot.sh holds $LOCK; remove it if no copy is running"; exit 1; fi
trap 'rmdir "$LOCK"' EXIT
log() { echo "[$(date '+%H:%M:%S')] $*"; }
carla_fresh() {
  powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep 4; & 'D:/Uni/Node_Placement_Study/carla_autoware/scripts/start_carla.ps1' -Quality Low" 2>&1 | tail -1
}
carla_stop() {
  powershell.exe -NoProfile -Command "Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force" >/dev/null 2>&1
}
t3() {   # id layout mode mapping pacing timeout_min
  local id=$1 lay=$2 mode=$3 map=$4 dt=$5 tmo=$6
  log "T3 $id start"
  carla_fresh
  # the run folder is cleared inside WSL by tier3_run.sh (a delete from Windows leaves a stale entry in the container)
  MSYS_NO_PATHCONV=1 timeout $((tmo * 60)) wsl.exe -e bash /mnt/d/Uni/Node_Placement_Study/carla_checks/wsl/tier3_run.sh $id $lay $mode $map $dt 20 10 0 A > $ROOT/carla_checks/runs/$id.log 2>&1
  local rc=$?
  [ $rc -eq 124 ] && { log "T3 $id TIMEOUT after $tmo min, stopping the stack"; MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "cd /mnt/d/Uni/Node_Placement_Study/carla_autoware && scripts/container.sh exec 'bash tools/stop_stack.sh'" >/dev/null 2>&1; }
  log "T3 $id end rc=$rc: $(tr -d '\n' < $ROOT/carla_autoware/results/raw/$id/summary.json 2>/dev/null | head -c 300)"
}

log "night pilot start"
# ---------------------------------------------------------------- A  Tier 3
t3 t3_pilot_C90emu_A_s0_n1 C90_mixed_native_sides emu nuscenes_no_cameras 0.25 70
t3 t3_pilot_REFemu_A_s0_n1 REF_nuscenes emu nuscenes_no_cameras 0.25 70
t3 t3_pilot_GT_A_s0_n1 REF_nuscenes gt nuscenes_no_cameras 0.10 60
t3 t3_pilot_REFreal_A_s0_n1 REF_nuscenes full nuscenes_800x450 0.40 120

# ---------------------------------------------------------------- B  Tier 2, S1
for arm in REF_nuscenes C90_mixed_native_sides C_mixed Cb_mixed_multicrop; do
  log "T2 S1 $arm"
  timeout 1800 $PY carla_checks/run_aeb.py --scenario S1 --arm $arm --param v_kmh=50 --run pilot --quality Low 2>&1 | grep -v "^INFO" | tail -1
done

# ---------------------------------------------------------------- C  Tier 1, S0 at Low
for arm in REF_nuscenes C90_mixed_native_sides; do
  log "T1 S0 Low $arm"
  timeout 2400 $PY carla_checks/run_open_loop.py --scenario S0 --arm $arm --run pilot_low --quality Low 2>&1 | tail -2
done
carla_stop
log "T1 detection (GPU, CARLA stopped)"
timeout 5400 $PY carla_checks/detect_offline.py carla_checks/runs/pilot_low/S0_*/REF_nuscenes carla_checks/runs/pilot_low/S0_*/C90_mixed_native_sides --device 0 2>&1 | tail -3
timeout 1200 $PY carla_checks/artifacts_fp.py carla_checks/runs/pilot_epic carla_checks/runs/pilot_low 2>&1 | tail -25

# ---------------------------------------------------------------- D  determinism
log "T1 determinism: S1 REF again"
timeout 2400 $PY carla_checks/run_open_loop.py --scenario S1 --arm REF_nuscenes --param v_kmh=50 --run pilot_det --quality Low 2>&1 | tail -1
carla_stop
$PY - <<'EOF'
import glob, json
a = sorted(glob.glob("carla_checks/runs/pilot/S1_v_kmh50_s0/REF_nuscenes*/poses.jsonl"))
b = sorted(glob.glob("carla_checks/runs/pilot_det/S1_v_kmh50_s0/REF_nuscenes*/poses.jsonl"))
if not a or not b:
    print("determinism: missing poses", a, b)
else:
    la = [json.loads(l) for l in open(a[0])]; lb = [json.loads(l) for l in open(b[0])]
    def flat(o):
        if isinstance(o, dict):
            return [v for k in sorted(o) for v in flat(o[k])]
        if isinstance(o, (list, tuple)):
            return [v for x in o for v in flat(x)]
        return [o] if isinstance(o, (int, float)) and not isinstance(o, bool) else []
    n = min(len(la), len(lb)); d = 0.0
    for x, y in zip(la[:n], lb[:n]):
        x = {k: v for k, v in x.items() if k != "frame"}; y = {k: v for k, v in y.items() if k != "frame"}   # frame and carla_id differ per CARLA start
        for o in (x, y):
            for v in o.get("actors", {}).values():
                v.pop("carla_id", None)
        fx, fy = flat(x), flat(y)
        if len(fx) == len(fy):
            d = max([d] + [abs(p - q) for p, q in zip(fx, fy)])
    print(f"determinism: {n} frames compared ({len(la)} vs {len(lb)}), max abs difference {d:.6g}")
EOF

# ---------------------------------------------------------------- E  summary
log "summary"
$PY carla_checks/night_pilot_summary.py
log "night pilot done"
