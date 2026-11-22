#!/usr/bin/env bash
# t3_episode.sh -- one Tier 3 Autoware episode from Git Bash: fresh CARLA (Low), the run in the container with
# video recording, a CARLA watchdog (a dead CARLA ends the run within 30 s instead of waiting for the timeout).
# Usage: bash carla_checks/t3_episode.sh <id> <layout> <mode gt|nocam|emu|full> <mapping> <pacing> <timeout_min> "<episode>" [oracle]
#   episode: "S1 v_kmh=50 child=True" (route EP) or "route:A" (a route with 20 vehicles and 10 walkers)
# Env: PROBE=1 also records tools motion probe output to carla_checks/runs/<id>.probe.log
set -u
id=$1 lay=$2 mode=$3 map=$4 dt=$5 tmo=$6 ep=$7 orc=${8:-}
ROOT=/d/Uni/Node_Placement_Study
RAW=$ROOT/carla_autoware/results/raw
log() { echo "[$(date '+%H:%M:%S')] $*"; }
if [[ "$ep" == route:* ]]; then route=${ep#route:}; ep=""; nv=20; nw=10; vmax=8.33
else route=EP; nv=0; nw=0
  v=$(echo "$ep" | sed -n 's/.*v_kmh=\([0-9.]*\).*/\1/p'); v=${v:-30}
  vmax=$(awk "BEGIN{printf \"%.2f\", $v/3.6}")
fi
log "T3 $id start ($mode $lay, ${ep:-route $route}, vmax $vmax${orc:+, ORACLE})"
PS1=D:/Uni/Node_Placement_Study/carla_autoware/scripts
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $PS1/carla_fresh.ps1 -Quality Low 2>&1 | tail -1
# episodes end 40 s after the ego stops (stopped behind the target, or after a collision); routes keep 120 s
rx="${RUNNER_EXTRA:-}"; [ "$route" = EP ] && rx="$rx --stuck-s 40 --end-after-hit-s 8"
export MONITOR_SCALE=${MONITOR_SCALE:-1} LOCKSTEP=${LOCKSTEP:-false} VIDEO=${VIDEO:-1} EPISODE="$ep" VMAX=$vmax NODE_ORACLE=$orc RUNNER_EXTRA="$rx" AUTOWARE_EXTRA="${AUTOWARE_EXTRA:-}" WSLENV=MONITOR_SCALE/u:LOCKSTEP/u:VIDEO/u:EPISODE/u:VMAX/u:NODE_ORACLE/u:RUNNER_EXTRA/u:AUTOWARE_EXTRA/u
MSYS_NO_PATHCONV=1 timeout $((tmo * 60)) wsl.exe -e bash /mnt/d/Uni/Node_Placement_Study/carla_checks/wsl/tier3_run.sh $id $lay $mode $map $dt $nv $nw 0 $route \
  > $ROOT/carla_checks/runs/$id.log 2>&1 &
RUNPID=$!
if [ "${PROBE:-0}" = 1 ]; then
  (sleep 240; MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "docker exec nodeplace bash -c 'source /opt/autoware/setup.bash; python3 /home/aw/carla_checks/tier3_motion_probe.py --seconds 900'" \
    > $ROOT/carla_checks/runs/$id.probe.log 2>&1) &
  PROBEPID=$!
fi
dead=0
while kill -0 $RUNPID 2>/dev/null; do
  sleep 30
  if ! powershell.exe -NoProfile -ExecutionPolicy Bypass -File $PS1/carla_health.ps1 >/dev/null 2>&1; then
    kill -0 $RUNPID 2>/dev/null || break
    log "T3 $id: CARLA died or froze (assertion dialog), stopping the run"
    powershell.exe -NoProfile -Command "Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force" >/dev/null 2>&1
    dead=1
    MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "cd /mnt/d/Uni/Node_Placement_Study/carla_autoware && scripts/container.sh exec 'bash tools/stop_stack.sh'" >/dev/null 2>&1
    sleep 20
    kill $RUNPID 2>/dev/null
    break
  fi
done
wait $RUNPID 2>/dev/null
rc=$?
[ "${PROBE:-0}" = 1 ] && kill $PROBEPID 2>/dev/null
[ $rc -eq 124 ] && { log "T3 $id TIMEOUT"; MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "cd /mnt/d/Uni/Node_Placement_Study/carla_autoware && scripts/container.sh exec 'bash tools/stop_stack.sh'" >/dev/null 2>&1; }
git -C $ROOT rev-parse --short HEAD > $RAW/$id/git_commit.txt 2>/dev/null
[ $dead = 1 ] && echo '{"outcome": "carla_crashed"}' > $RAW/$id/carla_crashed.json
log "T3 $id end rc=$rc carla_dead=$dead: $(tr -d '\n' < $RAW/$id/summary.json 2>/dev/null | head -c 260)"
