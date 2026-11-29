#!/usr/bin/env bash
# One complete closed-loop run inside the container.
# Usage: tools/run_one.sh <run_id> <route A|B> <gt|full> <sensor_mapping> <max_real_delta_s>
#                         <vehicles> <walkers> <seed> <weather> [lockstep=false] [max_velocity=0 (Autoware default 4.17 m/s; topic can only lower it)]
# Result: results/raw/<run_id>/{summary.json,events.jsonl,track.csv,gpu.csv,bridge.log,autoware.log,runner.log}
ID=$1; ROUTE=$2; MODE=$3; MAPPING=$4; DT=$5; NV=$6; NW=$7; SEED=$8; WEATHER=$9; LOCK=${10:-false}; VMAX=${11:-0}
B=/home/aw/baseline; RUN=$B/results/raw/$ID
mkdir -p "$RUN"
# clean slate: an orphaned node from an earlier run (same name) makes Autoware's
# duplicated_node_checker block autonomous mode (seen 2026-11-17)
bash $B/tools/stop_stack.sh > /dev/null 2>&1
ROUTES=$B/scenarios/routes.json
# scenario episode (route EP): EPISODE="S1 v_kmh=50 child=false" -> tools/make_episode.py builds the route and the actors
if [ "$ROUTE" = EP ]; then
  python3 $B/tools/make_episode.py "$RUN" $EPISODE --seed "$SEED" > "$RUN/make_episode.log" 2>&1 || { echo "make_episode failed"; cat "$RUN/make_episode.log"; exit 1; }
  ROUTES=$RUN/episode_route.json
  RUNNER_EXTRA="$RUNNER_EXTRA --routes $ROUTES"
fi
python3 - "$ROUTES" "$RUN/scenario.json" "$ROUTE" "$NV" "$NW" "$SEED" "$WEATHER" "$RUN" <<'PY'
import json, os, sys
routes, out, route, nv, nw, seed, weather, run = sys.argv[1:]
r = json.load(open(routes))[route]
d = dict(route=route, vehicles=int(nv), walkers=int(nw), seed=int(seed), weather=weather, ego_spawn_carla=r["ego_spawn_carla"])
if route == "EP":
    d["episode_file"] = os.path.join(run, "episode.json")
# CARLA recorder log, written by the Windows CARLA server: the run folder as a Windows path
# (HOST_STACK_WIN is set by carla_checks/wsl/tier3_run.sh; without it the log path stays a container path)
host = os.environ.get("HOST_STACK_WIN", "/home/aw/baseline")
d["carla_log"] = run.replace("/home/aw/baseline", host) + "/carla.log"
json.dump(d, open(out, "w"), indent=1)
PY
LAYOUT_NAME=$(basename "${NODE_LAYOUT:-REF_nuscenes.yaml}" .yaml)
echo "{\"id\":\"$ID\",\"layout\":\"$LAYOUT_NAME\",\"oracle\":\"${NODE_ORACLE:-}\",\"episode\":\"$EPISODE\",\"route\":\"$ROUTE\",\"mode\":\"$MODE\",\"sensor_mapping\":\"$MAPPING\",\"max_real_delta_s\":$DT,\"vehicles\":$NV,\"walkers\":$NW,\"seed\":$SEED,\"weather\":\"$WEATHER\",\"lockstep\":$LOCK,\"max_velocity\":$VMAX}" > "$RUN/config.json"
# VIDEO=1: passenger + chase cameras in the bridge (10 Hz, 960x540) and the pipeline recorder, rendered after the run
if [ "${VIDEO:-0}" = 1 ]; then export BRIDGE_EXTRA="$BRIDGE_EXTRA demo_dir:=$RUN/frames"; mkdir -p "$RUN/frames" "$RUN/rec"; fi
$B/tools/stack.sh "$RUN" "$MODE" "$MAPPING" "$DT" "$RUN/scenario.json" "$LOCK" > "$RUN/stack.log" 2>&1 &
source /opt/autoware/setup.bash
source $B/ros2_ws/install/setup.bash
REC=
if [ "${VIDEO:-0}" = 1 ]; then
  for i in $(seq 1 360); do grep -q "bridge up" "$RUN/stack.log" && break; sleep 1; done
  python3 $B/tools/demo_recorder.py "$RUN/rec" > "$RUN/recorder.log" 2>&1 &
  REC=$!
fi
python3 $B/tools/run_scenario.py --route "$ROUTE" --mode "$MODE" --run-dir "$RUN" --max-velocity "$VMAX" $RUNNER_EXTRA > "$RUN/runner.log" 2>&1
[ -n "$REC" ] && { kill -INT $REC; sleep 3; }
bash $B/tools/stop_stack.sh >> "$RUN/stack.log" 2>&1
cat "$RUN/summary.json"
