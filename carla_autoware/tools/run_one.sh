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
python3 - "$B/scenarios/routes.json" "$RUN/scenario.json" "$ROUTE" "$NV" "$NW" "$SEED" "$WEATHER" <<'PY'
import json, sys
routes, out, route, nv, nw, seed, weather = sys.argv[1:]
r = json.load(open(routes))[route]
json.dump(dict(route=route, vehicles=int(nv), walkers=int(nw), seed=int(seed), weather=weather,
               ego_spawn_carla=r["ego_spawn_carla"]), open(out, "w"), indent=1)
PY
echo "{\"id\":\"$ID\",\"route\":\"$ROUTE\",\"mode\":\"$MODE\",\"sensor_mapping\":\"$MAPPING\",\"max_real_delta_s\":$DT,\"vehicles\":$NV,\"walkers\":$NW,\"seed\":$SEED,\"weather\":\"$WEATHER\",\"lockstep\":$LOCK,\"max_velocity\":$VMAX}" > "$RUN/config.json"
$B/tools/stack.sh "$RUN" "$MODE" "$MAPPING" "$DT" "$RUN/scenario.json" "$LOCK" > "$RUN/stack.log" 2>&1 &
source /opt/autoware/setup.bash
python3 $B/tools/run_scenario.py --route "$ROUTE" --mode "$MODE" --run-dir "$RUN" --max-velocity "$VMAX" $RUNNER_EXTRA > "$RUN/runner.log" 2>&1
bash $B/tools/stop_stack.sh >> "$RUN/stack.log" 2>&1
cat "$RUN/summary.json"
