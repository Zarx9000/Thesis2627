#!/usr/bin/env bash
# Demo drive with video (NOT a baseline run). Starts the stack with two extra recording
# cameras (passenger + chase) and the CARLA spectator following the ego, records every
# pipeline stage (tools/demo_recorder.py), drives the route via tools/run_scenario.py, stops
# the stack and renders results/demo/<name>/<name>.mp4 (H.264, plays at real-world speed).
#
# Usage (inside the container; CARLA running):
#   tools/demo.sh <name> <gt|full> [sensor_mapping=nuscenes_800x450] [max_real_delta_s=0.40]
#                 [vehicles=20] [walkers=10] [seed=0] [route=A] [rviz=false]
# Example: scripts/container.sh exec tools/demo.sh demo2 full
NAME=$1; MODE=$2; MAPPING=${3:-nuscenes_800x450}; DT=${4:-0.40}; NV=${5:-20}; NW=${6:-10}; SEED=${7:-0}
ROUTE=${8:-A}; RVIZ=${9:-false}
B=/home/aw/baseline; RUN=$B/results/demo/$NAME
mkdir -p "$RUN/frames" "$RUN/rec"
bash $B/tools/stop_stack.sh > /dev/null 2>&1
python3 - "$B/scenarios/routes.json" "$RUN/scenario.json" "$ROUTE" "$NV" "$NW" "$SEED" <<'PY'
import json, sys
routes, out, route, nv, nw, seed = sys.argv[1:]
r = json.load(open(routes))[route]
json.dump(dict(route=route, vehicles=int(nv), walkers=int(nw), seed=int(seed), weather="ClearNoon",
               ego_spawn_carla=r["ego_spawn_carla"]), open(out, "w"), indent=1)
PY
export BRIDGE_EXTRA="demo_dir:=$RUN/frames spectator:=chase"
export AUTOWARE_EXTRA="rviz:=$RVIZ"
$B/tools/stack.sh "$RUN" "$MODE" "$MAPPING" "$DT" "$RUN/scenario.json" false > "$RUN/stack.log" 2>&1 &
source /opt/autoware/setup.bash
source $B/ros2_ws/install/setup.bash
for i in $(seq 1 360); do grep -q "bridge up" "$RUN/stack.log" && break; sleep 1; done
python3 $B/tools/demo_recorder.py "$RUN/rec" > "$RUN/recorder.log" 2>&1 &
REC=$!
python3 $B/tools/run_scenario.py --route "$ROUTE" --mode "$MODE" --run-dir "$RUN" > "$RUN/runner.log" 2>&1
kill -INT $REC; sleep 3
bash $B/tools/stop_stack.sh >> "$RUN/stack.log" 2>&1
cat "$RUN/summary.json"
echo "rendering video ..."
python3 $B/tools/render_demo.py "$RUN" "$RUN/raw.mp4" && \
  ffmpeg -loglevel error -y -i "$RUN/raw.mp4" -c:v libx264 -preset veryfast -crf 26 -pix_fmt yuv420p "$RUN/$NAME.mp4" && \
  rm -f "$RUN/raw.mp4" && echo "video: results/demo/$NAME/$NAME.mp4"
