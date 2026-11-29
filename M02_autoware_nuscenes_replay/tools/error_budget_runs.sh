#!/usr/bin/env bash
# Run the pipeline headless once per oracle mode and keep each evaluator summary.
# Usage (inside the container): bash tools/error_budget_runs.sh <bag> <tag> [mode ...]
# mode = input_mode:range_source, e.g. yolox:flat_ground gt_2d_oracle:lidar_oracle
set -u
bag=$1; tag=$2; shift 2
modes=${*:-yolox:flat_ground yolox:lidar_oracle gt_2d_oracle:flat_ground gt_2d_oracle:lidar_oracle}
out=~/data/results/error_budget; mkdir -p "$out"
for m in $modes; do
  im=${m%%:*}; rs=${m##*:}
  echo "=== $tag $im $rs ==="
  before=$(ls ~/data/results/eval_*.json 2>/dev/null | tail -1)
  timeout -s INT 85 ros2 launch nusc_perception_sim full_pipeline.launch.py gui:=false rate:=0.5 \
      bag:="$bag" input_mode:="$im" range_source:="$rs" > "$out/${tag}_${im}_${rs}.log" 2>&1
  sleep 5
  latest=$(ls ~/data/results/eval_*.json | tail -1)
  [ "$latest" != "$before" ] && cp "$latest" "$out/${tag}_${im}_${rs}.json"
  grep -A40 "=== evaluation" "$out/${tag}_${im}_${rs}.log" | sed 's/^\[evaluator-[0-9]*\] //' | head -40
done
