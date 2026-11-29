#!/usr/bin/env bash
# Start bridge + Autoware inside the container, logs into <run_dir>.
# Usage: tools/stack.sh <run_dir> <gt|full|emu|nocam> <sensor_mapping> <max_real_delta_s> <scenario_json> [lockstep true|false]
#   emu with NODE_ORACLE=1: ORACLE-CAM (perfect detection, WP0)
#   emu (node-placement copy): camera ROIs from tools/node_roi_emulator.py for the layout in $NODE_LAYOUT
#        (/home/aw/placement/layouts/<name>.yaml) with the model $NODE_MODEL; use sensor_mapping nuscenes_no_cameras
#   sensor_mapping: nuscenes_800x450 | nuscenes_1600x900 | nuscenes_no_cameras
# Stops everything on SIGTERM/SIGINT.
# Optional env: BRIDGE_EXTRA (extra bridge launch args), AUTOWARE_EXTRA (extra e2e args, e.g. rviz:=true)
set +u
RUN=$1; MODE=$2; MAPPING=$3; DT=$4; SCEN=$5; LOCK=${6:-false}
MAP=/home/aw/autoware_data/maps/Town01
mkdir -p "$RUN"
source /opt/autoware/setup.bash
source /home/aw/baseline/ros2_ws/install/setup.bash
pids=()
cleanup() { for p in "${pids[@]}"; do kill -INT "$p" 2>/dev/null; done; sleep 8; for p in "${pids[@]}"; do kill -KILL "$p" 2>/dev/null; done; pkill -f ros2 2>/dev/null; exit 0; }
trap cleanup INT TERM

GT=false; PERC=camera_lidar_radar_fusion; EMPTY=false
if [ "$MODE" = gt ]; then GT=true; PERC=lidar; EMPTY=true; fi
# nocam (WP0): stock Autoware without any camera input (perception_mode lidar_radar_fusion); use sensor_mapping nuscenes_no_cameras
if [ "$MODE" = nocam ]; then PERC=lidar_radar_fusion; fi
if [ "$MODE" = emu ]; then
  NODE_MODEL=${NODE_MODEL:-/home/aw/carla_checks/perception_model.json}
  NPODS=$(python3 -c "import yaml,sys; print(len(yaml.safe_load(open(sys.argv[1]))['pods']))" "$NODE_LAYOUT")
  AUTOWARE_EXTRA="$AUTOWARE_EXTRA image_number:=$NPODS"
  echo "emu: layout $NODE_LAYOUT, $NPODS pods, model $NODE_MODEL"
fi

# fusion lists sized to this run's ROI inputs (stock for 6 real cameras); bind-mounted overlay, see docker/compose.yaml
FC=/opt/autoware/autoware_launch/share/autoware_launch/config/perception/object_recognition/detection/image_projection_based_fusion/fusion_common.param.yaml
# A14: simulation fusion timing for every arm (offsets 0, noise windows 0.01 s): cameras / ROIs share the LiDAR tick stamp
NROI=6; [ "$MODE" = emu ] && NROI=$NPODS
python3 /home/aw/baseline/tools/make_fusion_params.py /home/aw/baseline/docker/overlay/fusion_common.param.yaml.stock $FC sim $NROI
grep -m1 "rois_timestamp_offsets" $FC
cp $FC "$RUN/fusion_common.param.yaml"
# A15: topic-state monitors scaled to the simulation's slowdown (MONITOR_SCALE, default 1 = stock; 30 with lockstep)
TM=/opt/autoware/autoware_launch/share/autoware_launch/config/system/component_state_monitor/topics.yaml
python3 /home/aw/baseline/tools/make_monitor_params.py /home/aw/baseline/docker/overlay/component_state_monitor_topics.yaml.stock $TM ${MONITOR_SCALE:-1}
head -1 $TM; cp $TM "$RUN/component_state_monitor_topics.yaml"

ros2 launch nusc_carla_bridge nusc_carla_bridge.launch.xml map_path:=$MAP sensor_mapping:=$MAPPING \
  max_real_delta_seconds:=$DT scenario_file:=$SCEN publish_gt_objects:=$GT lockstep:=$LOCK $BRIDGE_EXTRA \
  > "$RUN/bridge.log" 2>&1 &
pids+=($!)
for i in $(seq 1 360); do grep -q "scenario ready" "$RUN/bridge.log" && break; sleep 1; done
grep -q "scenario ready" "$RUN/bridge.log" || { echo "bridge did not start"; tail -20 "$RUN/bridge.log"; cleanup; }
echo "bridge up"

# CORES=1: allow core dumps of Autoware's processes (junction crash backtrace, FUSION_FIX problem 12); where they go
# is set per run by the queue through the kernel core_pattern (WSL-wide), so the default 0 changes nothing
[ "${CORES:-0}" = 1 ] && { ulimit -c unlimited; echo "core dumps enabled: $(cat /proc/sys/kernel/core_pattern)"; }
ros2 launch autoware_launch e2e_simulator.launch.xml map_path:=$MAP vehicle_model:=sample_vehicle \
  sensor_model:=nuscenes_sensor_kit simulator_type:=carla launch_simulator_interface:=false \
  use_sim_time:=true rviz:=false perception_mode:=$PERC use_traffic_light_recognition:=false \
  use_empty_dynamic_object_publisher:=$EMPTY data_path:=/home/aw/autoware_data/ml_models $AUTOWARE_EXTRA \
  > "$RUN/autoware.log" 2>&1 &
pids+=($!)
echo "autoware launching"
# object-level perception record next to CARLA ground truth (WP0 camera-value analysis), every mode
python3 /home/aw/baseline/tools/perception_eval_recorder.py "$RUN" --ros-args -p use_sim_time:=true > "$RUN/perception_eval_recorder.log" 2>&1 &
pids+=($!)
if [ "$MODE" = full ]; then
  # Autoware 0.52 does not start YOLOX itself (enable_2d_detection=false); 6 YOLOX in one container
  ros2 launch nusc_carla_bridge camera_detector.launch.py > "$RUN/camera_detector.log" 2>&1 &
  pids+=($!)
  echo "camera detector launching"
fi
if [ "$MODE" = emu ]; then
  python3 /home/aw/baseline/tools/node_roi_emulator.py --layout "$NODE_LAYOUT" --model "$NODE_MODEL" --seed "${NODE_SEED:-0}" ${NODE_ORACLE:+--oracle}     --ros-args -p use_sim_time:=true > "$RUN/node_roi_emulator.log" 2>&1 &
  pids+=($!)
  echo "node ROI emulator launching"
fi
if [ "$MODE" = gt ]; then
  # our bridge publishes ground-truth objects on the same topic; remove the empty publisher
  for i in $(seq 1 180); do pkill -f "lib/autoware_dummy_perception_publisher/empty_objects_publisher" && { echo "empty_objects_publisher stopped"; break; }; sleep 1; done
fi
wait
