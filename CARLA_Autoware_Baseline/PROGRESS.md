# Progress

Plan: phases 0 to 6 (feasibility, CARLA, stock Autoware with GT, slow-motion tuning,
nuScenes sensor kit, full perception fit, scenario harness, results).

## 2026-11-17

### Phase 0: feasibility (done)
- Image `universe-devel-cuda-jazzy` (Autoware 0.52.0, Python 3.12.3) already contains
  `autoware_carla_interface`, `carla_sensor_kit_description/launch` (MEASURED: `ros2 pkg prefix`).
- The 0.52 bridge has no radar, no ground-truth objects, no traffic-light publishing.
  Its tick loop sleeps to `max_real_delta_seconds` per 0.05 s step, so slow motion =
  raising that value. It does not wait for Autoware.
- Upstream `carla_sensor_kit` stores CARLA (y right) coordinates in the file that also
  feeds the URDF, so its TF is mirrored left/right. Our kit stores ROS coordinates and
  the bridge extension converts.
- CARLA 0.9.16 ships a cp312 wheel (MEASURED: pip download), matching the Jazzy image.

### Phase 1: CARLA (done)
- CARLA 0.9.16 Windows zip 7,812,252,810 B, unpacked 18.1 GB at `D:\Sim\CARLA_0.9.16` (MEASURED).
- Container -> Windows server via `host.docker.internal:2000` works.
- Sync mode exact: 200 ticks at 0.05 s = 10.000 s sim (MEASURED).
- VRAM (MEASURED, nvidia-smi, whole GPU): idle Town10HD Low quality 5.86 GB;
  Town01 2.43 GB.
- Empty Town01: 6.9 ms/tick, max real-time factor 7.3 (MEASURED).
- nuScenes suite on Town01 (6 cams + 32-beam LiDAR 20 Hz + 5 radars 13 Hz, autopilot ego,
  no traffic), all rates correct in sim time (MEASURED, `tools/sensor_load_test.py`):
  - cameras 1600x900: 530 ms/tick, max RTF 0.09
  - cameras 800x450: 151 ms/tick, max RTF 0.33
- One CARLA crash: assertion `session == _session.load()` in LibCarla
  `streaming/detail/MultiStreamState.h` after a client disconnect; did not reproduce on
  restart. Restart with `tools/start_carla.ps1 -Restart`.

### nuScenes extrinsics (done)
- `tools/nuscenes_extrinsics.py` -> `nuscenes_sensor_kit_description/config/sensor_kit_calibration.yaml`
  from scene-0061 (n015, singapore-onenorth). Camera hFOV from intrinsics: 64.3 to 65.0 deg,
  CAM_BACK 89.3 deg (SOURCED [nuScenes]).

### Phase 2: bridge, sensor kit, map, first drive (in progress)
- `ros2_ws/src/nusc_carla_bridge`: imports the upstream bridge and patches it at import
  time (upstream untouched). Adds ROS-convention calibration, generic blueprint attributes
  (sensor_tick), radar (ego-motion compensated, clustered -> DetectedObjects on
  /sensing/radar/detected_objects), GT objects (PredictedObjects, constant-velocity paths),
  GT traffic lights, seeded traffic and walkers, collision / lane-invasion / red-light
  events, tick stats, optional lockstep, fresh world load per run. Its own launch file
  drops upstream's 7 image compression nodes and the camera combiner.
- `nuscenes_sensor_kit_description` (22 URDF frames) and `nuscenes_sensor_kit_launch`
  (includes carla_sensor_kit_launch for LiDAR/IMU preprocessing).
- Camera topics are named /sensing/camera/camera0..5 (Autoware perception input names).
- Town01 Lanelet2 map: `tools/add_traffic_lights.py` added 36 traffic-light regulatory
  elements with stop lines from CARLA's own stop waypoints (all 36 matched a lanelet;
  lanelet2 parses 36 TrafficLight elements). Ids in `maps/Town01/traffic_light_id_map.json`.
- Models: CenterPoint v3.0 (HF AutowareFoundation/lidar_centerpoint), YOLOX-s+ seg16
  (Autoware artifacts), in `data/ml_models` (gitignored).
- Routes (`tools/make_routes.py` -> `scenarios/routes.json`): A = spawn 88 -> 246, 1005.5 m;
  B = spawn 32 -> 42, 995.5 m; 6 junction turns each (MEASURED, CARLA GlobalRoutePlanner).
- First closed-loop drive (GT mode, no cameras, 0.25 s pacing): localization init via AD API,
  route set, engaged, Autoware drove route A at 4.2 m/s, RTF 0.14 to 0.19 (MEASURED).
- Autoware's default `max_vel` is 4.17 m/s (SOURCED: autoware_launch common.param.yaml);
  runs use 8.33 m/s (30 km/h, Town01 limit) via /planning/scenario_planning/max_velocity_default.
- Bug fixed: lockstep/stats compared CARLA episode time with the bridge's game time (/clock).
- Runner `tools/run_scenario.py` + `tools/run_one.sh` + `tools/stop_stack.sh`.

### Visualisation request (later)
User wants to see the drive (passenger view, sensor views, Autoware controls). Plan: CARLA
recorder during runs + rosbag of control topics, render offline with replay cameras.
