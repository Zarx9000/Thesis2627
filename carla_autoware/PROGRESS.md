# Progress

Lab notebook of this sub-project, newest decisions first, then a dated log. File paths in
older entries may predate the 2026-11-17 reorganisation (one-time tools moved to
`tools/offline/`, Windows scripts to `scripts/`, `run.sh` replaced by `scripts/container.sh`).

Plan: phases 0 to 6 (feasibility, CARLA, stock Autoware with GT, slow-motion tuning,
nuScenes sensor kit, full perception fit, scenario harness, results).

## Handoff status (2026-11-17)

**Works:** setup from scratch (docs/SETUP.md), bridge with nuScenes sensor kit, Town01 with
traffic lights, gt and full perception modes, scenario runner with Leaderboard-style metrics,
demo recording and video, Windows matrix driver with CARLA restart per run, unit tests (8).

**Fixed but not yet verified in a complete run** (the first run after the fixes should check):
- radar velocity sign -1 (expect few radar objects from static scenery while driving);
- runner sends the reference route as waypoints (route completion should rise smoothly to 1.0);
- runner waits for confirmed AUTONOMOUS mode; container cleaned before each run;
- `km_driven` is now an odometer value.

**Open decisions (agree before the baseline matrix):**
1. Speed cap: stock Autoware `max_vel` 4.17 m/s (15 km/h), or overlay the config to ~8.33 m/s?
2. Departure: keep `enable_keep_stopped_until_steer_convergence` (35 s sim wait after engaging,
   only at the start), or disable it?
3. Pacing for full mode (0.40 s/tick used in the demo, RTF 0.124) and whether to use lockstep.
4. Matrix size: 2 routes x 3 traffic levels x 5 seeds x 2 modes = 60 runs, about 37 h of
   compute (ASSUMED: ~60 min per full run as measured in the demo, ~15 min per gt run).

**Rule:** the baseline matrix is only started on an explicit go from the project owner.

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

### Harness fixes (2026-11-17)
- CARLA crash #2: EXCEPTION_ACCESS_VIOLATION when the bridge reloaded the world in a running
  server that still had sensors of a killed client. Now CARLA is restarted before every
  run (`tools/run_matrix.ps1`, `tools/start_carla.ps1 -Restart`); bridge only waits for it.
- Orphaned node from an earlier run (same name) -> Autoware duplicated_node_checker ->
  autonomous mode never available. `run_one.sh` / `demo.sh` now clean the container first.
- Runner read the stale latched mode right after engaging; now waits for AUTONOMOUS.
- Radar velocity sign: CARLA radar velocity is towards the sensor; with +1 static clutter
  became ~29 'moving' objects per scan while driving (MEASURED) -> sign -1.

### Full perception mode, first start (demo, not a baseline run)
- Autoware 0.52 does not launch YOLOX (enable_2d_detection=false); our
  `camera_detector.launch.py` runs 6 YOLOX in one container -> rois0..5.
- YOLOX INT8 engine build (once, single node): 8 min 10 s (MEASURED).
- Full stack (windowed CARLA 1280x720, 6 cams 800x450, 20 vehicles + 10 walkers, CenterPoint,
  6x YOLOX, radar, fusion, planning, control): VRAM 4.40 GB of 6 GB, WSL RAM 10.2 GB of
  12 GB, swap 0.2 GB (MEASURED, nvidia-smi / free). Pacing target 0.40 s/tick (RTF 0.125);
  tick_stats samples are single ticks and noisy (one read 335 ms), run average from summary.
  Perception objects ~8 Hz sim.
- After engaging, the PID controller held the ego STOPPED for 35.0 s sim (27.2 -> 62.2) while
  the trajectory asked 0.25 m/s: `enable_keep_stopped_until_steer_convergence` and the
  standstill steering command jitters at median 0.051 rad/s vs `mpc_converged_threshold_rps`
  0.01 (MEASURED from control.jsonl). Not seen after later stops (red light wait 27 s).
  Decision for the user: keep stock or disable for the sim.
- Autoware stock speed cap: `max_vel` 4.17 m/s (15 km/h); the velocity-limit topic can only
  lower it. Runs now keep the stock cap (decision for the user).

### Demo 1 (full perception, route A, 20 vehicles + 10 walkers, seed 0) -- 2026-11-17
- Outcome ARRIVED. Collisions 0, red-light crossings 0, lane invasions 0 (MEASURED).
- 7 MRM emergency-stop events, each < 1 s, all after localization scan_matching_status WARN
  (NDT on the 32-beam LiDAR), e.g. during a junction turn.
- Sim 443.8 s, wall 3591 s, RTF 0.124; VRAM peak 4.48 GB, mean 4.45 GB (MEASURED).
- Driven 1022 m (odometer from poses) vs reference route 1006 m: Autoware chose a different
  path to the goal, so route completion against the reference stalled at 0.37. Fixed: the
  runner now sends the reference route as waypoints every 40 m; km_driven is now an odometer.
- Video: results/demo/demo1_full_A.mp4 (tools/render_demo.py). Pipeline explainer page:
  docs/pipeline.html (published as a private artifact).

### Visualisation request (later)
User wants to see the drive (passenger view, sensor views, Autoware controls). Plan: CARLA
recorder during runs + rosbag of control topics, render offline with replay cameras.
