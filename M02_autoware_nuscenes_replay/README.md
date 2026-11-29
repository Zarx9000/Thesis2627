# Playground 2: nuScenes surround cameras through Autoware perception

A small "simulator" that replays the 6 cameras of a real nuScenes drive as live ROS 2
streams, runs them through Autoware's perception, and produces the two outputs that
Autoware planning and control consume:

| Output | Topic | Type |
|---|---|---|
| Objects with predicted motion | `/perception/object_recognition/objects` | `autoware_perception_msgs/PredictedObjects` |
| Free / occupied / unknown space | `/perception/occupancy_grid_map/map` | `nav_msgs/OccupancyGrid` |

Everything is visible live in a web dashboard (`http://localhost:8080`) that also explains
every stage.

![Live dashboard](docs/dashboard.png)

What the dashboard offers:
- **Header:** scene picker, pause/resume (space bar), restart, replay speed, loop, timeline.
- **Cameras:** 6 tiles laid out as on the car, with overlays you can toggle: YOLOX 2D boxes,
  ground truth, lifted 3D boxes, tracks, semantic mask and class labels. "disable" simulates
  a failed camera; the same button (or a click on the tile) switches it back on.
- **Bird's-eye view:** occupancy grid, ground truth, detections, tracks with velocity, predicted
  paths and camera fields of view. Zoom with the -/+ buttons.
- **Live scores:** recall/precision, grid quality, end-to-end delay, GPU load.
- **Pipeline:** every stage with live rate, data age and output bandwidth. Click a stage for an
  explanation of what it does and how to inspect it.
- **Metrics:** recall and error by distance, data age per stage, bandwidth per representation. Learning material: [docs/01_concepts.md](docs/01_concepts.md) (ROS 2, Autoware,
nuScenes, frames) and [docs/02_interfaces.md](docs/02_interfaces.md) (every topic).

```
nuScenes mini ──nuscenes_to_bag──> ROS 2 bag ──ros2 bag play──> 6 x JPEG
   │                                     (the "simulator", time-faithful)
   ▼
[Autoware] JPEG decompress x6 ─> YOLOX x6 (2D boxes + semantic mask)      one GPU process
   ├─ boxes ─> [ours] 2D→3D lifter ─> [Autoware] multi-object tracker ─> [ours] predictor ─> objects ─┐
   └─ masks ─> [ours] camera occupancy grid ───────────────────────────────────────────────> grid ─────┤
                                                                                       planning & control
[ours] evaluator: scores everything against nuScenes ground truth       [ours] dashboard: shows it all
```

## Quick start

All commands run in **WSL (Ubuntu)**, with Docker Desktop running.

```bash
cd /mnt/d/Uni/Thesis/M02_autoware_nuscenes_replay
./run.sh                                    # shell inside the Autoware container
# --- inside the container ---
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch nusc_perception_sim full_pipeline.launch.py
```

Open **http://localhost:8080** in the Windows browser. Replay starts after ~20 s (the 6
TensorRT engines load first). Use the scene picker to switch between the 10 scenes.

Second terminal into the same container: `./run.sh --attach`.

### First-time setup (already done on this machine)

| Step | Command | Notes |
|---|---|---|
| Docker image | `docker compose -f docker/compose.yaml build` | Autoware `universe-devel-cuda-jazzy` (28 GB) + aiohttp |
| nuScenes mini | `curl -LO https://www.nuscenes.org/data/v1.0-mini.tgz` into `data/nuscenes/`, untar | 4 GB, 10 scenes, non-commercial licence |
| YOLOX model | `data/ml_models/tensorrt_yolox/`: `yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx`, its `.EntropyV2-calibration.table`, `label.txt`, `semseg_color_map.csv` | URLs + checksums in `~/autoware/ansible/roles/artifacts/tasks/main.yaml` |
| TensorRT engine | `ros2 launch autoware_tensorrt_yolox yolox_s_plus_opt.launch.xml build_only:=true use_decompress:=false` | once, ~7 min, cached next to the .onnx |
| Bags | `ros2 run nusc_perception_sim nuscenes_to_bag --scene all` | ~10 s and ~200 MB per scene |

Everything large lives in `data/` on **D:** (ignored by git). Do not put datasets in the
WSL home: the Ubuntu virtual disk is on C:, and filling C: makes Linux remount its disk
read-only (this happened once during setup).

## Useful variations

```bash
ros2 launch nusc_perception_sim full_pipeline.launch.py cameras:=0 rate:=0.5     # front camera only, half speed
ros2 launch nusc_perception_sim full_pipeline.launch.py gui:=false bag:=/home/aw/data/bags/scene-1077
ros2 launch nusc_perception_sim full_pipeline.launch.py rviz:=true                # also RViz (WSLg window)
ros2 run nusc_perception_sim nuscenes_to_bag --scene scene-0103 --lidar          # include LIDAR_TOP point clouds
# oracle diagnostics (docs/03_error_budget.md): perfect 2D boxes and/or LiDAR range in the lifter
ros2 launch nusc_perception_sim full_pipeline.launch.py input_mode:=gt_2d_oracle range_source:=lidar_oracle     bag:=/home/aw/data/bags/scene-0103_lidar
```

Inspect any stage while it runs:

```bash
ros2 topic list | grep perception
ros2 topic hz /perception/object_recognition/objects
ros2 topic echo /perception/object_recognition/objects --once
ros2 run tf2_tools view_frames          # TF tree -> frames.pdf
ros2 component list                     # the 12 Autoware nodes inside the perception container
```

## Measured on this laptop (RTX 3060 6 GB, scene-0061, 6 cameras, 1.0x)

| | |
|---|---|
| Throughput | every stage at the full camera rate (~11.5 Hz per camera, 69 images/s) |
| Latency from capture | YOLOX 27 ms, lifted 34 ms, tracked 43 ms, **predicted objects 54 ms**, grid 49 ms |
| GPU | ~55% utilisation, 1.3 GB memory for 6 INT8 YOLOX engines |
| Bandwidth | raw RGB 294 MB/s, JPEG 10.4 MB/s, masks (RLE) 2.9 MB/s, 3D objects ~0.2 MB/s, grid 0.4 MB/s |
| Accuracy (within 50 m) | lifted recall 24% / precision 42%; recall 41% at 0-10 m, 13% at 30-50 m |
| Grid | 50% of cells under real objects marked occupied, 16% wrongly marked free |

The accuracy is low, and that is expected: a flat-ground lift of 2D boxes is the simplest
possible camera-only 3D method. The dashboard shows *why* (range error grows
with distance squared; objects on raised sidewalks are lifted metres too far), which is
the starting point for better methods and for the thesis comparison of node outputs.
[docs/03_error_budget.md](docs/03_error_budget.md) measures where the error comes from with
oracle runs: LiDAR range instead of flat ground raises recall from 23% to 43% (scene-0061),
perfect 2D boxes only to 34%.

## Lessons from building it (worth knowing before extending it)

1. **Processes vs components.** Six YOLOX nodes as separate processes needed 1.8 GB RAM
   each and copied 4.3 MB images through DDS: the laptop swapped and dropped frames. As
   composable nodes in one container they share one CUDA context and pass images
   intra-process: memory 10 GB -> 4 GB, CPU load from saturated to 30%.
2. **Never block on sim time inside a callback.** `lookup_transform(..., timeout=...)`
   with `use_sim_time` waits on a clock that only advances when the blocked node
   processes `/clock`: deadlock. We retry later instead (`common.TfRetryQueue`).
3. **Time jumps.** Restarting a bag makes time go backwards; TF buffers and trackers keep
   stale state. Our nodes reset on a clock-jump callback; Autoware's tracker is restarted.
4. **Python is the slowest link.** The dashboard reads message timestamps from the raw
   CDR bytes and decodes messages only when it needs them.
5. **Autoware's YOLOX mask is run-length encoded** even though the message says `mono8`
   (see `decode_mask` in `camera_occupancy_grid.py`).
6. **DDS buffers.** The Docker Desktop VM caps socket buffers at 8 MB; asking CycloneDDS for
   more makes every node fail to start (`docker/cyclonedds.xml`).

## Files

```
run.sh                         start / attach to the container
docker/                        Dockerfile, compose.yaml, cyclonedds.xml
docs/                          concepts, interface reference, error budget
tools/                         oracle runs and their tables (docs/03_error_budget.md)
ros2_ws/src/nusc_perception_sim/
  nusc_perception_sim/
    nuscenes_to_bag.py         nuScenes scene -> ROS 2 bag (cameras, TF, ground truth, optional LiDAR)
    camera_object_lifter.py    2D boxes -> 3D objects (flat-ground ray casting, motion compensation)
    simple_predictor.py        tracks -> constant-velocity predicted paths
    camera_occupancy_grid.py   semantic masks -> IPM -> Bayesian log-odds grid
    evaluator.py               recall / precision / error vs ground truth, CSV + JSON
    dashboard_node.py          web dashboard backend, owns bag player and tracker
    geometry.py, labels.py, common.py
  launch/full_pipeline.launch.py      everything
  launch/camera_perception.launch.py  decompress + YOLOX for N cameras, one container
  launch/tracker.launch.py            Autoware multi_object_tracker
  config/cameras.yaml                 camera naming, dashboard layout, size priors
  config/tracker_input_channels.yaml  how much the tracker trusts our detections
  dashboard/static/                   index.html, app.js, style.css
data/                          (git-ignored) nuscenes/, bags/, ml_models/, results/
```

## Next steps this is built for

- **Smart sensor node stand-in:** replace one camera's YOLOX output with what a GAP9 node
  would send (obstacle list, 64x64 depth) and compare accuracy and bytes in the same
  evaluator and bandwidth table.
- **LiDAR:** convert with `--lidar`, add Autoware CenterPoint as a second tracker channel and
  `probabilistic_occupancy_grid_map` next to the camera grid.
- **Camera-only 3D detectors already in the image:** `autoware_camera_streampetr`,
  `autoware_tensorrt_bevdet`, `autoware_tensorrt_bevformer` (need their models).
- **Planning:** feed the outputs to Autoware planning in a scenario with a Lanelet2 map (the
  planning simulator you already ran).
