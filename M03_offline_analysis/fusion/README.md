# Fusion testbench: what should smart sensor nodes send?

This folder answers two questions from the promotors with real nuScenes data:

1. **How does perception change between fusion levels?** At one end the nodes send only object lists
   and the central unit merges them (late fusion). At the other is the conventional Autoware approach:
   raw data goes to the central unit, which fuses camera ROIs with LiDAR data. Everything in between
   counts too, for camera, LiDAR and radar. Written up in `../report.md` Section 9.
2. **Which edge preprocessing still feeds Autoware planning, and what does it do to central compute?**
   Each candidate design must deliver every perception input planning uses: objects with velocity,
   obstacle information, free space and traffic lights. Written up in `../report.md` Section 11 and as
   an interactive web report: https://claude.ai/artifact/UUfXW5i9FJfQyq4bH1fs93 (private until shared;
   source `../figures/fusion_report.html`).

Everything runs offline in Python on nuScenes v1.0-mini (10 scenes, 404 labelled keyframes, 2,342
camera frames at 12 Hz). Autoware itself is not run: its fusion nodes are reimplemented in simplified
form after the Autoware documentation [13]. **Results are relative comparisons between designs on the
same data and detectors**, not the performance of a production vehicle (see "Limitations").

## Key findings

All numbers are MEASURED by the scripts named, unless labelled otherwise. 95 % intervals come from a
bootstrap over the 10 scenes.

| # | Finding | Evidence |
|---|---|---|
| 1 | Object lists find as many objects as mid-level fusion but place them worse. Class-aware recall is not significantly different (+0.03, interval [-0.05, +0.08]), but recall within 1 m is 0.06 to 0.10 lower and mAP is a third to a half. | `run_fusion.py`, report 9.2 |
| 2 | The cheapest route that keeps quality: camera nodes send 2D ROIs and the LiDAR sends obstacle points (bundle B1). It keeps 72 % of the conventional tracked mAP, cuts the camera links from 103 to 0.7 Mbit/s, and removes the central camera DNN. | `bundles.py`, report 11 |
| 3 | Node masks painted onto LiDAR points give the best single-frame mAP (0.201), but cost 3,049 GFLOPs/s on 72 nodes, three times the central 1280 px detector. | `run_fusion.py`, `edge_seg.py` |
| 4 | Pure object-list designs keep 29 % of the conventional tracked mAP. Their extra obstacle coverage comes with 293 reports per frame at precision 0.07. | `bundles.py` |
| 5 | Free space from camera nodes is less safe: 15 to 23 % of object footprints are wrongly declared free, against 5.6 % for LiDAR ray-casting. | `freespace.py`, `bundles.py` |
| 6 | Small nodes cannot read traffic lights; a dedicated narrow node or the central camera can (analytic, sizes ASSUMED). | `traffic_lights.py` |
| 7 | Mid-level fusion is fragile. A 1 deg camera yaw error costs it 0.04 mAP, and painting keeps nothing when the LiDAR fails. Late fusion barely notices either. | `sensitivity.py`, report 9.3 |
| 8 | With node preprocessing the central DNN load no longer scales with camera pixels. For 14 cameras of 8 Mpx (ASSUMED) raw images need 66 % of a Jetson AGX Orin (SOURCED [18], 30 % utilisation ASSUMED). The DNN work moves to the nodes: 1,709 nodes of 256 x 256 px for the same pixels on target. | `scaling.py` |

## Concepts

**Interface levels**: what crosses a sensor's link.

| Level | Camera | LiDAR | Radar |
|---|---|---|---|
| L0 raw | JPEG to a central detector | full sweep | (raw radar data is not in nuScenes) |
| L1 preprocessed | | obstacle points (ground removed) | radar point cloud |
| L2 features | 2D ROIs, a 3-class mask, free-space columns | clusters as point sets | |
| L3 objects | 3D objects lifted on the node (+ unknown obstacles) | fitted boxes (+ polar free space) | clustered objects |

Camera sources: `full1280` (YOLO11n float32 at 1280 px, central), `n1` (one 256 px int8 node per
camera, 4.0 px/deg), `t116` (twelve 11.6 deg int8 nodes per camera, 24.8 px/deg).

**Central operators** in `central.py`, with the Autoware node they stand in for:

| Operator | Autoware node | Needs |
|---|---|---|
| `late_merge` | object_association_merger | object lists |
| `roi_cluster` | roi_cluster_fusion | camera ROIs + LiDAR clusters |
| `roi_object` | roi_detected_object_fusion | camera ROIs + LiDAR boxes |
| `roi_depth` | roi_pointcloud_fusion | camera ROIs + LiDAR obstacle points |
| `paint` | pointpainting_fusion (with clustering, not CenterPoint) | node masks + LiDAR obstacle points |
| `radar_attach` | radar_fusion_to_detected_object | objects + radar points |
| `radar_roi` | camera-radar frustum association (after CenterFusion) | camera ROIs + radar points |

**Architectures** (38, `run_fusion.pipelines()` and `central.pipelines()`) are named
`<sensors>_<operator>[<camera source>]`, for example `CL_roidepth[t116]`.

**Bundles** (`bundles.py`) are complete designs that feed every Autoware planning input:
- **B0 conventional:** raw everything.
- **B1:** node ROIs, LiDAR obstacle points, radar points.
- **B2:** object lists everywhere.
- **B3:** camera nodes and radar, no LiDAR.

**Metrics** (`evaluate.py`):
- **Class-agnostic recall:** a detection of any class within 2 m + 5 % of range counts (Hungarian matching, the gate of the earlier Autoware-playground evaluator).
- **Class-aware recall and precision:** vehicles and pedestrians must match their own class.
- **Recall within 1 m:** a localisation measure.
- **nuScenes-style mAP:** centre distance over vehicle and pedestrian, 0 to 50 m.
- **ATE and AVE:** mean translation and velocity error.
- **Free space** (`freespace.py`): the share of object footprints wrongly declared free, and coverage of LiDAR-visible free space.

## Code map

```mermaid
flowchart LR
  D[data.py<br>keyframes + 12 Hz steps] --> EC[edge_camera.py<br>ROIs, flat-ground lift]
  D --> EL[edge_lidar.py<br>ground, clusters, boxes]
  D --> ER[edge_radar.py<br>points, objects]
  SD[sweep_detections.py<br>12 Hz YOLO] --> EC
  ES[edge_seg.py<br>SegFormer masks] --> C
  ES --> FS[freespace.py]
  EC --> C[central.py<br>fusion operators]
  EL --> C
  ER --> C
  C --> RF[run_fusion.py<br>38 architectures]
  C --> B[bundles.py<br>Autoware-complete designs]
  FS --> B
  T[tracker.py] --> B
  RF --> EV[evaluate.py]
  B --> EV
  RF --> IF[interfaces.py<br>bandwidth, compute]
  IF --> B
  RF --> S[sensitivity.py]
  IF --> SC[scaling.py]
  B --> R[build_report.py<br>web report]
```

| File | Role |
|---|---|
| `data.py` | nuScenes loader: keyframe index (`frames()`), 12 Hz tracker steps (`steps()`), its own LiDAR and radar readers, GT with velocity, motion compensation into one reference frame per step. |
| `edge_camera.py` | Camera ROIs from the detection caches, cross-node NMS, flat-ground lift (reimplemented from the Autoware-playground lifter), duplicate merge. |
| `edge_lidar.py` | Ground removal, Euclidean clustering (Autoware voxel parameters), L-shape box fit, size-based class, size correction. |
| `edge_radar.py` | Radar objects from velocity-consistent clusters. |
| `edge_seg.py` | SegFormer-B0 masks on the node inputs (GPU), cached as 19-class maps; `load()` gives the 3-class mask, `load_raw()` the full map. |
| `sweep_detections.py` | YOLO detections on all 14,008 camera images for tracking (GPU + CPU). |
| `central.py` | Fusion operators and the architecture registry. |
| `tracker.py` | Constant-velocity Kalman tracker (simplified multi_object_tracker) with radar radial velocity. |
| `freespace.py` | Free space from node mask columns, LiDAR polar free space, the LiDAR ray-cast reference, unknown obstacles from masks, scoring. |
| `evaluate.py` | All detection metrics and the scene bootstrap. |
| `run_fusion.py` | Runs the 38 architectures, self-test, perturbation options. |
| `interfaces.py` | Required interface level per architecture, bytes, link rates and compute. |
| `sensitivity.py` | Calibration error, fewer LiDAR beams, extra radar sweeps, sensor failures. |
| `other_obstacles.py` | Detection of obstacles outside the trained classes. |
| `bundles.py` | Autoware-complete designs B0 to B3: every planning input scored, tracking at 12 Hz, costs. |
| `traffic_lights.py` | Analytic traffic-light visibility per camera option. |
| `scaling.py` | Central compute, memory traffic, links and node count against the sensor set. |
| `gating_check.py` | Check A: stage-1 gate (YOLO11n int8 ROIs) plus full-resolution crops with YOLO11n at 256 px; measures coverage, recall and central cost against the 1280 px reference. |
| `visualize_scenarios.py` | One nuScenes keyframe through every setup: scenario input, node outputs and central BEV pictures. |
| `export_model.py` | Per-architecture detection and error tables for the Monte Carlo simulator (`../sim/`). |
| `figures.py`, `build_report.py`, `report_template.html` | Static figures and the web report (all numbers read from the result files). |

Earlier code is imported by path, never copied: `geometry.py` and `labels.py` from the Autoware
playground; `load_tables`, `tile_rects`, `build_int8` and `nms` from `../emulation/`; `Segmenter`
from the smart_sensor_thesis package.

## Reproduce

Run from `M03_offline_analysis/` with `PY=.venv/Scripts/python.exe`. Data: nuScenes v1.0-mini in
`../M02_autoware_nuscenes_replay/data/nuscenes/` and the keyframe detection cache of
`../emulation/nuscenes_detectors.py` in `data/emulation_cache/`. GPU jobs must not run alongside
other GPU jobs (study rule).

| Step | Command | Time (laptop, MEASURED) | Writes |
|---|---|---|---|
| 1 | `$PY fusion/data.py` | seconds | `data/fusion_cache/frames.pkl` |
| 2 | `$PY fusion/edge_seg.py` | 9.2 min GPU, 60 MiB | `data/fusion_cache/seg/`, `mask_bytes.csv`, `seg_gflops.json` |
| 3 | `$PY fusion/run_fusion.py --selftest` then `$PY fusion/run_fusion.py` | about 4 min CPU | `summary.csv`, `gt_records.csv.gz`, `counts.csv`, `timing.csv` |
| 4 | `$PY fusion/interfaces.py` | seconds | `costs.csv` |
| 5 | `$PY fusion/sensitivity.py` | about 40 min CPU | `summary_<condition>.csv`, `sensitivity.csv` |
| 6 | `$PY fusion/other_obstacles.py`, `$PY fusion/export_model.py` | 3 min, seconds | `other_obstacles.csv`, `fusion_model.json` |
| 7 | `$PY fusion/sweep_detections.py` | 39 min (CPU int8 + GPU 1280 px, 96 MiB) | `data/fusion_cache/sweep_preds.npy`, `sweep_images.csv` |
| 8 | `$PY -c "import sys; sys.path.insert(0,'fusion'); import data; data.steps(rebuild=True)"` | seconds | `data/fusion_cache/steps.pkl` |
| 9 | `$PY fusion/tracker.py --selftest`, `$PY fusion/freespace.py --selftest` | seconds | (checks only) |
| 10 | `$PY fusion/bundles.py` | about 30 min CPU | `bundles.csv` |
| 11 | `$PY fusion/traffic_lights.py`, `$PY fusion/scaling.py` | seconds | `traffic_lights.csv`, `scaling.csv`, `scaling_model.json` |
| 12 | `$PY fusion/figures.py`, `$PY fusion/build_report.py` | seconds | `figures/fusion_*.png`, `figures/fusion_report.html` |

All outputs go to `results/fusion/` unless another path is shown. Scripts with options print them
with `--help`. The long-running ones have smoke-run options: `run_fusion.py` and `edge_seg.py` take
`--max-samples`, `bundles.py` takes `--max-keyframes` and `--max-steps`, and `sweep_detections.py`
takes `--max-images`. `run_fusion.py --only REGEX` prints a subset
without overwriting `summary.csv`; add `--tag NAME` to write separate files.

Python packages beyond `../requirements.txt`: `transformers` (SegFormer). Development checks:
`pyflakes` (static check, clean) and `esprima` (parse check of the web report script).

## Conventions

- **Frames.** Every object is in the reference ego frame of its keyframe or step: x forward, y left,
  z up, origin under the rear axle on the ground. Sensors are motion-compensated into it through the
  global frame with the ego pose at their own timestamp.
- **Object record.** Every detector, operator and tracker returns a plain dict with:
  - pose and size: `x, y, z, l, w, h, yaw`
  - class and confidence: `group` (`vehicle`, `pedestrian` or `unknown`) and `score`
  - velocity: `vx, vy` (NaN when unknown)
  - uncertainty: `sigma_r, sigma_t` (radial and tangential, in metres)
  - origin: `src`

  Optional keys: `box`, `cam`, `n_points`, `rcs`, `track_id`.
- **Ground truth.** nuScenes boxes with at least one LiDAR or radar point, within 50 m. Targets are
  vehicles (car, truck, bus, trailer, construction) and pedestrians. Bicycles, motorcycles, barriers,
  cones and other objects are ignore regions in the main metrics, and the targets of
  `other_obstacles.py`.
- **Labels.** Every number is MEASURED (produced here), SOURCED [n] (reference n in
  `../configs/constants.yaml`) or ASSUMED (a placeholder with a range in that file).

## Extending

- **New architecture:** add a lambda to `central.pipelines()` that maps the edge outputs (see
  `run_fusion.edge_outputs()` for the keys), and add its interface levels to
  `interfaces.required_levels()`.
- **New operator:** a pure function on edge outputs or object lists in `central.py`. Use
  `late_merge` and `cov` for association, and keep the object record keys above.
- **New bundle:** add an entry to `bundles.BUNDLES`, `objects_fn`, `free_space` and `costs`.
- **New perturbation:** add an option to `run_fusion.py` (see `PERTURB`) and a condition to
  `sensitivity.CONDITIONS`.

## Limitations

- **Dated sensors.** One 32-beam LiDAR and an ARS408 radar. LiDAR and radar rows are
  underestimated, and raw radar cannot be tested.
- **Not real Autoware.** The operators are simplifications, and LiDAR detection is classical
  clustering, not CenterPoint. This favours camera-heavy routes and penalises `roi_cluster` most.
- **Node positions.** Nodes are crops of the roof cameras, not separate sensors in the body.
- **Small, urban sample.** 10 scenes. Two parameters were chosen on a quarter of the evaluation
  frames: the LiDAR ground margin and the ROI association threshold, documented where they are set.
- **Not measured.** Localization (ground-truth pose is used), traffic-light recognition (geometry
  only), closed-loop driving (planned in CARLA), and tracker ID switches.
- **Masks and the camera "unknown obstacle" blobs** come from a Cityscapes-trained SegFormer at
  256 px. Their many false reports are part of the result, not tuned away.
