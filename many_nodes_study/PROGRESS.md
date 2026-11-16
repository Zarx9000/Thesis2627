# Many-nodes study: progress

## Current phase

Fusion-level testbench (`fusion/`, plan approved 2026-11-16): phases F1 to F4 done (data, single modality, fusion operators, interface costs, node masks + paint, sensitivity, model export, figures, `report.md` Section 9, brief section). Next: discuss with the supervisors whether nodes may send ROIs or masks; optional fidelity upgrades (real Autoware nodes, learned LiDAR detector, modern dataset).
Earlier: phases 0 to 3 and review round 1 finished (2026-11-10); `meeting_brief.md` and `report.md` written; quiz pending.

## Autoware-complete bundles and computational scaling (2026-11-16, done)

Plan approved 2026-11-16: score edge preprocessing options that still feed every Autoware planning input (objects with velocity, obstacles, free space, traffic lights), model central compute scaling, and publish a visual report.
User-approved exception to the 256 px input rule: YOLO11n at 1280 px on the GPU for the central reference on all 12 Hz camera images (CLAUDE.md not edited).

Done so far (MEASURED unless marked):
- `sweep_detections.py`: 14,008 camera images (all sweeps), n1 + t116 int8 on CPU, 1280 px on GPU; 39.3 min, peak 96 MiB; 231,937 detections. Bit-identical to the keyframe cache on the 90 keyframe images checked.
- `data.steps()`: 2,342 tracker steps at CAM_FRONT times (404 keyframes), nearest reading of every sensor, motion compensated.
- `tracker.py`: CV Kalman tracker (simplified multi_object_tracker). Self-test on interpolated GT: recall 0.973, vehicle AVE 0.122 m/s, pedestrian 0.088 m/s. Bug found on the way: `frames()` is sorted by token, not time.
- `freespace.py`: node free-space columns (19-class SegFormer masks, rerun 9 min GPU, 60 MiB), LiDAR polar free space, LiDAR polar ray-cast reference. Plain 2D ray cast rejected (57 % false-free on GT footprints: rays over car roofs). Polar reference false-free 7.4 %: 0.4 % for objects with >= 100 LiDAR points, 11 to 12 % below 20 points (LiDAR sparsity).
- `traffic_lights.py` (analytic, ASSUMED head size and height): n1 2.4 px on a signal head at 25 m (unusable); t116 sees lights only beyond 69 m (strip ends 2.6 deg above the horizon); central crop usable 10 to 37 m; a dedicated 12 deg TL node usable 17 to 36 m but only 2.4 m lateral half-width at the 23 m stopping distance.
- `bundles.py` (MEASURED): tracked mAP B0 0.212, B1[t116] 0.152, B2[t116] 0.061, B3[t116] 0.062; false-free 0.057 / 0.161 / 0.149 / 0.226; links 123.7 / 21.7 / 1.57 / 1.25 Mbit/s. Node unknown-obstacle blobs raise obstacle coverage but at 293 reports per frame, precision 0.07 (flagged in the report).
- Report: `report.md` Section 11, `meeting_brief.md` block, web page https://claude.ai/artifact/UUfXW5i9FJfQyq4bH1fs93 (private; built by `build_report.py`; script parse-checked with esprima, not viewed in a browser because the Chrome extension was not connected).
- `scaling.py`: central DNN load for 14 x 8 Mpx at 30 Hz (Hyperion 9 counts SOURCED [19], resolution ASSUMED) = 66 % of one Jetson AGX Orin at 30 % utilisation (SOURCED [18], utilisation ASSUMED); raw camera link 40 Gbit/s vs 7 Mbit/s for node ROIs; equal-pixel coverage needs 1,709 nodes of 256x256; the DNN work moves to the nodes, it does not disappear.



Question from the promotors: how does perception change between "nodes send object lists, centre fuses them" and the conventional Autoware approach (camera ROIs fused with LiDAR data), for camera, LiDAR and radar. Offline Python on nuScenes mini (404 keyframes, 10 scenes, 9,940 target boxes within 50 m); Autoware fusion nodes reimplemented in simplified form (Autoware itself is not run). Results are RELATIVE comparisons: 32-beam LiDAR, ARS408 radar, classical LiDAR clustering instead of CenterPoint, roof-mounted cameras (see the representativeness box in the plan and the report section to come).

Scripts: `data.py` (loader, motion compensation, own LiDAR/radar readers), `edge_camera.py` (cached ROIs `full1280` / `n1` / `t116`, flat-ground lift), `edge_lidar.py` (ground removal, Euclidean clusters, L-shape boxes), `edge_radar.py`, `central.py` (late_merge, roi_cluster, roi_object, roi_depth, radar_attach, radar_roi; 35 architectures), `evaluate.py`, `run_fusion.py` (3.5 min CPU), `interfaces.py` (bandwidth and compute per architecture). Self-test passes: GT-as-detection gives recall/precision/mAP 1.000; re-projected GT vs cached 2D GT median IoU 1.000; LiDAR points in GT boxes / annotated count 1.00; radar radial velocity error 0.29 m/s median.

Tuning done on evaluation frames (mildly optimistic, documented in the code): LiDAR ground neighbourhood 3x3 / margin 0.3 m (5x5 / 0.2 m merged raised sidewalks; near recall 0.40 -> 0.60); ROI association by horizontal IoU >= 0.5 (full 2D IoU: only 31 % of ROIs reach 0.3 because projected clusters lose their bottom).

First results (MEASURED, all 404 keyframes; recall class-agnostic at 2 m + 5 % of range, 95 % scene-bootstrap interval; mAP nuScenes-style over vehicle and pedestrian):
- Single sensor: camera 1280 px recall 0.31 [0.23, 0.38], mAP 0.057; 1 node/cam 0.19, 0.030; 12 nodes/cam 0.28, 0.033; LiDAR clusters 0.58 [0.56, 0.61], mAP 0.032 (class heuristic weak, class-aware recall 0.22); radar 0.52, no class.
- Late fusion (everything L3, 0.2 to 0.5 Mbit/s with node cameras): highest class-agnostic recall (CL 0.68, CLR 0.71) but class-aware precision only 0.29 to 0.36 and mAP 0.06 to 0.08.
- ROI depth (camera ROIs + LiDAR obstacle points, 20.7 Mbit/s LiDAR link): best mAP, 0.189 with the central camera, 0.148 with 12 nodes/cam, 0.076 with 1 node/cam; class-aware recall 0.44 and precision 0.59 to 0.84. Range from LiDAR is what late fusion cannot recover well (same finding as the error budget).
- roi_cluster / roi_object (Autoware-like): class-aware precision highest (0.73 to 0.84) but class-aware recall only 0.17 to 0.26 and pedestrian AP near 0: crowds merge into one cluster that no single ROI matches. Bound by classical clustering; a learned LiDAR detector would change this row most.
- Camera + radar: frustum association (CR_roi) raises mAP 0.057 -> 0.069 and gives velocity to 62 % of matched objects; radar range helps far less than LiDAR depth (ARS408 sparsity).
- Bandwidth: camera JPEG 103 Mbit/s for 6 cameras vs 0.02 (n1) to 0.18 (t116) Mbit/s for node object lists; LiDAR 20.7 Mbit/s for obstacle points, 20.2 for clusters as point sets (almost the same: nearly every obstacle point is in a cluster), 0.2 for boxes; radar 0.34 (points) or 0.14 (objects).
- Edge DNN load: 75 GFLOPs/s (1 node/cam) or 899 GFLOPs/s (12 nodes/cam) vs 1,077 GFLOPs/s centrally for 1280 px.

F3 + F4 (2026-11-16, MEASURED; these supersede the F1/F2 notes above where they overlap):
- Node masks (`edge_seg.py`, SegFormer-B0 at 256 px, 31,512 inferences, 9.2 min GPU, peak 60 MiB): 3-class mask 53 B (n1) / 65 B (t116 tile) per node message; 1.73 / 3.53 GFLOPs per inference.
- Paint with 12-node masks: best row, mAP 0.201, class-aware recall 0.50 (+0.055 over central ROI depth, scene-bootstrap [0.003, 0.101]), recall 0-10 m 0.98 (LiDAR alone 0.59). Edge load 3,049 GFLOPs/s. With 1 node/cam: mAP 0.055.
- Late vs mid: class-aware recall difference not significant (ROI depth - late +0.03 [-0.05, +0.08]); recall within 1 m significantly higher for ROI depth (+0.057 [0.042, 0.069]) and paint (+0.10 [0.06, 0.15]). Node ROIs vs central detector for ROI depth: class-aware recall equal (-0.002 [-0.031, +0.025]), mAP 0.148 vs 0.189.
- Sensitivity (`sensitivity.py`, change in mAP): camera yaw 1 deg: late -0.001, ROI depth -0.036, paint -0.042. 8 LiDAR beams: late -0.023, paint -0.143. LiDAR failure: late and ROI depth fall back to camera-only, paint and roi_cluster to nothing. Radar sweeps / failure: at most 0.002.
- Bug found and fixed during the sweep: camera failure first left the node masks in place (paint kept its full mAP); masks are now zeroed too and that condition was rerun.
- Obstacles outside the trained classes (`other_obstacles.py`, 3,139 barriers, cones, bicycles, motorcycles, debris within 50 m; any output object within the gate counts): camera-only node or central object lists see 7 to 8 %, LiDAR alone 49 %, radar 39 %, LiDAR-based fusion 49 to 56 %. Object lists from camera nodes trained on person/vehicle leave Autoware's obstacle stop without input for these.
- `export_model.py` writes per-architecture detection and error tables (5 m bins) to `results/fusion/fusion_model.json` for `sim/` (not yet used there).

## ODD speed sweep (2026-11-10)

`analytic/r2_odd_sweep.py` (derived from the MEASURED int8 recall curve; requirements ASSUMED: forward = stopping distance, sides min(stop, 20 m), rear min(stop, 15 m)). Camera nodes needed at the 50 % per-frame criterion, 1x / 2x coverage: 10 to 20 km/h 5 / 10; 30 km/h 8 / 14; 40 km/h 17 / 32; 50 km/h 18 / 34; 70 km/h 19 / 36; 90 km/h 25 / 46; 130 km/h no lens in the catalogue reaches the range. At the 90 % criterion: 30 km/h 19 / 35, 50 km/h 30 / 55, 80 km/h and above infeasible. The 6-camera rig (YOLO11n, 1280 px) meets the 50 % criterion up to 60 km/h and the 90 % one up to 40 km/h. The jump between 30 and 40 km/h is driven by the assumed side range (10.8 m is reachable with 60 deg lenses, 17 m is not). Figure `figures/r2_odd_sweep.png`.

## Review round 1 additions (2026-11-10): done

All numbers MEASURED by the named script unless marked. These supersede the older figures in "Findings so far" where they overlap (recall curves, ranges, tele node, occlusion).

1. **Node-realistic detector** (`emulation/nuscenes_detectors.py`, `nuscenes_detectors_analyse.py`; 364,085 cached detections, peak GPU 526 MiB).
   Pedestrian box height at 50 % / 90 % of the plateau, and plateau: YOLO11x (resolution upper bound) 25.3 / 46.3 px, 0.85; YOLO11n float32 35.5 / 60.9 px, 0.73; YOLO11n int8 34.8 / 59.1 px, 0.72. Vehicles: 8.5 / 18.7, 0.90; 11.4 / 24.6, 0.79; 10.7 / 21.0, 0.76. Int8 costs almost nothing here; the small model costs about 40 % more pixels than YOLO11x. Correction of the premise: the earlier nuScenes curves were already YOLO11n float32, not YOLO11x.
   The 1280 px reference (YOLO11n on the full image) needs MORE network pixels: 47.4 / 89.0 px (person), 17.2 / 30.0 px (vehicle).
2. **Relative recall** (1.00 = the 1280 px reference, IoU 0.3, int8): 11.6 deg nodes 1.03 / 1.07 / 1.29 for pedestrians at 10-20 / 20-30 / 30-40 m and 0.90 / 0.93 / 0.98 for vehicles; but 0.22 for vehicles under 10 m (objects larger than the view), 1.03 when a wide node is added. One 256 px node per camera: 0.31 and 0.02 for pedestrians at 10-20 and 20-30 m. IoU 0.5 sensitivity (10-40 m, 11.6 deg nodes): pedestrians 0.99 instead of 1.07, vehicles 0.77 instead of 0.93.
3. **Fusion penalty** (3 node FOVs per camera, int8): 22.1 % of objects are cut by a seam without overlap. Relative recall of cut objects 0.84 (0.65 for narrow ones) at 0 % overlap, 0.99 at 10 %, 1.02 at 20 %. Overlap by widening the FOV costs interior recall (0.86 -> 0.85 -> 0.83); overlap by adding nodes raises overall relative recall 0.85 -> 0.94 (4 nodes) -> 0.98 (5 nodes). Share of detected objects reported by two or more nodes: 2 %, 9 %, 18 %, 36 %, 66 %. Duplicates left after cross-node NMS: 0.13 to 0.23 per detected object.
4. **Requirement-driven layout** (`analytic/r1_requirement_layout.py`, requirements ASSUMED: forward +-30 deg to the 50 km/h stopping distance 24.4 m, front sides 20 m, rear 15 m, full body in view from 2 m). Nodes needed: 30 (1x) / 55 (2x) at the 90 % single-frame criterion, 18 / 34 at the 50 % criterion; with 5 radars and 10 m camera range on sides and rear: 23 / 42 and 11 / 20. Judged by the same rule, the 6-camera rig with YOLO11n at 1280 px meets the 50 % criterion but not the 90 % one (19.9 m forward).
   Nominal totals (prices ASSUMED): 18 nodes 1,045 USD, 31 W, 8.8 Mbit/s; 34 nodes 1,877 USD, 49 W, 16.7 Mbit/s; 20 nodes + 5 radars 1,664 USD, 66 W; 6 cameras 949 USD, 69 W, 2,488 Mbit/s; full rig 2,177 USD, 114 W. Break-even node count 15.8 vs 6 cameras (2.6 to 91.5 over the price ranges), 38.8 vs the full rig (11.7 to 165.6).
5. **Occlusion reframed** (`analytic/h6_occlusion.py`, scene ASSUMED): pedestrian emerging between parked cars on a collision course. Best viewpoint on the car vs the roof camera: +0.54 m of travel at 30 km/h (impact 13.2 -> 9.5 km/h), +0.49 m at 50 km/h (37.1 -> 36.1 km/h). System latency matters far more.
6. **11.6 deg node** is now the tele node everywhere (pedestrian range 37.3 m at 90 %, 63.4 m at 50 %).
7. Simulator rerun with separate curves for nodes and conventional cameras, including the generated layouts (`results/sim/run_*.log`).

Note: the three-detector run took 653 min wall time because the laptop slept from 22:53 to 09:18; CPU time was under 1 h.

## Done

- 2026-11-09: snapshot commit, environment check, inventory (`INVENTORY.md`), folder structure, `CLAUDE.md` rules.
- 2026-11-09: inventory verified against the files (all tables match). Three additions: earlier recall was bucketed by box height and scored against YOLO11x (pseudo-GT), not by distance against labels; `nuscenes-devkit` is not installed (own JSON reader written); C: is nearly full (venv and pip cache on D:).
- 2026-11-09: venv `many_nodes_study/.venv`, torch 2.14.1+cu126, CUDA works on the RTX 3060 (MEASURED).
- 2026-11-09: `configs/sensor_configs.yaml` (6 configurations incl. `nuscenes_rig`) and `configs/constants.yaml` (every constant labelled, 12 IEEE references).
- 2026-11-09: KITTI tracklet labels for drive 0005 downloaded (717 real 3D boxes over all 154 frames) and used as ground truth: `emulation/kitti_recall_vs_pixels.py`.
- 2026-11-09: nuScenes mini node emulation with real 3D labels: `emulation/nuscenes_node_emulation.py` (GPU, 7 min, peak 97 MiB torch memory MEASURED) and `nuscenes_analyse.py`.
- 2026-11-10: Phase 1, 11 analytic scripts in `analytic/` (h1 to h8, d1 to d3), all run.
- 2026-11-10: Phase 2, geometric Monte Carlo simulator in `sim/`, urban and highway layouts, failure injection.

Deviation from the plan order: the nuScenes emulation run (planned in Phase 3) was done before
Phase 2, because KITTI has only 9 usable pedestrian boxes and the simulator needs a pedestrian
recall curve from real labels. Its interpretation and write-up are still Phase 3.

## Findings so far

All numbers MEASURED by the named script unless marked.

**Detection model (the input to everything else)**
- Recall depends on pixels on target, about the same whatever the tiling: 50 % of the plateau at a box height of 35.5 network px for pedestrians and 11.7 px for vehicles (nuScenes, pooled over 4 node tilings; per tiling 27 to 47 px and 10 to 19 px). KITTI real labels give 15.0 px for vehicles (313 boxes). `results/calibration/`.
- Recall plateaus at 0.73 (person) and 0.78 (vehicle) even with ample pixels, for the 1280 px reference too. Pixels are not the only limit.
- Flag, contradiction with the earlier sweep: the earlier "large object recall 0.249 at 256 px" understated what a 256 px network sees. With real labels, vehicle recall at imgsz 256 on the same KITTI drive is 1.00 / 0.84 / 0.58 at 0-10 / 10-20 / 20-30 m. Cause: the earlier score required the exact YOLO11x class (van as car vs truck) and counted every YOLO11x box, including objects that are not labelled traffic participants. The earlier S/M/L numbers are reproduced by the new script (largest difference 0.039, not explained further: CPU vs GPU and ultralytics 8.4.175 vs 8.4.208).
- IoU 0.3 is used for nuScenes because projected 3D cuboids are loose boxes; the h50 values barely change with IoU 0.5 (35.3 vs 35.5 px), only the plateau does (0.51 vs 0.73 for persons).

**H1 tiling: holds, at a price**
- nuScenes, same labels: 6 node FOVs of 256x256 across one camera image (23.8 px/deg) match or beat YOLO11n on the full image at 1280 px: pedestrian recall 0.54 vs 0.50 at 20-30 m, 0.34 vs 0.29 at 30-40 m; vehicle 0.74 vs 0.69 at 30-40 m. One 256 px node per camera (4.0 px/deg) drops to 0.00 for pedestrians beyond 20 m.
- Narrow nodes miss near objects (vehicle recall 0.29 at 0-10 m for the 6-FOV tiling), a wide node recovers them (0.97 for wide + narrow).
- Price: matching the conventional 24.8 px/deg over 360 deg takes 32 nodes for one ring, 63 with 2x overlap (h1). Each sees only an 11.6 deg tall strip.

**D1 range vs speed: the main loss**
- Pedestrian range at 90 % of the plateau: 6 m (60 deg node), 14 m (30 deg), 21 m (20 deg), 41 m (10.3 deg), 29 m (conventional at 1280 px). Supported speed with ASSUMED latency 0.5 s and 6 m/s^2: 21, 35, 46, 68 and 53 km/h.
- Simulator, forward range with P >= 0.9 per frame: nodes_12 6 m, nodes_24 13 m, nodes_48 58 m, hybrid 49 m, 6 cameras 27 m, full rig 67 m (LiDAR, ASSUMED P = 0.9).
- No camera option here reaches the 130 m needed at 130 km/h. Radar (250 m SOURCED [1]) does.

**H3 bandwidth: holds strongly; compute is moved, not removed**
- 491 kbit/s per node (2,000 B ASSUMED budget at 30 Hz) vs 415 Mbit/s per raw camera: 845x. 24 nodes: 11.8 Mbit/s vs 2,576 Mbit/s for the rig.
- 8 nodes on one 10BASE-T1S segment use 39 % of 10 Mbit/s; payload limit 5,162 B per frame, so objects + occupancy grid (6,483 B) does not fit 8 nodes at 30 Hz.
- DNN work: 749 GFLOPs/s spread over 24 nodes vs 1,077 GFLOPs/s centrally for 6 cameras at 1280 px (scaled from MEASURED GFLOPs).

**H4 degradation: holds for random failures, fails for common causes**
- 6 cameras: any single failure opens a blind sector of 52 deg on average. Rings with 2x overlap: no blind sector after 1 failure; P(blind sector) after 2 failures 0.17 (12 nodes), 0.08 (24), 0.03 (48).
- One bus segment lost with contiguous wiring: 104 deg blind sector. Interleaved wiring: 0 deg.
- Dirt on all sensors below 1 m (ASSUMED 70 % loss): near-field coverage of the node rings collapses (nodes_24: 0.23 to 0.00) while the roof-mounted rig barely changes (0.79 to 0.78).

**H2 triangulation: holds only with tight calibration**
- Baseline 1.74 m vs 0.12 m: 14.5x better depth. A relative yaw error of 0.2 deg (ASSUMED) costs 3.5x, net 4.2x. Yaw must be known to 0.06 deg to keep the full gain.
- Monocular flat-ground ranging is 2.5x worse from 0.6 m bumper height than from 1.5 m.

**H5 wiring: partially**
- Central ports: 3 (24 nodes) vs 12. Harness length: 21 m (24 nodes) vs 31 m, but 72 m for 48 nodes.

**H6 occlusion: mostly fails**
- Pedestrian behind a parked van: the best viewpoint on the car gains 0.17 s at 5 m and 0.03 s at 20 m over the roof camera. A car is too narrow for viewpoint diversity to matter. Low nodes cannot look over parked cars.

**H7 cost and power: depends on ASSUMED prices**
- Break-even vs the full rig: 39 nodes nominal (12 to 166 over the ASSUMED ranges). Power: 24 nodes 38 W vs 114 W.

**H8 latency: holds for information age, 30 Hz is marginal**
- Mean age of information 63 ms (node, 30 Hz) vs 86 ms (conventional, 12 Hz). 23.84 ms inference [2] + 5 ms pre/post (ASSUMED) fits 33.3 ms; with 29 ms [3] it does not.

**D2, D3**
- 24 nodes: 4x the repair rate of 6 cameras, about 1,000x lower probability of a camera blind sector per year under independence (ASSUMED FIT).
- Free-running 30 Hz nodes: up to 0.46 m fusion error at 50 km/h relative speed. 144 extrinsic parameters for 24 nodes.

## Next steps

- After review: Phase 3 write-up, `meeting_brief.md`, `report.md`, then the 5-question quiz.
- Open choice for the reviewer: keep IoU 0.3 as the primary nuScenes matching criterion (IoU 0.5 is reported next to it).

## Open questions for supervisors

- Is 30 Hz a requirement or a target? At 256x256 the STM32N6 has about 4 ms of margin.
- Is highway driving in scope? If yes, a long-range radar (or tele nodes) is unavoidable.
- May nodes sit behind the windscreen or on the roof, or only in the body shell? Low mounting is exposed to dirt.
- Which bus: 10BASE-T1S (8 nodes per segment) or UART/SPI point to point?
