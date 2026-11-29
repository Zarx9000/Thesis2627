# M03 offline analysis: progress

## Current phase

Fusion studies done (2026-11-16): the fusion-level testbench (`report.md` Section 9) and the Autoware-complete interface bundles with the computational scaling model (Section 11, web report). Code documented in `fusion/README.md`. Next: discuss with the supervisors (1) whether nodes may send ROIs or masks instead of only objects, (2) whether the node interface must support full Autoware planning. Optional fidelity upgrades: real Autoware perception nodes on the existing bags, a learned LiDAR detector, a modern-sensor dataset, CARLA closed loop (other study).
Earlier: phases 0 to 3 and review round 1 finished (2026-11-10); `meeting_brief.md` and `report.md` written; quiz pending.

## Setup proposal plan (2026-11-23)

After the promotor's week 7 feedback: Autoware closed loop parked; plan to a concrete setup proposal by 2026-12-04
(evidence audit, hardware capability table via ST Edge AI Developer Cloud, interface choice A/B/C, proposal text).
Full context, key data and the reply draft for continuing in Claude Cowork: [`HANDOFF_COWORK.md`](HANDOFF_COWORK.md).
2026-11-24: first draft of the official thesis proposal for promotor and copromotor written as a Claude Doc
"Thesis proposal: smart camera nodes for Autoware" (https://claude.ai/artifact/5nRkJMhKr21eBQLPSbqMxj, private).
Main RQ: at a fixed per-node pixel budget P, how many nodes, which FOV per sector and which interface keep the
class-aware detection range of the central 6-camera Autoware baseline; RQ1 hardware, RQ2 geometry (px/deg vs FOV),
RQ3 interface, RQ4 system; hypotheses H1 to H4 with numbers; evidence table per RQ (existing results only, no new
runs); architecture and roadmap diagrams; 9 decisions for the supervisors. Deviation from the original thesis
definition stated (bandwidth is a consequence, not the question; detection instead of depth; ring instead of one
node). References [11], [12], [20], [21] still to verify against the source.
Same day, traffic lights added to the proposal: boxes-only is not enough when traffic lights are in scope, so the
interface becomes A on all nodes + C (central ROI requests) on forward nodes. Options T0 dedicated streaming camera
(about 17 Mbit/s, DERIVED), T1 crop on request (about 3.9 Mbit/s for 4 lights, 64x64 RGB, 10 Hz, ASSUMED sizes,
DERIVED), T2 state on request (under 0.01 Mbit/s, preferred), T3 map on node. Key points: crops come from the full
sensor frame, so lights set a requirement on sensor native px/deg, not on P; ROIs can be sent ahead from the predicted
pose (lights are static), so the request is off the critical path; overlap of at least 0.34 deg keeps a light whole in
one node; multi-node results merge in traffic_light_multi_camera_fusion. New H5, evidence row (analytic
`fusion/traffic_lights.py`), risk row (CARLA-Autoware uses ground-truth light states), architecture diagram redrawn.

## Interim report plan (2026-11-26)

Promotor emails: complete first draft of the interim report to Rusci + Nadalini by Thu 17 Dec 2026 07:00, Toledo
upload Mon 4 Jan 2027, slides for review Fri 22 Jan 07:00, presentation Fri 29 Jan; sections problem/background,
RQ + state of the art, methodology + semester-2 timeline, preliminary results; at most half the final length; code must
be explainable, reproducible from the repository with READMEs, results from executable code, AI use disclosed.
Plan written in Notion under Thesis: "Interim report + presentation plan (Dec 2026 to Jan 2027)"
(https://app.notion.com/p/424874cd3ac08130a453e06ee34e545c) with a task board (38 tasks), a per-section outline with
word budget (about 4,750 words), a keep/rework/drop audit of every existing result plus tests P1 to P6, and a code
cleanup page with an evidence register (claim -> script -> result file -> label; 19 rows pre-filled). Absorbs the
"setup proposal by 4 Dec" plan. Main accuracy items found: every relative recall uses YOLO11n at 1280 px as the
reference while the RQ baseline is Autoware's YOLOX at 960 px (P4; its ONNX is on disk); fusion parameters tuned on
the evaluation frames (P5); node curves from YOLO11n, not a deployable model (P2). ST community post of 8 Nov 2026
reports the STM32N6570-DK missing from the Developer Cloud board list: check before P1, ask EAVISE for a board.

## Model comparison STM32N6 vs Autoware (started 2026-11-29)

Rusci's remark of 29 Nov: table of STM32N6 detectors vs Autoware's, due in the 4 Dec report. New folder
[`model_comparison/`](model_comparison/README.md) (README, CSV, draft table, scripts). Done: default Autoware detector traced in source
(autoware_launch `object_recognition_camera_lidar_radar.launch.xml` -> `camera_2d_detector.launch.xml` ->
`yolox.launch.xml` -> `yolox_s_plus_opt.param.yaml`); it runs **int8** in TensorRT (Entropy), not FP16; 960x960
letterbox confirmed in `tensorrt_yolox.cpp`. `scripts/onnx_profile.py` (validated on YOLO11n 640: 3.27 GMACs vs
3.25 published): YOLOX-s+ seg16cls 960 px 15.52 M params / 60.60 GMACs, detection part 14.82 M / 51.07 GMACs
(MEASURED). The graph is resolution-agnostic; `scripts/make_bridge_onnx.py` builds detection-only ONNX at 256 px
(3.63 GMACs) and 320 px (5.68 GMACs), verified with onnxruntime. Risk: about 14.5 MB int8 weights (DERIVED) vs 4.2 MB
SRAM. Next: profile yolox-tiny, GMACs of zoo models, re-check zoo READMEs, int8 quantization + Developer Cloud run.

## Repository rename and Claude Code setup (2026-11-29)

Folder renamed `many_nodes_study/` -> `M03_offline_analysis/` (the CARLA study became `M05_carla_node_layouts/`); paths in code, docs
and script usage lines updated, venv works from the new place (MEASURED: torch 2.14.1+cu126 imports). The obsolete
pointer `placement_study/README.md` was removed. Reviewer, promotor and housekeeper agents in `../.claude/agents/`,
rules in `../CLAUDE.md`. Details: root `README.md`, "History".
Later the same day all study folders were numbered per author in start order (M01 to M05 for Michiel, K01 for Kian; this study is M03, the CARLA study M05); table and collaboration rules in the root `README.md`.

## Node placement study (started 2026-11-18)

Moved on 2026-11-18 to its own repository; since 2026-11-23 it lives in this repository as `../M05_carla_node_layouts/`; it imports `common.py`, `sim/` and `results/calibration/` from here read-only. physical layouts of many low-res nodes on the CARLA Prius from real camera modules, literature rigs and pixel-density profiles, shown as dimensioned 3D models before any test. Phase 0 (literature) done.

## Copromotor meeting prep (2026-11-18)

`reports/meeting_prep_copromotor.html` (web page https://claude.ai/artifact/4EAqpDufZAUujivp7hcF59, private): meeting order for the node track covering framing, literature gap, which DL preprocessing fits on a node (STM32N6 zoo timings vs 33.3 ms), whether many low-res nodes help (gating_check layouts), what a node should send (bundles), the gate-and-crop direction, plan and six decisions. No new measurements; all numbers taken from existing results. Word version for presenting: `reports/meeting_prep_copromotor.docx` (9 pages, built by `reports/make_meeting_docx.py`, which also writes `figures/meeting_n6_model_times.png` and `figures/meeting_layout_recall.png`; python-docx and pymupdf added to the venv).
PowerPoint version (main deliverable for the meeting): `reports/meeting_prep_copromotor.pptx`, 20 slides, built by `reports/make_meeting_pptx.py` (python-pptx). Story starts from the baseline (nuScenes suite, stock Autoware central) and names the edit point: the 2D detection stage, node publishes `rois{i}` for camera-LiDAR fusion, everything from fusion to prediction unchanged. Includes an experiments overview (E1 emulation, E2 analytic/sim, E3 fusion testbench, E4 bundles, E5 gating check, E6 CARLA harness) with per-slide tags, and highlighted source screenshots in `figures/sources/` captured by `reports/capture_sources.py` (Playwright on installed Chrome, PyMuPDF for the Orin datasheet; accessed 18 Nov 2026). Opened and exported without errors in PowerPoint. playwright and python-pptx added to the venv.
Deck update (2026-11-18, 23 slides): pixels-per-degree slide (pedestrian 1.75 m, node detector needs 34.8 / 59.1 px for 50 / 90 % of plateau recall; at the 24.4 m stopping distance (ASSUMED, 50 km/h) that is 8.5 / 14.4 px/deg, DERIVED; 1 node per camera = 4.0 px/deg reaches pedestrians to about 11 m at 50 %), annotated CAM_FRONT slide (1 node vs 12 nodes), slide on why 5 nodes per camera came out best and what that does not cover (body positions, redundancy, lens per sector, near field). MPU class now NXP: i.MX 93 (Ethos-U65, 0.5 TOPS) 19.9 ms vs i.MX 8M Plus 41.1 ms on NXP's 2-model hand detection demo (SOURCED, AN14272 Rev. 2.0 Table 3, screenshot `figures/sources/nxp_an14272_imx93_timing.png`); NXP publishes no YOLO timing for the i.MX 93 (eIQ model zoo checked).
Deck update 2 (26 slides): simulator overview and a results-at-a-glance slide moved to the front; baseline slide states what camera ROIs do in Autoware (roi_cluster_fusion labels LiDAR clusters, roi_detected_object_fusion updates LiDAR object classes, roi_pointcloud_fusion makes unknown objects; occupancy grid is LiDAR only, checked in the Autoware docs); 'wrongly free' corrected: the extra error in B1/B2 comes from the node free-space columns added in those bundles, a ROI-only interface keeps the LiDAR grid of B0; new computational scaling slide (central camera DNN 1,077 GFLOPs/s today vs 0 with 30 ROI nodes, 936 GFLOPs/s moved to the nodes, DERIVED from MEASURED per-inference GFLOPs); new caveat slide: the study emulated nodes as tiles of one image, the planned setup uses separate small-FOV modules (calibration, sync, poses, module quality, Autoware ROI inputs camera0..8); gate-and-crop reframed: 1.04x at p95 means no central saving at nuScenes resolution and no larger image to crop with separate modules.

## Go/no-go checks for node gating (2026-11-16)

Check A (`fusion/gating_check.py`, MEASURED on 2,424 nuScenes keyframe images, 2D labels, IoU 0.3, 3.6 min GPU, 162 MiB): gate = cached int8 node ROIs, stage 2 = YOLO11n on full-resolution square crops (2x the ROI, at least 192 px, resized to 256 px; crop size chosen on 120 images, tight 1.2x crops cut objects). Recall of the cascade vs the central 1280 px detector:
- 12 nodes/cam gate (t116, conf 0.25): pedestrians 0.37 vs 0.35, vehicles 0.58 vs 0.54 overall; better at range (pedestrians 40-50 m 0.17 vs 0.09, vehicles 50+ m 0.42 vs 0.39); worse for vehicles at 0-10 m (0.79 vs 0.92, narrow tiles). Coverage (recall bound) 0.76 / 0.87.
- 1 node/cam gate (n1, = a central gate on a 256 px downscaled stream): fails beyond about 15 m (pedestrians 20-30 m 0.07 vs 0.35, vehicles 40-50 m 0.28 vs 0.48). A cheap gate must keep pixels on target, so the per-pixel work stays (at the edge).
- Central stage-2 cost at nuScenes resolution: mean 7.4 crops = 0.51x the 1280 px detector, p95 1.74x, max 3.5x (21 % of images empty). Savings appear only when the central model is heavier per object than the gate or the camera resolution is higher (cost per crop is constant, a native-resolution detector grows with Mpx); needs a crop cap and crop merging.

Correction (2026-11-16): crops that keep recall (2x the object, at least 192 px) cover on average 20 % of the image and 51 % at p95 (MEASURED, t116 gate); the earlier 5.5 % / 18 % used tight crops that lose recall. Central input saving for gate + crop is therefore about 5x on average and 2x in busy frames.

Node layouts as gates (`gating_check.py --gates n2,n3,n3o50 --tag layouts`, MEASURED, one 256 px inference per node): recall after crops vs central 1280 px (pedestrians / vehicles): 1 node per camera 0.18 / 0.43; 3 nodes (11.9 px/deg, no overlap) 0.33 / 0.56; 5 nodes (11.9 px/deg, 50 % overlap) 0.35 / 0.58; 12 nodes 0.37 / 0.58; central 0.35 / 0.54. Central compute vs the whole-image detector, mean / p95: 0.28 / 0.90 (3 nodes), 0.35 / 1.04 (5 nodes), 0.51 / 1.74 (12 nodes). Proposal page `figures/gate_crop_proposal.html` (5 nodes per camera).

Check B (`research_notes/Central SoC input limits/central_soc_limits.md`, datasheets, some items snippet-only): Jetson AGX Orin ISP 1.85 GPix/s, 16 CSI lanes (40 Gbps D-PHY), 204.8 GB/s; TDA4VM ISP 720 MP/s theoretical, 20 Gbps CSI; Jetson Thor: no ISP figure published, up to 32 cameras via virtual channels; DRIVE Orin 16 GMSL. For 8.3 MP cameras at 30 Hz (249 MP/s, about 3 Gbps raw each): Orin ISP saturates at about 7 cameras, its D-PHY CSI at about 13; TDA4VM at about 3 (ISP) and 6 (CSI). Cameras with their own ISP remove the ISP limit without any AI, so the CSI/port limit is the robust one.

## Literature positioning (2026-11-16)

`reports/Smart camera node research gaps.md` (notes in `research_notes/Smart camera node research gaps/`, web search by research agents, partial coverage; several figures only from abstracts or search summaries and flagged in the report). Conclusions: ROI cascades, split computing and column free space each exist, but no published system lets a per-camera MCU detector select regions for a central full-resolution model with scaling measured against camera count (closest: RT-BEV, Panopticus, which select centrally after full frames arrive). Dead ends: raw link bandwidth, energy savings (unmeasured), object-list-only nodes, feature-level split inference on a tiny node, "nodes are more accurate". Surviving arguments: central ingest / ISP / port limits at many high-resolution cameras (14 x 8 Mpx x 30 Hz = 3.36 GPix/s vs Orin module ISP 1.85 GPix/s, to verify on the automotive part), content-proportional central compute, failure isolation. The key baseline to add: central gating from a downscaled stream. Stixels (StixelNet, StixelNExT, StixelNExT++ by Vosshans et al.): useful as a class-agnostic free-space / ROI-proposal layer next to the ROI list, not as the main contribution; none run on MCUs or feed Autoware so far.

## Fusion-level testbench (2026-11-16, `report.md` Section 9)

Question from the promotors: how does perception change between "nodes send object lists, centre fuses them" and the conventional Autoware approach (camera ROIs fused with LiDAR data), for camera, LiDAR and radar. Offline Python on nuScenes mini (404 keyframes, 10 scenes, 9,940 target boxes within 50 m); Autoware fusion nodes reimplemented in simplified form (Autoware itself is not run). Results are RELATIVE comparisons: 32-beam LiDAR, ARS408 radar, classical LiDAR clustering instead of CenterPoint, roof-mounted cameras.

Scripts (all in `fusion/`, see its README): loader, camera / LiDAR / radar / mask edge levels, central operators (late_merge, roi_cluster, roi_object, roi_depth, paint, radar_attach, radar_roi; 38 architectures), evaluator, costs, sensitivity, model export, figures. Self-tests pass: GT-as-detection gives recall, precision and mAP 1.000; re-projected GT vs cached 2D GT median IoU 1.000; LiDAR points in GT boxes / annotated count 1.00; radar radial velocity error 0.29 m/s median.

Tuning done on evaluation frames (mildly optimistic, documented in the code): LiDAR ground neighbourhood 3x3 / margin 0.3 m (5x5 / 0.2 m merged raised sidewalks; near recall 0.40 -> 0.60); ROI association by horizontal IoU >= 0.5 (full 2D IoU: only 31 % of ROIs reach 0.3 because projected clusters lose their bottom).

Results (MEASURED, 404 keyframes; recall class-agnostic at 2 m + 5 % of range with 95 % scene-bootstrap interval; mAP nuScenes-style over vehicle and pedestrian):
- Single sensor: camera 1280 px recall 0.31 [0.23, 0.38], mAP 0.057; 1 node/cam 0.19, 0.030; 12 nodes/cam 0.28, 0.033; LiDAR clusters 0.58 [0.56, 0.61], mAP 0.032 (class heuristic weak, class-aware recall 0.22); radar 0.52, no class.
- Late fusion (object lists, 0.2 to 0.5 Mbit/s with node cameras): highest class-agnostic recall (CL 0.68, CLR 0.71) but class-aware precision 0.29 to 0.36 and mAP 0.06 to 0.08.
- ROI depth (camera ROIs + LiDAR obstacle points, 20.7 Mbit/s LiDAR link): mAP 0.189 with the central camera, 0.148 with 12 nodes/cam, 0.076 with 1 node/cam. Node ROIs vs central detector: class-aware recall equal (-0.002 [-0.031, +0.025]).
- Paint (node masks on LiDAR points): best row, mAP 0.201, class-aware recall 0.50 (+0.055 over central ROI depth [0.003, 0.101]), recall 0-10 m 0.98 (LiDAR alone 0.59). Masks cost 53 B (n1) / 65 B (t116 tile) per message but 3,049 GFLOPs/s on the 72 nodes. With 1 node/cam: mAP 0.055.
- Late vs mid: class-aware recall difference not significant (ROI depth - late +0.03 [-0.05, +0.08]); recall within 1 m significantly higher for ROI depth (+0.057 [0.042, 0.069]) and paint (+0.10 [0.06, 0.15]).
- roi_cluster / roi_object (Autoware-like): class-aware precision highest (0.73 to 0.84) but class-aware recall 0.17 to 0.26 and pedestrian AP near 0 (crowds merge into one cluster). Bound by classical clustering.
- Camera + radar: frustum association raises mAP 0.057 -> 0.069 and gives velocity to 62 % of matched objects.
- Bandwidth: camera JPEG 103 Mbit/s for 6 cameras vs 0.02 (n1) to 0.18 (t116) Mbit/s for node object lists; LiDAR 20.7 Mbit/s for obstacle points, 20.2 for clusters as point sets, 0.2 for boxes; radar 0.34 (points) or 0.14 (objects).
- Sensitivity (change in mAP): camera yaw 1 deg: late -0.001, ROI depth -0.036, paint -0.042. 8 LiDAR beams: late -0.023, paint -0.143. LiDAR failure: late and ROI depth fall back to camera-only, paint and roi_cluster keep nothing. Radar sweeps or failure: at most 0.002.
- Obstacles outside the trained classes (3,139 barriers, cones, bicycles, motorcycles, debris within 50 m): camera object lists see 7 to 8 %, LiDAR alone 49 %, radar 39 %, LiDAR-based fusion 49 to 56 %.
- Bug found and fixed: camera failure first left the node masks in place (paint kept its full mAP); masks are now zeroed too and that condition was rerun.

## Autoware-complete bundles and computational scaling (2026-11-16, `report.md` Section 11)

Score edge preprocessing options that still feed every Autoware planning input (objects with velocity, obstacles, free space, traffic lights), model central compute scaling, publish a visual report. User-approved exception to the 256 px input rule: YOLO11n at 1280 px on the GPU for the central reference on all 12 Hz camera images (CLAUDE.md not edited).

Results (MEASURED unless marked):
- Sweep detections: 14,008 camera images, n1 + t116 int8 on CPU, 1280 px on GPU; 39.3 min, peak 96 MiB; 231,937 detections. Bit-identical to the keyframe cache on the 90 keyframe images checked.
- Tracker steps: 2,342 at CAM_FRONT times (404 keyframes). Tracker self-test on interpolated GT: recall 0.973, vehicle AVE 0.122 m/s, pedestrian 0.088 m/s.
- Free space: node free-space columns from 19-class SegFormer masks (rerun 9 min GPU, 60 MiB), LiDAR polar free space, LiDAR polar ray-cast reference. A plain 2D ray cast was rejected (57 % false-free: rays over car roofs). Polar reference false-free 7.4 %: 0.4 % for objects with >= 100 LiDAR points, 11 to 12 % below 20 points.
- Bundles: tracked mAP B0 0.212, B1[t116] 0.152, B2[t116] 0.061, B3[t116] 0.062; footprints wrongly free 0.057 / 0.161 / 0.149 / 0.226; links 123.7 / 21.7 / 1.57 / 1.25 Mbit/s. Node unknown-obstacle blobs raise obstacle coverage but at 293 reports per frame with precision 0.07.
- Traffic lights (analytic, head size and height ASSUMED): n1 puts 2.4 px on a signal head at 25 m; t116 sees lights only beyond 69 m; the central crop is usable 10 to 37 m; a dedicated 12 deg node 17 to 36 m with only 2.4 m lateral half-width at the 23 m stopping distance.
- Scaling: for 14 x 8 Mpx cameras at 30 Hz (Hyperion 9 counts SOURCED [19], resolution ASSUMED) raw images need 66 % of one Jetson AGX Orin for detection at 30 % utilisation (SOURCED [18], utilisation ASSUMED); the raw camera link is 40 Gbit/s vs 7 Mbit/s for node ROIs; the same pixels on target need 1,709 nodes of 256x256. The DNN work moves to the nodes, it does not disappear.
- Bugs found on the way: `frames()` is sorted by token, not time (tracker self-test input); the keyframe heading of this log was overwritten during an edit (restored in the cleanup).
- Report: `report.md` Section 11, `meeting_brief.md` block, web page https://claude.ai/artifact/UUfXW5i9FJfQyq4bH1fs93 (private; built by `build_report.py`; script parse-checked with esprima).

## Cleanup (2026-11-16)

pyflakes clean on `fusion/`; private helpers used across modules renamed (`extend_to_prior`, `as_unknown`); hard-coded ROI count in `scaling.py` replaced by the MEASURED value (7.89, outputs changed in the 4th decimal); `run_fusion.py --only` no longer overwrites `summary.csv`. Regression check: a full rerun reproduces all 38 rows of `summary.csv` exactly (max difference 0.0); all three self-tests pass; costs, obstacle, traffic-light and model-export outputs unchanged.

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
- 2026-11-09: venv `M03_offline_analysis/.venv`, torch 2.14.1+cu126, CUDA works on the RTX 3060 (MEASURED).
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

- The 5-question quiz on the 10 Nov report is still pending.
- Open choice for the reviewer: keep IoU 0.3 as the primary nuScenes matching criterion (IoU 0.5 is reported next to it).
- After the supervisor meeting: if ROIs or masks are allowed, size the node message and the per-node compute (YOLO + SegFormer) against the STM32N6 budget; feed `results/fusion/fusion_model.json` into `sim/`; hand the bundle definitions to the CARLA study.

## Open questions for supervisors

- Is 30 Hz a requirement or a target? At 256x256 the STM32N6 has about 4 ms of margin.
- Is highway driving in scope? If yes, a long-range radar (or tele nodes) is unavoidable.
- May nodes sit behind the windscreen or on the roof, or only in the body shell? Low mounting is exposed to dirt.
- Which bus: 10BASE-T1S (8 nodes per segment) or UART/SPI point to point?
- May the nodes send ROIs or coarse masks (a few hundred bytes) instead of only objects? In the fusion testbench this changes mAP by a factor of 2 to 3.
- Must the node interface support full Autoware planning (free space, unknown obstacles, traffic lights), or only object-level tasks?
- Is a LiDAR (or another range sensor) in the target sensor set? Without it, node free space wrongly clears 23 % of object footprints.
