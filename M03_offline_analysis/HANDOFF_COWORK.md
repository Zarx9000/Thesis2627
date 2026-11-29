# Handoff: setup proposal (written 2026-11-23, for continuing in Claude Cowork)

Read this file first. It is self-contained: goal, rules, state, plan, the data needed, and where everything lives.
Repository root: `D:\Uni\Thesis` (git, branch `main`). Paths below are relative to that root.

## 1. Who and what

- Michiel de Jong, master's thesis at KU Leuven EAVISE, promotor Manuele Rusci. Partner student Kian works on a
  separate CARLA baseline (crossing-pedestrian braking).
- Thesis question: can many cheap low-resolution smart camera nodes (MCU or MPU with NPU, each running a small
  detector and/or segmentation locally) replace a conventional software-defined-vehicle camera suite (6 central
  high-res cameras, YOLO on the central GPU) without losing perception, safety or end-to-end driving performance,
  while still feeding Autoware?
- Target node device is **not chosen** (STM32N6, NXP, Infineon, Alif are candidates; `MCU_Selection/`). Do not
  present any device as final.
- The user likes explanations they can learn from, and push-back where something is wrong.

## 2. Standing rules (from `CLAUDE.md`, must be followed)

- Files outside `M03_offline_analysis/` and `M05_carla_node_layouts/` are read-only: reference them, never edit or copy.
- Label every number **MEASURED**, **SOURCED [ref]** or **ASSUMED** (derived values: DERIVED). Never invent numbers
  or references. Cite in IEEE style.
- **Never use em dashes.**
- Compute: RTX 3060 Laptop, 6 GB VRAM. Small models, inputs 256x256 or smaller. Estimate VRAM and runtime before any
  GPU job. Never run CARLA alongside other GPU jobs.
- Autoware runs only in the `nodeplace` container of `M05_carla_node_layouts/`, and test runs or nights only on the
  user's explicit go. **Current decision: no Autoware work before the proposal.**
- Paths in code derive from the script location; no absolute `D:/...` paths.
- Ask before installing anything over 2 GB.
- After every finished script or phase: update the study's PROGRESS log and make a small git commit.

## 3. Current situation (2026-11-23)

The promotor commented on the week 7 progress report. Main points of his feedback:
1. Edge YOLO removing the separate camera compute unit: "indeed!".
2. Search for pretrained automotive models and test them on the board. Answer: **no board available**.
3. "It's also the lens, not just resolution; high-res cameras are downscaled to similar small resolution anyway."
4. Why only CARLA and not on the device? Skeptical that CARLA or vehicle GPUs process 256x256. Idea: crop over time,
   central unit tracks and coordinates the crops.
5. Traffic lights: "we can send crops, not that critical".
6. VSC (Flemish supercomputer): request free trial tokens, tokens are limited.
7. Check the MCUs bottom-up: what can current MCUs do with small models, which pretrained models exist.
8. Experiments at this stage should not be extensive: they must justify the research questions for next semester.

Analysis of the feedback: Notion page "Promotor feedback week 7: analysis and research leads"
(https://app.notion.com/p/421874cd3ac081b89c76d10445d2b2c8). Core conclusions:
- The right variable is **angular resolution (px/deg) = network input pixels / FOV**, not "resolution". With a fixed
  256 px node, px/deg x FOV is about constant. Two failure modes: (a) small/distant objects lost when px/deg is too
  low, (b) large/near objects cut off when the node FOV is too narrow. **This trade-off is the research question.**
- The promotor's "downscaled to similar small resolution" is wrong for Autoware: its YOLOX runs at 960x960.
- Traffic lights are the hardest small-object case for px/deg, and need a central-to-node ROI request (HD map lives
  centrally), the same mechanism as his crop-over-time idea.
- Crop over time: cuts the revisit rate per region (12 crops at 30 fps = 2.5 Hz, DERIVED) and needs a high-res sensor
  with ROI readout. Read FOVEA (Thavamani et al., ICCV 2021) and Towards Streaming Perception (Li, Wang, Ramanan,
  ECCV 2020) before answering.
- Where the user went wrong: said "low-res" instead of px/deg; mixed the two failure modes; planned top-down (CARLA
  sets MCU requirements, circular); used a one-frame demo while quantitative results already exist; excluded traffic
  lights for a weak reason; invested in heavy closed-loop Autoware runs too early; unsourced claim that Autoware's
  YOLO runs on a separate compute unit.

## 4. The plan (approved by the user; deadline Fri 4 Dec 2026)

Notion page with checkboxes: "Plan: setup proposal by 4 Dec 2026"
(https://app.notion.com/p/421874cd3ac081ad8a7bc3e91439afa7). Plan file:
`C:\Users\Michiel de Jong\.claude\plans\based-on-the-feedback-piped-perlis-of-31565f7c-2f2d-4e02-842c-23a19cb470f2.md`.

Why this order: most evidence already exists; the node **interface** (what a node sends) must be chosen before any
fine-tuning, because it decides the model; hardware latency can be measured without training. Fine-tuning is
next-semester work.

| Days | Task | Status |
|---|---|---|
| 1 (Mon 23 / Tue 24 Nov) | Reply to the promotor (draft in Appendix A), with the 5 deciding questions; request VSC trial tokens; park Autoware | Draft written, **not sent**; check placeholders and numbers first |
| 2 (Tue 24 / Wed 25) | Evidence audit: claim -> existing result -> file -> label -> gap (no new runs) | Not started |
| 3-4 (Wed 25 / Thu 26) | Hardware capability table: ST Edge AI Developer Cloud, pretrained zoo models (det, seg, det+seg) at 128/192/256 px; record ms, RAM, flash, unsupported ops | Not started. **Note: a SOURCED version already exists (Section 6.4); Developer Cloud adds MEASURED end-to-end numbers.** Verify that Developer Cloud supports the STM32N6570-DK |
| 5 (Fri 27) | Choose the setup: interface A / B / C, layout (C90 or C), px/deg vs FOV per sector. Optional < 1 h figure of recall vs distance from cached detections | Not started |
| 6-8 (Mon 30 Nov - Wed 2 Dec) | Write the proposal | Not started |
| 9-10 (Thu 3 / Fri 4 Dec) | Review, labels, PROGRESS + commit, send | Not started |

Explicitly **not now**: fine-tuning, new Autoware nights, the junction crash fix, buying a board, VSC runs.

Candidate node interfaces for day 5:
- **A: boxes only.** Node publishes `rois{i}` into Autoware's `roi_cluster_fusion`. Cheapest. No traffic lights.
- **B: boxes + coarse masks.** Paint-style; best row in the fusion testbench; needs segmentation on the node, only if
  it fits the hardware budget.
- **C: boxes + crops on request.** Central unit sends a ROI (HD-map traffic light, far or tracked object), node
  returns crop or classified state. Covers traffic lights and the crop-over-time idea; costs a downlink and latency.
- Recommendation to bring: A as baseline interface, C as the extension, B only if the segmentation model fits.

Proposal structure (days 6-8): research question (px/deg vs FOV at a fixed per-node pixel budget, safety, Autoware
fit) -> baseline (6 central cameras, YOLOX 960 px, about 14.8 px/deg) -> proposed setup (layout, node hardware
budget, interface, Autoware entry point) -> evidence so far (audit table) -> limitations -> next-semester experiments:
1. fine-tune a deployable zoo model on automotive data (BDD100K / nuImages) at 256 px for the chosen interface, int8
   accuracy on Developer Cloud or a board;
2. refit the emulator curves with it (`M05_carla_node_layouts/carla_checks/fit_curves.py`) and rescore CARLA Tiers 1/2;
3. small Autoware closed-loop matrix (S1E, SFP, S2; REF vs nodes; on VSC) after the REF baseline is accepted;
4. traffic-light crop path and crop over time.

Done when: every number labelled with a source; one audit row per claim pointing to a result file; hardware table has
Developer Cloud (or SOURCED) values for detection and segmentation at 256 px; the setup choice traces to the hardware
budget and the fusion testbench rows.

## 5. Where the evidence lives

| Topic | File |
|---|---|
| Repository map | `README.md`, data outside git: `DATA.md` |
| Many-nodes study: all findings, dated log, open supervisor questions | `M03_offline_analysis/PROGRESS.md` |
| Full write-up (fusion testbench Section 9, bundles + traffic lights + scaling Section 11) | `M03_offline_analysis/report.md` |
| Short brief | `M03_offline_analysis/meeting_brief.md` |
| Copromotor meeting deck (26 slides, STM32N6 timing figure, px/deg slide) | `M03_offline_analysis/reports/meeting_prep_copromotor.pptx` (built by `make_meeting_pptx.py`) |
| Node device throughput (STM32N6 zoo, Hailo, TI, NXP, IMX500) | `M03_offline_analysis/research_notes/Node device throughput/node_device_throughput.md` |
| Literature gaps | `M03_offline_analysis/reports/Smart camera node research gaps.md` |
| Central SoC input limits | `M03_offline_analysis/research_notes/Central SoC input limits/central_soc_limits.md` |
| Detector curves (px on target) | `M03_offline_analysis/emulation/nuscenes_detectors.py`, `nuscenes_detectors_analyse.py`; `M03_offline_analysis/results/calibration/` |
| Gating / cropping check | `M03_offline_analysis/fusion/gating_check.py` |
| Node Placement Study state and plan | `M05_carla_node_layouts/docs/ROADMAP.md` ("State at handoff") |
| CARLA Tier 1/2 results | `M05_carla_node_layouts/docs/NIGHT1_RESULTS.md` |
| Autoware fusion fixes, REF baseline problems | `M05_carla_node_layouts/docs/FUSION_FIX.md` |
| Fixed test design | `M05_carla_node_layouts/docs/PREREGISTRATION.md` |
| Layouts on the car | `M05_carla_node_layouts/placement/README.md` |
| MCU candidates | `MCU_Selection/` (matrix xlsx, Alif E8, Infineon PSOC Edge E84, NXP i.MX 93 notes) |

## 6. Key data (copied from the files above; labels as in the source)

### 6.1 Baseline and px/deg
- Autoware camera detector: `yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls`, INT8 TensorRT, input 960x960
  (MEASURED from config, `M05_carla_node_layouts/carla_autoware/ros2_ws/src/nusc_carla_bridge/launch/camera_detector.launch.py:23`).
  The `seg16cls` model also outputs segmentation masks.
- nuScenes cameras 1600x900, 12 Hz; front camera about 65 deg horizontal FOV (SOURCED, nuScenes).
- px/deg (DERIVED): Autoware 960 px about 14.8; native camera / tiles about 24.8; 1 node of 256 px per camera 4.0;
  6 tiles per camera 23.8; 3 nodes per camera 11.9.
- Pedestrian (1.75 m) needs 34.8 / 59.1 px box height for 50 / 90 % of plateau recall (YOLO11n int8, MEASURED). At the
  24.4 m stopping distance at 50 km/h (ASSUMED) that is 8.5 / 14.4 px/deg (DERIVED). 1 node per camera reaches
  pedestrians to about 11 m at 50 %.

### 6.2 Perception parity on nuScenes mini (MEASURED, 404 keyframes, real 3D labels, IoU 0.3)
- 6 node FOVs of 256x256 per camera (23.8 px/deg) vs YOLO11n full image 1280 px: pedestrian recall 0.54 vs 0.50 at
  20-30 m, 0.34 vs 0.29 at 30-40 m; vehicle 0.74 vs 0.69 at 30-40 m.
- 1 node per camera (4.0 px/deg): pedestrians 0.00 beyond 20 m.
- Narrow nodes miss near vehicles (0.29 at 0-10 m); adding a wide node: 0.97.
- Relative recall (1.00 = 1280 px reference, int8): 11.6 deg nodes 1.03 / 1.07 / 1.29 for pedestrians at 10-20 /
  20-30 / 30-40 m; vehicles 0.90 / 0.93 / 0.98; vehicles under 10 m 0.22 (1.03 with a wide node).
- Seams: 22.1 % of objects cut by a seam without overlap; relative recall of cut objects 0.84 at 0 % overlap, 0.99 at
  10 %, 1.02 at 20 %. Overlap by adding nodes: 0.85 -> 0.94 (4 nodes) -> 0.98 (5 nodes).
- Recall plateaus at 0.73 (person) / 0.78 (vehicle) even with ample pixels; small model costs about 40 % more pixels
  than YOLO11x; int8 costs almost nothing.
- Caveat: all node results use YOLO11n on GPU/CPU, not an MCU-deployable model, and tiles of one image emulate
  separate cameras at the same mounting point.

### 6.3 CARLA Tiers 1/2 (MEASURED, Town01, 2 seeds, indications only; `NIGHT1_RESULTS.md`)
- Layouts: REF = 6 central cameras at 1280 px; C90 = 35 nodes; C = 25 nodes; Cb = 25 crops on 15 modules.
- Range at first confirmation: C90/C match or beat REF (stationary car +2 to +10 m, far-side pedestrian +2 to +7 m),
  equal in occluded and nearside cells, trail on the far-side cyclist diagonal (-2 to -6 m). Cb worse (10 Hz crops).
- Redundancy: one failed REF camera loses crossing VRUs completely; one failed C90 node keeps detection everywhere.
- Braking (Tier 2, shared AEB): occluded pedestrian at 50 km/h, C90 avoided 4/4, REF hit 4/4. Cyclist cells: all
  arms collide.
- Central compute: REF 2.97 GPU-s/s and 518 MB/s (YUV422, ASSUMED) vs nodes 0 and about 0.01 MB/s of boxes.

### 6.4 Node hardware (SOURCED, ST model zoo, STM32N6570-DK, int8, model only, excludes capture/ISP/resize/NMS)
| Model | Input | ms |
|---|---|---|
| ST YOLOX-nano d033_w025 | 192 / 256 / 320 / 416 | 6.63 / 9.42 / 13.29 / 21.30 |
| YOLOv8n | 192 / 256 / 320 / 416 | 16.33 / 23.83 / 29.93 / 54.67 |
| YOLO11n (person) | 256 | 26.39 |
| YOLO26n (person) | 256 | 20.99 |
| ST YOLO-LC v1 | 192 / 224 / 256 | 1.90 / 2.26 / 2.90 |
| YOLOv8n-seg (instance, person) | 256 / 320 | 32.16 / 42.61 |
| DeepLabv3 MobileNetV2 (semantic) | 256 / 320 | 26.58 / 40.86 |
Frame budget 33.3 ms at 30 fps. DERIVED: YOLOX-nano 192 + DeepLabv3 256 = 33.21 ms (no headroom); YOLOX-nano 256 +
DeepLabv3 256 = 36.0 ms (does not fit). One ST community report shows a model 180x slower than its README (setup
errors), so everything must be re-measured. Other devices (Hailo, TI, IMX500, NXP) in `node_device_throughput.md`.
NXP i.MX 93: 19.9 ms vs i.MX 8M Plus 41.1 ms on a 2-model hand demo (SOURCED, AN14272); no NXP YOLO timing.

### 6.5 Fusion and interfaces (MEASURED offline on nuScenes mini, simplified Autoware fusion; `report.md` S9/S11)
- ROI depth fusion (camera ROIs + LiDAR): mAP 0.189 central camera, 0.148 with 12 nodes/cam, 0.076 with 1 node/cam;
  class-aware recall of node ROIs equal to the central detector (-0.002 [-0.031, +0.025]).
- Paint (node masks on LiDAR points): best row, mAP 0.201; with 1 node/cam 0.055.
- Late fusion of object lists: high class-agnostic recall, low class-aware precision (mAP 0.06 to 0.08).
- Bandwidth: 6 cameras JPEG 103 Mbit/s vs node object lists 0.02 to 0.18 Mbit/s.
- Traffic lights (analytic, ASSUMED head size): 1 node/cam puts 2.4 px on a head at 25 m; a dedicated 12 deg node
  works 17 to 36 m. Example: 0.3 m head at 50 m = 0.34 deg, about 1.4 px at 4 px/deg, 8.5 px at 24.8 px/deg
  (ASSUMED geometry, DERIVED).
- Gate + crop check: 1 node/cam gate fails beyond about 15 m; a cheap gate must keep pixels on target.

### 6.6 Autoware state (do not extend now)
- Entry point: node boxes as `rois{i}` into `roi_cluster_fusion`, which labels LiDAR clusters. Real camera boxes now
  label clusters after the timing fix (e.g. pedestrian at 20 m: 0.89 with cameras vs 0.00 without).
- Autoware takes ROI inputs for a limited number of cameras (camera0..N); 25 to 35 nodes would need per-pod ROI
  merging. Note this in the proposal.
- REF baseline not accepted yet: junction crash in planning, S1E scenario defect, REF confirmation delay.
- CARLA + Autoware runs at about 1/60 real time on the laptop; one camera run about 47 min.

## 7. Questions for the promotor that decide the setup
1. May nodes send ROIs, masks or crops, or only object lists?
2. Is 30 Hz a requirement or a target?
3. Is a LiDAR in the target sensor set?
4. May nodes sit behind the windscreen or on the roof, or only in the body shell?
5. Is highway driving in scope?

## 8. Open verifications before citing
- Does ST Edge AI Developer Cloud benchmark on the STM32N6570-DK remotely? (Believed yes, unverified.)
- Source for "Autoware's camera YOLO runs on a separate compute unit" (from the week 7 report, uncited).
- The figure in the week 7 report marked "(placeholder)".
- Cause of the 1/60 real-time slowdown (before sizing a VSC request).
- FOVEA and streaming perception: read before replying on crop over time.

## Appendix A: reply draft to the promotor (not sent; check placeholders and numbers)

Subject: Re: Progress Report, week 7

Dear Manuele,

Thank you for the feedback. Some answers and a proposal for the coming two weeks.

**Lens vs resolution.** I agree that resolution alone is not the right variable. What matters is angular resolution:
the network input pixels divided by the FOV, in px/deg. I would not say that central pipelines downscale to a similar
size, though. Autoware's own YOLOX runs at 960x960. On a nuScenes front camera (about 65 deg) that is about 14.8
px/deg, against 4.0 px/deg for one 256 px node per camera.

Two failure modes come out of this:
- Distant or small objects are lost when px/deg is too low.
- Near or large objects are cut off when one node's FOV is too narrow.

With a fixed 256 px budget per node, px/deg times FOV is about constant. I would like to make this trade-off the core
research question.

**Quantitative results (instead of the one-frame example).** These are already measured on nuScenes mini (404
keyframes, real 3D labels, YOLO11n int8):
- 6 nodes of 256x256 per camera (23.8 px/deg) match or beat YOLO11n on the full image at 1280 px. Pedestrian recall
  is 0.54 vs 0.50 at 20-30 m and 0.34 vs 0.29 at 30-40 m.
- One 256 px node per camera drops to 0.00 for pedestrians beyond 20 m.
- The narrow nodes miss near vehicles (recall 0.29 at 0-10 m). Adding one wide node recovers them (0.97).

In CARLA (2 seeds, so indications only), the many-node layouts match or beat the central 6-camera rig on detection
range. One failed node does not blind a sector, while one failed central camera loses a crossing pedestrian
completely.

**Testing on the device.** I agree. Nuance on my sentence "only in CARLA": tiling one nuScenes image emulates narrow
cameras at the same mounting point. Different mounting positions need new viewpoints, hence CARLA. Running the same
tiles through the int8 model on the device is complementary and gives real quantized accuracy.

I don't have a board. I plan to use ST Edge AI Developer Cloud, which benchmarks on remote STM32N6570-DK boards. I'll
start bottom-up as you suggested: which pretrained detection and segmentation models deploy, and at what latency for
128, 192 and 256 px.

**Cropping over time.** Interesting, and I'd like to include it. Two concerns:
- Revisit rate: with 12 crops at 30 fps, each region is seen at 2.5 Hz, so a pedestrian appearing in an unscanned
  region is detected late.
- Sensor: the node then needs a high-resolution sensor with ROI readout, so it is no longer a cheap low-res camera.

A hybrid looks promising: a wide low-px/deg pass for the near field, plus tracked high-px/deg crops for far objects.
I'll read FOVEA (Thavamani et al., ICCV 2021) and the streaming perception work (Li et al., ECCV 2020) first.

**Traffic lights.** Agreed that sending crops is cheap. The traffic-light ROI comes from the HD map and localization,
which run centrally. So it needs a request from the central unit to the node, which is the same mechanism as your
cropping idea. One design can cover both. Traffic lights are also the hardest small-object case for px/deg, so I'll
keep them in scope.

**VSC.** I'll request the trial tokens now. Before using them I want to profile why the simulation runs at 1/60 of
real time. Most open questions can also be answered open-loop, without Autoware. I'd only use closed-loop Autoware
runs for a few key scenarios next semester.

**Plan until 4 December.** No new Autoware experiments. Instead:
1. An overview of which claims the existing results already support, and the gaps.
2. A hardware capability table (Developer Cloud, pretrained models, no training yet).
3. A choice of node interface: (A) boxes only, into Autoware's roi_cluster_fusion; (B) boxes plus coarse masks;
   (C) boxes plus crops on request (traffic lights, far objects).
4. A written proposal of the concrete setup for next semester. Fine-tuning a deployable model on automotive data comes
   after the interface is fixed.

**Questions that decide the setup:**
1. May nodes send ROIs, masks or crops, or only object lists?
2. Is 30 Hz a requirement or a target?
3. Is a LiDAR part of the target sensor set?
4. May nodes sit behind the windscreen or on the roof, or only in the body shell?
5. Is highway driving in scope?

Kind regards,
Michiel
