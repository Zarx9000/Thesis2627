# Many smart sensor nodes vs a conventional sensor suite: report

Michiel de Jong, KU Leuven EAVISE, 10 Nov 2026. Companion to `meeting_brief.md`.

Every number carries a label: **MEASURED** (produced by a script in this repository, named in
the text), **SOURCED [n]** (reference n in Section 10) or **ASSUMED** (placeholder with a range
in `configs/constants.yaml`). "Derived" means computed from labelled inputs by the named script.

## 1. Question and scope

Can a software-defined vehicle replace a conventional sensor suite (nuScenes rig: 6 cameras at
1600x900, 1 LiDAR, 5 radars [1]) by many cheap smart sensor nodes, each with a low-resolution
input (256x256 or smaller), on-node DNN inference on an MCU with NPU (STM32N6 class) and a few
KB per frame to a central unit, without losing perception quality? Under which requirements
and in which configuration does that pay off?

In scope: analytic models (Phase 1), a geometric Monte Carlo simulator (Phase 2), dataset-based
node emulation on KITTI and nuScenes mini (Phase 3). Out of scope here: closed-loop driving
(Autoware + CARLA, later on a lab workstation), new mounting positions rendered in CARLA,
measurements on the STM32N6 board.

## 2. Fixed inputs and assumptions

Supervisor constraints: node = MCU with NPU, input VGA or smaller, models at 256x128 or
256x256, under about 50 USD per node, a few KB per frame, UART/SPI or 10BASE-T1S, 30 fps as an
exploratory target, central unit ideally without GPU.

Main constants (full list with ranges: `configs/constants.yaml`):

| Quantity | Value | Label |
|---|---|---|
| YOLOv8n int8 256x256 on STM32N6570-DK | 23.84 ms (29 ms in [3]) | SOURCED [2], [3] |
| Energy per inference, 256x256 | 9.4 mJ | SOURCED [3] |
| Node power | 0.8 to 1.2 W | SOURCED [4], as recorded in `MCU_Selection_Matrix.xlsx`, not re-verified |
| Neural-ART peak | 600 GOPS | SOURCED [6] |
| Object list size per frame | 52 B (28 to 108 B) | MEASURED, earlier `sweep_summary.csv` |
| Node payload budget | 2,000 B per frame | ASSUMED ("a few KB") |
| nuScenes cameras | 1600x900, 12 Hz; focal length 1266 px (HFOV 64.6 deg), rear 809 px (89.3 deg) | SOURCED [1]; intrinsics MEASURED from `calibrated_sensor.json` |
| LiDAR | 20 Hz, usable range 70 m, 12 W | SOURCED [1], [5] |
| Radar | 13 Hz, up to 250 m | SOURCED [1] |
| 6 cameras raw RGB / JPEG | 294 MB/s / 10.4 MB/s | MEASURED, `M02_autoware_nuscenes_replay/README.md` |
| Central GPU load, 6 INT8 YOLOX | 55 % of an RTX 3060, 27 ms | MEASURED, same file |
| 10BASE-T1S | 10 Mbit/s shared; 8 nodes, 25 m per segment | SOURCED [7]; [8] (secondary) |
| System latency before braking, deceleration | 0.5 s (0.2 to 1.0), 6 m/s^2 (4 to 8) | ASSUMED |
| Unit prices (node 50, camera 60, LiDAR 700, radar 100, GPU central 500, CPU central 100 USD) | see ranges | ASSUMED (LiDAR: SOURCED [9], low reliability) |
| FIT rates (node 500, camera 500, LiDAR 2000, radar 300) | see ranges | ASSUMED |
| PMHF targets | 100 FIT (ASIL B), 10 FIT (ASIL D) | SOURCED [11] |

## 3. Earlier work and what was reused

`INVENTORY.md` lists it. Reused by import (never copied): the KITTI loader, the detector
wrapper, the matching and IoU functions and the link presets of `smart_sensor_thesis/`; the
projection geometry and label mapping of `nusc_perception_sim/`. Reused as MEASURED inputs:
bytes per representation, GFLOPs per input pixel, the Autoware pipeline's bandwidth, GPU load
and latency.

**Contradiction with the earlier low-resolution sweep (flagged).** The earlier sweep reported a
large-object recall of 0.249 at 256 px on KITTI drive 0005 and concluded that 256 px inputs
barely detect anything. With the official KITTI tracklet labels [12] as ground truth (717 boxes,
all 154 frames), vehicle recall of the same network at imgsz 256 is 1.00 / 0.84 / 0.58 at
0-10 / 10-20 / 20-30 m (MEASURED, `emulation/kitti_recall_vs_pixels.py`). Reason: the earlier
score used YOLO11x boxes as pseudo ground truth, required the exact class (a van predicted as
car instead of truck counted as a miss) and included every YOLO11x box. The earlier numbers are
reproduced by the new script to within 0.039; the residual was not investigated. The earlier
qualitative finding stands: distant pedestrians are lost at 256 px with a wide lens. KITTI has
only 9 usable pedestrian boxes in this drive, so pedestrian results come from nuScenes.

## 4. Methods

### 4.1 Configurations
`configs/sensor_configs.yaml` describes sensor types and configurations: `nuscenes_rig`
(baseline), `cameras_only_6`, rings `nodes_12` (60 deg), `nodes_24` (30 deg), `nodes_48`
(36 x 20 deg + 12 x 11.6 deg), `hybrid`, and layouts generated from requirements (4.5). The
11.6 deg node has the focal length of the conventional camera (128 / tan 5.8 deg = 1260 px vs
1266 px).

### 4.2 Dataset emulation (Phase 3)
nuScenes v1.0-mini, 404 keyframes x 6 cameras, 15,276 projected 3D annotations of pedestrians
and vehicles, 10,485 with visibility of at least 40 %. Each 1600x900 image is re-split into
node views resized to 256x256 with area averaging: one view per camera (4.0 px/deg), 800 px
tiles (7.9), 533 px tiles (11.9) and native 256 px tiles (the 11.6 deg node, 24.8 px/deg), with
50 % overlap unless stated. Three detectors see identical tiles
(`emulation/nuscenes_detectors.py`):

- YOLO11x float32: **resolution upper bound** (what a strong detector extracts from these pixels);
- YOLO11n float32;
- YOLO11n int8: **node-realistic**. Convolutions quantised with ONNX Runtime static
  quantisation (per-channel weights, 8-bit activations, calibrated on 300 KITTI crops); box
  decoding and NMS in float. This emulates deployment quantisation; it is not ST Edge AI output.

Reference: YOLO11n float32 on the whole image at 1280 px. All recalls are reported relative to
it. Matching: same class group, greedy by confidence, IoU 0.3 (primary) and 0.5 (sensitivity).
IoU 0.3 is primary because the ground-truth box is the projection of a 3D cuboid, which is
looser than the visible silhouette.

Recall curve: P(h) = pmax * sigmoid(a + b ln h), h = box height in network pixels, fitted by
maximum likelihood on fully visible objects that fit inside a view. h50 and h90 are the heights
at 50 % and 90 % of the plateau pmax.

Limits: this only re-splits existing roof-camera viewpoints and cannot create new mounting
positions; the tiles come from a good sensor downsampled, not from a cheap VGA sensor; COCO
weights without fine-tuning; mini split only (10 scenes).

### 4.3 Analytic models (Phase 1)
One script per claim in `analytic/`, each stating its formula in the docstring:
pixels on target (h1), triangulation error (h2), bandwidth and compute (h3), coverage after
failures (h4), harness (h5), occlusion (h6), cost and power (h7), latency (h8), range vs speed
(d1), failure rates (d2), sync and calibration (d3), requirement-driven layout (r1).

### 4.4 Geometric simulator (Phase 2)
`sim/`: random urban and highway scenes with box occluders, 1 m grid, line of sight by ray
casting with heights, detection probability per sensor from the measured recall curves (nodes:
int8 curve; conventional cameras: curve of the 1280 px reference), LiDAR and radar as
range-limited detectors with ASSUMED probabilities (0.9; radar 0.5 for pedestrians). Sensors
are fused as independent looks, which is optimistic. Failure injection: k random sensors, one
bus segment, dirt on sensors mounted below 1 m (ASSUMED 70 % loss).

### 4.5 Requirement-driven layout
Requirements per sector (all ASSUMED; the regulations UN R152, R158 and R159 are the natural
sources but their numbers were not retrieved): forward +-30 deg to the stopping distance at
50 km/h (24.4 m with the assumed latency, deceleration and 3 confirmation frames), front sides
20 m, rear 15 m, standing pedestrian fully in view from 2 m. For each sector the solver chains
lenses from a catalogue (90, 60, 45, 30, 20, 15, 11.6, 8 deg): the widest lens that reaches the
range, then the widest that covers the near limit of the previous one. Node count per lens and
sector is ceil(overlap x angle / HFOV).

## 5. Results

### 5.1 Recall depends on pixels on target (MEASURED, `nuscenes_detectors_analyse.py`)

| Detector on 256 px tiles | Pedestrian h50 / h90 (px), plateau | Vehicle h50 / h90 (px), plateau |
|---|---|---|
| YOLO11x float32 (resolution upper bound) | 25.3 / 46.3, 0.85 | 8.5 / 18.7, 0.90 |
| YOLO11n float32 | 35.5 / 60.9, 0.73 | 11.4 / 24.6, 0.79 |
| YOLO11n int8 (node-realistic) | 34.8 / 59.1, 0.72 | 10.7 / 21.0, 0.76 |
| Reference: YOLO11n float32, full image at 1280 px | 47.4 / 89.0, 0.75 | 17.2 / 30.0, 0.77 |

- Int8 quantisation costs almost nothing in this emulation.
- The small model needs about 40 % more pixels than YOLO11x and has a lower plateau.
- The same small network needs more network pixels on the full 1280 px image than on tiles.
  Interpretation (not tested further): COCO-trained YOLO11n is used far from its training
  scale when objects are tiny in a large frame.
- With IoU 0.5 the int8 pedestrian h50 is 34.7 px (unchanged) and the plateau drops to 0.45.
- KITTI cross-check, real labels: vehicle h50 15.0 px (313 boxes, float32).

### 5.2 H1 Tiling (MEASURED)
Recall of YOLO11n int8 relative to the 1280 px reference, IoU 0.3:

> Note (2026-11-30): the 1280 px YOLO11n reference is weaker than Autoware's own detector (YOLOX-s+, 960 px) on the
> same images and labels, so these ratios overstate the nodes. Ratios against Autoware: M06 baseline,
> `../M06_node_perception_model/results/baseline_relative_to_autoware.csv` (PROGRESS 2026-11-30).

| Class, distance | Reference, absolute recall | 1 node / camera | 3 FOVs (11.9 px/deg) | 11.6 deg nodes | wide + 11.6 deg |
|---|---|---|---|---|---|
| Pedestrian 0-10 m | 0.76 | 0.72 | 1.06 | 0.86 | 1.02 |
| 10-20 m | 0.61 | 0.31 | 1.01 | 1.03 | 1.06 |
| 20-30 m | 0.50 | 0.02 | 0.82 | 1.07 | 1.07 |
| 30-40 m | 0.29 | 0.00 | 0.57 | 1.29 | 1.29 |
| Vehicle 0-10 m | 0.93 | 1.03 | 1.01 | 0.22 | 1.03 |
| 10-20 m | 0.75 | 0.94 | 1.09 | 0.90 | 1.13 |
| 20-30 m | 0.73 | 0.67 | 1.04 | 0.93 | 1.07 |
| 30-40 m | 0.69 | 0.37 | 1.00 | 0.98 | 1.03 |
| 50-70 m | 0.54 | 0.18 | 0.93 | 1.09 | 1.15 |

Sensitivity, 10-40 m, 11.6 deg nodes: pedestrians 1.07 (IoU 0.3) vs 0.99 (IoU 0.5), vehicles
0.93 vs 0.77. YOLO11x on the 11.6 deg tiles reaches 1.29 to 1.69 for pedestrians at 10-40 m.

Reading: at equal pixels per degree a node matches the reference; narrow nodes fail on near,
large objects and need a wide companion. Matching 24.8 px/deg over 360 deg takes 32 nodes for
one ring, 63 with 2x overlap; the node array has fewer pixels (2.1 vs 8.6 Mpx) because it only
looks at an 11.6 deg tall strip (derived, h1).

### 5.3 D1 Range and speed (derived from MEASURED curves, ASSUMED braking)
Pedestrian range at 90 % / 50 % of the plateau: node 60 deg 6.6 / 11.2 m, 30 deg 14.1 / 24.0 m,
20 deg 21.5 / 36.5 m, 11.6 deg 37.3 / 63.4 m; reference at 1280 px 19.9 / 37.3 m. Supported
speed (90 % criterion): 22, 36, 46, 64 and 42 km/h. Stopping distances: 10.8 m (30 km/h),
24.4 m (50), 67 m (90), 130 m (130). No camera option here covers 130 km/h; radar range is
250 m SOURCED [1] (for vehicles), LiDAR 70 m.

### 5.4 Fusion penalty (MEASURED, 3 node FOVs per camera, int8)

| Overlap | Rel. recall, all | interior | cut by a seam | cut and narrow | seen by >= 2 nodes | duplicates after NMS |
|---|---|---|---|---|---|---|
| 0 %, 3 nodes | 0.85 | 0.86 | 0.84 | 0.65 | 2 % | 0.13 |
| 10 %, 3 nodes, wider FOV | 0.89 | 0.85 | 0.99 | 0.94 | 9 % | 0.17 |
| 20 %, 3 nodes, wider FOV | 0.89 | 0.83 | 1.02 | 0.90 | 18 % | 0.18 |
| 33 %, 4 nodes | 0.94 | 0.91 | 1.02 | 0.89 | 36 % | 0.21 |
| 50 %, 5 nodes | 0.98 | 0.95 | 1.05 | 0.96 | 66 % | 0.23 |

22.1 % of objects are cut by a seam without overlap. 10 % overlap is enough to recover them;
overlap bought by widening the lens costs resolution elsewhere; overlap bought with nodes
raises recall but multiplies the association work. This quantifies the 2D part of the
late-fusion cost only. Cross-node association in 3D and track fusion were not measured.

### 5.5 Requirement-driven layout (derived; requirements and prices ASSUMED)

| Requirement set | Criterion | Nodes 1x / 2x | Cost 1x / 2x (USD) | Power (W) | Bandwidth (Mbit/s) |
|---|---|---|---|---|---|
| Urban 50, cameras alone | 90 % per frame | 30 / 55 | 1,670 / 2,971 | 45 / 73 | 14.7 / 27.0 |
| Urban 50, cameras alone | 50 % per frame | 18 / 34 | 1,045 / 1,877 | 31 / 49 | 8.8 / 16.7 |
| Urban 50 + 5 radars | 90 % per frame | 23 / 42 | 1,822 / 2,813 | 69 / 91 | 12.3 / 21.7 |
| Urban 50 + 5 radars | 50 % per frame | 11 / 20 | 1,195 / 1,664 | 56 / 66 | 6.4 / 10.9 |
| 6 cameras + GPU central | | 6 | 949 | 69 | 2,488 |
| Full rig + GPU central | | 12 | 2,177 | 114 | 2,576 |

Judged by the same rule, the 6-camera rig with YOLO11n at 1280 px meets the 50 % criterion in
all sectors (37.3 m forward, 23.9 m rear) but not the 90 % one (19.9 m forward vs 24.4 m). The
fair like-for-like comparison is therefore the 50 % row at 1x: 18 nodes vs 6 cameras.
Break-even node count: 15.8 against 6 cameras (2.6 to 91.5 over the price ranges) and 38.8
against the full rig (11.7 to 165.6). Node price for cost parity with 6 cameras: about 44 USD
at 18 nodes, about 22 USD at 34 nodes.

### 5.6 Other hypotheses
- **H2 triangulation** (derived): baseline 1.74 m vs 0.12 m gives 14.5x smaller depth error
  (0.54 m vs 7.9 m at 30 m, 30 deg nodes, 0.5 px matching error ASSUMED). A relative yaw error
  of 0.2 deg (ASSUMED) leaves 4.2x; the full gain needs 0.06 deg (0.023 deg for 11.6 deg
  nodes). Closed form checked by Monte Carlo (0.54 m both). Flat-ground monocular ranging is
  2.5x worse from 0.6 m than from 1.5 m mounting height.
- **H3 bandwidth and compute** (MEASURED bytes, ASSUMED budget): 491 kbit/s per node vs
  415 Mbit/s per raw camera (845x). Eight nodes load one T1S segment to 39 %; the payload limit
  is 5,162 B per frame, so objects plus the 6,483 B occupancy grid do not fit. A 115.2 kbaud
  UART carries 384 B per frame at 30 Hz. DNN work is moved, not removed: 34 nodes run
  1,061 GFLOPs/s in total against 1,077 GFLOPs/s for 6 cameras at 1280 px.
- **H4 degradation** (derived geometry): one failed camera opens a 52 deg blind sector. The
  34-node layout has no blind direction after one failure and P < 0.001 up to three. Common
  causes: one bus segment with contiguous wiring blinds 104 deg, interleaved wiring 0 deg. In
  the simulator, 4 random failures cut the 6-camera near-field coverage from 0.26 to 0.09 and
  the 34-node layout from 0.25 to 0.23; dirt on low sensors (ASSUMED) takes `nodes_24` from
  0.24 to 0.00.
- **H5 wiring** (derived, prices ASSUMED): 34 nodes need 5 central ports and 38 m of single
  pair; 6 cameras 6 ports and 14 m of high-speed cable; the full rig 12 ports and 31.5 m.
- **H6 occlusion** (derived, scene ASSUMED): pedestrian emerging between parked cars on a
  collision course. First sight at 8.8 m (30 km/h) and 14.2 m (50 km/h) from the roof camera.
  The best viewpoint on the car gains 0.54 m and 0.49 m of travel; impact speed 13.2 -> 9.5
  km/h and 37.1 -> 36.1 km/h. With 0.2 s latency and 8 m/s^2 the car stops at 30 km/h from
  every viewpoint. Bumper-height nodes cannot look over parked cars.
- **H7 cost and power**: Section 5.5. Power is lower for nodes in every case considered.
- **H8 latency** (SOURCED + ASSUMED): mean information age 63 ms (node, 30 Hz) vs 86 ms
  (conventional pipeline, 12 Hz, MEASURED 27 ms + 7 ms on the laptop). At 30 Hz the node has
  4.5 ms of margin with 23.84 ms inference [2] and none with 29 ms [3]. PLCA worst-case bus
  wait for 8 nodes: 11.5 ms (derived).
- **D2 failure rate** (ASSUMED FIT): 34 nodes give 5.7x the repair rate of 6 cameras. Under
  independence the probability of a camera blind sector per year is orders of magnitude lower.
- **D3 sync and calibration** (derived): free-running 30 Hz nodes are up to 33 ms apart, 0.46 m
  at 50 km/h relative speed; a 0.5 m association gate needs under 36 ms at 50 km/h and under
  7 ms for oncoming traffic at 130 km/h. 34 nodes mean 204 extrinsic parameters, 148
  overlapping pairs and 4 lens variants.

### 5.7 Simulator (MEASURED by `sim/run_mc.py`; LiDAR, radar and dirt models ASSUMED)
Forward range with P >= 0.9 in one frame (pedestrian, free field): 6 cameras 18 m, 18-node
layout 21 m, 34-node layout 30 m, 55-node layout 41 m, 20 nodes + 5 radars 34 m, full rig 67 m
(set by the assumed LiDAR). Mean detection probability in the urban near field with occluders:
6 cameras 0.46, 34 nodes 0.41, 55 nodes 0.50, full rig 0.77. The simulator agrees with the
analytic ranking and adds that the LiDAR, not the cameras, carries the rig's near-field
coverage: its worst single failure drops coverage from 0.78 to 0.34.

## 6. Verdict

> Superseded in part on 2026-11-30, see `PROGRESS.md` (entries "P2 and P4 in the layout verdict" and "layout check
> at an equal FP budget per vehicle"): "18 nodes equal 6 cameras" holds only under the relative criterion below;
> against Autoware's detector and the absolute criterion chosen in M06 decision D4 (X = 0), no node layout is
> consistent with today's node models, also at an equal false-positive budget per vehicle (the best, emulated node
> model's plateau is above the target up to 22 nodes, but the layout then needs 2.0 to 2.6 times the nodes).
> Rewording pending (author).

Many nodes pay off when (1) the ODD is urban, up to about 50 km/h; (2) low central bandwidth
and compute, lower power and tolerance to single failures are valued; (3) lenses are chosen per
sector so that the pixels-on-target requirement is met. In that case 18 nodes equal 6 cameras
on the stated requirement at about equal assumed cost, 45 % of the power and 0.4 % of the
bandwidth; 34 nodes add full single-failure tolerance at about twice the cost.

They do not pay off (1) on the highway with cameras alone; (2) on cost alone at 50 USD per
node with redundancy; (3) if nodes must be mounted low; (4) if a large central model is
allowed, because a strong detector extracts more from the same pixels; (5) for occlusion
handling, where a car is too narrow to give useful viewpoint diversity.

## 7. Threats to validity

1. **Requirements are assumed.** Node counts scale directly with the required range and with
   the choice between 50 % and 90 % per-frame recall.
2. **Weak reference.** The reference is YOLO11n at 1280 px with COCO weights. A production
   stack would use a larger, fine-tuned model and temporal fusion. (Addressed 2026-11-30 for pedestrians: Autoware's
   YOLOX-s+ as the reference, `analytic/p2_curve_swap.py`; see `PROGRESS.md`. Temporal fusion still missing.)
3. **Emulated nodes.** Downsampled high-quality images, no real optics, sensor noise, motion
   blur or ISP; int8 by ONNX Runtime, not ST Edge AI; latency and power from vendor sources.
4. **Small data.** nuScenes mini (10 scenes), one KITTI drive.
5. **2D detection only.** No 3D localisation, tracking or planning; object-level fusion is
   modelled as independent looks in the simulator, which is optimistic.
6. **Viewpoints.** Dataset emulation re-splits roof-camera views. Bumper-height views, parallax
   between nodes and real overlap regions are untested (CARLA phase).
7. **Prices, FIT rates, dirt, LiDAR and radar detection probabilities** are placeholders.
8. **Matching criterion.** IoU 0.3 against projected cuboids; IoU 0.5 lowers vehicle relative
   recall for 11.6 deg nodes from 0.93 to 0.77 at 10-40 m.
9. **Plateau below 1.** About a quarter of fully visible objects are missed even with ample
   pixels by all YOLO11n variants; h50 and h90 describe where pixels stop being the limit, not
   absolute safety.

## 8. Reproduction

See `README.md`. GPU use MEASURED: YOLO11n runs peak at 97 MiB of torch memory, the
three-detector run at 526 MiB. Results in `results/`, logs of the analytic scripts in
`results/analytic/*.log`, simulator logs in `results/sim/run_*.log`.

## 9. Fusion levels: what to process on the node and what centrally (added 16 Nov 2026)

### 9.1 Question and set-up

The promotors asked how perception changes between two ends: nodes that send only object lists, which
the central unit merges (late fusion), and the conventional Autoware approach, where the central unit
fuses camera ROIs with LiDAR data. Everything in between counts too, for camera, LiDAR and radar and
their combinations. The testbench in `fusion/` describes every architecture as **what each sensor
sends over its link** plus **which fusion operator runs centrally**, and scores it on real nuScenes
mini data [1]: 404 keyframes, 10 scenes, 9,940 vehicles and pedestrians within 50 m (MEASURED,
`fusion/data.py`). Autoware itself is not run; its fusion nodes are reimplemented in simplified
Python after their documentation [13].

Two things are kept apart because together they set the result. **Where processing runs** limits the
model: the node runs YOLO11n int8 at 256 px (`n1`: one node per camera, `t116`: twelve 11.6 deg
nodes per camera), the central unit runs YOLO11n at 1280 px on the JPEG. **What crosses the link**
decides which fusion operator is possible:

| Level | Camera | LiDAR | Radar |
|---|---|---|---|
| L0 raw | JPEG to the central detector | full sweep | (raw ADC data not in nuScenes) |
| L1 preprocessed | | obstacle points (ground removed) | radar point cloud |
| L2 features | 2D ROIs from the nodes, or a 3-class node mask (`L2mask`) | clusters as point sets | |
| L3 objects | 3D objects lifted on the node | fitted boxes | clustered objects |

Central operators (Autoware name in brackets [13]): `late` merges object lists by covariance-weighted
association (object_association_merger); `roicluster` / `roiobj` label LiDAR clusters or boxes with the
camera ROI they overlap (roi_cluster_fusion / roi_detected_object_fusion); `roidepth` takes the range
of a camera ROI from the LiDAR points inside it (roi_pointcloud_fusion); `paint` paints LiDAR points
with the node mask class and clusters each class separately (pointpainting_fusion [15], with clustering
instead of a learned detector); `radar_attach` gives objects a radar velocity
(radar_fusion_to_detected_object); `radar_roi` gives a camera ROI the range and velocity of a radar
point in its frustum (after CenterFusion [16]). LiDAR detection is classical: ground removal,
Euclidean clusters, L-shape boxes [14], size-based class. Metrics: class-agnostic recall within
2 m + 5 % of range (the gate of the earlier evaluator), class-aware recall and precision, recall within
1 m (localisation), nuScenes-style mAP over vehicle and pedestrian [1], and 95 % intervals from a
bootstrap over the 10 scenes. Bandwidth uses ASSUMED byte layouts and MEASURED counts at the nuScenes
rates (camera 12 Hz, LiDAR 20 Hz, radar 13 Hz [1]).

Self-tests (MEASURED, `run_fusion.py --selftest`): ground truth fed as detections scores recall,
precision and mAP 1.000; re-projected ground truth matches the cached 2D boxes at median IoU 1.000;
LiDAR points inside ground-truth boxes equal the annotated count (median ratio 1.00); radar radial
velocity on moving objects is within 0.29 m/s (median) of the ground truth.

### 9.2 Results (MEASURED, `fusion/run_fusion.py`, `fusion/interfaces.py`)

| Architecture | Camera / LiDAR / radar level | Link Mbit/s | Node DNN GFLOPs/s | Recall [95 % CI] | Class-aware recall / precision | Recall within 1 m | mAP |
|---|---|---|---|---|---|---|---|
| `C[full1280]` | L0 / - / - | 102.68 | 0 | 0.31 [0.23, 0.38] | 0.31 / 0.55 | 0.13 | 0.057 |
| `C[n1]` | L3 / - / - | 0.02 | 75 | 0.19 [0.13, 0.24] | 0.19 / 0.66 | 0.10 | 0.030 |
| `C[t116]` | L3 / - / - | 0.18 | 899 | 0.28 [0.18, 0.36] | 0.27 / 0.37 | 0.07 | 0.033 |
| `L` | - / L3 / - | 0.20 | 0 | 0.58 [0.56, 0.61] | 0.22 / 0.29 | 0.30 | 0.032 |
| `R` | - / - / L3 | 0.14 | 0 | 0.52 [0.46, 0.59] | 0.00 / - | 0.11 | 0.000 |
| `CL_late[full1280]` | L0 / L3 / - | 102.88 | 0 | 0.68 [0.65, 0.71] | 0.42 / 0.35 | 0.35 | 0.083 |
| `CL_late[t116]` | L3 / L3 / - | 0.39 | 899 | 0.68 [0.65, 0.71] | 0.41 / 0.29 | 0.33 | 0.067 |
| `CL_roicluster[full1280]` | L0 / L2 / - | 122.84 | 0 | 0.58 [0.56, 0.61] | 0.26 / 0.83 | 0.32 | 0.081 |
| `CL_roiobj[t116]` | L2 / L3 / - | 0.37 | 899 | 0.58 [0.56, 0.61] | 0.22 / 0.62 | 0.32 | 0.035 |
| `CL_roidepth[full1280]` | L0 / L1 / - | 123.37 | 0 | 0.69 [0.66, 0.73] | 0.44 / 0.74 | 0.40 | 0.189 |
| `CL_roidepth[t116]` | L2 / L1 / - | 20.86 | 899 | 0.70 [0.66, 0.74] | 0.44 / 0.59 | 0.39 | 0.148 |
| `CL_roidepth[n1]` | L2 / L1 / - | 20.71 | 75 | 0.63 [0.60, 0.65] | 0.24 / 0.84 | 0.35 | 0.076 |
| `CL_paint[t116]` | L2mask / L1 / - | 21.25 | 3049 | 0.69 [0.64, 0.73] | 0.50 / 0.55 | 0.43 | 0.201 |
| `CL_paint[n1]` | L2mask / L1 / - | 20.73 | 125 | 0.65 [0.62, 0.68] | 0.31 / 0.39 | 0.36 | 0.055 |
| `CR_roi[full1280]` | L0 / - / L1 | 103.01 | 0 | 0.33 [0.24, 0.41] | 0.32 / 0.58 | 0.17 | 0.069 |
| `CLR_late[t116]` | L3 / L3 / L3 | 0.52 | 899 | 0.71 [0.67, 0.75] | 0.42 / 0.30 | 0.33 | 0.067 |
| `CLR_autoware[full1280]` | L0 / L2 / L1 | 123.17 | 0 | 0.58 [0.56, 0.61] | 0.26 / 0.83 | 0.32 | 0.081 |
| `CLR_mid[t116]` | L2 / L1 / L1 | 21.19 | 899 | 0.70 [0.66, 0.74] | 0.44 / 0.59 | 0.39 | 0.148 |

All 38 rows are in `results/fusion/summary.csv` and `costs.csv`; figures `figures/fusion_pareto.png`,
`fusion_range_heatmap.png` and `fusion_sensitivity.png`. The camera link at L0 is JPEG (178 kB per
image, MEASURED); raw RGB would be 2,488 Mbit/s (Section 5.6).

What the numbers say (all MEASURED):

1. **Object lists are enough to see things, not to place them.** Late fusion of node object lists
   (`CL_late[t116]`, 0.39 Mbit/s) finds as many objects as the best mid-level routes (class-agnostic
   recall 0.68 vs 0.69 to 0.70; class-aware recall of ROI depth minus late +0.03, interval
   [-0.05, +0.08], not significant). It loses on localisation and precision: recall within 1 m is
   0.057 lower than ROI depth ([0.042, 0.069]) and 0.10 lower than paint ([0.06, 0.15]), class-aware
   precision is 0.29 against 0.55 to 0.84, and mAP is 0.067 against 0.148 to 0.201. A camera object
   carries a flat-ground range with metres of error (`M02_autoware_nuscenes_replay/docs/03_error_budget.md`);
   once only the object is sent, the LiDAR can no longer correct that range per ROI.
2. **The cheapest mid level that recovers it is "camera ROIs from the nodes + LiDAR obstacle points".**
   ROI depth with node ROIs (`CL_roidepth[t116]`) reaches mAP 0.148 against 0.189 with the central
   detector, at 21 instead of 123 Mbit/s, with equal class-aware recall (difference -0.002,
   [-0.031, +0.025]). The camera side stays fully on the nodes; the LiDAR has to send its obstacle
   points (20.7 Mbit/s). Sending LiDAR clusters as point sets saves almost nothing (20.2 Mbit/s):
   nearly every obstacle point lies in a cluster.
3. **Masks from the nodes are the best single route, but cost node compute.** Painting the LiDAR
   points with 12-node masks (`CL_paint[t116]`) gives the highest mAP (0.201), class-aware recall
   (0.50; +0.055 over central ROI depth, [0.003, 0.101]) and recall at 0 to 10 m (0.98 vs 0.59 for
   LiDAR alone: class-wise clustering splits crowds that Euclidean clustering merges). A 3-class mask
   costs only 53 to 65 B per node message, but 72 SegFormer-B0 nodes need 3,049 GFLOPs/s, about three
   times the central 1280 px detector (1,077 GFLOPs/s). With one node per camera the masks are too
   coarse (mAP 0.055).
4. **The Autoware-style ROI-to-cluster route is the weakest combination here.** `roicluster` has the
   best class-aware precision (0.83) but class-aware recall 0.26, 0.17 below late fusion
   ([0.13, 0.20]), and pedestrian AP near zero. A camera ROI only labels a cluster that matches it,
   and classical clustering merges people and parked cars. This row depends most on the LiDAR
   detector; a learned detector (CenterPoint, Autoware's default) would change the ranking here most.
5. **Node resolution matters as much as the fusion level.** With one 256 px node per camera, ROI depth
   drops to class-aware recall 0.24 (0.20 below twelve nodes, [0.12, 0.26]). Fusion cannot add
   objects that the camera never detected.
6. **Radar adds velocity, little else.** Radar velocity reaches 41 to 62 % of the matched objects
   (mean velocity error 0.8 to 1.2 m/s for vehicles, radial component only). `radar_roi` raises
   camera mAP from 0.057 to 0.069; the ARS408 points are too sparse to replace LiDAR depth.

### 9.3 Robustness (MEASURED, `fusion/sensitivity.py`, change in mAP)

| Condition | Late (`CL_late[t116]`) | ROI depth (`CL_roidepth[t116]`) | Paint (`CL_paint[t116]`) | ROI cluster (`CL_roicluster[full1280]`) |
|---|---|---|---|---|
| camera yaw error 0.2 / 0.5 / 1.0 deg | -0.000 / -0.000 / -0.001 | -0.002 / -0.013 / -0.036 | +0.001 / -0.014 / -0.042 | -0.005 / -0.010 / -0.015 |
| 16 / 8 LiDAR beams | -0.017 / -0.023 | -0.046 / -0.079 | -0.069 / -0.143 | -0.043 / -0.069 |
| LiDAR fails | -0.034 (falls back to the cameras) | -0.115 (falls back to the cameras) | -0.201 (nothing left) | -0.081 (nothing left) |
| cameras fail | -0.034 (falls back to the LiDAR) | -0.148 | -0.201 | -0.081 |

Mid-level fusion gains the most and loses the most. It needs a camera-to-LiDAR calibration better than
about 0.5 deg (ASSUMED error range; the nominal 0.2 deg costs almost nothing), and it degrades faster
with a cheaper LiDAR. Late fusion barely notices calibration error and degrades to the surviving
sensor. When the LiDAR is gone, ROI depth falls back to camera-only objects, while paint and
ROI-cluster fusion keep nothing. When the cameras are gone, every mid-level route loses its classified
objects and keeps only unknown LiDAR objects; late fusion keeps the LiDAR size-based classes. Three
radar sweeps or a radar failure change mAP by at most 0.002.

### 9.4 What this means for the smart sensor node

- If nodes may only send objects (about 50 B per frame), the system finds about as many objects but
  localises them worse: here between a third and a half of the mAP of the best mid levels, because the
  LiDAR can no longer fix the camera range.
- The promising split is **camera ROIs (or a coarse mask) from the nodes, depth from a LiDAR (or
  another range sensor), fused centrally**: 0.2 to 0.6 Mbit/s for the camera side instead of
  103 Mbit/s of JPEG, at 78 % of the central-detector mAP with ROIs and 106 % with 12-node masks. The
  LiDAR link (21 Mbit/s) then dominates the bandwidth.
- Mid-level fusion moves the safety argument to calibration and to the LiDAR: it needs a fallback path
  (ROI depth falls back to flat-ground camera objects) and an online extrinsic check.

### 9.5 Representativeness (read before quoting any number)

Results are **relative** comparisons, not the performance of a modern SDV:
- **Dated sensors**: one 32-beam LiDAR (modern cars use 64 to 128 beams or several units), so the LiDAR
  rows are underestimated; the ARS408 radar is sparse and pre-clustered, so the radar rows are
  underestimated and raw radar cannot be tested.
- **Not real Autoware**: simplified reimplementations, and classical LiDAR clustering instead of
  CenterPoint. Absolute scores are far below published nuScenes results for learned detectors
  (CenterPoint, LiDAR only: test mAP 0.580 [17]; CenterFusion, camera + radar: 0.326 [16]; both over
  10 classes with class-specific ranges, so not directly comparable). This favours camera-heavy
  routes and penalises `roicluster` most.
- **Node positions**: the emulated nodes sit at the roof camera positions, not in the body or bumpers.
- **Small, urban sample**: 10 scenes (Boston, Singapore). Two parameters were chosen on a quarter of the
  evaluation frames (LiDAR ground margin, ROI association threshold; documented in the code), which
  is mildly optimistic for the LiDAR-based rows.
- **Single frame**: no tracking; velocity comes only from radar.
- Within each comparison the same edge detectors are used on both sides, so differences isolate the
  fusion level.

Future work to raise fidelity (not done): real Autoware perception nodes on the existing bags, a
modern-sensor dataset with 4D radar, CARLA with sensors at real node positions.

### 9.6 Reproduction

Full run order, runtimes, file roles and conventions: `fusion/README.md`. In short:

`python fusion/data.py` (index), `fusion/edge_seg.py` (node masks; GPU, 9.2 min, peak 60 MiB
MEASURED), `fusion/run_fusion.py` (38 architectures, about 4 min CPU), `fusion/interfaces.py` (costs),
`fusion/sensitivity.py` (9 conditions, about 40 min CPU), `fusion/export_model.py` (per-architecture
detection and error tables for `sim/`: `results/fusion/fusion_model.json`) and `fusion/figures.py`.

## 11. Autoware-complete edge preprocessing and computational scaling (added 16 Nov 2026)

Web version with interactive scaling: https://claude.ai/artifact/UUfXW5i9FJfQyq4bH1fs93 (private until shared; source `figures/fusion_report.html`, built by `fusion/build_report.py` from the result files).

Each design below delivers every perception input Autoware planning uses [13]: objects with velocity, obstacle information, free space and traffic-light state. B0 conventional (JPEG to a central detector, raw LiDAR, radar points); B1 node ROIs + free-space columns, LiDAR obstacle points, radar points; B2 node objects + unknown obstacles + free-space columns, LiDAR boxes + polar free space, radar objects; B3 camera nodes and radar only. New measurements: detections on all 14,008 camera images (12 Hz), a constant-velocity tracker (`fusion/tracker.py`, self-test: vehicle velocity error 0.12 m/s on interpolated ground truth), node free space from 19-class SegFormer-B0 masks and LiDAR free space (`fusion/freespace.py`), all scored by `fusion/bundles.py` (MEASURED).

| Design | Link Mbit/s | Node DNN GFLOPs/s | Central DNN GFLOPs/s | Tracked mAP | Velocity error m/s | Non-trained obstacles seen / precision | False-free | Free-space coverage |
|---|---|---|---|---|---|---|---|---|
| `B0[full1280]` | 123.71 | 0 | 1077 | 0.212 | 1.10 | 0.51 / 0.21 | 0.057 | 0.91 |
| `B1[t116]` | 21.75 | 3948 | 0 | 0.152 | 1.23 | 0.52 / 0.20 | 0.161 | 0.88 |
| `B1[n1]` | 21.09 | 200 | 0 | 0.123 | 1.09 | 0.49 / 0.20 | 0.197 | 0.89 |
| `B2[t116]` | 1.57 | 3948 | 0 | 0.061 | 1.40 | 0.81 / 0.07 | 0.149 | 0.82 |
| `B2[n1]` | 0.60 | 200 | 0 | 0.042 | 1.25 | 0.67 / 0.16 | 0.201 | 0.87 |
| `B3[t116]` | 1.25 | 3948 | 0 | 0.062 | 1.80 | 0.65 / 0.07 | 0.226 | 0.58 |
| `B3[n1]` | 0.28 | 200 | 0 | 0.048 | 1.45 | 0.38 / 0.22 | 0.308 | 0.74 |

Velocity error and tracked mAP over 2,342 steps; obstacles and free space at the 404 keyframes. The node DNN load includes SegFormer-B0 for the free-space columns on every node.

Findings (MEASURED):
1. B1 keeps 72% of the conventional tracked mAP while the camera links drop from 103 to 0.72 Mbit/s and the central camera DNN disappears. The LiDAR obstacle points (20.7 Mbit/s) then dominate the bandwidth.
2. Object-list designs keep 29% (B2) and 29% (B3) of the tracked mAP. Their extra obstacle coverage (non-trained obstacles seen 81% in B2) comes from node boundary blobs at 293 reports per frame with precision 0.07 (B0: 81 and 0.21), so it is coverage bought with false alarms.
3. Node free space is less safe: object footprints wrongly free 16.1% (B1) to 22.6% (B3) against 5.7% for the LiDAR polar ray-cast (B0). The ray-cast reference itself leaks 7.4 % on sparsely hit objects (0.4 % above 100 LiDAR points).
4. Traffic lights (analytic, `fusion/traffic_lights.py`, sizes ASSUMED): small nodes cannot read them (n1: 2.4 px on a head at 25 m; t116 sees lights only beyond 69 m). The central crop works from 10 to 37 m; a dedicated 12 deg node from 17 to 36 m, with only 2.4 m lateral reach at the 23 m stopping distance.

Computational scaling (`fusion/scaling.py`; detector and segmenter cost per pixel MEASURED, Jetson AGX Orin 64GB [18] at ASSUMED 30 % utilisation, modern rig = Hyperion 9 sensor counts [19] with ASSUMED 8 Mpx and 30 Hz):

| Rig | Level | Central DNN, share of one Orin | Camera ingest GB/s | Camera link Mbit/s | LiDAR link Mbit/s | Node DNN GFLOPs/s | Nodes at equal pixels |
|---|---|---|---|---|---|---|---|
| nuScenes rig (6 x 1.44 Mpx, 1 LiDAR) | L0 | 2.0 % | 0.31 | 1244.2 | 65.9 | 0 | 0 |
| nuScenes rig (6 x 1.44 Mpx, 1 LiDAR) | L2 | 0.0 % | 0.00 | 0.3 | 20.7 | 1645 | 132 |
| nuScenes rig (6 x 1.44 Mpx, 1 LiDAR) | L2m | 0.0 % | 0.00 | 1.8 | 20.7 | 5583 | 132 |
| nuScenes rig (6 x 1.44 Mpx, 1 LiDAR) | L3 | 0.0 % | 0.00 | 0.3 | 0.3 | 1645 | 132 |
| nuScenes rig (6 x 1.44 Mpx, 1 LiDAR) | L3c | 0.0 % | 0.00 | 1.1 | 0.0 | 7228 | 132 |
| modern rig (14 x 8 Mpx, 3 LiDARs) | L0 | 66.1 % | 10.08 | 40320.0 | 921.6 | 0 | 0 |
| modern rig (14 x 8 Mpx, 3 LiDARs) | L2 | 0.0 % | 0.00 | 6.9 | 289.4 | 53320 | 1709 |
| modern rig (14 x 8 Mpx, 3 LiDARs) | L2m | 0.0 % | 0.00 | 59.5 | 289.4 | 180936 | 1709 |
| modern rig (14 x 8 Mpx, 3 LiDARs) | L3 | 0.0 % | 0.00 | 7.0 | 0.5 | 53320 | 1709 |
| modern rig (14 x 8 Mpx, 3 LiDARs) | L3c | 0.0 % | 0.00 | 33.2 | 0.0 | 234256 | 1709 |

The central DNN load and the camera ingest scale with pixels only when raw data goes central. With node preprocessing they fall to zero and the central load follows objects and LiDAR points. The DNN work is moved, not removed: the same pixels on target need 1709 nodes of 256 x 256 px for the modern rig.

Reproduction: steps 7 to 12 of the run order in `fusion/README.md`.

Trade-offs: links and central compute go down; node count, node power and coupling to node firmware go up. Mid-level fusion needs camera-to-LiDAR calibration within about 0.5 deg, and painting has no fallback when the LiDAR fails (Section 9.3). Raw data is no longer available centrally for new methods. Localization was not tested (ground-truth pose) and closed-loop driving is left to the CARLA study. Representativeness as in Section 9.5.

## 10. References

[1] H. Caesar et al., "nuScenes: A multimodal dataset for autonomous driving," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2020. arXiv:1903.11027.

[2] STMicroelectronics, "Yolov8n object detection quantized," STM32 model zoo model card. [Online]. Available: https://huggingface.co/STMicroelectronics/yolov8n (accessed Nov. 9, 2026).

[3] Ultralytics, "STMicroelectronics runs Ultralytics YOLO on an MCU at just 9.4 mJ per inference," Jun. 23, 2025. [Online]. Available: https://www.ultralytics.com/customers/embedded-vision-ai-with-ultralytics-yolo-and-stmicroelectronics-mcu (accessed Nov. 9, 2026).

[4] L. Capogrosso, P. Bonazzi, and M. Magno, "Performance analysis of edge and in-sensor AI processors: A comparative review," arXiv:2603.08725, 2026.

[5] Velodyne LiDAR, "HDL-32E datasheet." [Online]. Available: https://platformselect.autonomoustuff.com/wp-content/uploads/2019/05/HDL-32E_Datasheet_whitelabel.pdf (accessed Nov. 9, 2026).

[6] STMicroelectronics, "STM32N6: Our very own NPU in the most powerful STM32 to inaugurate a new era of computing," ST blog. [Online]. Available: https://blog.st.com/stm32n6/ (accessed Nov. 9, 2026).

[7] IEEE Standard for Ethernet, Amendment 5: Physical Layers Specifications and Management Parameters for 10 Mb/s Operation and Associated Power Delivery over a Single Balanced Pair of Conductors, IEEE Std 802.3cg-2019, 2019.

[8] Granite River Labs, "Next-gen 10BASE-T1S automotive Ethernet," technical blog, Feb. 27, 2025. [Online]. Available: https://www.graniteriverlabs.com/en-us/technical-blog/next-gen-10base-t1s-automotive-ethernet (accessed Nov. 9, 2026).

[9] Thunder Said Energy, "LiDAR: costs and deflation," research note. [Online]. Available: https://thundersaidenergy.com/?p=71772 (accessed Nov. 9, 2026).

[10] NVIDIA, "nuScenes dataset," NCore conversion notes. [Online]. Available: https://nvidia.github.io/ncore/conversions/nuscenes/nuscenes.html (accessed Nov. 9, 2026).

[11] Road vehicles: Functional safety, Part 5: Product development at the hardware level, ISO 26262-5:2018, 2018.

[12] A. Geiger, P. Lenz, C. Stiller, and R. Urtasun, "Vision meets robotics: The KITTI dataset," Int. J. Robot. Res., vol. 32, no. 11, pp. 1231-1237, 2013.

[13] Autoware Foundation, "Autoware Universe documentation: perception packages (image_projection_based_fusion, euclidean_cluster, shape_estimation, object_merger, radar_fusion_to_detected_object)." [Online]. Available: https://autowarefoundation.github.io/autoware_universe/main/ (accessed Nov. 16, 2026).

[14] X. Zhang, W. Xu, C. Dong, and J. M. Dolan, "Efficient L-shape fitting for vehicle detection using laser scanners," in Proc. IEEE Intell. Veh. Symp. (IV), 2017, pp. 54-59.

[15] S. Vora, A. H. Lang, B. Helou, and O. Beijbom, "PointPainting: Sequential fusion for 3D object detection," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2020, pp. 4604-4612.

[16] R. Nabati and H. Qi, "CenterFusion: Center-based radar and camera fusion for 3D object detection," in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), 2021, pp. 1527-1536.

[17] T. Yin, X. Zhou, and P. Krähenbühl, "Center-based 3D object detection and tracking," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2021, pp. 11784-11793.
