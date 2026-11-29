# CARLA tests of the node layouts: setup and pilot results

Status 2026-11-19. Pilot only (one seed per cell); the matrix has not run. Every number is labelled
**MEASURED** (from a run in this folder), **SOURCED** (from a standard or dataset, with reference) or **ASSUMED**
(a chosen value). Detailed day-by-day log: `PROGRESS.md`. Fixed test design: `PREREGISTRATION.md`.

## 1. Question and approach

Can many cheap low-resolution camera nodes replace the nuScenes 6-camera suite without losing perception or
driving performance? The placement study (`../placement/`) answered this geometrically and with a Monte Carlo
model. The CARLA tests check it with rendered images, a real detector and a real driving stack, always paired
against the nuScenes rig (REF) on the same car, the same trajectories and the same seeds.

Three tiers, each closer to driving:

| Tier | What runs | What it answers | Script |
|---|---|---|---|
| 1 Open loop | Scripted, identical trajectories; every setup's cameras rendered; YOLO11n offline | When and at what distance each setup first confirms a target | `run_open_loop.py`, `detect_offline.py`, `metrics.py` |
| 2 Closed-loop AEB | Same scenarios; one shared rule-based emergency brake driven by each setup's detections | Does the earlier or later detection change the collision outcome | `run_aeb.py` |
| 3 Autoware | Autoware 0.52 drives a route with traffic; camera boxes per setup feed its fusion | Does the setup change end-to-end driving | `../carla_autoware/tools/run_one.sh` |

## 2. Simulator setup

- CARLA 0.9.16, Town01, synchronous mode. Tier 1 and 2 tick 1/60 s; the Autoware stack ticks 0.05 s (MEASURED settings).
- Every episode starts a fresh CARLA process, because `reload_world` crashed the server twice (MEASURED).
- Ego: `vehicle.toyota.prius`; its CARLA box equals the mesh (4.514 x 2.007 x 1.525 m, MEASURED), so the ego frame
  used by the layout files is confirmed.
- Render quality: Epic for the first Tier 1 pilot, Low for Tier 2, Tier 3 and the night runs (Section 6.3 shows Low is acceptable).
- Determinism: all actors move kinematically through `apply_batch_sync` before each tick. Two renders of the same
  episode give identical poses, boxes and times (difference 0, MEASURED).

## 3. Setups compared (arms)

| Arm | Cameras | Detector input | Rate |
|---|---|---|---|
| REF (baseline) | nuScenes 6 cameras, 1600x900, nuScenes poses moved to the Prius roof | YOLO11n at 1280 px (also a 1600 px row) | 30 Hz (user decision, amendment A0; nuScenes records at 12 Hz [SOURCED, nuScenes]) |
| C90 | 35 nodes in 7 pods (`C90_mixed_native_sides.yaml`) | YOLO11n at 256 px per crop | 30 Hz |
| C | 25 nodes, the cost variant (`C_mixed.yaml`) | same | 30 Hz |
| Cb | 25 crops on 15 modules, crops taken in turn (`Cb_mixed_multicrop.yaml`) | same | 10 to 15 Hz per crop |

Tier 3 adds GT (Autoware gets perfect objects; upper bound), REF-real (Autoware's own YOLOX on rendered 800x450
images, the original baseline path) and the emulated arms (Section 5.3).

Same for every arm: detector weights and thresholds (confidence 0.25, NMS IoU 0.7), LiDAR, radars, controller,
Autoware parameters.

Wide nodes are rendered through an equisolid lens model, not a plain pinhole: a 120 deg pinhole made off-axis
targets 1.8x too tall (30.5 vs 16.9 px, MEASURED).

## 4. Scenarios

Catalogue S1 to S10, each aimed at a known weak spot (full table in `PREREGISTRATION.md`):

| ID | Scenario | Stresses |
|---|---|---|
| S0 | Empty road, no actors | False detections (trees, flicker) |
| S1 | Pedestrian steps out between parked cars (Euro NCAP CPNC style) | Occlusion, near field |
| S2 | Cyclist crossing | Side diagonals |
| S3 | Junction departure, car crossing; requirement 104.2 m (AASHTO B1, 7.5 s at 50 km/h) | Side range |
| S4 | Left turn across oncoming traffic | Forward-left band |
| S5 | Motorcycle closing in the adjacent lane (ISO 17387) | Rear and blind spot |
| S6 | Child 1 m in front of or behind the car | Bonnet and roof blind zones |
| S7 | Pedestrian crossing several node seams | Seam continuity |
| S8 | Truck or bus alongside, cut-in | Large objects in narrow crops |
| S9 | Oblique approach at 35 to 55 deg | Diagonals |
| S10 | Stationary or braking lead car at 50 km/h | Sanity check |

Implemented and piloted so far: S0, S1, S3, S10.

## 5. How each tier measures

### 5.1 Tier 1 (open loop)
- Ground truth: the instance-segmentation box of the target in each camera (the visible part).
- Visible: mask box at least 4 px high and at least 25 % of the target's full height (ASSUMED, amendment A2).
- Match: same class group and IoU >= 0.3 (parent study rule).
- A setup detects a target in a frame if any of its cameras matches it. It confirms after 3 consecutive detections at its own rate.
- Primary metric: distance at first confirmation minus the scenario's requirement distance.

### 5.2 Tier 2 (AEB)
- The ego cruises at the scenario speed.
- A track is confirmed after 3 detections within 3 frame periods of the observing camera, using each image's capture time.
- The ego brakes when a confirmed object is inside the corridor and within the stopping distance.
- Corridor: ego half width + 0.5 m = 1.445 m (ASSUMED).
- Brake latency: 0.5 s (ASSUMED).
- Deceleration: 6 m/s^2 (ASSUMED).
- Detections inside the ego footprint are dropped, because the windscreen node saw the car's own bonnet as a car.
- Outcomes: collision, impact speed, minimum TTC.

### 5.3 Tier 3 (Autoware)
**Stack:**
- Autoware 0.52 in Docker (`nodeplace` container).
- LiDAR CenterPoint, radar and the fusion chain are unchanged.
- Speed cap raised to 8.33 m/s, the Town01 limit (overlay file).
- Route A: about 1.0 km in Town01, 20 vehicles and 10 walkers, seed 0.

**Node arms (no camera rendering in the loop):** `tools/node_roi_emulator.py` publishes camera boxes (ROIs) for each pod.
- Inputs: CARLA ground truth, ray-cast visibility, and detection probability from pixel height.
- Detection probability currently uses the nuScenes recall curves. The CARLA curve fit from Tier 1 was rejected as degenerate on the pilot data (MEASURED).
- Each pod is one virtual camera with its own `camera_info` and TF frame.

**REF is run twice, emulated and real.** The gap between REF-real and REF-emu is the emulator's bias. It will be reported next to every Tier 3 claim.

**Validity:** a run counts only if no Autoware process died. The first C90-emu run failed this check: the fusion node crashed on 7 inputs, and that is now fixed.

## 6. Pilot results

### 6.1 Tier 1, one seed (2026-11-18, Epic)
- **S1, pedestrian behind a van, 50 km/h:** REF, C90 and C confirm 0.2 s after the pedestrian steps out, at 11.7 m. Cb confirms 0.57 s after, 5.1 m later than REF, because of its crop rate (MEASURED).
- **S3, crossing car with a van at the corner:** first confirmation per setup (MEASURED):

  | Setup | First confirmation |
  |---|---|
  | REF at 1600 px | 50.7 m |
  | C90 | 32.0 m |
  | C | 27.5 m |
  | REF at 1280 px | 26.2 m |
  | Cb | 15.1 m |

  The requirement is 104.2 m, so no setup meets it in this cell. With the van in place, the crossing car becomes visible only late, so placement matters more here than resolution.
- **Videos:** `videos/4_pilot_and_tests/pilot_2026-11-18/S1_v_kmh50_s0_highlight.mp4` and `videos/4_pilot_and_tests/pilot_2026-11-18/S3_corner_vanTrue_from_leftTrue_s0_highlight.mp4`, each with a full-length `video_full.mp4`.

### 6.2 Tier 2, S10 sanity check (stationary car, 50 km/h)
- **REF and C90:** brake at about 5.93 to 5.97 s and stop; minimum TTC 0.86 to 0.94 s (MEASURED). C, the 12 Hz REF variant and ground-truth perception also stop.
- **Cb:** brakes at 6.22 s and hits at 22 km/h (MEASURED). At 10 Hz it needs 0.3 s for 3 frames, where the requirement assumed 0.1 s.

### 6.3 Night pilot, 2026-11-19 01:27 to 04:21 (Low quality, one seed)
All results MEASURED; generated tables in `runs/night_pilot_summary.md`, raw log in `runs/night_pilot.log`.

**Tier 3, route A with traffic**

| Run | Valid | Outcome | Route completion | Driving score | MRMs | Sim s | Wall s | Real-time factor | VRAM peak GiB |
|---|---|---|---|---|---|---|---|---|---|
| C90-emu | yes | arrived | 1.0 | 1.0 | 5 | 385 | 1923 | 0.20 | 3.0 |
| REF-emu | yes | arrived | 1.0 | 1.0 | 6 | 431 | 2155 | 0.20 | 3.0 |
| GT | yes | arrived | 1.0 | 1.0 | 9 | 322 | 649 | 0.50 | 2.4 |
| REF-real | yes | arrived | 1.0 | 1.0 | 7 | 344 | 2744 | 0.125 | 4.4 |

**What the table shows:**
- All four arrived along the reference route without infractions.
- **Emergency stops (MRMs) are not caused by perception.** They are watchdog stops during simulator stalls, and they happen in GT too. The analysis will report them minus the GT count on the same route and seed.
- **One route is too easy to separate the setups.** The scenario episodes (S1 to S10) are where differences are expected.
- **Visible actors get detected less often in C90 than in REF.**
  - C90-emu: 11,479 of 30,289 visible actor-frames (0.38).
  - REF-emu: 16,696 of 38,697 (0.43).

  The traffic and run length differ between the two runs, so this is not a paired comparison.
- **Camera boxes rarely change Autoware's object labels.** Autoware's stock fusion labels an object only when the camera box and the projected LiDAR cluster overlap with IoU >= 0.65 (stock parameter file). The roof LiDAR sees a nearby car as a thin vertical band, which a full-object box rarely overlaps that much. In the C90-emu run, 8 samples counted 499 unlabelled objects, 6 cars, 2 trucks and 1 other. The other runs have no samples: the sampler was stopped when memory ran low.

**Tier 2, S1 (occluded adult pedestrian, 50 km/h)**

| Arm | Collision | Impact km/h | Brake command s |
|---|---|---|---|
| REF | yes | 47.8 | 8.87 |
| Cb | yes | 50.0 | 8.97 |
| C90 | yes | 50.0 | 9.07 |
| C | yes | 50.0 | 9.07 |

**Why S1 can't separate the setups yet:**
- Every setup collides.
- The pedestrian enters the corridor at about 8.85 s, when the bumper is about 6 m away (MEASURED from the logged poses).
- Stopping needs about 23 m: 0.5 s latency at 13.9 m/s, plus 13.9² / (2 x 6) (from the ASSUMED constants).
- So no perception can prevent this impact with a brake rule that waits for corridor entry. As configured, S1 at 50 km/h does not separate the setups.
- REF commanded the brake 0.2 s before C90 and C. This is one seed.

**Tier 1, S0 empty road: false detections at Low vs Epic**

| Quality | Arm | False detections per image | Share on vegetation | Confirmed false detections per image |
|---|---|---|---|---|
| Epic | C90 | 0.016 | 0.03 | 0.003 |
| Epic | REF 1280 px | 0.051 | 0.00 | 0.011 |
| Epic | REF 1600 px | 0.096 | 0.00 | 0.013 |
| Low | C90 | 0.026 | 0.01 | 0.006 |
| Low | REF 1280 px | 0.050 | 0.03 | 0.004 |
| Low | REF 1600 px | 0.058 | 0.02 | 0.006 |

- **Trees are not the problem.** Low quality does not raise false detections, and at most 3 % of the false boxes lie on vegetation.
- **What the tree flicker in the baseline video likely was:** Autoware's YOLOX at 800x450, not this detector.
- **Short-lived:** 89 to 93 % of the false tracks; the 3-frame confirmation removes most of them.

**Other night checks:**
- **Determinism:** a second render of S1 REF matches the first exactly. The night log printed a difference, but it came only from frame numbers and actor IDs that change with every CARLA start; the check is fixed.
- **Detection speed on the GPU:** REF 7,200 images in 190 s; C90 21,000 crops in 196 s (MEASURED).

### 6.4 Simulator artifacts from the baseline demo
- **Spurious radar points.** Root cause MEASURED:
  - CARLA scales the radar velocity of static returns with sensor tick / world tick;
  - an earlier sign change marked 92.7 % of static returns as moving.

  Fixed in the copy (radars fire every world tick, velocity sign +1, rigid-body ego-motion compensation): the spurious share is now 0.056 % (MEASURED). The radars are identical in every arm.
- **Flickering boxes on trees:** see S0 above. Not a material effect for YOLO11n.

## 7. Known limitations
- One seed per cell so far; no intervals yet.
- **Tier 3 boxes are emulated:**
  - the emulated box (a projected 3D box) is larger than a silhouette box, and it is not yet calibrated against the Tier 1 mask boxes;
  - the detection probability uses the nuScenes curves, not CARLA-fitted curves;
  - the REF-real minus REF-emu bias is not analysed yet.
- **Autoware runs slowly:** a real-time factor of 0.125 to 0.5 causes the watchdog stops. Each run takes 11 to 46 min of wall time, about 3x the planned 12 min.
- **CARLA domain gap and a COCO-trained detector:** absolute numbers do not carry over to real cameras; the paired differences are the result.
- **Fixed AEB constants:** the S1 outcome depends on the brake rule (Section 6.3).

## 8. Open decisions (needed before the matrix)
1. **S1 brake rule:** add a shared constant-velocity crossing prediction to the AEB (recommended), or keep the corridor-entry rule and run S1 only at 30 km/h.
2. **Autoware fusion rule:** keep the stock IoU 0.65 rule, or use one documented looser rule for all arms.
3. **Matrix size.** At 35 to 45 min per emulated or real Autoware run, a 12 h night fits about 10 to 12 Tier 3 runs. Proposal: route A with 2 seeds for the 6 Tier 3 arms (GT, REF-real, REF-emu, C90-emu, C-emu, Cb-emu), and the rest of the night for Tiers 1 and 2.

The matrix starts only on an explicit go, after `PREREGISTRATION.md` records these choices.

## 9. Where things are

| Path | Content |
|---|---|
| `PREREGISTRATION.md` | Fixed design, metrics, analysis, amendments A0 to A7 |
| `PROGRESS.md` | Dated log of every step, bug and fix |
| `carla_checks/runs/archive/pilot_2026-11-18/pilot/` | Tier 1 pilot episodes (frames, detections, videos) and Tier 2 `aeb/` outcomes |
| `carla_checks/runs/archive/pilot_2026-11-18/pilot_low/`, `.../pilot_det/` | Night S0 at Low, determinism rerun |
| `runs/night_pilot_summary.md`, `runs/night_pilot.log` | Night pilot tables and raw log |
| `../carla_autoware/results/raw/t3_pilot_*_n1/` | Tier 3 run folders (summary, logs, fusion parameters used) |
| `../carla_autoware/docs/` | Setup and running of the Autoware stack (copied from the original baseline) |
| `../placement/` | Layout design and the layout files used by every arm |

## 10. Update 2026-11-19 afternoon: does the camera matter in Autoware? (WP0)

**Why.** In the stock Autoware setup the cameras only label LiDAR clusters (Section 6.3), so the camera layout might
not change driving at all. Before engineering a better fusion, the camera's value in Autoware is bracketed between
"no camera" and "perfect camera" in the same scenarios.

**Where the class matters (SOURCED, autoware_launch 0.52.0 parameter files).**
- `obstacle_stop` checks objects that will cut in from outside the ego's path only when they are not UNKNOWN.
- `road_user_stop` acts only on PEDESTRIAN and BICYCLE.
- `obstacle_slow_down` ignores UNKNOWN.

So a camera that turns an UNKNOWN cluster into PEDESTRIAN can make Autoware react before a crossing VRU enters the path.
Town01's map has no crosswalks, so the crosswalk module is never active here.

**Arms (amendment A10, exploratory).**
- GT: perfect objects. This includes occluded ones, so it is not a ceiling for occlusion scenarios.
- NOCAM: stock `lidar_radar_fusion`, no camera input.
- ORACLE-CAM: perfect detection of every visible object, through the stock fusion.
- REF-real and C90-emu.

**Scenario episodes in Autoware (A9).**
- The pedestrian or cyclist is started by the ego's position.
- Traffic lights are frozen green.
- Speed is 30 km/h: Autoware accelerates at about 0.4 m/s² (MEASURED) and does not reach 50 km/h in Town01.

**First single runs (MEASURED, exploratory, one run each, 30 km/h).**

| Episode | Arm | First Autoware object on the target | Outcome |
|---|---|---|---|
| S10 stationary car | NOCAM | at about 20 m | stopped about 7 m short after hard braking |
| S1 occluded pedestrian | GT | at 116 m (sees through the van) | stopped 1.3 m short |
| S1 occluded pedestrian | ORACLE-CAM | 0.95 s after step-out, 4.8 m ahead | collision at about 22 km/h |
| S2 crossing cyclist | REF-real | 1.6 s after it set off, 0.2 s before impact | collision at about 12 km/h |

In the S2 video, YOLOX boxes the cyclist 0.8 s before impact while Autoware has no object on it and no stop reason.

**Tier 2 (A8 prediction rule).** S1 at 50 km/h: REF brakes at 8.27 s and hits at 31.6 km/h. Perfect perception
brakes at 8.23 s and hits at 30.6 km/h. Without prediction it was 8.87 s and 47.8 km/h.

**Videos.** Every Tier 3 episode now records the passenger view, chase view, camera inputs, top view (ground truth
under Autoware's objects) and dashboard, with an event timeline. Tier 2 has a side-by-side top view per cell.

**Night 1 (prepared, started by the user).** `night1.sh`, started with `night1_start.ps1`.
- 25 Autoware episodes: GT, NOCAM, ORACLE-CAM, REF-real and C90-emu on S1 adult, S1 child, S2, SFP and S10.
- 24 Tier 2 runs.
- 12 Tier 1 runs plus detection.
- All videos, plus `carla_checks/runs/night1/night1_summary.md`.

ESTIMATE about 10 to 12 h.

**Open:**
- The NOCAM route-A stall at the lunch run (cause unknown, episodes are not affected).
- Two CARLA crashes, mitigated as above.
- Emergency stops from Autoware's watchdog during simulator stalls (flagged per episode).

## 11. Literature anchors: what we test against (added 2026-11-19 evening)

**End goal.** Can many low-resolution cameras (VGA-level pixel density, YOLO-nano at the edge on an STM32N6-class
MCU) sustain or improve perception, driving and redundancy compared with fewer, high-quality cameras processed
centrally with YOLO? In both cases the boxes feed Autoware and are fused with LiDAR and radar.

| # | Source | Sensor placement | Reported (SOURCED) | Our matching test |
|---|---|---|---|---|
| L1 | [A1] Tab. 1 and 2, nuScenes val | nuScenes rig: 6 roof cameras 1600x900 + 32-beam roof LiDAR (our REF placement) | Camera gain over LiDAR-only, TransFusion-L to BEVFusion: +4.3 mAP (64.2 to 68.5). By range: +0.97 (0-18 m), +5.53 (18-36 m), +5.77 (36-54 m). By class: pedestrian +2.0, bicycle +8.8, motorcycle +7.7 AP | WP0: Autoware object recall and class accuracy in the same bands and classes; gain = arm minus NOCAM |
| L2 | [A2] nuScenes test | nuScenes rig | Painting camera semantics onto LiDAR: +6.3 mAP (PointPillars+); every class improves | As L1 (Autoware's roi_cluster_fusion also labels LiDAR objects with camera classes) |
| L3 | [A3] CARLA, Euro NCAP CPNC-50 and CBNA, ego 20-60 km/h | One front camera 1920x1080, 110 deg, 10 Hz + 72x30 deg solid-state LiDAR | Vehicle-only avoidance: CPNC-50 65.6 %, CBNA about 33 % (braking 7.72 m/s^2, 3-frame confirmation) | Tier 2 replication, night 2 (REF, C90, C, Cb) |
| L4 | [A4] | Multi-camera vehicle rig | Downsampling 8K to 2K cut the person detection range from 40 m to 10 m | Tier 1 detection range per arm vs pixel density |
| L5 | [A5] CARLA dart-out from behind a parked vehicle | nuScenes-style rig | With a camera cue the crosser is first detected at about 15 m vs 11.9 m without | S1 / S1E first detection and visibility latency |

**What the literature does and doesn't settle.**
- **Where cameras add the most** on top of LiDAR on our exact baseline placement: at 18-54 m and for two-wheelers
  (L1), with almost nothing near the car.
- **No published evaluation of Autoware's own camera-LiDAR fusion (roi_cluster_fusion) was found**, so WP0 is new
  evidence.

[A1] Q. Jiang, H. Sun, and X. Zhang, "SemanticBEVFusion: Rethink LiDAR-camera fusion in unified bird's-eye view representation for 3D object detection," arXiv:2212.04675, 2022.
[A2] S. Vora, A. H. Lang, B. Helou, and O. Beijbom, "PointPainting: Sequential fusion for 3D object detection," in Proc. IEEE/CVF CVPR, 2020, pp. 4604-4612.
[A3] J. Gamerdinger, S. Teufel, S. Roller, and O. Bringmann, "CarlaNCAP: A framework for quantifying the safety of vulnerable road users in infrastructure-assisted collective perception using EuroNCAP scenarios," arXiv:2512.11551, 2025.
[A4] P. Radecki, M. Campbell, and K. Matzen, "All weather perception: Joint data association, tracking, and classification for autonomous ground vehicles," arXiv:1605.02196, 2016.
[A5] J. Gong, Y. Li, E. Javanmardi, W. Mao, and M. Tsukada, "CARE: Camera-residual reserves for first sightings in adaptive LiDAR sensing," arXiv:2608.24282, 2026.

## 12. Detail moved from PROGRESS.md

Long progress-log entries moved here verbatim on 2026-11-29; PROGRESS.md keeps a short summary of each.

### 2026-11-19 (entry moved verbatim from PROGRESS.md, 2026-11-29)

- 2026-11-19 night: three night_pilot.sh copies had run in parallel (stopping the calling shell does not stop the script) and restarted CARLA under each other; their outputs (S1 AEB, S0 Low, determinism) were deleted, a single-instance lock added, one clean queue started at about 01:35. Fusion check on the running C90-emu run (tier3_fusion_probe.py, MEASURED): ROIs and LiDAR clusters share stamps exactly and the pod geometry is right (cluster x-extent 717 to 1119 px vs ROI 670 to 1116 px in pod 5), but every fused object stays UNKNOWN: Autoware's roi_cluster_fusion labels a car only at IoU >= 0.65 (stock roi_cluster_fusion.param.yaml) and the roof-LiDAR cluster of a car 2 m behind covers only a thin vertical band (y 508 to 575 vs ROI 421 to 788, IoU 0.16). A full-silhouette detector box (real YOLOX) meets the same rule, so this is a property of the stock stack, not of the emulator; the emulator's box (projected 3D box) is still larger than a silhouette box and must be calibrated against Tier 1 mask boxes before Tier 3 claims. Night sampler wsl/label_sampler.sh records fused labels per run in runs/night_fusion_labels.tsv (REF-real shows how often real YOLOX boxes pass).
