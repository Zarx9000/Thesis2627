# M05 CARLA node layouts: roadmap

How to continue: read this file first (the state section right below, then the plan), then the latest results
(`FUSION_FIX.md` for the REF baseline and the fusion, `NIGHT1_RESULTS.md` for Tiers 1 and 2), `PROGRESS.md` (dated
log) and `PREREGISTRATION.md` (fixed design, amendments A0 to A15). `SETUP_AND_PILOT.md` explains the setup for
readers. The sections from "Night plan" on were written on 2026-11-19/20 and are kept as the plan of record.

## State at handoff (2026-11-23, evening; work stopped here)

Source: `FUSION_FIX.md` problems 12 and 13 and the 2026-11-23 entries of `PROGRESS.md` (all MEASURED). Three
baseline queues ran clean: `baseline1`, `baseline1b` (2026-11-22/23) and `baseline1c` (2026-11-23, S1E fixed, 3 runs
per arm, junction diagnostic with core dumps); summaries in `carla_checks/runs/baseline*/`.

**The REF baseline is close to accepted but not yet.** Step 0 of the plan below; done and open:
1. **S1E scenario defect: fixed and verified** (pedestrian covers 12.0 m in all 6 baseline1c runs, all arrived).
2. **Junction crash: located, fix not yet applied or tested.** gdb backtraces put it in two planning modules
   (static obstacle avoidance, obstacle slow-down) looking up per-class parameters for an object labelled 8 or 9
   (ANIMAL / HAZARD), which YOLOX's stock label remap produces and these modules do not know. Proposed fix: remap
   those YOLOX classes to UNKNOWN (0) in the study's camera detector launch, then rerun `b2_diag_junction_REF1600`
   (one camera run). Details and evidence: `FUSION_FIX.md` problem 13.
3. **False MRMs from localization (new):** every MRM in baseline1c follows an NDT score drop below the 2.3 threshold,
   including a repeatable false one on the empty S1E road at x about 334 (NOCAM). Affects every arm; check the NDT
   score along the route and fix the threshold or the point-cloud map there.
4. **REF confirmation delay, smaller but open:** about 0.27 s later than NOCAM in the final output (3 of 3 runs),
   after CenterPoint. The tentative tracks needed to explain it are recorded in every b2 run and not yet analysed.

Detection itself favours REF: near pedestrians (0-18 m) found 0.81-0.95 with cameras vs 0.41-0.46 without.
That gain comes from the standing phase, not the crossing (`carla_checks/coverage_by_phase.py`): while walking both
arms have the pedestrian equally often (S1E 53/60 vs 51/60); standing at the kerb REF 33/33 vs NOCAM 0/38, because
CenterPoint drops the standing pedestrian and roi_cluster_fusion keeps its cluster as PEDESTRIAN (FUSION_FIX problem 13).
Not adopted: the camera VRU detector and the `roi_detected_object_fusion` variant.

**Operational warning:** a camera run needs most of the laptop's 44 GB commit limit (28 GB RAM + 16 GB page file).
Close the browser and VS Code during camera runs, or add a page file on D:. A daytime start with apps open crashed
the WSL VM (`FUSION_FIX.md` problem 13, memory).

**Where to resume, in order (none needs a new design decision):** (a) junction fix + one test run; (b) tracker trace
from `trk_tentative.jsonl`; (c) NDT score check on the S1E route; (d) then plan step 1. A handoff deck with the
results so far is in `reports/` (kept out of git, shared separately).

## Plan to the node comparison (2026-11-23; supersedes "Next steps (2026-11-20)")

Question: do many low-resolution, edge-processed cameras bring an advantage over 6 central high-resolution cameras
when both feed Autoware and are fused with the same 128-channel LiDAR? Answered on the three axes of the end goal.
Tiers 1 and 2 (no Autoware) already give a first answer; the Autoware tier has to show whether it holds in a full
driving stack.

**Starting point from Tiers 1 and 2 (MEASURED, NIGHT1_RESULTS.md, 2 seeds):**
- Perception: C90 / C match or beat REF on detection range, except the far-side cyclist on the diagonal; occluded
  pedestrian at 50 km/h (Tier 2): C90 avoided it 4 of 4, REF hit it 4 of 4.
- Redundancy: one failed REF camera loses crossing VRUs completely, one failed C90 node does not.
- Compute: REF needs 2.97 GPU-s/s and 518 MB/s of video centrally; the nodes send boxes only.

### Step 0: accept the REF baseline (queue baseline1c ran 2026-11-23; status in "State at handoff")

- S1E with the fixed scenario (pedestrian to the far kerb), 3 runs per arm (REF-real, NOCAM).
- Tracker trace of the REF confirmation delay from the recorded tentative tracks (`trk_tentative.jsonl`).
- Junction crash: backtrace from the core dumps (install gdb in the container for the analysis).
- Acceptance: no Autoware process death on the test cells, no false MRM, REF at least as good as NOCAM on detection
  in every cell, the confirmation delay explained. If the delay is stock tracker behaviour (fusion channel merging the
  pedestrian with a neighbouring object), it is documented and kept: it applies to every camera arm, nodes included,
  so the comparison stays fair. If it is a simulation artefact, it is fixed first.
- Junction crash, time-boxed: fixed if the backtrace points to a map defect or our bridge; otherwise junction routes
  stay out of the comparison and are reported as a limitation for every arm. The test cells have no junctions.

### Step 1: validate the node arms in Autoware (1 night, ESTIMATE)

- Before the night (no GPU): fit the emulator's detection curves on the CARLA Tier 1 data
  (`carla_checks/fit_curves.py`); they are still the parent study's nuScenes curves (placeholder).
- Probe runs (SPROBE): ORACLE (perfect visible-silhouette boxes, the camera upper bound), REF-real, C90-emu, NOCAM.
- Pass: ORACLE labels clusters at least as often as REF-real; C90-emu within the range set by REF-real and ORACLE
  on the near targets; peak VRAM below 5.8 GB (option A silhouette cameras).

### Step 2: fix the fusion row (same night as step 1)

- The fusion survey shrinks: the camera VRU detector and roi_detected_object_fusion were not adopted (FUSION_FIX
  problem 12). Remaining: stock roi_cluster_fusion, plus one sensitivity row on roi_scale_factor (documented range
  1.0-2.0, SOURCED: Autoware documentation), applied identically to every arm.

### Step 3: closed-loop comparison in Autoware (main result)

- Arms: NOCAM (lower bound), REF-real (conventional suite), C90-emu (nodes), ORACLE (upper bound).
- Cells, first pass: S1E, SFP, S2 (where cameras are expected to matter most; L1: largest camera gain for VRUs and
  two-wheelers at mid range). Second pass: S1c, S5 (motorcycle, to implement). S10 left out (stuck in both arms in
  baseline1: no difference between arms to measure).
- Repeats: at least 3 per cell and arm (single runs proved unreliable on S1E; decision open, see below).
- Metrics per run: time and distance of the first confirmed track of the target, avoided or not, minimum TTC, MRM
  events, detection per L1 range band (wp0_perception_eval), false objects per sample. Videos for every camera run.
- Cost: one camera run about 47 min, one NOCAM run about 12 min (MEASURED, baseline1). First pass: 3 cells x 3 camera
  arms x 3 repeats = 27 camera runs plus 9 NOCAM runs, about 23 h, so 2 to 3 nights (ESTIMATE). The NOCAM rows of
  baseline1c can be reused for S1E.

### Step 4: real node crops in the loop

- `node_crop_detector.py`: the bridge crops each node's low-resolution view, YOLO11n ONNX on the CPU, boxes into
  Autoware in place of C90-emu. Then the C and Cb layouts.
- Repeats the first-pass cells of step 3 with the real crops; C90-emu against real crops also validates the emulator.

### Step 5: redundancy in the closed loop

- One REF camera down vs one node pod down, on the crossing cells (S1E, SFP, S2), REF-real and the node arm of step 4.

### Compute axis

- No extra Autoware runs needed: the Tier 1/2 benchmark stands (REF 2.97 GPU-s/s and 518 MB/s centrally, nodes boxes
  only), supplemented by the central load measured in the Autoware runs (gpu.csv per run).

### Decisions open (user)

1. Repeats per cell: 3 everywhere, or 5 on the key cells S1E and SFP (roughly doubles their cost).
2. Order of steps 3 and 4: emulator matrix first (faster), or real node crops first (stronger thesis evidence, more
   build time before the next night).

### Order of nights (ESTIMATE, if each night runs clean)

| Night | Content |
|---|---|
| 2026-11-23 | Step 0: baseline1c (S1E fixed, junction backtrace) |
| +1 | Steps 1 and 2: node-arm probes, fusion sensitivity row |
| +2, +3 | Step 3 first pass: S1E, SFP, S2 x 4 arms x 3 repeats |
| +4 | Step 3 second pass (S1c, S5) or step 4, by decision 2 |
| +5 and later | Step 4 / step 5 |

## End goal

Can **many low-resolution (VGA-level pixel density) cameras, each processed at the edge** (YOLO-nano on an MCU with
NPU, STM32N6 class) bring an advantage over the **conventional suite of 6 high-resolution cameras processed centrally**
with YOLO? In both cases the boxes feed **Autoware and are fused with the LiDAR**. Three axes:

1. **Perception:** detection range, occlusion, near field, two-wheelers.
2. **Redundancy:** what is lost when one camera, node or pod fails.
3. **Central compute scaling:** central GPU load and data rate against the number of cameras.

**Fixed scope decisions (user):**
- **Fusion:** camera-LiDAR fusion is tested now. Radar stays stock Autoware in every arm; LiDAR-radar fusion is a
  later study.
- **LiDAR:** a modern 128-channel unit for every arm. A cheap or low-resolution LiDAR is a later, separate study.
- **Fusion method:** prefer existing, tested methods, ideally Autoware's, applied identically to REF and the nodes.
  A new method only if none works.

## Literature anchors (SOURCED, details in SETUP_AND_PILOT.md section 11)

- **L1** SemanticBEVFusion (nuScenes, our REF placement): camera on top of LiDAR is worth +1.0 mAP at 0-18 m, +5.5
  at 18-36 m and +5.8 at 36-54 m; pedestrian +2.0, bicycle +8.8, motorcycle +7.7 AP.
- **L2** PointPainting: +6.3 mAP.
- **L3** CarlaNCAP (CARLA, Euro NCAP): vehicle-only avoidance CPNC-50 65.6 %, CBNA about 33 %.
- **L4** Resolution vs range: 8K to 2K cut the person range from 40 m to 10 m.
- **L5** CARE: a camera cue moves the first detection of an occluded pedestrian from 11.9 m to about 15 m.

No published evaluation of Autoware's own camera-LiDAR fusion was found.

## Where we stand (MEASURED, mostly single runs)

**Tier 1 / Tier 2** (rendered images, real YOLO11n, shared AEB) work for REF, C90, C and Cb. Videos exist for both.

**Autoware tier:**
- **On the old 32-beam LiDAR, Autoware detected 0 % of pedestrians at every range**, with and without cameras.
- **With the 128-channel LiDAR** (probe sm16, no cameras):
  - cars are detected to 40 m (98 %);
  - LiDAR clusters exist on pedestrians at 5-20 m, but CenterPoint does not classify them, and Autoware's lanelet
    filter drops UNKNOWN objects off the road;
  - so a camera label on those clusters (roi_cluster_fusion) is the concrete place where cameras can add value in
    stock Autoware.
- **Pedestrian LiDAR point counts** were halved by CARLA's default LiDAR drop-off (about 45 % of points removed); drop-off disabled for every arm (MEASURED with lidar_count_check.py).

**Scenario episodes in Autoware:**
- position-triggered, ego-synchronised actors;
- physical impacts;
- Autoware MRM after a hit;
- traffic lights frozen green;
- 30 km/h (Autoware does not reach 50 km/h in Town01).

**Infrastructure:**
- offline episode builder (no extra CARLA client);
- watchdog for a dead or frozen CARLA;
- supervisor with auto-restart;
- multi-view replays with every camera of a layout.

## Night plan

| Night | Content | Decides |
|---|---|---|
| 1 (2026-11-19) | Probe matrix with the 128-channel LiDAR: CenterPoint tiny / full x NOCAM / REF-real / ORACLE-CAM / C90-emu, plus the camera VRU detector. Tier 1 and Tier 2: 7 cells x 4 arms x 2 seeds, L3 replication (S1 child at 20/40/60 km/h, 7.72 m/s^2). Redundancy rescoring. Compute benchmark. Videos | CenterPoint variant (A13 rule: pedestrians >= 80 % to 30 m, cars to 50 m); first node-vs-REF numbers in Autoware |
| 2 | Fusion survey F2 with the chosen variant: each camera-agnostic Autoware method on its own (roi_cluster_fusion stock, roi_detected_object_fusion, near_range_camera_vru_detector, camera_lidar_merger priority modes, then the best combination), arms NOCAM / ORACLE-CAM / REF-real, cells probe / S1E / SFP. PointPainting if its download is approved | Fusion row(s) for the node comparison |
| 3 | Tier 3 WP0 with the chosen fusion: NOCAM / ORACLE-CAM / REF-real / C90-emu on S1E, SFP, S2, S10, S5 (motorcycle, to implement), with Autoware videos and multi-view replays | Camera value in Autoware, REF vs nodes |
| 4+ | Real node crops in the loop (node_crop_detector.py: crop cameras in the bridge, YOLO11n ONNX on the CPU) replacing C90-emu; C and Cb arms; redundancy cells in the closed loop (one pod down vs one REF camera down) | The main closed-loop result |

## Night 1 outcome (2026-11-20, details in NIGHT1_RESULTS.md)

- Tiers 1 and 2 and the compute analysis favour C90 / C over REF; Cb is limited by its crop rate.
  - Note 2026-11-27: the Cb penalty is mostly an evaluation artefact (Tier 1 slot rule and Tier 2 ego-frame tracker); see the 2026-11-27 entry in [PROGRESS.md](PROGRESS.md) and the correction in [NIGHT1_RESULTS.md](NIGHT1_RESULTS.md). The original result text above is unchanged.
- Redundancy: a single REF camera failure loses crossing VRUs completely.
- Autoware: no CenterPoint variant meets the A13 rule, and the stock roi_cluster_fusion almost never labels clusters
  (also with perfect boxes). **New first open item: diagnose the camera-fusion matching** (collector timestamps,
  IoU geometry) before night 2.

## Simulation fidelity fixes (2026-11-20/22, amendments A14-A15; full account in FUSION_FIX.md)

- Camera-LiDAR fusion timing fixed (capture-tick stamps, no dropped LiDAR sweeps, 10 Hz synchronised sensors,
  simulator fusion windows): REF-real's real camera boxes now label clusters (e.g. a pedestrian at 20 m that the
  LiDAR alone never classifies: 0.89 in the final output vs 0.00 without cameras).
- CenterPoint tiny: cars to 50 m, motorcycles to 30 m and bicycles to 20 m with the right class, pedestrians to 30 m
  depending on the CARLA walker model; walker.pedestrian.0005 never detected -> left out of the scenarios (user,
  pending a visual inspection: carla_checks/walker_gallery.py). CenterPoint does not use intensity.
- Emulated boxes (ORACLE, C90-emu) changed from the projected 3D box to the visible silhouette (bridge-rendered
  instance-segmentation cameras); first version (800x450 every tick) ran CARLA out of VRAM; option A (400x225 on
  the LiDAR ticks, VRAM guard) under test.
- Known property of stock roi_cluster_fusion at 800x450: its inside gate (all cluster points inside the box + 10 %)
  rejects small objects on 1-2 px of quantisation (MEASURED: LiDAR returns match the silhouette to 1-2.5 px).

## Open items (in order)

1. **Read night 1:**
   - `carla_checks/runs/night1/night1_summary.md`, `.../night1/night1_probe.md`, `.../night1/compute_scaling.md`;
   - the `metrics_drop_*.json` files.
   - Choose the CenterPoint variant by the A13 rule.
2. **(Done 2026-11-19: drop-off disabled.) Re-check pedestrian points in the night-1 probes:**
   - the recorder's box test vs a direct count in CARLA (semantic LiDAR or ray count);
   - Autoware's sensing preprocessing (crop box, ring outlier filter, distortion corrector).
3. **Probe the fusion switches by hand once each** before night 2 (launch arguments in
   `tier4_perception_component.launch.xml`: `use_camera_vru_detector`, `camera_vru_detector_rois_ids`,
   `ml_camera_lidar_merger_priority_mode`, `use_roi_detected_object_validator`, `lidar_detection_model`).
4. **PointPainting model:** check the size (`image_projection_based_fusion` in Autoware's artifacts) and ask the
   user before any download over 2 GB.
5. **Implement S5** (motorcycle: L1's largest camera gain) and the CBNA occluded-cyclist cell for the L3
   replication.
6. **Real node crops in the Autoware loop** (night 4+).
7. **Known limitations to keep reporting:**
   - CARLA domain gap and the CARLA intensity channel (attenuation);
   - MRM watchdog stalls at RTF 0.2 (lockstep mode untested);
   - 0.4 deg LiDAR horizontal resolution (simulation cost);
   - no crosswalks in the Town01 map.

## How to run a night

All commands from the repository root (the Thesis2627 clone). The scripts find their own folders, so the clone can
live anywhere on a path without spaces.

**Start:** `powershell -ExecutionPolicy Bypass -File M05_carla_node_layouts\carla_checks\night1_start.ps1`
(or the night's own start script).

**Unattended:**
- VS Code and Claude Code can be closed.
- The laptop must stay **on mains power and logged in**: locking is fine, but logging off or a Windows Update
  restart stops it.
- The supervisor restarts the queue up to 3 times, and finished steps are skipped.

**Logs:** `carla_checks/runs/night1/logs/night1.log` (steps) and `night1_supervisor.log` (restarts). **Videos:** `videos/` (rebuild the index with `python carla_checks/make_video_index.py` after a night).

**Since 2026-11-22 (baseline night and later):** start any queue with
`powershell -ExecutionPolicy Bypass -File M05_carla_node_layouts\carla_checks\queue_start.ps1 -Queue baseline_night.sh -Name baseline1`
(`-Queue` is a script name in `carla_checks/`). Progress and time left:
`powershell -ExecutionPolicy Bypass -File M05_carla_node_layouts\carla_checks\queue_status.ps1 -Name baseline1`.
The supervisor keeps the PC awake, starts Docker Desktop and the container if needed, and restarts the queue after a
stop. Logs: `carla_checks/runs/baseline1/logs/`. Summary after the night: `carla_checks/runs/baseline1/baseline1_summary.md`.

## Decks

Slide decks are git-ignored (`../reports/`, shared outside git). Log entries moved here verbatim from
[`PROGRESS.md`](PROGRESS.md) on 2026-11-29:

- 2026-11-25 progress-meeting deck for the copromotor: `reports/Node_Placement_Study_progress_2026-11-25.pptx` (git-ignored, 15 slides, 5.4 MB), cut from the handoff deck v2. Kept only SOURCED facts and results that hold in every run or seed: requirement basis rebuilt on Euro NCAP 2026 + ISO 17387 (new table), geometry columns that are identical under the 18 Nov and 25 Nov requirement (near field, blind spot, ISO rear lane), Tier 1 redundancy (checked per seed in `runs/night1/*/metrics_drop_*.json`: REF never confirms in either seed in 5 of 7 cells, C90 confirms in both seeds in all 7), the Autoware pipeline and fusion-method survey, the four simulator fixes, and the standing-pedestrian result (33/33 vs 0/38) with the S1E video. Left out: Tier 1 ranges, Tier 2 braking, Monte Carlo, density sweep, compute, the superseded AASHTO-based layout scores, and the open Autoware problems (listed on a final "still open" slide). Validated; rendered through PowerPoint for visual QA.

## Archive

Superseded sections, kept verbatim (moved here 2026-11-29).

### Next steps (2026-11-20; superseded by "Plan to the node comparison")

1. **Option A check:** ORACLE and C90-emu probes with silhouette boxes, VRAM logged (carla_checks/runs/fusion_fix/audit7.sh).
   Pass: ORACLE labels clusters at least as often as REF-real; peak VRAM below 5.8 GB.
2. **Choose the CenterPoint variant** (A13 rule not met strictly by either; tiny reaches cars to 50 m and riders,
   full only cars to 30 m): proposal tiny, user decision.
3. **Fit the emulator's detection model on CARLA Tier 1 data** (carla_checks/fit_curves.py): it still uses the parent
   study's nuScenes curves (placeholder), which matters as soon as C90-emu is compared with REF-real in Autoware.
4. **Night 2 = fusion survey on the fixed setup:** arms NOCAM / ORACLE / REF-real / C90-emu; methods
   roi_cluster_fusion (stock, plus roi_scale_factor sensitivity), roi_detected_object_fusion, camera VRU detector,
   merger priority modes; cells probe, S1E, SFP, S2 (riders), with videos. Decides the fusion row(s) for WP0.
5. **Night 3 = WP0 again in Autoware** with the chosen fusion (night 1's Tier 3 rows predate A14 and are superseded;
   Tiers 1 and 2 are unaffected).
6. **Night 4+ = real node crops in the loop.**
