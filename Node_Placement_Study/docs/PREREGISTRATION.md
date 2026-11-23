# Pre-registration of the CARLA tests (written 2026-11-18, before any CARLA scenario run)

Purpose: fix the scenarios, parameter cells, metrics, pass criteria and analysis before results exist, so that no choice can be steered by the outcome. Anything added later is labelled **exploratory**. Only two items are left open on purpose and are set from the pilot's timing, before the matrix starts: the number of seeds per cell and the subset of modifier cells. Neither may be changed after matrix results are seen.

## Arms
| Arm | Cameras | Detector | Rate |
|---|---|---|---|
| REF12 (primary baseline) | nuScenes 6 cameras, 1600x900, nuScenes poses on the Prius roof (`placement/layouts/REF_nuscenes.yaml`) | YOLO11n, input 1280 px | 12 Hz (nuScenes, SOURCED) |
| REF30 | same | same | 30 Hz |
| REF1600 | same | YOLO11n, input 1600 px | 12 Hz |
| C90 | `C90_mixed_native_sides.yaml` (35 nodes, 7 pods) | YOLO11n, 256 px per crop | 30 Hz |
| C | `C_mixed.yaml` (25 nodes) | same | 30 Hz |
| Cb | `Cb_mixed_multicrop.yaml` (25 crops on 15 modules) | same | 10 to 15 Hz per crop as in the file |
Tier 3 adds: GT (ground-truth objects, upper bound), REF-real (Autoware YOLOX on rendered 800x450 as in the original baseline, and on 1600x900), and the emulated arms REF-emu, C90-emu, C-emu, Cb-emu.
Detector weights: the parent study's `yolo11n.pt` (Playground_ComputerVison_1/smart_sensor_thesis/weights), confidence 0.25, NMS IoU 0.7 (ultralytics defaults), identical for every arm.

## Scenarios and parameter cells
| ID | Cells (all crossed) | Requirement distance used for pass / fail |
|---|---|---|
| S1 occluded pedestrian | walker adult / child; ego 30 / 50 km/h; step-out distance 15 / 25 m; occluder van | stopping distance at the ego speed (requirements.yaml) |
| S2 cyclist crossing | nearside / farside; ego 30 / 50 km/h | stopping distance |
| S3 junction departure | crossing car from left / right; 50 km/h; corner van yes / no | 104.2 m (AASHTO B1 7.5 s x 50 km/h) |
| S4 left turn across oncoming | oncoming 30 / 50 km/h | 5.5 s x oncoming speed (AASHTO F) |
| S5 motorcycle closing | closing 10 / 15 / 20 m/s; left / right lane | 25 / 45 / 70 m (ISO 17387 SAV / MAV / FAV) |
| S6 child near the car | front 1 m / rear 1 m; standing / crossing | in view before the ego moves (coverage) |
| S7 seam crossing | distance 15 / 25 m; left / right side | continuity (no pass / fail distance) |
| S8 large vehicle alongside | truck / bus; lateral 1.5 / 3 m; with cut-in yes / no | in view (coverage) |
| S9 oblique approach | car / pedestrian; azimuth 35 / 55 deg; range 15 / 30 m | stopping distance (pedestrian), 5.5 s gap (car) |
| S10 lead vehicle | stationary / braking 6 m/s^2; ego 50 km/h | stopping distance |
Modifiers (on a subset fixed after the pilot): weather ClearNoon (all cells), WetCloudySunset, HardRainNight; dirt on mounts below 1 m (Gaussian blur sigma 3 px plus 30 % opacity smear, ASSUMED); failure of the worst pod of the MC run (node arms) and of the camera covering the target (REF).
Seed effects: actor start time +-0.3 s, actor start offset +-1 m, walker or vehicle blueprint from a fixed list, all from the seed.

## Ground truth and matching
- Per camera: CARLA 3D boxes projected with the arm's intrinsics and extrinsics; visible fraction from an instance-segmentation camera at the same pose and FOV.
- A target is "visible to a camera" when at least 25 % of its projected box area is unoccluded and its box is at least 4 px high (ASSUMED); "physically visible" = visible to any camera of any arm.
- Match: same class group (person / rider / vehicle), IoU >= 0.3 between detection and the visible part of the projected box (parent study rule).
- Object level per arm: detected in a frame if any camera of the arm matches it; confirmed after 3 consecutive detections at the arm's rate.

## Metrics (primary first)
1. **Pass rate and margin**: distance from ego to target at first confirmed detection minus the requirement distance (m, and pass if >= 0).
2. **Visibility latency**: time from first physical visibility to first confirmation (s).
3. TTC at first confirmation (s).
4. Per-frame recall per range bin (0 to 10, 10 to 30, 30 to 60, 60 to 120 m).
5. False positives per frame (detections matching no GT target), before and after confirmation; share on vegetation (semantic camera).
6. Track continuity: share of frames detected after the first confirmation until the episode ends or the target leaves all FOVs.
7. Seam duplicates: detections of one target by two or more crops of the same arm in a frame, left after cross-crop NMS.
Tier 2 (AEB): collision yes / no, impact speed, minimum TTC, stopping margin.
Tier 3 (Autoware): route completion, infraction score, driving score (CARLA Leaderboard rules as in run_scenario.py), collisions, red-light crossings, MRM count, minimum TTC to VRUs, time from physical visibility to first brake command, object recall vs GT within 0 to 30 and 30 to 60 m.

## Analysis
- Every metric as a paired difference vs REF12 per episode, with a bootstrap 95 % interval (2,000 resamples over episodes); REF30 and REF1600 rows shown next to it.
- A difference is called a difference only when the interval excludes 0; no p-value hunting, no per-arm thresholds.
- Tier 3 claims are reported next to the emulator bias (REF-real minus REF-emu, same runs).
- Every result is reported, including those against the node layouts.

## Validity checks that must pass before the matrix
GT-as-detection gives recall 1.0 and confirmation at first visibility; projected-box vs instance-mask IoU median >= 0.9 per arm; known-size target gives the expected pixel height within +-1 px; actor poses identical across rendering passes (max difference 0); Tier 2 with GT perception never collides in S10 at 50 km/h; spurious radar and vegetation false-positive rates measured on empty-map runs and, if needed, mitigated with thresholds fixed on those runs only.

## Amendments (before any matrix result)
- A0 (2026-11-18, user decision): the baseline cameras run at 30 Hz, the same rate as the node arms (REF30 is the primary baseline row; the nuScenes recording rate of 12 Hz is no longer a separate row).
- A1: GT box = instance-mask box (the visible part); calibration checked by box height and centre (a walker's cuboid projection vs silhouette gives IoU 0.72 with correct calibration).
- A2: visible = mask box height >= 4 px and >= 25 % of the target's full height through the lens model.
- A3: crossing scenarios (S1, S2): confirmation and first physical visibility count only after the VRU has stepped out (lateral offset reduced by >= 0.3 m).
- A4: segmentation twins of cameras behind window glass sit 5 cm in front of the glass (segmentation renders the glass as opaque).
- A5: every episode on a fresh CARLA process (reload_world crashed the server).
- A6: Tier 2 confirmation uses each image's capture time; detections inside the ego footprint (own bonnet) are dropped.
- A7: the radars in the copied stack fire every world tick (20 Hz) with velocity sign +1 and rigid-body compensation (MEASURED root cause of the spurious radar points).
- A8 (2026-11-19, user decision): the Tier 2 AEB uses one shared crossing prediction for every arm. A confirmed track
  also triggers braking when its constant-velocity lateral path (least-squares fit over the track's last 0.3 s, at
  least 3 detections spanning 0.1 s, ASSUMED) enters the corridor before the ego front reaches it, within the
  stopping distance. The corridor-entry-only rule stays available as --no-predict (rows marked _nopred).
- A9 (2026-11-19): Tier 3 scenario episodes (tools/make_episode.py, bridge episode hook). The scripted actors start
  when the ego front's time to the conflict point equals the actor's own time to it (Euro NCAP-style timing in the
  closed loop); the ego route gets a 120 m run-up and a 100 m tail (ASSUMED); all traffic lights are frozen green so
  light phases cannot differ between arms; no background traffic. Episodes run at 30 km/h: Autoware accelerates at
  about 0.4 m/s^2 from standstill (MEASURED, smoke S10) and does not reach 50 km/h on Town01 run-ups. An episode ends
  40 s after the ego comes to rest.
- A10 (2026-11-19, user request: does the camera matter in Autoware at all?): exploratory WP0 arms in Tier 3: NOCAM
  (stock perception_mode lidar_radar_fusion, no camera input) and ORACLE-CAM (the emulator with perfect detection:
  every target in view with visible share >= 0.25, true class, noise-free projected 3D box, REF camera layout).
  Camera value captured = (arm - NOCAM) / (ORACLE-CAM - NOCAM) per metric. WP0 results are labelled exploratory.
- A11 (2026-11-19, after user review of the videos): episode physics and post-collision behaviour. Scripted moving
  vehicles (the S2 bicycle) follow their path kinematically on the road surface and switch to physics at contact
  (released, then braked after 0.3 s); parked and stationary vehicles have physics with the handbrake; a hit
  pedestrian stops walking. A physics-off actor acted as infinite mass (ego from 26 km/h to 0 in one tick). Stock
  Autoware has no collision detection; when the ego hits the scenario target, the bridge acts as the collision
  sensor and requests a minimal-risk manoeuvre through Autoware's AD API (/api/fail_safe/mrm_request/send, strategy
  DELEGATE), so Autoware stops the car with its own MRM emergency stop (-2.5 m/s^2, jerk -1.5 m/s^3, SOURCED:
  autoware_launch 0.52.0 mrm_emergency_stop_operator.param.yaml). The episode ends 8 s after the hit. All metrics
  (impact speed, first detection, first brake) are taken before the hit, so the rule does not affect them.
- A12 (2026-11-19, user request: anchor to literature, cut to the end goal): literature anchors, each with its
  matching test (full table in SETUP_AND_PILOT.md section 11):
  - L1 [SemanticBEVFusion, arXiv:2212.04675, Tab. 1-2, nuScenes val, nuScenes rig = our REF placement]: camera gain over LiDAR-only (TransFusion-L -> BEVFusion) +0.97 mAP at 0-18 m, +5.53 at 18-36 m, +5.77 at 36-54 m; pedestrian +2.0, bicycle +8.8, motorcycle +7.7 AP. WP0 reports Autoware object recall and class accuracy in the same bands (0-18 / 18-36 / 36-54 m) and classes; camera gain = arm minus NOCAM.
  - L3 [CarlaNCAP, arXiv:2512.11551]: vehicle-only avoidance CPNC-50 65.6 %, CBNA about 33 % (one front camera 1920x1080 110 deg + solid-state LiDAR, braking 7.72 m/s^2, 3-frame confirmation, ego 20-60 km/h). Replicated in Tier 2 on night 2 for REF, C90, C, Cb.
  Episode trigger timing now uses the episode's set speed (max of momentary and set speed): with the momentary speed the SFP pedestrian started too late (smoke: 4 m short of the lane). New cell S1E = S1 with extra_m = 2.5 m (ASSUMED): the pedestrian starts behind the parked-car line and walks about 3.6 s instead of 1.8 s, so earlier detection can avoid the collision (S1 is unavoidable for Autoware at 30 km/h in the smoke tests). Scope cut to the end goal: route drives, REF-emu, S3-S9 except S5, weather modifiers parked.
- A13 (2026-11-19 evening, user decisions): (1) Scope: camera-LiDAR fusion is what is tested now; radar stays stock Autoware in every arm (no-camera reference = lidar_radar_fusion with the same radar); LiDAR-radar fusion is a later study. (2) LiDAR: a modern 128-channel unit for every arm (Hesai Pandar128 values: 128 channels, 40 deg vertical FOV, 200 m, SOURCED; +15 / -25 deg split ASSUMED; simulation deviations ASSUMED and documented in the mapping: 20 Hz full sweeps, 0.4 deg horizontal resolution, 2.304 M rays/s); no further 32-beam measurements; lower-resolution LiDARs are a later separate study. Reason: Autoware detected 0 % of pedestrians at every range on the 32-beam LiDAR (route A, MEASURED). (3) Detection-range probe SPROBE (standing pedestrians and cars at 5-60 m, observe only) with per-stage recording; model choice rule fixed now: the CenterPoint variant (tiny / full) detecting standing pedestrians in >= 80 % of samples to 30 m and cars to 50 m (ASSUMED thresholds), tiny if both pass. (4) Fusion survey: every camera-agnostic Autoware 0.52 fusion method (roi_cluster_fusion, roi_pointcloud_fusion, roi_detected_object_fusion, near_range_camera_vru_detector, camera_lidar_merger priority modes, PointPainting after download approval), identical for every arm; methods tied to the nuScenes camera rig (BEVFusion, StreamPETR) only as REF reference rows; a new fusion method only if none lets cameras add value. (5) Redundancy metric: Tier 1 rescoring with the camera (REF) or pod (nodes) that detects the target most often removed (metrics.py --drop-best camera|pod). (6) Compute metric: central GPU load (MEASURED YOLO11n GPU time per image x images/s) and data rate (YUV422, ASSUMED) for the central architecture vs boxes only for the edge architecture, node inference 23.84 ms / 9.4 mJ (SOURCED [2], [3] of the parent report). (7) Tier 1 and 2 cells get seed 1 in addition to seed 0; L3 replication cells: S1 child at 20 / 40 / 60 km/h with 7.72 m/s^2 (run_aeb.py --decel).
- A14 (2026-11-20, simulation fidelity of the Autoware tier; user request: the camera fusion and the LiDAR detections must work as Autoware with a modern sensor set should, before any further camera comparison). Night 1's Tier 3 probes showed roi_cluster_fusion labelling about 5 % of samples with REF's real YOLOX boxes and none with perfect boxes, plus collector warnings. Measured causes and changes, applied identically to every arm (MEASURED with carla_checks/stamp_audit.py, fusion_geometry_check.py, lidar_silhouette_check.py):
  (1) Sensor timing. The CARLA interface stamped every sensor message with the step in which it was collected, not the tick in which it was captured, so late camera frames were 50-100 ms off the LiDAR stamp (19-74 % of frames); its publish worker dropped LiDAR sweeps when the per-point Python conversion was slower than a tick (LiDAR at 6-7.7 Hz instead of 10 in simulation time). Bridge patches: capture-tick stamps (current tick minus frames since capture), a vectorised LiDAR conversion (byte-identical output, carla_checks/conv_equiv_test.py) and publish workers that wait instead of dropping. Result: LiDAR 10.0 Hz, every ROI input on the LiDAR stamp in 97 % of frames, no collector warnings, no NDT stamp errors.
  (2) Synchronised sensors: LiDAR 10 Hz with one full sweep per measurement (rotation 20 Hz x 0.05 s tick, fired every second tick), 0.2 deg horizontal (ASSUMED deviation from the datasheet's 0.1 deg at 10 Hz); cameras 10 Hz on the same ticks (the simulation counterpart of LiDAR-triggered cameras); radar unchanged at 20 Hz. CenterPoint's fourth point feature is the time lag between stacked sweeps (point_feature_size 4 = x, y, z, time lag; Autoware header centerpoint_config.hpp), which is now 0.1 s as in training instead of 0.05 s.
  (3) Fusion windows for a simulator: rois_timestamp_offsets 0 for every camera and noise windows 0.01 s (the stock offsets 0.062-0.147 s describe the real vehicle's trigger delays). tools/make_fusion_params.py "sim" mode, for REF and every node arm.
  (4) Emulated camera boxes (ORACLE-CAM and the node emulator): the visible silhouette from CARLA instance-segmentation cameras at the pod poses instead of the projected 3D box (the 3D box was wider than a car's outline, fusion IoU about 0.52 < 0.65, and narrower than a walker, failing the fusion's inside gate); two-wheelers get BICYCLE / MOTORCYCLE instead of CAR.
  (5) LiDAR intensity from the surface class (semantic LiDAR, per-class reflectivity table, ASSUMED values) instead of CARLA's attenuation value; this does not affect CenterPoint (it does not use intensity) and is kept for realism.
  (6) SPROBE gets standing bicycles and motorcycles at 10-40 m; probe_report.py scores the class as well as presence.
  Detector and fusion thresholds stay stock unless a measured simulator artefact requires a documented change (see PROGRESS.md 2026-11-20).
- A15 (2026-11-20 / 22, REF baseline fusion; user request: REF must fuse as well as stock Autoware can before any other testing): REF cameras at the native nuScenes 1600 x 900; queued sensor frames are no longer dropped; the camera-LiDAR fusion waits (rois_timeout_sec, msg3d_timeout_sec) are 3.0 s of wall time and the bridge lockstep holds the simulation clock until the fusion output of the previous LiDAR frame exists (allowed lag 0.25 s simulated), because the fusion's timers run on wall time while the simulation runs about 0.03-0.09 x real time. Applied identically to every arm. Full account: FUSION_FIX.md.
