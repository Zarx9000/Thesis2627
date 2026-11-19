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
