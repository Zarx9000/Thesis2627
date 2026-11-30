# CARLA results of week 8, explained (facts for the 4 Dec report)

Answers the promotor's week-8 question: which configurations, how many cameras, which mission, and why a sensor was
changed (the LiDAR, not the radar). Facts with pointers into M05; the reply is written by the author. All numbers
MEASURED in CARLA 0.9.16, Town01, unless labelled otherwise.

## 1. Configurations (arms)

Source: `M05_carla_node_layouts/docs/PREREGISTRATION.md` (Arms), `docs/NIGHT1_RESULTS.md` section 4.

| Arm | What | Cameras | Detector | Rate |
|---|---|---|---|---|
| REF | nuScenes camera rig on the CARLA Prius roof, central processing | 6 x 1600 x 900 | YOLO11n at 1280 px on the central GPU | 30 Hz (A0) |
| C90 | node layout: 35 low-resolution nodes in 7 pods (windscreen top 7, front bumper corners 7 + 7, under each mirror 2 + 2, front bumper centre 1, tailgate spoiler 9; `placement/layouts/C90_mixed_native_sides.yaml`) | 35 | YOLO11n at 256 px per node | 30 Hz |
| C | same 7 pod positions, fewer nodes (windscreen 7, corners 4 + 4, mirrors 2 + 2, front 1, tailgate 5; `placement/layouts/C_mixed.yaml`) | 25 | same | 30 Hz |
| Cb | crops in turn: 25 crops from 15 camera modules | 25 crops | same | 10 to 15 Hz per crop |
| NOCAM, ORACLE-CAM, REF-real, C90-emu | Autoware tier only: no camera, perfect camera boxes, Autoware's YOLOX on rendered REF images, node boxes from the emulator | | | |

Detector caveat: in Tiers 1 and 2, REF runs YOLO11n at 1280 px, not Autoware's YOLOX-s+ at 960 px; the same
reference mismatch was fixed offline in M06 (Autoware's detector as reference, pedestrians). Tier 3 REF-real uses
Autoware's YOLOX.

## 2. The tests (missions)

Three tiers. The first two do not use Autoware; they isolate the camera layout.

- **Tier 1, perception (open loop):** range at first confirmed detection of the target, per scenario cell.
- **Tier 2, braking (closed loop):** a simple AEB controller (`run_aeb.py`, one shared crossing-prediction rule for
  every arm, A8) brakes on the arm's detections; result = collision or not, impact speed. Not Autoware.
- **Tier 3, Autoware:** the full Autoware 0.52 stack in the loop (LiDAR CenterPoint + camera fusion + planning).

Scenario cells (Euro NCAP-like, scripted): S1 pedestrian (adult / child) stepping out from behind a parked van,
S1E the same with the pedestrian visible longer, S2 cyclist crossing (near / far side), SFP pedestrian on the far
side, S10 stationary car ahead; ego at 30 or 50 km/h; 2 seeds. Plus an L3 replication of CarlaNCAP CPNC-50 (child
behind parked cars, 20 / 40 / 60 km/h).

## 3. Headline results (night 1, 19 to 20 Nov; `NIGHT1_RESULTS.md` sections 1 to 4)

- **Perception range:** C90 and C match or beat REF at long range (stationary car +2 to +10 m, far-side pedestrian +2
  to +7 m), equal in the occluded and near-side cells, worse in the far-side cyclist cell (-2 to -6 m). Cb looked
  clearly worse, but most of that gap is a scoring artefact (re-examined 27 Nov: median gap to C 2.2 m at its own crop
  rate).
- **Braking:** occluded pedestrian at 50 km/h: C90 stopped in 4 of 4 episodes, REF hit in 4 of 4. Cyclist cells:
  every arm collides (crossing takes 1.9 s). 2 seeds only, so an indication.
- **Redundancy:** with the most useful REF camera removed, the crossing pedestrian or cyclist is lost completely in
  S1, S1E and S2; with the most useful C90 node removed, every cell keeps a detection.
- **Central compute and data:** REF needs 2.97 GPU-s per s of central detection and about 518 MB/s of camera data
  (YUV422, ASSUMED format); the node arms send boxes, 0.005 to 0.010 MB/s.

## 4. The sensor change: LiDAR, not radar

- Change (decision A13, 19 Nov): the Autoware tier now uses a modern 128-channel LiDAR (Hesai Pandar128 values,
  SOURCED; simulation deviations ASSUMED and listed in A13) for every arm, instead of the 32-beam default.
- Reason: with the 32-beam LiDAR, Autoware detected 0 % of pedestrians at every range on route A (MEASURED). With
  that LiDAR any camera result would only measure a broken LiDAR baseline.
- Radar: unchanged, stock Autoware, same in every arm. LiDAR-radar fusion and cheaper LiDARs are later, separate
  studies.
- Further fidelity fixes (A14, 20 Nov, same for every arm): LiDAR and cameras synchronised at 10 Hz, so that the
  camera-LiDAR fusion pairs messages correctly; before that, `roi_cluster_fusion` labelled about 5 % of samples.

Mission success, stated plainly: the only closed-loop result so far is Tier 2, a simple AEB controller with 2 seeds,
not Autoware driving a route. The node arms have not run in Autoware yet, so there is no end-to-end mission result
for the nodes. Whether end-to-end testing belongs to track 1 or to track 2 (Kian) is still an open question to the
supervisors.

## 5. State of the Autoware tier (for honesty in the reply)

REF baseline not yet accepted (`ROADMAP.md`, "State at handoff", 23 Nov): junction crash located (unknown labels 8 and
9 from YOLOX), false MRMs from localisation, REF confirmation about 0.27 s later than NOCAM. Detection favours REF:
standing pedestrian at the kerb REF 33 / 33 samples vs NOCAM 0 / 38. The node arms have not run in Autoware yet
(plan step 1).
