# Candidate preliminary results for the interim report (seed for the evidence register)

A short list of results that already exist, each with its number, label, the script and result file behind it, and
the caveat a reader will ask about. The author picks at most four, walks through each script (teach-back) and only
then copies the row into the evidence register (Notion). Nothing here is new: every number is copied from the file
named in its row. Collected 2026-11-30.

The selection rule from the supervisors (wk7): experiments at this stage only have to justify the research
questions for next semester. So each row also names the semester 2 question it motivates.

| ID | Claim (short) | Key numbers | Label | Script | Result file | Caveat | Motivates |
|---|---|---|---|---|---|---|---|
| P-a | With this model (YOLO11n), recall at range follows pixels per degree: one node per camera loses far pedestrians, tiling recovers them | pedestrian recall (IoU 0.3, YOLO11n fp32): one 256 px node per camera (4.0 px/deg) 0.004 at 20 to 30 m, 0.000 beyond 30 m; 6 nodes per camera (23.8 px/deg) 0.54 vs 0.50 for YOLO11n on the full image at 1280 px (20 to 30 m), 0.34 vs 0.29 (30 to 40 m); price: vehicle recall 0.29 at 0 to 10 m for the 6 narrow nodes; 32 nodes for one ring at 24.8 px/deg, 63 with 2x overlap | MEASURED (recall); DERIVED (ring count) | `emulation/nuscenes_node_emulation.py` (detections), `emulation/nuscenes_analyse.py` (recall); `analytic/h1_pixels_on_target.py` (ring) | `results/emulation/nuscenes_recall_vs_distance_iou30.csv`; summary in `PROGRESS_ARCHIVE.md` "Findings so far", H1 | YOLO11n 1280 px reference (P4, now replaced by Autoware in P-b); nodes emulated as crops of nuScenes images | how many nodes of which FOV (layout, M05) |
| P-b | A COCO-person node model reaches 0.72 of Autoware's pedestrian recall with 3 nodes per camera (0.48 / 0.666, DERIVED) | Autoware YOLOX-s+ 960 px 0.67; YOLO11n int8 256 px 0.25 (n1) to 0.48 (n3); Autoware minus YOLO11n n3: +0.19 (0.12 to 0.23); YOLO11n vs ST YOLOX-nano +0.09 (0.05 to 0.14) | MEASURED, intervals by scene bootstrap | `M06_node_perception_model/baseline/autoware_yolox_nuscenes.py`, `zoo/zoo_nuscenes.py`, `zoo/zoo_analyse.py` | `M06_node_perception_model/results/zoo_summary.csv`, `zoo_bootstrap.csv`, `baseline_summary.json` | thresholds set on the evaluation frames (P5); nuScenes mini, 9 scenes with pedestrians; person only; onnxruntime, not the board | fine-tuning in Autoware's classes (M06 H1); success threshold X (D4) |
| P-c | Models of that size fit the frame budget on a candidate node NPU | ST YOLOX-nano d033 256 px 9.70 ms, 320 px 13.51 ms, d050 256 px 20.13 ms on an STM32N6570-DK, within 3 % of the zoo; 0.196 GMACs (d033 256) vs 51.07 GMACs for Autoware's detection part | MEASURED (board, graph counts) | `model_comparison/scripts/devcloud_summary.py`, `onnx_profile.py` | `model_comparison/results/devcloud_summary.csv`, `onnx_profile.csv` | network only (no ISP, no post-processing); weights counted in internal RAM in these runs; 1 class | multi-task head within 33.3 ms (M06 H2) |
| P-d | Many node cameras keep detection when one unit fails and brake earlier for occluded pedestrians (Tier 1 / 2, no Autoware) | occluded pedestrian at 50 km/h: C90 stop 4 / 4, REF hit 4 / 4; best REF camera removed: crossing VRU lost in S1, S1E, S2; C90 keeps every cell | MEASURED, 2 seeds | `M05_carla_node_layouts/carla_checks/` (`metrics.py`, `run_aeb.py`) | `carla_checks/runs/night1/night1_summary.md`; `docs/NIGHT1_RESULTS.md` sections 1 to 3 | 2 seeds; simple AEB, not Autoware; YOLO11n COCO in CARLA renders | Autoware closed loop with node arms (M05 steps 1 to 3) |
| P-e | With node processing, the central camera DNN share and the camera-link rate no longer grow with camera pixels (DERIVED) | central DNN share of one Orin: 2.0 % (nuScenes rig) and 66.1 % (modern 14-camera rig) for raw images, 0.0 % with node outputs; camera links 1244.2 vs 0.3 Mbit/s (nuScenes rig); the work moves to the nodes (1709 nodes of 256 px for the modern rig at equal pixels) | DERIVED from MEASURED per-pixel costs; Orin utilisation 30 % and modern rig resolution ASSUMED | `fusion/scaling.py` | `report.md` section 11 | ASSUMED utilisation and rig; for the nuScenes rig the central share is only 2.0 % of one Orin, so the case rests on the modern 14-camera rig (66.1 %); the work moves to 1709 nodes there, whose cost is not estimated; detection accuracy at equal pixels not shown | central unit requirements; cost model (promotor wk5, wk8: scalability in the abstract) |

## Gaps the promotor-style review pointed out (2026-11-30)

- No cost figure anywhere (node hardware, wiring, central unit), although the supervisors framed the architecture as a
  cost question (wk5, 19 Oct). `analytic/h7_cost_power.py` exists in M03; check what it covers before the draft.
- The research questions are not yet written as a list; the "Motivates" column is input for that, not a substitute.
- Scope: the CARLA tiers (P-d) may belong to track 2; the question to the supervisors is still open.

## Known accuracy items (from the interim audit, tests P1 to P6)

- P2: node curves were not from a deployable model. Partly fixed by M06 step 2 (ST's own int8 model on the node tiles).
- P4: reference detector YOLO11n 1280 px vs Autoware's YOLOX 960 px. Fixed for pedestrians by M06 step 1.
- P5: fusion and equal-FP thresholds tuned on the evaluation frames. State as a limitation, or retune on a separate
  split (M06 revision item R2).

## Suggested pick (for the author to decide)

P-a, P-b and P-c form one chain (resolution, then model quality, then fits on the device) and each motivates a
semester 2 step. P-d or P-e as the fourth: P-e answers the promotor's scalability point directly, P-d is the only
closed-loop evidence but rests on 2 seeds and a non-Autoware controller.
