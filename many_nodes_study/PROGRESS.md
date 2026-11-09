# Many-nodes study: progress

## Current phase

Phase 2 finished (2026-11-10, night run). **Waiting for review before the Phase 3 write-up,
`meeting_brief.md` and `report.md`.**

## In progress (2026-11-10, review round 1 additions; session stopped on a usage limit)

Done and committed:
- Item 5: exact-match 11.6 deg node (`node_tele`) replaces the 10.3 deg node in the config and scripts.
- Item 4: `analytic/h6_occlusion.py` rewritten for the pedestrian emerging between parked cars, reported as metres of travel and impact speed at 30 and 50 km/h. MEASURED by the script (scene ASSUMED): best viewpoint on the car gains 0.54 m at 30 km/h (impact 13.2 -> 9.5 km/h) and 0.49 m at 50 km/h (37.1 -> 36.1 km/h).
- Item 2: `analytic/r1_requirement_layout.py` written and run once WITH THE OLD float32 recall curve (h90 = 60.4 px). Provisional: 27 nodes (1x) / 53 nodes (2x overlap) for the urban 50 km/h requirement set, 20 / 39 with radars. Must be rerun after the int8 curve exists.
- Items 1 and 3: `emulation/nuscenes_detectors.py` (YOLO11x, YOLO11n float32, YOLO11n int8; tilings with 0 / 10 / 20 / 33 / 50 % overlap; 11.6 deg tiles) and `nuscenes_detectors_analyse.py` written and smoke-tested on 3 keyframes.

Not done yet:
- The full three-detector run was started in the background; check `data/emulation_cache/preds.npy` (should hold about 2,424 images). If missing, rerun `emulation/nuscenes_detectors.py` (about 50 min).
- Then: `emulation/nuscenes_detectors_analyse.py` (writes the int8 recall curve), rerun all `analytic/*.py` (r1 first), `sim/run_mc.py` for both layouts.
- `results/calibration/detect_model_nuscenes.json` is still the OLD float32 model until that analysis runs. Numbers below under "Findings so far" are from before these additions.
- `meeting_brief.md`, `report.md`, the quiz.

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
