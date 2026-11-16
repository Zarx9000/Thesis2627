# Many smart sensor nodes vs a conventional sensor suite: meeting brief

Michiel de Jong, 11 Nov 2026. Labels: **M** = MEASURED (script in this repo), **S [n]** = SOURCED (reference n in `report.md`), **A** = ASSUMED. Recall is given relative to the reference: YOLO11n on the full 1600x900 image at 1280 px (1.00 = equal).

## Verdict: under which requirements and configuration do many nodes pay off?

Many nodes pay off when three conditions hold together. (1) The requirement is an **urban ODD up to about 50 km/h**, where pedestrians must be seen at 15 to 25 m: 18 nodes (bare coverage) or 34 nodes (every direction seen twice) meet it, with lenses mixed per sector; the case is strongest at 30 km/h or below (8 to 14 nodes). (2) The goal is **low central load and fault tolerance**, not lowest part cost: the nodes send 9 to 17 Mbit/s instead of 2,488 Mbit/s, need no central GPU for detection, and lose no direction after one node failure. (3) Each node is **narrow enough**: detection follows pixels on target, so a 256 px node needs a 20 deg lens for 20 m and an 11.6 deg lens to equal the conventional camera. They do not pay off for highway speeds with cameras alone (no option reaches 130 m; radar is needed), when cost is the only criterion at 50 USD per node (break-even is 16 nodes against 6 cameras, with all prices assumed), or when nodes must sit low in the body shell where dirt hits them all at once.

## ODD and architecture: where to investigate

Three architectures differ in what the sensor sends: **A** satellite (raw data to a central unit, the trend for higher autonomy), **B** smart pre-processing (depth, segmentation, grid: 85 B to 6.4 KB per frame, M), **C** smart object-level (28 to 108 B, M; the architecture tested here). Camera nodes needed per ODD speed (50 % per-frame criterion, 1x / 2x coverage; requirements A, `r2_odd_sweep.py`):

| ODD | Nodes | Verdict |
|---|---|---|
| 10 to 20 km/h (parking, manoeuvres) | 5 / 10 | Strong case |
| 30 km/h (shuttle, delivery, campus) | 8 / 14, about 830 USD vs 949 USD (A) | Strongest case |
| 40 to 50 km/h (urban) | 17 to 18 / 32 to 34 | Crossover zone |
| 70 to 100 km/h | 19 to 25 / 36 to 46 | Marginal: the 6-camera rig itself fails above 60 km/h |
| 130 km/h | no lens reaches 130 m | Radar, LiDAR or long-focal cameras needed |

The jump between 30 and 40 km/h comes from the assumed side range. Hypothesis (not checked against commercial systems): forward long range stays central at higher autonomy, and nodes serve as the near-field surround. **Premise to test:** raw ingest of 6 cameras is 294 MB/s (M), small against the memory bandwidth of a central board, so the case for nodes rests on removing the central DNN, not on the link; measure the Orin's memory use per camera. Information age gains only 23 ms (0.32 m at 50 km/h): detection range, not latency, sets the safe speed. Figure: `figures/r2_odd_sweep.png`.

## Claims

| Claim | Key number | Label | Conf. | Holds? |
|---|---|---|---|---|
| H1 Tiling restores angular resolution | 11.6 deg nodes, int8: relative recall 1.03 / 1.07 / 1.29 (pedestrian, 10-20 / 20-30 / 30-40 m), 0.90 / 0.93 / 0.98 (vehicle). One node per camera: 0.31 / 0.02 | M | high | Holds, costs nodes: 32 per 360 deg ring |
| Node-realistic detector | Pixels for 50 % of plateau recall, pedestrian: int8 34.8, float32 35.5, YOLO11x 25.3 (upper bound) | M | medium | Int8 loss negligible in emulation, not yet on the board |
| D1 Long range at speed | Pedestrian range (90 % of plateau): 14 m (30 deg), 21.5 m (20 deg), 37 m (11.6 deg), 20 m (reference). 130 km/h needs 130 m (A) | M + A | medium | Loses on highway, radar 250 m S [1] |
| H2 Wide-baseline triangulation | 14.5x better depth than a 0.12 m stereo node; 0.2 deg yaw error (A) leaves 4.2x; needs 0.06 deg | derived, A | medium | Partially |
| H3 Central bandwidth and compute | 491 kbit/s per node (2,000 B A, 30 Hz) vs 415 Mbit/s per raw camera: 845x. DNN work for 34 nodes 1,061 GFLOPs/s vs 1,077 centrally | M + A | high | Bandwidth holds; compute is moved, not removed |
| H4 Graceful degradation | One camera lost: 52 deg blind. 34-node layout: no blind direction after 3 random failures (P < 0.001) | M (geometry) | high | Holds for independent failures |
| H4 Common causes | One bus segment, contiguous wiring: 104 deg blind; interleaved: 0. Dirt on low nodes (A): coverage 0.24 to 0.00 | M + A | medium | Fails unless designed for |
| H5 Wiring | 34 nodes: 5 central ports, 38 m; 6 cameras: 6 ports, 14 m | derived, A | medium | Fewer ports, more cable |
| H6 Occlusion | Pedestrian between parked cars: best viewpoint gains 0.54 m at 30 km/h, 0.49 m at 50 km/h | M (geometry), scene A | medium | Fails: car too narrow |
| H7 Cost and power | 18 nodes 1,045 USD, 31 W; 34 nodes 1,877 USD, 49 W; 6 cameras 949 USD, 69 W | A | low | Power yes, cost only at 1x |
| H8 Latency | Information age 63 ms (30 Hz) vs 86 ms (12 Hz). 23.84 ms inference S [2] leaves 4.5 ms at 30 Hz | S + A | medium | Holds, 30 Hz is marginal |
| Fusion penalty | 22 % of objects cut by a seam at 0 % overlap: relative recall 0.84 (0.65 if narrow); 0.99 with 10 % overlap. 9 % of objects then reported twice | M | high | Solved by 10-20 % overlap |
| Calibration and sync | Free-running 30 Hz: 0.46 m error at 50 km/h. 34 nodes: 204 extrinsic parameters | derived | high | Real cost |
| Failure rate | 34 nodes: 5.7x the repairs of 6 cameras (FIT A) | A | low | Real cost |

## Fusion levels: what should the nodes send? (new, 16 Nov)

Testbench on nuScenes mini (404 keyframes, camera + LiDAR + radar, Autoware fusion nodes reimplemented, classical LiDAR detection; RELATIVE results only, see `report.md` 9.5). M = `fusion/run_fusion.py`.

| Route | What crosses the links | Link | mAP (M) | Weak point |
|---|---|---|---|---|
| Late: object lists | camera objects + LiDAR boxes | 0.4 Mbit/s | 0.067 | localisation: camera range uncorrected |
| ROI depth | node ROIs + LiDAR obstacle points | 21 Mbit/s | 0.148 | needs calibration < 0.5 deg |
| Paint | 3-class node masks (53 to 65 B) + LiDAR points | 21 Mbit/s | 0.201 | 72 SegFormer nodes: 3,049 GFLOPs/s |
| Autoware-like ROI-to-cluster | central 1280 px detector + LiDAR clusters | 123 Mbit/s | 0.081 | cluster merging (classical LiDAR) |
| Central reference ROI depth | JPEG + LiDAR obstacle points | 123 Mbit/s | 0.189 | camera link 103 Mbit/s |

Message: **object lists see as much (recall 0.68 vs 0.70, not significant) but place it worse** (recall within 1 m 0.06 to 0.10 lower, significant over scenes). The best split keeps the camera on the nodes and sends LiDAR depth centrally: ROI depth with node ROIs reaches 78 % of the central mAP, node masks 106 %. Mid-level fusion is brittle: 1 deg camera yaw error costs 0.04 mAP, LiDAR failure leaves paint with nothing, while late fusion degrades to the surviving sensor. Figures: `figures/fusion_pareto.png`, `fusion_sensitivity.png`.

Question for the supervisors: **may the nodes send ROIs or masks (a few hundred bytes) instead of only objects?** That one interface decision moves mAP by a factor of 2 to 3 in this setting.

## Autoware-complete node interfaces (new, 16 Nov)

Web report: https://claude.ai/artifact/UUfXW5i9FJfQyq4bH1fs93 (share it from the page before the meeting). M = `fusion/bundles.py`.

| Design | Link | Tracked mAP (M) | Footprints wrongly free (M) |
|---|---|---|---|
| B0 conventional | 124 Mbit/s | 0.212 | 5.7% |
| B1 node ROIs + LiDAR points | 22 Mbit/s | 0.152 | 16.1% |
| B2 object lists everywhere | 1.6 Mbit/s | 0.061 | 14.9% |
| B3 camera nodes + radar, no LiDAR | 1.2 Mbit/s | 0.062 | 22.6% |

Proposal: B1 as the node interface, LiDAR kept for range and free space, dedicated traffic-light nodes. Central compute no longer scales with camera pixels, but the DNN work moves to the nodes rather than disappearing.

## Key figures (in `figures/`)

`nuscenes_relative_recall.png` (recall vs distance per lens), `d1_range_vs_speed.png` (stopping distance vs range), `h4_degradation.png` and `sim_failures_urban.png` (coverage after failures), `h3_bandwidth.png` (bandwidth vs N), `h7_cost_power.png` (cost and power vs N), `r2_odd_sweep.png` (nodes vs ODD speed).

## Recommended hybrid configuration (urban, extendable)

**20 camera nodes + 5 radars**, all at 256x256, object lists only:
- Forward +-30 deg: 6 nodes of 20 deg at windscreen height (36 m at the 50 % criterion), 2 nodes of 90 deg for the near field.
- Sides and rear: 12 nodes of 60 deg around the body, each direction seen twice.
- 1 front long-range radar (vehicles to 250 m S [1]) and 4 corner radars for presence beyond camera range.
- 3 interleaved 10BASE-T1S segments, hardware-timestamped sync, CPU-class central unit.
- Nominal 1,664 USD, 66 W, 10.9 Mbit/s (prices A). With the stricter 90 % single-frame criterion: 42 nodes.

## The five hardest questions

1. **"A 256 px image cannot see far. Why would this work?"** Range depends on pixels per degree, not pixels per sensor. An 11.6 deg node has the focal length of the 1600 px camera and measured 1.07 relative recall at 20-30 m. The price is node count and a thin vertical strip, so wide nodes are still needed nearby (vehicle recall 0.22 under 10 m without them).
2. **"Your baseline is weak: a central GPU can run a bigger model."** Correct. YOLO11x on the same tiles reaches the plateau with 25 px instead of 35 px. My reference is the same small network on the full image, so the comparison isolates resolution, not model size. A central large model would beat both.
3. **"What is lost with object-level fusion?"** Measured: objects cut by a view boundary (22 %) lose recall unless views overlap 10-20 %; then 9-18 % of objects arrive twice and must be associated. Not measured: features that only raw-data fusion can use, and 3D accuracy.
4. **"Is it cheaper?"** Not shown. At 50 USD per node, 18 nodes cost about the same as 6 cameras with a GPU-class computer, 34 nodes about twice. Parity at 34 nodes needs about 22 USD per node. Every price is assumed.
5. **"Does a real STM32N6 reach these numbers?"** Unknown. Latency is a vendor figure (23.84 ms), the int8 model is an ONNX Runtime emulation, and the images are downsampled nuScenes frames, not a VGA sensor.

## Questions for the supervisors

1. Which ODD and speed should the thesis design for: low-speed urban (30 km/h) or up to 50 km/h, with highway as an explicit limit? Is architecture B (pre-processing) or C (object lists) the target?
2. Per-frame recall or track-level detection as the requirement (18-34 vs 30-55 nodes)?
3. Where may nodes be mounted: windscreen and roof line, or only the body shell?
4. Is 30 Hz a requirement? Is 10BASE-T1S (8 nodes per segment) the intended bus?
5. Is redundancy (2x overlap) part of the value proposition, or should cost parity at 1x be the target?

## Next measurements on the STM32N6 board

1. End-to-end latency at 256x256 and 192x192: capture, ISP, inference, NMS, transmit (check the 33.3 ms budget).
2. Accuracy of the ST-quantised model on the same nuScenes tiles (compare with the 34.8 px curve).
3. Power per frame at 10, 20 and 30 Hz, active and idle.
4. Bytes per frame for object lists in real scenes, and bus load with 8 nodes on one segment.
5. Timestamp accuracy between two boards (target under 1 ms).
