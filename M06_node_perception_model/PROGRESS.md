# M06 node perception model: progress

Dated log, newest first. Plan: [`docs/PLAN.md`](docs/PLAN.md).

## Current phase (updated 2026-12-16)

Steps 1 and 2 done, plus the pixel-height analysis, the curves for M03's layout verdict, decision D4 (X = 0),
the FP budget per vehicle and the two probes (all 2026-11-30, log below). Held-out thresholds by scene half done
(2026-12-16, `checks/`). Still open before step 3: the sensitivity row that counts duplicate detections as FP (P5 / R2). The order of the later steps
(board check of a YOLO11n-class model, fine-tuning, D3) is proposed in the promotor-style review of 2026-11-30
and is for the author to decide (plan section 8 not yet changed).

## Log

### 2026-12-16: report figures, paired size differences, YOLO11n on the board

New in `checks/`: `size_ladder_paired.py` (paired intervals, YOLO11m - n +0.103 [0.070, 0.144], Autoware tiles - m +0.012 [-0.047, 0.059], MEASURED); `devcloud_reports_yolo11n.py` (YOLO11n 20.02 ms on the STM32N6570-DK, Developer Cloud 2026-12-16, against 26.39 ms in the ST zoo; matched by file name); `report_figures_4_2.py` (report Figures 4.1 and 4.2). Details: [`docs/CHECKS_4.2.md`](docs/CHECKS_4.2.md).

### 2026-12-16: size ladder figure

New: `checks/size_ladder_figure.py` (`figures/checks_size_ladder.png`, interim report Figure 4.2): the size ladder of check B as recall with 95 % intervals against GMACs per 256 px tile; draws `checks_size_ladder*.csv` only and asserts the two agree.

### 2026-12-16: held-out thresholds and size ladder

New: `checks/` (summary [`docs/CHECKS_4.2.md`](docs/CHECKS_4.2.md)). (A) Equal-FP thresholds chosen on one fixed
half of the scenes and scored on the other: recall moves -0.005 to +0.010 on every probes and downscaled row
(MEASURED); the n3_o50 gap chain keeps its order, total 0.186 in-sample, 0.176 held-out. (B) COCO YOLO11 FP32 on the
n3_o50 tiles at Autoware's FP per image: n 0.498, s 0.562, m 0.601, Autoware on tiles 0.613; Autoware minus m 0.012
[-0.047, 0.059] (MEASURED, scene bootstrap).

### 2026-12-06: gap chain chart

New: `zoo/probes_chain_figure.py` (`figures/probes_chain_n3_o50.png`): the n3_o50 gap chain of 2026-11-30 as a
staircase (66.6 -> 66.6 -> 61.3 -> 49.8 -> 48.0 %, steps 0 / 5 / 12 / 2 pp with their intervals); draws
`probes_summary.csv` and `probes_chain.csv` only and asserts the two agree.

### 2026-12-06: resolution test for vehicles too

New: `baseline/downscaled_by_group.py` (`results/downscaled_by_group.csv`). The downscaled Autoware caches hold all
classes, so the resolution test is now per group, at equal FP (MEASURED, recall 0 to 50 m, pedestrians / vehicles):
full image 0.67 / 0.88, n3_o50 scale 0.67 / 0.88, n2 0.65 / 0.89, n1 0.47 / 0.84. Vehicles lose at most 4 points even
at one node per camera; pedestrians lose 19 there. The native-tile probe (Autoware on 256 px tiles) stays pedestrian
only (its cache stored persons only).

### 2026-12-06: node setups distance figure at equal false positives

`baseline/node_setups_distance_figure.py` now uses the step 2 equal-FP rule for every curve (it used default
thresholds), per group; for the vehicle panel the new runner `zoo/node_vehicle_dets.py` stores YOLO11n int8 vehicle
boxes on the n1, n2, n3_o50 and t116 tiles down to 0.05 (7.6 min CPU). Recall 0 to 50 m, pedestrians / vehicles
(MEASURED; thresholds and FP reached in `results/node_setups_equal_fp_thresholds.csv`): Autoware 0.67 / 0.88,
YOLO11n full image 0.58 / 0.78, n1 0.25 / 0.70, n2 0.42 / 0.76, n3_o50 0.48 / 0.74, t116 0.45 / 0.53. t116 needs the
strictest thresholds (0.33 / 0.47: 12 tiles share the per-image FP budget). n1 stays below the FP target (0.41 of
0.46, 1.70 of 1.85), so its recall is a lower bound. Pedestrian node recalls reproduce step 2, full-image rows
reproduce `reference_detectors.csv` (asserted). `baseline/t116_near_vehicle_check.py` redone at t116's equal-FP
threshold: 453 of 556 near vehicles missed, all larger than a tile, 65 % with a fragment box (median IoU 0.19), 19 %
other boxes, 17 % none. Code review (medium): edge cases, image-count and stale-threshold checks, FP range in the
figure title.

### 2026-12-06: t116 near-vehicle dip checked on the detections

New: `baseline/t116_near_vehicle_check.py` (`results/t116_near_vehicle_check.csv`). Vehicles 0 to 10 m, visibility
>= 2, YOLO11n int8 t116 at >= 0.25 (as M03): recall 0.20 (556 vehicles, 443 missed; MEASURED). All 443 missed
vehicles are wider or taller than one tile (256 px). 311 (70 %) have a fragment box (at least 80 % of the box inside
the label, covering at least 10 % of it; cut-offs ASSUMED): best fragment IoU median 0.19, covering a median 0.19 of
the label, so below the 0.3 match. 90 (20 %) have other touching boxes, 42 (9 %) none. The size explanation of the dip
holds for most misses; it is a scoring effect of one node against the whole label, which a central merge of fragments
would have to resolve.

### 2026-12-06: node setups figure with all four layouts

New: `baseline/node_setups_distance_figure.py` (`figures/node_setups_recall_vs_distance.png`,
`results/node_setups_recall_vs_distance.csv`): the step 1 distance figure with n2 and n3_o50 added (it showed only
n1 and t116, no reason recorded) and cut to the nuScenes benchmark ranges like the Autoware reference figure. Default
thresholds (Autoware > 0.35, YOLO11n >= 0.25), not equal FP. The Autoware, YOLO11n 1280, n1 and t116 curves reproduce
`baseline_recall_vs_distance.csv` (asserted). MEASURED, nuScenes mini.

### 2026-12-05: is Autoware's lead training or size? Two more full-image detectors

New: `baseline/reference_detectors.py` (runner) and `baseline/reference_detectors_analyse.py`. Same images, labels and
matching as step 1; equal-FP rule of step 2 (threshold on the evaluation frames, P5); 0 to 50 m; 95 % scene
bootstrap (MEASURED; `results/reference_detectors*.csv`, `figures/reference_detectors.png`). Recall at YOLOX-s+'s FP
rate (pedestrians 0.46, vehicles 1.85 FP per image):
- Autoware YOLOX-s+ (Autoware 8 classes, T4 fine-tuned, 14.8 M params): pedestrians 0.67, vehicles 0.88.
- Autoware YOLOX-tiny (Autoware 8 classes, training data not documented, 5.2 M, 960 x 608): 0.61 / 0.85; difference to YOLOX-s+ +0.05 (-0.03 to 0.15) /
  +0.03 (-0.01 to 0.07).
- YOLO11x (COCO, 57.0 M, 1280 px): 0.69 / 0.88; difference -0.02 (-0.08 to 0.03) / -0.00 (-0.02 to 0.01).
- YOLO11n (COCO, 2.6 M, 1280 px): 0.58 / 0.78; difference +0.08 (0.02 to 0.13) / +0.10 (0.04 to 0.18).
- Training data (Autoware Hugging Face model card, read 2026-12-05): "training datasets ... of the T4 finetuned
  variants are not publicly documented"; nothing is stated for yolox-tiny. "Automotive training" is therefore likely
  for YOLOX-s+ (T4 = TIER IV fine-tuned, 8 Autoware classes) but not documented, and unknown for YOLOX-tiny.
- Reading: a large COCO model matches Autoware's YOLOX-s+ on these frames, and Autoware's small model is not clearly
  better than the small COCO model (0.61 vs 0.58 pedestrians, 0.85 vs 0.78 vehicles,
  differences not tested pairwise). On nuScenes mini, model size explains Autoware's lead at least as well as
  automotive training; this weakens "a large part of the gap can be recovered by training on automotive data" (it is
  not excluded: fine-tuning on nuScenes itself is a different, in-domain test). YOLO11x also sees 1280 px against
  960 px. Not equal compute: YOLO11x is about 4x YOLOX-s+'s parameters.
- Checks: YOLOX-s+ rows reproduce step 1 (0.666 / 0.881); YOLOX-tiny input BGR 0 to 255 (`--tiny-check 20`: person
  17/20, vehicle 36/39; scaled to 0 to 1: nothing); box caps never reached (at most 76 boxes per image for tiny, 67
  for YOLO). Code review (medium): image-count check, per-model VRAM, equal-FP edge cases fixed; YOLOX-tiny's NMS is
  redone in Python (per class, IoU 0.3, max 100), not TensorRT's plugin.

### 2026-12-05: Autoware reference figure and the reasons for the evaluation choices

New: `baseline/autoware_reference_figure.py` (`figures/baseline_autoware_reference.png`,
`results/baseline_reference_variants.csv`): Autoware alone, recall per distance bin 0 to 100 m, MEASURED. 0 to 50 m
pedestrians / vehicles: primary (IoU 0.3, visibility >= 2) 0.67 / 0.88; IoU 0.5 0.50 / 0.86; all visibilities
0.53 / 0.73. Reasons for the choices (inherited from M03, written down here):
- IoU 0.3: the labels are projected 3D cuboids, looser than the object (M03 report 4.2); the loss at IoU 0.5 falls
  almost entirely on pedestrians (thin objects in loose boxes). The nuScenes benchmark itself uses no IoU but a 2 m
  centre distance on the ground plane (devkit `detection_cvpr_2019.json`, SOURCED).
- Visibility >= 2 (at least 40 % visible; nuScenes bins 0-40, 40-60, 60-80, 80-100 %, computed over all 6 cameras,
  devkit `schema_nuscenes.md`, SOURCED): mostly hidden objects are not a fair target for any camera detector; caveat:
  the level is over all cameras, not per image.
- 0 to 50 m: the nuScenes detection benchmark range is 50 m for vehicles and 40 m for pedestrians (devkit, SOURCED),
  so 50 m is the benchmark range for vehicles and stricter than it for pedestrians; beyond 50 m the pedestrian bins
  are small (300 and 93 labels). The figure shows only the benchmark ranges (author's choice, same day); pedestrian
  recall 0 to 40 m 0.68 (0 to 50 m 0.67), vehicles 0 to 50 m 0.88; the CSV keeps all bins to 100 m.

### 2026-12-05: can the int8 node models run on the GPU instead? (check, no code kept)

Throwaway test outside the repository (separate venv on D:, `onnxruntime-gpu`, ST YOLOX-nano 256 px `qdq_int8.onnx`,
CUDA and cuDNN DLLs borrowed from the M03 PyTorch 2.14 cu126 install; driver 595.97, MEASURED):
- onnxruntime-gpu 1.31.1 (PyPI, built for CUDA 13) does not find `cudart64_13.dll` and silently falls back to the CPU
  (session providers CPU only, identical outputs and speed): a run would look like a GPU run but is not.
- onnxruntime-gpu 1.23.2 (CUDA 12) runs on the CUDA EP (warning: `nvrtc64_120_0.dll` missing, not fatal), 18 ms vs
  60 ms per batch of 16 tiles, but the objectness scores differ from the CPU by up to 0.29 on real tiles (16 tiles of
  one CAM_FRONT image): the CPU EP runs integer kernels (QLinearConv), the CUDA EP runs the QDQ graph with float
  convolutions, so it is a different int8 emulation, not the same model faster.
- Reading: keep the int8 runs on the CPU (closer to integer NPU arithmetic, and the cached results stay valid); the
  CPU runs take 11 to 18 min, so speed is no reason to switch. TensorRT int8 (real int8 on the GPU) not tried: needs
  the TensorRT libraries.

### 2026-12-05: example frames with detections (pictures for the weekly update)

New: `zoo/example_frames.py` (cache only, no model run, CPU about 20 s). Five figures in `figures/examples_*.png` (the fifth, added the same day, `examples_tilings.png`, draws the four node layouts), frames
chosen by fixed rules (`results/examples_frames.csv`), operating points as in the results (recalls asserted against
`zoo_summary.csv` and `probes_summary.csv`; YOLO11n n3_o50 0.4802 against 0.4796, the same small difference as in
`zoo_pixel_height_gap.csv`): far pedestrians (image 82, Autoware 14 of 19 target persons, YOLO11n int8 n3_o50 8 of 19);
1 node per camera (image 1709, Autoware 12 of 14 on the full image, 1 of 14 on the image shrunk to x0.16); ST
YOLOX-nano n3_o50 at 0.25 vs 0.893 (image 82, 15 of 19 with 23 false positives vs 1 of 19 with 0); Autoware's truck
box over a trailer (image 989). Single frames chosen to show each problem at its worst: illustrations, not evidence.

### 2026-12-01: FP budget, sensitivity to people outside the tiles

New: `zoo/zoo_fp_budget_inview.py`. The node curve in `zoo_fp_budget.py` uses M03's selection rule, which checks
box size only; the narrow tilings cover a horizontal strip of the image, so people above, below or cut by it count
as node misses while the rig sees the full image (YOLO11n, N = 18, t116: 85 of 1994 people less than 90 % inside any
tile, recall 0.20 against 0.61, MEASURED). Refit without them, same thresholds (`results/zoo_fp_budget_inview.csv`,
urban_50, overlap 1, DERIVED from MEASURED fits; cut-offs ASSUMED):
- X = 0: still no consistent N for either model; with the 0.9 cut-off YOLO11n needs 1.5 to 2.0 times the budgeted
  nodes for N = 12 to 32 (32 for N = 18, committed 42).
- X = 0.05, smallest consistent N for YOLO11n: 34 (committed), 32 (0.5 cut-off), 26 (0.9 cut-off; N = 30 fails
  again). ST YOLOX-nano: none. Overlap 2: none.
- Reading: "no layout at X = 0" holds; the node counts (34 nodes, 2.0 to 2.6 times) depend on this choice. Dropping
  the people favours the node: it assumes the layout covers the vertical band where pedestrians appear.
- Found on the way: M03 `results/analytic/p2_rig_recall.csv` is rounded to 3 decimals; using it as the target
  instead of the unrounded values changes node counts (plateaus sit a few thousandths above the target). The
  committed M03 tables are correct (rerun reproduces them); the new script computes the target as M03 does.

### 2026-11-30: FP budget per vehicle and the two probes (what "model" is made of)

New: `zoo/zoo_fp_budget.py`, `zoo/probes_nuscenes.py` (Autoware's YOLOX-s+ on the native 256 px node tiles in a
3 x 3 mosaic, CPU 50 min; YOLO11n FP32 on the same tiles, GPU, TF32 off, 2.3 min), `zoo/probes_analyse.py`.
Pedestrians, nuScenes mini, thresholds chosen on the evaluation frames (P5); intervals scene bootstrap 95 % over the
10 scenes with thresholds fixed (optimistic).
- Gap chain at n3_o50, 0 to 50 m, equal FP per camera image (MEASURED, `results/probes_chain.csv`): of the +0.186
  (0.123 to 0.235) between Autoware and YOLO11n int8, pixel information 0.000, network input 960 upsampled to 256
  native +0.052 (0.040 to 0.061), capacity and training (Autoware to YOLO11n FP32 on the same tiles) +0.115 (0.060
  to 0.154), quantisation +0.019 (0.011 to 0.024). n1: pixels +0.191, input +0.017 (-0.039 to 0.059), capacity and
  training +0.192, int8 +0.015. t116 (11.6 deg nodes, the narrow lens the solver picks for long ranges): tiling
  and input from the full image +0.149 (0.091 to 0.216; mixes tiling, input size and more pixels, and the strict
  per-camera threshold of 12 tiles), capacity and training +0.054 (-0.027 to 0.101), int8 +0.016. At n3_o50 the
  input and capacity intervals touch (0.061 and 0.060); the chain uses FP per camera image, not D4's per vehicle.
- Reading of the chain: at n3_o50, capacity and training is the largest single link (about 62 % of the gap, wide
  interval); architecture, model size and training data are not separable here (YOLOX-s+ with Autoware's training
  against a nano COCO model). At n1 pixels weigh as much as capacity. int8 costs 0.015 to 0.019 for YOLO11n with our
  own post-training quantisation, Ultralytics FP32 on the GPU against the step 2 ONNX pipeline (pipeline differences
  included), not for the deployable ST model or the real node toolchain. The 0.05 input link is an upper bound on
  the input effect: it also carries the stricter threshold that tiles need and the mosaic artefacts (context and
  NMS across cells), and it is Autoware's model, not the node's; a node run at a larger input would test it.
- FP budget per vehicle (`results/zoo_fp_budget*.csv`): the rig makes 6 x 0.46 = 2.76 FP per frame (DERIVED from
  step 2); with each of N nodes at 2.76 / N, the refitted YOLO11n plateau is 0.78 (N = 12), 0.77 (18), 0.755 (24),
  0.74 (32), 0.72 (42); ST 0.67 to 0.58 for N = 12 to 42 (DERIVED from MEASURED fits; grid N = 6, 10 to 48 in steps
  of 2, 64, 96). The per-camera rule gave 0.67 (`results/detect_model_m06.json`) because it uses cross-tile NMS and
  very strict thresholds on the many-tile layouts; this budget uses no cross-tile NMS (see the limits).
- Layout consistency in M03 (`analytic/p2_curve_swap.py`, `results/analytic/p2_fp_budget_layout.csv`, urban_50,
  full-image target up to 0.757, DERIVED): at X = 0 no N on the grid is consistent (N <= 12 needs 24, N = 14 needs
  29, N = 22 needs 56, from N = 24 on the side sectors fail: the plateau drops below 0.757). At X = 0.05 the smallest
  consistent layout on the grid is 34 nodes at 1x (curve for 34 needs 34). The deployable ST model is consistent
  nowhere. So for the emulated YOLO11n the plateau stays above the highest sector target (0.757) up to N = 22 and drops below it from N = 24, but wherever it is above, the layout needs 2.0 to 2.6 times the nodes the budget allows (24 for 12, 29 for 14, 42 for 18, 56 for 22); with eval-frame thresholds (P5) and a non-deployable
  model (P2). The margins are a few thousandths, inside the evaluation interval (about +/- 0.06): read this as
  an X-against-node-count curve, not as pass or fail.
- Limits: tiles of nuScenes cameras stand in for nodes with their own optics (FP rate per node ASSUMED to transfer);
  in the budget, duplicate detections and tile-edge fragments on a labelled person are not FP (central merger
  assumed; favours the node), an FP seen by two overlapping tiles counts twice (conservative), and the rig's boxes
  went through Autoware's NMS while the node's went through none; Autoware's NMS runs over the whole mosaic (probe
  header); single-frame, no tracking; person only.

### 2026-11-30: decision D4 (X) taken: X = 0 against Autoware

The author chose X = 0 against Autoware's absolute per-frame recall of fully visible pedestrians per sector (plan
section 9, D4; revision draft R1 option a), after the P2 numbers below. With today's models and this fit no node
layout passes: the rig's target is 0.73 to 0.76 for urban_50 (Autoware on full images; 0.76 to 0.78 with the pooled
curve; up to 0.81 for urban_50_radar), the node plateau 0.67 at equal FP to Autoware (0.72 at a fixed score 0.25,
with more false positives; YOLO11n is an onnxruntime emulation, not deployed). Step 3 therefore needs a node plateau
above the highest sector target (at least 0.76; 0.81 for the radar variant) plus room for the evaluation interval
(about +/- 0.06 on mini): necessary, not sufficient. Y for H2 stays open.
Promotor-style review the same day (for the author to decide): present D4 as a proposal to the supervisors
(non-inferiority on a held-out set at an equal FP-per-vehicle budget, the X-against-node-count curve as the
result, a mission-level check later), and do before step 3: (1) an FP-per-vehicle budget (N nodes give about N / 6
times the rig's false positives today); (2) two probes, Autoware's YOLOX-s+ directly on the 256 px node tiles and
YOLO11n FP32 against int8 on the same tiles, to split "model" into input size, capacity, training and
quantisation; (3) the held-out split (P5 / R2). Texts updated: PLAN H1, D4, step 3 gate, risk 1; M03 report
section 6 and threat 2 and the positioning notes carry superseded pointers.

### 2026-11-30: curves for M03's layout verdict (P2, P4)

`zoo/zoo_detect_curves.py` writes `results/detect_model_m06.json` (MEASURED fits, nuScenes mini, fully visible
pedestrians): node YOLO11n int8 at equal FP plateau 0.67 (with cross-tile NMS; 0.72 at score 0.25 without, M03's
rule, asserted to reproduce M03's curve), ST YOLOX-nano 0.54, Autoware YOLOX-s+ 0.84 on full images (0.85 pooled with
the downscaled images). Used by M03 `analytic/p2_curve_swap.py`: under X = 0 the node plateau decides. Detail: M03
PROGRESS, 2026-11-30.

### 2026-11-30: distance at equal pixel height (within-configuration test)

`zoo/zoo_distance_test.py`, pedestrians with visibility >= 2 at all distances (no 50 m cap, unlike step 2), fixed
scores (YOLO11n >= 0.25, Autoware > 0.35, as step 2), nuScenes mini only (MEASURED; scene bootstrap 95 % intervals;
`results/zoo_distance_test_*.csv`). Reviewer fixes applied the same day: the first version's bootstrap kept the
original near / far weights in every resample (biased, lopsided intervals) and used all pixel bins.
- Within one configuration (test B), each pixel bin split at its median distance; primary variant bins up to 48 px.
  Far minus near recall: YOLO11n n2 and the five n3 tilings -0.066 to -0.112, intervals excluding 0 (for example
  n3_o50 -0.109, -0.168 to -0.014), median distance gap 12 to 14 m (DERIVED, median over bins of the per-bin gap);
  n1 -0.042 (-0.088 to 0.008, gap only 6 m), t116 -0.108 (-0.191 to 0.065, 2 bins), Autoware full -0.108 (-0.181 to
  0.116): intervals include 0, and the t116 and Autoware intervals (few bins or scenes) are lopsided and unreliable.
  The 48 px restriction was chosen after the first review (post hoc, to limit the pixel confound); with all bins,
  all 9 intervals exclude 0, but the far half then has 6 to 11 % fewer pixels (ratio 0.895 to 0.943, DERIVED).
- Residual pixel confound (bins up to 48 px): the far half has 2 to 6 % fewer pixels (median far / near ratio
  0.937 to 0.978, DERIVED; t116 0.911). The pooled YOLO11n curve rises about 0.47 recall per unit of ln pixel height
  between 28 and 39 px (DERIVED from `zoo_pixel_height.csv`); that slope already contains the distance effect, so
  it is an upper bound on the pure pixel slope. Pixels therefore explain at most about 0.01 to 0.03 (t116 0.04):
  a minority of the difference in n2 and the n3 tilings, but up to about 70 % on n1.
- Not independent: the 9 configurations share the same pedestrians (n3_o33 and n3_o50 hold identical persons), so
  "6 of 9" is about 2 or 3 independent looks at one 9-scene dataset; do not quote it as a count in slides or the
  report. Other confounds not removed: occlusion and crowding within visibility >= 2, label-box looseness, scene mix,
  correlated persons per image. The Autoware row uses its own deployed threshold, so it is not like for like with
  YOLO11n; the P4 (reference detector) and P5 (thresholds on the evaluation frames) caveats of step 2 apply.
- Autoware at four image scales, one threshold, no tiles (test A; unpaired bin recalls, same resamples): the
  farthest set (full scale) has lower recall in 11 of 12 comparisons from 24 to 128 px, 7 of them with intervals
  excluding 0 (32 to 48 px: -0.049, -0.089 to -0.024 vs scale 0.48). In the other direction, one group of 59 very
  near pedestrians (about 5 m, likely cut off at the image edge) gives the two intervals excluding 0 (64 to 128 px
  at 0.16 and 128+ px at 0.32: the same 59 persons); 128+ px shows no negative difference (+0.007, -0.036 to 0.053
  at 0.48), and 16 to 20 px is positive in all three comparisons. Test A mixes distance with object size inside the
  network (the letterbox always scales to 960 px), so it supports B only weakly.
- Reading: at equal pixel height, pedestrians about 12 to 14 m farther are detected less often by YOLO11n int8
  within one configuration, of order 0.1 (point estimates -0.07 to -0.11 in n2 and the n3 tilings, intervals from
  -0.01 to -0.17); pixels explain at most a minority of it, occlusion and scene mix are not excluded. One small
  dataset: confirm on a larger set (P5 / R2) before the pixel-height specification becomes a node requirement.

### 2026-11-30: recall against pixel height; at n3_o50 the gap to Autoware is not the pixel information

New: `zoo/zoo_pixel_height.py` (analysis) and `baseline/autoware_yolox_downscaled.py` (Autoware's YOLOX-s+ on images
shrunk to a node's pixel scale, so it gets the node's pixel information over the full view). Pedestrians,
visibility >= 2, equal-FP thresholds of step 2, nuScenes mini. Pixel height = labelled 2D box height x the
pipeline's scale (node min(S / TILE_W, 1), Autoware 0.6, Autoware downscaled f), not the person's height.
- Gap split, 0 to 50 m (MEASURED; scene bootstrap 95 % intervals; `results/zoo_pixel_height_gap.csv`): at the
  n3_o50 scale (0.48) Autoware keeps its recall (0.666 vs 0.666; resolution part 0.000, -0.008 to 0.009). The gap
  to YOLO11n int8 (total +0.186, 0.123 to 0.234) is therefore not pixel information but "model" in the wide sense:
  architecture, network input (Autoware still runs at 960 px on the upsampled image), FP32 vs int8, training data.
  2.5 % of the n3_o50 pedestrians lie in no single tile; the model part on covered pedestrians only is +0.189
  (0.122 to 0.233). n2 (0.32): resolution +0.020 (0.002 to 0.036), model plus coverage +0.228 (covered only
  +0.229). n1 (0.16): resolution +0.191 (0.140 to 0.240), model plus coverage +0.224 (0.127 to 0.277).
- Collapse check (`results/zoo_pixel_height_collapse.csv`, `zoo_pixel_height_fixed_score.csv`): at 32 to 48 px the
  spread of recall across configurations is 0.14 for Autoware's four scales and 0.44 for YOLO11n's eight tilings.
  At equal pixel height YOLO11n recall falls with the number of tiles (32 to 48 px: n1 0.61, t116 0.18 at equal FP),
  consistent with equal FP per camera image forcing stricter thresholds on more tiles (0.075 n1 to 0.328 t116).
  At a fixed score 0.25 a spread remains (n1 0.45 at a median 9.7 m, t116 0.24 at 45.7 m). This is consistent with
  far pedestrians being harder at the same pixel height, but distance is not isolated: tile geometry, label-box
  geometry and scene mix differ between these configurations.
- Node specification per distance band (`results/zoo_pixel_height_spec.csv`, DERIVED, 1.7 m pedestrian ASSUMED;
  label-implied height median 1.61 m, p25 to p75 1.17 to 1.75 m): with the current node models and these
  thresholds, YOLO11n int8 reaches recall 0.5 at about 36 px (0 to 20 m) and 51 px (20 to 35 m) and not at 35 to
  50 m (maximum 0.27); Autoware reaches 0.5 at about 18 to 22 px in every band. The pooled curves mix
  configurations weighted by their number of pedestrians; in the 35 to 50 m band the samples above 48 px can only
  come from t116-type tilings (DERIVED from the tile scales), which have the strictest threshold. Not a node
  requirement yet: step 3 and a within-configuration distance test come first.
- Limits: person only; nuScenes mini (9 scenes with pedestrians, wide intervals); thresholds chosen on the
  evaluation frames (P5); reference is Autoware's YOLOX at 960 px, not YOLO11n at 1280 px (P4); node curves from
  models as they are, not a deployable fine-tuned model (P2); CPU onnxruntime (Autoware FP32, nodes int8), not
  TensorRT; Autoware downscaled sees an upsampled image, not a node sensor.

### 2026-11-30: interval correction, citations by logbook week

Autoware minus YOLO11n n3_o50: 95 % interval corrected to 0.12 to 0.23 (`results/zoo_bootstrap.csv`: 0.1229 to
0.2348; was written as 0.24), here, in `docs/PLAN_REVISION_DRAFT.md` R1 and in M03's model comparison. Supervisor
remarks and author positions in `docs/PLAN.md` and the revision draft are now cited by logbook week. BDD100K found
on D: (revision draft R2).

### 2026-11-30: promotor-style review of steps 1 and 2

`promotor` agent on steps 1 and 2. Small fixes applied (commit b52e9a8): attribution of the fine-tuning proposal and
the boundary preference corrected to the author; scene-bootstrap intervals; the tiling claim weakened; upsampled tile
flagged; border duplicates counted. Larger plan changes drafted for the author to decide, not applied: X anchored
before training, evaluation without leakage and on a larger set, report three classes, boundary head only,
traffic lights postponed, quantisation study postponed, owed replies first.
Detail: [`docs/PLAN_REVISION_DRAFT.md`](docs/PLAN_REVISION_DRAFT.md).

### 2026-11-30: step 2, node models as they are at node px/deg (pedestrians)

ST's st_yoloxn d033_w025 (COCO person, `qdq_int8.onnx` from zoo commit 1423c78, Git LFS, sha256 checked) and M03's
YOLO11n int8 (re-run on the same tiles down to score 0.05; at 0.25 and above it matches M03's cache, 20,477
detections, same counts per image and tiling, boxes within 0.001 px, scores equal at 3 decimals:
`results/zoo_checks.json`) on the
M03 node tiles of all 2,424 images: 256 px on 8 tilings (4.0 to 24.8 px/deg), ST also at 192 and 320 px on n1,
n3_o50, t116. ST decode as ST's services code (one anchor 0.5, score = objectness); the alternative objectness x
sigmoid(class) gave AP 0.38 vs 0.40 (n3_o50) and 0.32 vs 0.35 (t116) on 300 images (MEASURED,
`results/zoo_score_variant.csv`), so ST's choice is kept.
At fixed scores the ST model fires often: at 256 px, 13 to 29 false positives per image at score 0.25 and 5 to 8 at
0.5 (after cross-tile NMS; precision against labelled persons 0.06 to 0.09 and 0.14 to 0.18). At the equal-FP point
below (ST threshold about 0.89; these figures are ST's at 256 px), few extra boxes sit on labelled persons (0.02 to
0.04 per image; Autoware 0.24) and 76 to 79 % of ST's false positives overlap no labelled person (IoU < 0.1;
`results/zoo_fp_breakdown.csv`): unlabelled people, their duplicates or false alarms, not separable here; 21 to 24 %
overlap a labelled person only partly (IoU 0.1 to 0.3; YOLO11n 18 to 43 %). This says nothing about the many false
positives at score 0.25.
Main comparison, at an equal-FP operating point (lowest threshold with at most Autoware's 0.46 FP per image; FP
reached 0.37 to 0.46, so node recall is a lower bound at Autoware's FP; threshold chosen on the evaluation frames,
P5 caveat), pedestrian recall 0 to 50 m, IoU 0.3,
visibility >= 2 (MEASURED; ratios to Autoware DERIVED): YOLO11n int8 256 px 0.25 (n1, 4.0 px/deg) to 0.48 (n3,
11.9 px/deg), 0.72 of Autoware's
0.67; ST 256 px 0.18 to 0.39; ST 320 px n3_o50 0.46 (14.9 px/deg, 0.69 of Autoware). In this setup YOLO11n int8 is
better than ST's YOLOX-nano at the same input size (n3_o50: 0.48 vs 0.39; difference +0.09, 95 % interval 0.05 to
0.14, scene bootstrap). These equal-FP ratios supersede step 1's fixed-score ratios (t116 int8 0.80, n1 0.23 of
Autoware; now t116 0.67, n1 0.38 for YOLO11n): use these in the report. A larger input at the same tiling raises
recall (ST n3_o50: 0.28 / 0.39 / 0.46 at 192 / 256 / 320 px; 320 minus 256: +0.07, 0.04 to 0.11). More tiles at the
same input size (t116 vs n3_o50 at 256 px) is not clearly worse: ST -0.055 (-0.13 to -0.002, borderline), YOLO11n
-0.032 (-0.08 to +0.007, not significant); the 320 px t116 point is an upsampled tile (31.0 px/deg, above the 24.8
px/deg native resolution) that no real node would see, so its larger gap is not evidence. Part of the t116 false
positives are border duplicates of a box from another tile (16 % ST, 23 % YOLO11n, vs 9 % and 16 % for n3_o50).
Autoware minus YOLO11n n3_o50: +0.19 (0.12 to 0.23; corrected 2026-11-30, was 0.24). Intervals: 2,000 scene-level bootstrap draws over the 9 scenes
with labelled pedestrians, thresholds fixed (`results/zoo_bootstrap.csv`); small sample (nuScenes mini). AP over all distances (IoU 0.3): ST 0.10 to
0.46 (all 14 configurations), YOLO11n 0.20 to 0.46 (8 tilings at 256 px), Autoware 0.65.
Limits: ST's ONNX in onnxruntime emulates the N6 TFLite (not bit-identical); YOLO11n int8 is M03's own ORT
quantisation, not an ST deployment; per-tile NMS differs (ST: IoU 0.5, at most 100 boxes; YOLO11n: Ultralytics
predict default, IoU 0.5, at most 300 boxes); the fixed-score recall uses pooled boxes before cross-tile NMS (as M03),
the equal-FP recall boxes after it; person only; nuScenes mini; tiles are crops of nuScenes images. Checks (YOLO11n
vs M03 cache; curve vs direct matching at score 0.25 and at the equal-FP threshold, n3_o50 and t116, both models:
identical) in `results/zoo_checks.json`.
Code review (medium, twice) and reviewer agent: fixes applied (YOLO11n re-run, tie-exact equal-FP cut, FP breakdown,
variant test in the runner, wording).
Detail: [`zoo/README.md`](zoo/README.md), `results/zoo_summary.csv`, `results/zoo_fp_breakdown.csv`,
`figures/zoo_recall_vs_pxdeg.png`.

### 2026-11-30: step 1, Autoware YOLOX-s+ baseline on nuScenes mini (P4)

Autoware's default detector (960 px, FP32 onnxruntime, score > 0.35, class-agnostic NMS 0.7) on the same 2,424 images
and projected 3D labels as the M03 tile test. Ground truth matches M03's exactly: 15,276 person / vehicle boxes
(16,057 with motorcycle and bicycle); recall uses the 10,388 with visibility >= 2.
Input format: values 0 to 255 (scaled to 0 to 1 the model detects nothing) and sigmoid in the graph (output range
check); BGR chosen over RGB on weak evidence, recall 0.85 vs 0.80 on 20 evaluation images with 75 boxes (MEASURED,
`results/baseline_input_check.csv`).
Results (MEASURED, IoU 0.3, visibility >= 2, 0 to 50 m): recall person 0.67, vehicle 0.88; YOLO11n at 1280 px 0.51 /
0.74. The gap grows with distance: person +0.04 at 0 to 10 m to +0.38 at 40 to 50 m, vehicle +0.04 to +0.20.
Relative to Autoware (ratio of 0 to 50 m recalls), 11.6 deg nodes (t116 int8) reach 0.80 (person) and 0.70
(vehicle), 1 node per camera (n1 int8) 0.23 and 0.59 (fixed scores; pedestrian ratios superseded by step 2's
equal-FP ratios, YOLO11n int8 t116 0.67, n1 0.38; vehicle ratios unchanged, not rechecked). AP person / vehicle
0.65 / 0.73 (IoU 0.3).
Comparability: Autoware at score 0.35 and NMS 0.7, the M03 detectors at 0.25 and NMS 0.5; Autoware's higher threshold
can only lower its recall, so the ratios against Autoware are, if anything, too generous to the nodes. Autoware's
training data is not public and may include scenes like nuScenes, so part of its lead may be domain advantage.
Person 70 to 100 m (n = 93) is not interpreted.
Weak classes (class-aware): trailer 0.00, motorcycle 0.16, bicycle 0.37. For 41 of 54 trailer labels the best
detection is a truck box that overlaps the truck label (tractor) more: one box covers tractor and trailer (MEASURED);
the 54 labels come from only 15 image positions, so few physical trailers. Precision 0.75 / 0.63 is a lower bound
(unlabelled far objects count as false).
Limits: FP32 instead of the deployed TensorRT int8 (delta not measured), nuScenes mini only, cv2 resize.
Code review (medium) and reviewer agent: fixes applied (AP matching, 100 m filter, check table saved, wording).
Detail: [`baseline/README.md`](baseline/README.md), `results/baseline_*.csv`, `figures/baseline_recall_vs_distance.png`.

### 2026-11-30: study opened

Opened from the node model design note written in M03 the same day (moved here as `docs/PLAN.md`). Decisions: D1 new
study M06; D2 all 8 Autoware classes; D3 (free-space output) open, to settle by a head comparison; D5 Autoware model
licence checked: weights Apache-2.0 per the Hugging Face model cards, Autoware repository LICENSE Apache-2.0 (text supplied by the author), training data not public (PLAN section 11).
