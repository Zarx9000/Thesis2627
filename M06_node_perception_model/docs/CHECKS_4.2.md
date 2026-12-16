# Checks for interim report 4.2 (2026-12-16)

Two checks on M06 step 2 numbers: (A) are the equal-FP thresholds overfitted to the evaluation frames, and (B) how far
does model size close the "capacity and training" step on the n3_o50 tiles. No Autoware run was needed. No existing
script, CSV or figure was changed.

- Repository: runs made on top of commit `c51dfed`; the scripts and result CSVs are in the commit tagged
  `m06-checks-4.2`. The detection caches and model files are not in git (see `DATA.md`); the scripts rebuild them.
- Software: Ultralytics 8.4.208, torch 2.14.1+cu126, onnx 1.23.2, onnxruntime 1.31.1 (M03 venv), ONNX opset 18.
- Machine: RTX 3060 Laptop (6 GB), no other GPU process during the runs.
- Scripts: [`../checks/`](../checks/README.md). Matching, NMS, curves, thresholds and the bootstrap
  are imported from `zoo_analyse.py`, `zoo_fp_budget.py`, `probes_analyse.py` and `downscaled_by_group.py`.

All recall values are pedestrians (or vehicles where marked), 0 to 50 m, visibility >= 2, IoU 0.3, nuScenes mini,
MEASURED unless labelled otherwise.

## A. Held-out thresholds

**Split** (fixed before any result was computed; `results/checks_heldout_split.csv`). Rule: the 10 scene names in
sorted order, alternating positions. A contiguous split would put all three night scenes in one half.

| Half | Scenes | Images | Target pedestrians | Target vehicles |
|---|---|---|---|---|
| A | scene-0061, 0553, 0757, 0916, 1094 | 1,212 | 2,364 | 2,536 |
| B | scene-0103, 0655, 0796, 1077, 1100 | 1,212 | 1,172 | 2,598 |

**Method.** For each fold: Autoware's FP per image at > 0.35 is measured on the fit half. The detector's threshold is
chosen on the fit half with the committed function (`at_fp_strict` for probes rows, `at_fp` for downscaled rows).
Recall and FP are then measured on the other half. Then the halves swap.

Three held-out numbers:

- **Fold mean:** average of the two held-out recalls, as asked.
- **In-sample fold mean:** the same average, but each half scored with a threshold chosen on that same half.
- **Pooled:** each target scored with the threshold from the other half, then pooled over all targets.

Use the pooled value and the in-sample fold mean as the comparison. The fold mean compared with the all-data value
mostly measures the unequal halves, not threshold leakage. Autoware at its fixed 0.35 has no threshold to choose and
still moves from 0.666 to 0.691 between those two (MEASURED).

In-sample recall reproduces the committed CSVs (asserted to 1e-3 in the script).

| Source | Group | Detector | Tiling | In-sample (committed) | Held-out fold mean | Fold mean minus in-sample | In-sample fold mean | Held-out minus in-sample fold mean | Held-out pooled | Pooled minus in-sample | Held-out FP/img | Autoware FP/img (half mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| probes | ped | Autoware full (0.35 fixed) | full | 0.666 | 0.691 | +0.025 | 0.691 | 0.000 | 0.666 | 0.000 | 0.460 | 0.460 |
| probes | ped | Autoware downscaled | n3_o50 | 0.666 | 0.691 | +0.025 | 0.692 | -0.001 | 0.664 | -0.002 | 0.453 | 0.460 |
| probes | ped | Autoware on 256 px tiles | n3_o50 | 0.613 | 0.645 | +0.031 | 0.639 | +0.005 | 0.615 | +0.002 | 0.455 | 0.460 |
| probes | ped | YOLO11n FP32 | n3_o50 | 0.498 | 0.517 | +0.019 | 0.518 | -0.001 | 0.504 | +0.005 | 0.480 | 0.460 |
| probes | ped | YOLO11n int8 | n3_o50 | 0.480 | 0.502 | +0.022 | 0.500 | +0.002 | 0.490 | +0.010 | 0.469 | 0.460 |
| probes | ped | Autoware downscaled | n1 | 0.475 | 0.500 | +0.026 | 0.498 | +0.002 | 0.470 | -0.005 | 0.455 | 0.460 |
| probes | ped | Autoware on 256 px tiles | n1 | 0.458 | 0.487 | +0.028 | 0.484 | +0.003 | 0.457 | -0.001 | 0.455 | 0.460 |
| probes | ped | YOLO11n FP32 | n1 | 0.266 | 0.287 | +0.021 | 0.287 | +0.001 | 0.267 | +0.001 | 0.460 | 0.460 |
| probes | ped | YOLO11n int8 | n1 | 0.251 | 0.276 | +0.024 | 0.277 | -0.001 | 0.257 | +0.006 | 0.436 | 0.460 |
| downscaled | ped | Autoware downscaled | n3_o50 | 0.666 | 0.691 | +0.025 | 0.692 | -0.001 | 0.664 | -0.002 | 0.453 | 0.460 |
| downscaled | ped | Autoware downscaled | n2 | 0.646 | 0.675 | +0.029 | 0.672 | +0.004 | 0.646 | 0.000 | 0.454 | 0.460 |
| downscaled | ped | Autoware downscaled | n1 | 0.475 | 0.500 | +0.026 | 0.498 | +0.002 | 0.470 | -0.005 | 0.455 | 0.460 |
| downscaled | veh | Autoware downscaled | n3_o50 | 0.883 | 0.882 | -0.001 | 0.882 | +0.001 | 0.883 | 0.000 | 1.830 | 1.852 |
| downscaled | veh | Autoware downscaled | n2 | 0.886 | 0.885 | -0.001 | 0.885 | +0.001 | 0.886 | 0.000 | 1.840 | 1.852 |
| downscaled | veh | Autoware downscaled | n1 | 0.843 | 0.842 | -0.001 | 0.841 | +0.001 | 0.842 | 0.000 | 1.800 | 1.852 |

Source: `results/checks_heldout_thresholds.csv`; per fold (thresholds, FP and recall per half):
`results/checks_heldout_folds.csv`.

Notes for reading it:

- Threshold effect (pooled minus in-sample, or held-out minus in-sample fold mean): -0.005 to +0.010 on every row
  (MEASURED).
- Thresholds move between halves. For example, YOLO11n int8 n3_o50 gets 0.190 from half A and 0.139 from half B, and
  Autoware's FP target is 0.513 on A against 0.406 on B (MEASURED).
- The held-out FP per image is close to Autoware's on average, but not per half. YOLO11n FP32 n3_o50 reaches 0.633 on
  half A against Autoware's 0.513 there, and 0.327 on half B against 0.406 (MEASURED). The FP rate itself differs
  between scenes, so the equal-FP point transfers only on average.

**n3_o50 gap chain, held-out** (`results/checks_heldout_chain.csv`; recall drop per link, positive = lost)

| Link | In-sample (committed) [95 % CI] | Held-out fold mean | Held-out pooled [95 % CI] | Pooled minus in-sample |
|---|---|---|---|---|
| pixel information | 0.000 [-0.008, 0.009] | 0.000 | 0.002 [-0.008, 0.013] | +0.002 |
| network input (960 upsampled -> 256 native) | 0.052 [0.040, 0.061] | 0.046 | 0.049 [0.036, 0.059] | -0.004 |
| capacity and training (Autoware -> YOLO11n FP32) | 0.115 [0.060, 0.154] | 0.127 | 0.111 [0.048, 0.158] | -0.004 |
| quantisation (FP32 -> int8) | 0.019 [0.011, 0.024] | 0.016 | 0.014 [0.006, 0.023] | -0.005 |
| total (Autoware full -> YOLO11n int8) | 0.186 [0.123, 0.235] | 0.189 | 0.176 [0.109, 0.228] | -0.010 |

The intervals are from a scene bootstrap (2,000 draws, thresholds fixed, 9 scenes with target pedestrians). Each held-out
link lies inside the in-sample interval, and the order of the links does not change.

## B. Size ladder on the n3_o50 tiles

YOLO11s and YOLO11m (official COCO weights) ran through the probe's predict call: 256 px, person class, scores down
to 0.05, GPU, TF32 off. Scoring follows `probes_analyse.py`: cross-tile NMS, then the lowest threshold with FP per
camera image <= Autoware's 0.4596.

Same-settings check: the YOLO11n FP32 rerun with the new runner reproduces the probe cache exactly. Both have 24,812
detections, with the same count per tile and 0.0 difference in boxes and scores (MEASURED, `size_ladder_run_log.json`).
The YOLO11n FP32 and Autoware-tile recalls reproduce `probes_summary.csv` (asserted).

| Detector | Threshold | FP/img reached | Recall 0 to 50 m [95 % CI] | Params (M) at 256 px | GMACs at 256 px |
|---|---|---|---|---|---|
| Autoware full, 960 px (reference) | 0.35 | 0.460 | 0.666 [0.573, 0.771] | 15.52 (with seg head) | 60.60 at 960 px (committed M03) |
| Autoware on 256 px tiles | 0.428 | 0.459 | 0.613 [0.517, 0.732] | 14.82 (detection only) | 3.632 (detection only) |
| YOLO11n FP32 | 0.138 | 0.455 | 0.498 [0.401, 0.630] | 2.62 | 0.519 |
| YOLO11s FP32 | 0.126 | 0.459 | 0.562 [0.468, 0.689] | 9.45 | 1.719 |
| YOLO11m FP32 | 0.129 | 0.459 | 0.601 [0.513, 0.720] | 20.10 | 5.440 |

Source: `results/checks_size_ladder.csv`. Params and GMACs are MEASURED with M03 `onnx_profile.py` (imported) and
written to the new `results/checks_size_ladder_profile.csv`; the committed M03 `onnx_profile.csv` is untouched.

Figure (interim report Figure 4.2): [`../figures/checks_size_ladder.png`](../figures/checks_size_ladder.png), drawn
from these two CSVs by `checks/size_ladder_figure.py` (no new numbers).

**Paired differences** (`results/checks_size_ladder_differences.csv`, scene bootstrap, 2,000 draws)

| Difference | Value | 95 % CI |
|---|---|---|
| Autoware tiles minus YOLO11n FP32 | 0.115 | [0.060, 0.154] |
| Autoware tiles minus YOLO11s FP32 | 0.051 | [0.001, 0.085] |
| Autoware tiles minus YOLO11m FP32 | 0.012 | [-0.047, 0.059] |
| YOLO11s minus YOLO11n | 0.064 | [0.046, 0.094] |
| YOLO11m minus YOLO11n | 0.103 | [0.070, 0.144] |
| YOLO11m minus YOLO11s | 0.038 | [0.020, 0.060] |

Notes for reading it:

- On these tiles, a 20 M parameter COCO model comes within 0.012 of Autoware's recall, and the interval includes 0.
  Most of the n3_o50 "capacity and training" step therefore goes with model size in this family, not with Autoware's
  training data (MEASURED, one model family, nuScenes mini).
- Profile check: M03's own `yolo11n.onnx` profiled at 256 px gives the same 0.5193 GMACs. Params differ by 0.007 M
  (2.6163 against 2.6230) because the static 256 px export stores the anchor and stride grids (6,720 values) as
  constants, which the profiler counts as parameters (MEASURED).
- Autoware's 256 px profile matches the committed M03 detection-only row (14.8154 M, 3.632 GMACs).
- In the probe, Autoware ran in a 3 x 3 mosaic on its 960 px input. Its compute per tile there is 60.60 / 9 = 6.73 GMACs
  with the segmentation head, or 5.67 detection only (DERIVED from the committed M03 `onnx_profile.csv` 960 px rows),
  not the 3.63 GMACs of a single 256 px pass.
- Thresholds are still chosen on the evaluation frames (P5). Check A suggests this moves recall by about 0.01 at most.
- All rows are FP32 GPU. The int8 cost is about 0.02 for YOLO11n (quantisation link above) and has not been measured
  for s or m.

## Run times (MEASURED)

| Step | Device | Time |
|---|---|---|
| A `heldout_thresholds.py` | CPU | 1.4 min |
| B weights download (yolo11s.pt 19.3 MB, yolo11m.pt 40.7 MB) | network | about 5 s |
| B rerun YOLO11n FP32 (check) | GPU, 132 MiB VRAM | 2.4 min |
| B YOLO11s FP32 | GPU, 225 MiB VRAM | 2.3 min |
| B YOLO11m FP32 | GPU, 395 MiB VRAM | 3.5 min |
| B ONNX export n, s, m at 256 px | CPU | about 10 s |
| B `size_ladder_analyse.py` | CPU | 14 s |

Weights sha256: yolo11s.pt `85a76fe8...02d5`, yolo11m.pt `d5ffc1a6...5b95`, M03 yolo11n.pt `0ebbc80d...4ee1` (full
values in `M06_node_perception_model/data/zoo_cache/size_ladder_run_log.json`).

## Files

- Scripts: `M06_node_perception_model/checks/heldout_thresholds.py`, `size_ladder_dets.py`, `size_ladder_analyse.py`,
  `README.md`.
- Results: `M06_node_perception_model/results/checks_heldout_{split,thresholds,folds,chain}.csv`,
  `checks_size_ladder{,_differences,_profile}.csv`.
- Data (git-ignored): `data/zoo_cache/{y11n_fp32_rerun,y11s_fp32,y11m_fp32}_dets.csv`, `size_ladder_run_log.json`;
  `data/models/yolo11/` (weights and 256 px ONNX exports, 190 MB).

## Follow-ups (2026-12-16)

- Paired size differences: `results/checks_size_ladder_paired.csv` (`checks/size_ladder_paired.py`), the same values as the paired-differences table above.
- YOLO11n on the STM32N6570-DK (Developer Cloud, author's run 2026-12-16, ST Edge AI 4.1.0, setting default): 20.02 ms, RAM 658 KB, flash 2643.84 KB, MACC 0.509 G (MEASURED), against the ST zoo's 26.39 ms (Core 4.0.0, SOURCED); matched by file name only. `M03_offline_analysis/model_comparison/results/devcloud_summary_yolo11n.csv` (`checks/devcloud_reports_yolo11n.py`).
- Report figures 4.1 and 4.2: `figures/report_4_2_fig4_{1,2}.{png,pdf}` (`checks/report_figures_4_2.py`).
