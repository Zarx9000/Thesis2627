# M06 zoo: ST's YOLOX-nano as it is, at node px/deg

Plan step 2: ST's deployable person detector (st_yoloxn d033_w025, COCO person, int8; 6.63 / 9.42 / 13.29 ms at
192 / 256 / 320 px on the STM32N6570-DK, SOURCED [4] in `../../M03_offline_analysis/model_comparison/model_comparison.md`;
the STM32N6 is a candidate device, not the chosen part) and M03's YOLO11n int8, both unchanged, on the M03 node tiles
of nuScenes mini, against Autoware (step 1) on identical pixels. This is the "before fine-tuning" line for step 3.

| Script | Role | Runtime |
|---|---|---|
| [`zoo_nuscenes.py`](zoo_nuscenes.py) | runner: `--download` fetches the three `qdq_int8.onnx` files from the zoo's Git LFS at commit 1423c78 and checks their sha256 against the LFS pointers; `--check N` compares recall with YOLO11n int8 on N images and writes an overlay; the full run stores ST detections in `../data/zoo_cache/`; `--yolo11n` stores M03's YOLO11n int8 on the same tiles down to score 0.05 (at 0.25 and above it matches M03's cache: `../results/zoo_checks.json`); `--variant-test N` compares the two ST scorings (`../results/zoo_score_variant.csv`) | CPU: ST 17.5 min, YOLO11n 11 min (MEASURED, 2026-11-30) |
| [`zoo_analyse.py`](zoo_analyse.py) | analysis: pedestrian recall per distance bin and per px/deg, relative to Autoware, with precision, false positives per image and AP; writes `../results/zoo_*` and `../figures/zoo_*` | CPU, a few minutes |
| [`zoo_pixel_height.py`](zoo_pixel_height.py) | analysis: recall against the pedestrian's height in pixels of information, per configuration and pooled per model; collapse check at equal FP and at a fixed score; gap to Autoware split into resolution and model using Autoware on downscaled images (`../baseline/autoware_yolox_downscaled.py`); node specification per distance band; writes `../results/zoo_pixel_height*` and `../figures/zoo_recall_vs_pixel_height.png` | CPU, about 35 s (MEASURED) |
| [`zoo_detect_curves.py`](zoo_detect_curves.py) | fits recall-vs-pixels curves in M03's format (M03's fitter and selection rule) for the node models at equal FP, YOLO11n at 0.25 (reproduces M03's curve) and Autoware's YOLOX as the reference; writes `../results/detect_model_m06.json`, used by `M03_offline_analysis/analytic/p2_curve_swap.py` | CPU, about 18 s (MEASURED) |
| [`zoo_fp_budget.py`](zoo_fp_budget.py) | analysis: node threshold, recall and refitted curve at an equal FP budget per vehicle (rig FP / N per node) for N = 6 to 96; writes `../results/zoo_fp_budget*.csv`, the curves feed M03 `analytic/p2_curve_swap.py` | CPU, about 1 min (MEASURED) |
| [`zoo_fp_budget_inview.py`](zoo_fp_budget_inview.py) | sensitivity: the FP-budget fit and M03's layout check again, without people that lie mostly outside every tile (at least 50 % or 90 % of the box inside one tile, ASSUMED cut-offs); the "all" rows reproduce the committed tables (check); writes `../results/zoo_fp_budget_inview*.csv` | CPU, about 2 min (MEASURED) |
| [`probes_nuscenes.py`](probes_nuscenes.py) | runner: `--autoware-tiles` runs Autoware's YOLOX-s+ on the 256 px node tiles at native size (3 x 3 mosaic on its 960 px input); `--y11n-fp32` runs YOLO11n FP32 on the same tiles (GPU, TF32 off); caches in `../data/zoo_cache/` | CPU 50 min / GPU about 3 min (MEASURED) |
| [`probes_analyse.py`](probes_analyse.py) | analysis: splits the gap to Autoware per tiling into pixel information, network input, capacity and training, quantisation (paired scene bootstrap); writes `../results/probes_*.csv` | CPU, about 25 s (MEASURED) |
| [`probes_chain_figure.py`](probes_chain_figure.py) | figure: the gap chain of `probes_analyse.py` for one tiling as a staircase of recall bars with the cost of each step and its interval (no new numbers); writes `../figures/probes_chain_<tiling>.png` | CPU, seconds |
| [`zoo_distance_test.py`](zoo_distance_test.py) | analysis: at equal pixel height, are far pedestrians detected less often? (A) Autoware at four image scales, one threshold, no tiles; (B) within one configuration, far half minus near half of each pixel bin, scene bootstrap; writes `../results/zoo_distance_test_*.csv` | CPU, about 11 s (MEASURED) |
| [`node_vehicle_dets.py`](node_vehicle_dets.py) | runner: M03's YOLO11n int8 on the n1, n2, n3_o50 and t116 tiles for the vehicle classes, scores down to 0.05 (the step 2 cache is persons only); writes `../data/zoo_cache/y11n_int8_vehicle_dets.csv` | CPU 7.6 min (MEASURED) |
| [`example_frames.py`](example_frames.py) | pictures: example nuScenes frames with detections at the equal-FP operating points (far pedestrians Autoware vs 3-node YOLO11n; Autoware at 1 node per camera pixel scale; ST YOLOX-nano at 0.25 vs equal FP; Autoware's truck box over a trailer), each frame chosen by a fixed rule; asserts the recalls match `../results/zoo_summary.csv` and `probes_summary.csv`; writes `../figures/examples_*.png` and `../results/examples_frames.csv` | CPU, about 20 s (MEASURED) |

```
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py --download
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py --check 40
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py --yolo11n
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py --variant-test 300
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_analyse.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_pixel_height.py   # after zoo_analyse.py and the downscaled runs
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_distance_test.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_fp_budget.py            # then M03 analytic/p2_curve_swap.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_fp_budget_inview.py     # after p2_curve_swap.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/probes_nuscenes.py --y11n-fp32
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/probes_nuscenes.py --autoware-tiles   # not in parallel with the line above
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/probes_analyse.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/example_frames.py      # after zoo_analyse.py and probes_analyse.py
```

Pre- and post-processing follow ST's zoo config and `stm32ai-modelzoo-services` (RGB, /255; YOLOv2-style decode with
one anchor 0.5 at strides 8/16/32; score = sigmoid(objectness); NMS 0.5 per tile, at most 100 boxes). Tiles are M03's
(INTER_AREA crops, n1 padded with 114), so all node detectors see the same pixels.

Reading the results:

- Recall at a fixed score flatters a detector that fires often (the ST model at 0.25 has 13 to 29 false positives per
  image). The main comparison is therefore at an equal-FP operating point: each node model at the lowest score
  threshold whose false positives per image (after cross-tile NMS) do not exceed Autoware's 0.46. The FP actually
  reached (`fp_reached`) is reported, because scores are stored to 3 decimals.
- That threshold is chosen on the evaluation frames themselves (M03 test P5 caveat).
- Asymmetries: the node models get cross-tile NMS (M03's, IoU 0.5), Autoware keeps its own class-agnostic NMS (0.7);
  per-tile NMS differs between the node models (ST: IoU 0.5, at most 100 boxes; YOLO11n: Ultralytics default, IoU 0.5,
  at most 300 boxes); false positives count over all distances and visibilities, recall over 0 to 50 m with
  visibility >= 2. The fixed-score recall uses pooled boxes before cross-tile NMS (as M03), the equal-FP recall boxes
  after it.
- The FP reached at the equal-FP point is 0.37 to 0.46 (at most Autoware's 0.46), so node recall there is a lower
  bound.
- The false-positive breakdown (`../results/zoo_fp_breakdown.csv`) is at the equal-FP point only: extra boxes on
  labelled persons are rare there; boxes with no labelled person can be unlabelled people, their duplicates or false
  alarms (not separable).
- "Precision against labelled persons": a box counts as correct if it overlaps a labelled person of any visibility at
  IoU >= 0.3 (lenient), unlabelled people count as false (strict); it is not a strict bound either way.
- AP is over all distances (step 1 rules), recall over 0 to 50 m.
- Uncertainty: `../results/zoo_bootstrap.csv` gives 95 % intervals from a scene-level bootstrap (2,000 draws over the
  9 scenes with labelled pedestrians, thresholds fixed) for recall and paired differences.
- `upsampled_tile` in `zoo_summary.csv` marks configurations whose network input is larger than the native image
  pixels its FOV covers (t116 at 320 px, 31.0 px/deg against 24.8 native): no real node would see these pixels.
- Tilings: t116 is 12 tiles of 256 native px per camera (11.6 deg each, 24.8 px/deg, M03 `nuscenes_detectors.py`).
  M03's earlier "6 nodes per camera, 23.8 px/deg" result (`nuscenes_node_emulation.py`, variant n6) is a different
  tiling from a different experiment, not a mismatch.
Limits: ST's `qdq_int8.onnx` in onnxruntime emulates the int8 TFLite the N6 runs (not bit-identical); person only;
tiles cut from nuScenes images, not taken by a node sensor; nuScenes mini only.
