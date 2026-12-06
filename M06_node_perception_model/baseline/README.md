# M06 baseline: Autoware's camera detector on nuScenes mini

Plan step 1 (and M03 interim test P4): Autoware's default YOLOX-s+ (960 px) on the same 404 keyframes x 6 cameras
and the same projected labels as the M03 node tile test, so node models are measured against Autoware, not against
YOLO11n at 1280 px.

| Script | Role | Runtime |
|---|---|---|
| [`autoware_yolox_nuscenes.py`](autoware_yolox_nuscenes.py) | runner: `--check N` picks the input variant (channel order, scaling) on N images and writes an overlay; the full run stores ground truth and detections in `../data/baseline_cache/` | CPU: 870 ms median per forward pass, 32 min for all 2,424 images (MEASURED, 2026-11-30) |
| [`autoware_yolox_downscaled.py`](autoware_yolox_downscaled.py) | runner: the same model on images first shrunk to a node's pixel scale (0.48, 0.32, 0.16 = n3_o50, n2, n1 at 256 px), so Autoware gets the node's pixel information over the full view; `--check N` reproduces the step 1 cache at factor 1.0; stores `../data/baseline_cache/autoware_dets_down_f*.csv`. Used by `../zoo/zoo_pixel_height.py` | CPU: 523 to 536 ms median per forward pass, 22 to 24 min per factor (MEASURED, 2026-11-30) |
| [`downscaled_by_group.py`](downscaled_by_group.py) | analysis: the downscaled Autoware runs for pedestrians and vehicles at equal false positives (n3_o50 / n2 / n1 pixel scale); pedestrian rows reproduce `zoo_pixel_height_gap.csv`; writes `../results/downscaled_by_group.csv` and the bar chart `../figures/downscaled_by_group.png` | CPU, under 1 min |
| [`autoware_yolox_analyse.py`](autoware_yolox_analyse.py) | analysis: recall per distance bin next to the M03 reference and nodes, node recall relative to Autoware, per-class recall and confusion, precision and AP; writes `../results/baseline_*` and `../figures/baseline_recall_vs_distance.png` | CPU, under 1 min |
| [`autoware_reference_figure.py`](autoware_reference_figure.py) | figure: Autoware alone, recall against distance (0 to 100 m) for the primary setting (IoU 0.3, visibility >= 2) next to IoU 0.5 and all visibilities, labels per bin, the 0 to 50 m range and the nuScenes benchmark range; asserts the primary setting reproduces `baseline_recall_vs_distance.csv`; writes `../figures/baseline_autoware_reference.png` and `../results/baseline_reference_variants.csv` | CPU, about 10 s |
| [`node_setups_distance_figure.py`](node_setups_distance_figure.py) | figure: recall against distance for all four node setups (n1, n2, n3_o50, t116; YOLO11n int8) next to Autoware and YOLO11n at 1280 px, within the nuScenes benchmark ranges, at equal false positives (step 2 rule); asserts the pedestrian recalls of step 2 and the full-image rows of `reference_detectors.csv`; writes `../figures/node_setups_recall_vs_distance.png`, `../results/node_setups_recall_vs_distance.csv`, `../results/node_setups_equal_fp_thresholds.csv` | CPU, under 1 min |
| [`t116_near_vehicle_check.py`](t116_near_vehicle_check.py) | check (run after `node_setups_distance_figure.py`): for vehicles at 0 to 10 m that t116 misses at its equal-FP threshold, does a node box sit on part of the car (fragment) or is there no box; writes `../results/t116_near_vehicle_check.csv` | CPU, a few seconds |
| [`reference_detectors.py`](reference_detectors.py) | runner: Autoware's YOLOX-tiny (graph cut before the TensorRT NMS plugin, NMS redone) on the CPU (`--tiny-check N` picks the input variant), YOLO11x and YOLO11n at 1280 px on the GPU (`--yolo`), all on the full step 1 images, scores down to 0.05; caches `../data/baseline_cache/tiny_dets.csv`, `yolo_full_dets.csv`, `reference_run_log.json` | CPU 3.7 min / GPU 3.9 + 1.0 min (MEASURED) |
| [`reference_detectors_analyse.py`](reference_detectors_analyse.py) | analysis: the four full-image detectors at their default thresholds and at YOLOX-s+'s false-positive rate (step 2 rule), scene-bootstrap differences; writes `../results/reference_detectors*.csv`, `../figures/reference_detectors.png` | CPU, about 1 min |

Run from the repository root with the M03 environment:

```
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/autoware_yolox_nuscenes.py --check 20
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/autoware_yolox_nuscenes.py --channel-order bgr --norm 1
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/autoware_yolox_analyse.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/autoware_yolox_downscaled.py --check 20
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/autoware_yolox_downscaled.py
```

Pre- and post-processing follow `autoware_tensorrt_yolox` (letterbox top-left, pad 114, strides 8/16/32, score =
objectness x class, threshold 0.35, class-agnostic NMS 0.7). Known deviations: FP32 onnxruntime instead of TensorRT
int8, cv2 bilinear resize instead of Autoware's GPU kernel. Imports (not copies) M03's `common.py`, nuScenes loading
and matching, M02's geometry and labels, and M01's `box_iou`.

Notes on reading the results:

- The input check (`results/baseline_input_check.csv`) uses 20 images from the evaluation set itself. The scaling
  (0 to 255) is unambiguous; the BGR choice rests on a small margin (0.85 vs 0.80 recall on 75 boxes).
- `baseline_confusion.csv` gives, per labelled object, the class of the best-overlapping detection. The recall columns
  in `baseline_per_class.csv` use one-to-one greedy matching, so the two do not add up exactly.
- Autoware runs at score 0.35 and NMS 0.7, the M03 detectors at 0.25 and NMS 0.5.

