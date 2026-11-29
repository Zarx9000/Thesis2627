# Model comparison: STM32N6 detectors vs Autoware's camera detector

Answers the supervisor remark of 29 Nov 2026 (M. Rusci): "a table of models tested on the STM32N6 vs. the ones that
run with Autoware so to have a preliminary assessment". Scope: camera 2D object detectors (the part an edge node
replaces). Deadline: progress report of Fri 4 Dec 2026. Frame budget 33.3 ms (30 fps).

Part of the many-nodes study (hardware capability table, interim report tests P1 and P4). Log: `../PROGRESS.md`.

## Files

| File | Content |
|---|---|
| `model_comparison.csv` | raw data, one row per model / input size / device; every number carries a label column |
| `model_comparison.md` | formatted table, conclusion bullets, IEEE references (draft) |
| `scripts/onnx_profile.py` | params and MACs from an ONNX graph, split per output branch (e.g. detection vs segmentation head) |
| `scripts/make_bridge_onnx.py` | Autoware YOLOX-s+ cut to detection only, input set to 256 / 320 px, checked with onnxruntime |
| `results/onnx_profile.csv` | output of `onnx_profile.py` (MEASURED graph counts) |
| `models/` | generated ONNX files (git-ignored; rebuild with `make_bridge_onnx.py`) |

Reproduce (repository root, `M03_offline_analysis/.venv`, CPU only, under 1 min):

```
python M03_offline_analysis/model_comparison/scripts/make_bridge_onnx.py --sizes 256 320
python M03_offline_analysis/model_comparison/scripts/onnx_profile.py \
    M02_autoware_nuscenes_replay/data/ml_models/tensorrt_yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx \
    --size 960 --csv M03_offline_analysis/model_comparison/results/onnx_profile.csv
```

## Status (2026-11-29)

| Step | State |
|---|---|
| 1. Autoware numbers | default model, launch chain, precision and preprocessing verified in source; params/MACs MEASURED at 960/640/320/256. TODO: download and profile `yolox-tiny.onnx` and `yolox-sPlus-T4-960x960-pseudo-finetune.onnx` (URLs in Autoware `ansible/roles/artifacts/tasks/main.yaml`) |
| 2. ST numbers | zoo rows transcribed from `../research_notes/Node device throughput/node_device_throughput.md` (SOURCED, still to re-check against each README); GMACs of zoo models not yet computed; own Dev Cloud results not found in the repo, to be added |
| 3. Bridge test | FP32 ONNX at 256 and 320 px built and verified. TODO: int8 quantization (nuScenes calibration frames), operator check and benchmark in ST Edge AI Developer Cloud |
| 4. Same-data accuracy | not started (optional) |
| 5. Write-up | draft in `model_comparison.md` |

## Findings so far

- Default Autoware camera detector, verified in source: `object_recognition_camera_lidar_radar.launch.xml` sets
  `camera_2d_detector/model_path` to `yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx` [2], included through
  `camera_2d_detector.launch.xml` -> `yolox.launch.xml`, which loads `yolox_s_plus_opt.param.yaml` [1].
- **Precision is int8 on the GPU, not FP16**: `precision: "int8"`, `calibration_algorithm: "Entropy"` in
  `yolox_s_plus_opt.param.yaml` [1]. Only `yolox_tiny.param.yaml` uses fp16. The comparison is therefore int8 NPU vs
  int8 TensorRT GPU for the default model.
- Input 960x960 is fixed in the ONNX graph (MEASURED) and the preprocessing letterboxes with
  `scale = min(960/W, 960/H)` (`tensorrt_yolox.cpp` line 285 [1]): 1600x900 nuScenes becomes 960x540.
- The model also has a 16-class semantic segmentation head on the same backbone. Totals at 960 px: 15.52 M params,
  60.60 GMACs; detection part only: 14.82 M params, 51.07 GMACs (MEASURED, `onnx_profile.py`).
- The graph is resolution-agnostic (all Resize ops use scale factors, Reshapes use -1, the grid decode is in C++), so
  the same weights run at 256 or 320 px without retraining. Ops: Conv, Relu, Add, Concat, Resize (nearest),
  Reshape, Transpose, Sigmoid. Detection-only at 256 px: 3.63 GMACs; at 320 px: 5.68 GMACs (MEASURED).
- Weights are the problem, not the op set: 14.82 M params = about 14.5 MB at int8 (DERIVED), 5x the YOLOv8n zoo model
  (2959 KiB weights flash [4]) and above the 4.2 MB on-chip SRAM, so weights would stream from external flash.
  Compute floor at 256 px: 3.63 GMAC / 288 GMAC/s = 12.6 ms (ESTIMATED, 100 % NPU utilisation, 288 MAC/cycle at
  1 GHz [5]); the real figure must come from Developer Cloud.
- Counter check: YOLO11n at 640 px gives 2.616 M params and 3.27 GMACs (MEASURED) vs 2.6 M and 6.5 GFLOPs = 3.25 GMACs
  published by Ultralytics [7].

## Open points

- Developer Cloud board list: a ST community post (8 Nov 2026) reported the STM32N6570-DK missing; check first.
- Accuracy of Autoware's weights at 256 px is unknown (trained at 960 px); step 4 or a quick nuScenes check needed
  before the bridge row says anything about accuracy.
- 960 vs 1280 inconsistency: the tile test reference is YOLO11n at 1280 px, the Autoware baseline is YOLOX at 960 px
  (interim plan test P4). State this in the write-up.

## References

See `model_comparison.md`.
