# M06 zoo: ST's YOLOX-nano as it is, at node px/deg

Plan step 2: ST's deployable person detector (st_yoloxn d033_w025, COCO person, int8; 6.63 / 9.42 / 13.29 ms at
192 / 256 / 320 px on the STM32N6, SOURCED) on the M03 node tiles of nuScenes mini, against Autoware (step 1) and
M03's YOLO11n int8 on identical pixels. This is the "before fine-tuning" line for step 3.

| Script | Role | Runtime |
|---|---|---|
| [`zoo_nuscenes.py`](zoo_nuscenes.py) | runner: `--download` fetches the three `qdq_int8.onnx` files from the zoo's Git LFS at commit 1423c78 and checks their sha256 against the LFS pointers; `--check N` compares recall with YOLO11n int8 on N images and writes an overlay; the full run stores detections in `../data/zoo_cache/` | CPU, 17.5 min (MEASURED, 2026-11-30) |
| [`zoo_analyse.py`](zoo_analyse.py) | analysis: pedestrian recall per distance bin and per px/deg, relative to Autoware, with precision, false positives per image and AP; writes `../results/zoo_*` and `../figures/zoo_*` | CPU, a few minutes |

```
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py --download
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py --check 40
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_analyse.py
```

Pre- and post-processing follow ST's zoo config and `stm32ai-modelzoo-services` (RGB, /255; YOLOv2-style decode with
one anchor 0.5 at strides 8/16/32; score = sigmoid(objectness); NMS 0.5 per tile, at most 100 boxes). Tiles are M03's
(INTER_AREA crops, n1 padded with 114), so all node detectors see the same pixels.

Reading the results: recall alone flatters a detector that fires often. The ST model gives many low-score boxes at
0.25, so compare it at equal precision or false positives per image (`zoo_summary.csv`), not on recall alone.
Limits: ST's `qdq_int8.onnx` in onnxruntime emulates the int8 TFLite the N6 runs (not bit-identical); person only;
tiles cut from nuScenes images, not taken by a node sensor; nuScenes mini only.
