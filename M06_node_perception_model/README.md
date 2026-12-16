# M06 node perception model

One int8 model for an STM32N6-class camera node that detects road users in Autoware's 8 classes, gives a free-space
output, and serves traffic-light requests from the central unit (state classified on the node when the frame budget
allows, otherwise the crop is sent). It is characterised against Autoware's default camera detector (YOLOX-s+,
960 px). The STM32N6 is a candidate node device, not the chosen part.

Author: Michiel. Started 2026-11-30. Status: steps 1 (Autoware baseline) and 2 (zoo model as it is) done; step 3 (fine-tuning) and the D3 head comparison next.

## Documents

| File | Content |
|---|---|
| [`docs/PLAN.md`](docs/PLAN.md) | why, hypotheses H1 to H3, outputs mapped to Autoware, starting models, model edits, traffic-light path, data, characterisation, plan with gates, decisions D1 to D5, Autoware model licence |
| [`docs/PLAN_REVISION_DRAFT.md`](docs/PLAN_REVISION_DRAFT.md) | proposed plan changes R1 to R7 after the promotor-style review of steps 1 and 2, for the author to decide |
| [`PROGRESS.md`](PROGRESS.md) | dated log |

## Builds on

- `M03_offline_analysis/model_comparison/`: what fits on the N6, Autoware's detector on Jetson.
- `M03_offline_analysis/` node emulation and scoring on nuScenes (tile emulator, recall per distance band), the
  free-space reference (`fusion/freespace.py`) and the traffic-light interface (`fusion/traffic_lights.py`).
- `M02_autoware_nuscenes_replay/data/ml_models/tensorrt_yolox/`: Autoware's ONNX model, `label.txt`,
  `semseg_color_map.csv` (read only; M02 is frozen).
- `M05_carla_node_layouts/`: closed-loop tests, later.

## Scripts

| Folder | Role | README |
|---|---|---|
| `zoo/` | step 2: ST YOLOX-nano int8 as it is on the M03 node tiles (runner and analysis); results in `results/zoo_*`, figures `figures/zoo_*` | [zoo/README.md](zoo/README.md) |
| `checks/` | robustness checks on step 2 (2026-12-16): equal-FP thresholds held out by scene half, COCO YOLO11 n/s/m size ladder on the n3_o50 tiles; results in `results/checks_*`, figure `figures/checks_size_ladder.png`, summary [`docs/CHECKS_4.2.md`](docs/CHECKS_4.2.md) | [checks/README.md](checks/README.md) |
| `baseline/` | step 1: Autoware YOLOX-s+ on nuScenes mini (runner and analysis); results in `results/baseline_*`, figure `figures/baseline_recall_vs_distance.png` | [baseline/README.md](baseline/README.md) |

Caches in `data/` (git-ignored, listed in `DATA.md`). Each script starts with a header (purpose, inputs, outputs,
usage) and derives its paths from its own location.
