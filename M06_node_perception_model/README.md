# M06 node perception model

One int8 model for an STM32N6-class camera node that detects road users in Autoware's 8 classes, gives a free-space
output, and serves traffic-light requests from the central unit (state classified on the node when the frame budget
allows, otherwise the crop is sent). It is characterised against Autoware's default camera detector (YOLOX-s+,
960 px). The STM32N6 is a candidate node device, not the chosen part.

Author: Michiel. Started 2026-11-30. Status: planning; no scripts yet.

## Documents

| File | Content |
|---|---|
| [`docs/PLAN.md`](docs/PLAN.md) | why, hypotheses H1 to H3, outputs mapped to Autoware, starting models, model edits, traffic-light path, data, characterisation, plan with gates, decisions D1 to D5, Autoware model licence |
| [`PROGRESS.md`](PROGRESS.md) | dated log |

## Builds on

- `M03_offline_analysis/model_comparison/`: what fits on the N6, Autoware's detector on Jetson.
- `M03_offline_analysis/` node emulation and scoring on nuScenes (tile emulator, recall per distance band), the
  free-space reference (`fusion/freespace.py`) and the traffic-light interface (`fusion/traffic_lights.py`).
- `M02_autoware_nuscenes_replay/data/ml_models/tensorrt_yolox/`: Autoware's ONNX model, `label.txt`,
  `semseg_color_map.csv` (read only; M02 is frozen).
- `M05_carla_node_layouts/`: closed-loop tests, later.

## Scripts

None yet. Each script will start with a header (purpose, inputs, outputs, usage) and derive its paths from its own
location.
