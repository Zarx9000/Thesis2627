# Thesis2627

Master's thesis 2026-2027, KU Leuven (EAVISE):
**Integration of Smart Sensor Nodes in Software-Defined Vehicles**, node track.

Smart sensor nodes on low-power MCUs or MPUs (target device not yet chosen, see [`MCU_Selection/`](MCU_Selection/)) pre-process camera data and send compact
outputs (depth, segmentation, obstacle lists) to a central computer instead of raw pixels.

## Contents

| Folder | What |
|---|---|
| [`many_nodes_study/`](many_nodes_study/) | Main study: can many cheap low-resolution smart sensor nodes replace a conventional SDV sensor suite? Start from [PROGRESS.md](many_nodes_study/PROGRESS.md) and [INVENTORY.md](many_nodes_study/INVENTORY.md). |
| [`CARLA_Autoware_Baseline/`](CARLA_Autoware_Baseline/) | CARLA + Autoware closed-loop driving baseline harness. See its [README](CARLA_Autoware_Baseline/README.md). |
| [`Playground_ComputerVison_1/`](Playground_ComputerVison_1/) | Computer vision experiments on KITTI: depth estimation, semantic segmentation, and an interactive camera-node to bird's-eye-view simulation. See its [README](Playground_ComputerVison_1/README.md). |
| [`Playground_Autoware_2/`](Playground_Autoware_2/) | nuScenes 6-camera replay through Autoware perception (YOLOX, tracker) to planning-ready objects and an occupancy grid, with a live web dashboard. See its [README](Playground_Autoware_2/README.md). |
| [`MCU_Selection/`](MCU_Selection/) | MCU comparison matrix and per-candidate smart node notes. |
| [`Research_docs/`](Research_docs/) | Reference papers, whitepapers and documentation (PDF). |
| [`Research_graphics/`](Research_graphics/) | Diagrams and figure sources (Affinity). |

## Getting started

```
git clone https://github.com/Zarx9000/Thesis2627.git
cd Thesis2627/Playground_ComputerVison_1
pip install -r requirements.txt
```

Datasets are not in the repo (too large, separate license). Download instructions are in
[Playground_ComputerVison_1/README.md](Playground_ComputerVison_1/README.md#data).
