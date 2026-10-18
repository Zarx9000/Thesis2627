# Thesis2627

Master's thesis 2026-2027, KU Leuven (EAVISE):
**Integration of Smart Sensor Nodes in Software-Defined Vehicles**, node track.

Smart sensor nodes on ultra-low-power MCUs (GAP9) pre-process camera data and send compact
outputs (depth, segmentation, obstacle lists) to a central computer instead of raw pixels.

## Contents

| Folder | What |
|---|---|
| [`Playground_ComputerVison_1/`](Playground_ComputerVison_1/) | Computer vision experiments on KITTI: depth estimation, semantic segmentation, and an interactive camera-node to bird's-eye-view simulation. See its [README](Playground_ComputerVison_1/README.md). |
| [`Playground_Autoware_2/`](Playground_Autoware_2/) | nuScenes 6-camera replay through Autoware perception (YOLOX, tracker) to planning-ready objects and an occupancy grid, with a live web dashboard. See its [README](Playground_Autoware_2/README.md). |

## Getting started

```
git clone https://github.com/Zarx9000/Thesis2627.git
cd Thesis2627/Playground_ComputerVison_1
pip install -r requirements.txt
```

Datasets are not in the repo (too large, separate license). Download instructions are in
[Playground_ComputerVison_1/README.md](Playground_ComputerVison_1/README.md#data).
