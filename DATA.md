# Data that is not in git

GitHub holds all code, documents, figures and the results digests (summaries, metrics CSVs, run configs). The data
below is too large for git or not ours to redistribute. Sizes MEASURED on 2026-11-23 on the author's laptop
(MB = 2^20 bytes).

## 1. Irreplaceable: back these up

Produced by our own runs; cannot be downloaded again and would take nights of compute to regenerate.

| Path | Size | Content |
|---|---|---|
| `Node_Placement_Study/carla_checks/runs/` | 42,305 MB, about 1.08 M files | Tier 1/2 renders (`img/`, `sem/`), detections, per-frame streams, night logs |
| `Node_Placement_Study/carla_autoware/results/raw/` | 27,349 MB, about 217 k files | Autoware run folders: video frames, ground truth and pose streams, perception records, logs |
| `CARLA_Autoware_Baseline/results/` | 1,725 MB | runs of the original baseline harness (2026-11-17) |
| `many_nodes_study/data/` | 91 MB | KITTI tracklet labels, detection and mask caches of the many-nodes study |
| `Node_Placement_Study/placement/data/` | 31 MB | Prius mesh exported from the CARLA install (manual UE Viewer step, see `car_model.py`) |

`Node_Placement_Study/videos/` (3,661 MB) holds hard links to videos inside the two run folders above: no extra disk
space and no separate backup needed. Rebuild it after a restore with
`many_nodes_study/.venv/Scripts/python.exe Node_Placement_Study/carla_checks/make_video_index.py`.

**Backup:** `tools/backup_data.ps1 -Target <folder on an external drive>` copies section 1 with robocopy (additive,
re-run it to update; it never deletes anything at the target). About 72 GB; plan for a drive with at least 100 GB
free. `-IncludeDatasets` also copies section 2.

## 2. Downloadable or regenerable: backup optional

| Path | Size | How to get it back |
|---|---|---|
| `Playground_Autoware_2/data/` | about 8.4 GB | nuScenes v1.0-mini (5.1 GB, nuscenes.org, own license), ROS 2 bags made from it by `nuscenes_to_bag`, Autoware YOLOX model; see `Playground_Autoware_2/README.md` |
| `Playground_ComputerVison_1/data/` | about 2.5 GB | KITTI raw drive 2011_09_26_0005 and the KITTI depth selection set (cvlibs.net, own license); see `Playground_ComputerVison_1/README.md` |
| `Playground_ComputerVison_1/smart_sensor_thesis/weights/` | 115 MB | YOLO11n / YOLO11x weights (Ultralytics, downloaded on first use) |
| `Node_Placement_Study/carla_autoware/data/ml_models/` | 141 MB | Autoware models: `scripts/container.sh assets` (WSL) |
| `CARLA_Autoware_Baseline/data/`, `*/maps/*/pointcloud_map.pcd` | 130 MB, 182 MB | same, `scripts/container.sh assets` |
| `many_nodes_study/.venv/` | 5,290 MB | Python environment: recreate with the commands in `many_nodes_study/README.md` |
| `*/ros2_ws/build`, `install`, `log` | small | `scripts/container.sh ws` (WSL) |

## 3. Outside the repository

| What | Where (author's laptop) | How to get it back |
|---|---|---|
| CARLA 0.9.16 | `D:\Sim\CARLA_0.9.16` | carla.org release package; set its folder in `*/carla_autoware/.env` |
| Docker image `carla-autoware-baseline:jazzy-cuda` | Docker Desktop (WSL), on D: | `scripts/container.sh build` (pulls the Autoware base image, about 28 GB) |
| Docker image `nusc-perception-sim:jazzy-cuda` | Docker Desktop (WSL) | `Playground_Autoware_2/README.md` |
| Git bundle of the Node Placement Study before the merge | `D:\Uni\_backups\Node_Placement_Study_2026-11-23.bundle` | not needed: its history is in this repository |
