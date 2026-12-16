# Data that is not in git

GitHub holds all code, documents, figures and the results digests (summaries, metrics CSVs, run configs). The data
below is too large for git or not ours to redistribute. Sizes MEASURED on 2026-11-23 on the author's laptop
(MB = 2^20 bytes).

## 1. Irreplaceable: back these up

Produced by our own runs; cannot be downloaded again and would take nights of compute to regenerate.

| Path | Size | Content |
|---|---|---|
| `M05_carla_node_layouts/carla_checks/runs/` | 42,305 MB, about 1.08 M files | Tier 1/2 renders (`img/`, `sem/`), detections, per-frame streams, night logs |
| `M05_carla_node_layouts/carla_autoware/results/raw/` | 27,349 MB, about 217 k files | Autoware run folders: video frames, ground truth and pose streams, perception records, logs |
| `M04_carla_autoware_baseline/results/` | 1,725 MB | runs of the original baseline harness (2026-11-17) |
| `M03_offline_analysis/data/` | 91 MB | KITTI tracklet labels, detection and mask caches of the many-nodes study |
| `M06_node_perception_model/data/` | 448 MB | `baseline_cache/`: Autoware YOLOX-s+ detections and ground truth on nuScenes mini (rebuild: `baseline/autoware_yolox_nuscenes.py`, 32 min CPU) and on images downscaled to node pixel scale (`autoware_dets_down_f*.csv`, rebuild: `baseline/autoware_yolox_downscaled.py`, about 23 min CPU per factor); `models/st_zoo/`: ST YOLOX-nano `qdq_int8.onnx` files (`zoo/zoo_nuscenes.py --download`, sha256 in `download_log.json`); `zoo_cache/`: their detections on the node tiles (rebuild: `zoo/zoo_nuscenes.py`, 17.5 min CPU) and YOLO11n int8 on the same tiles (`zoo/zoo_nuscenes.py --yolo11n`, 11 min CPU); probe caches `aw_tiles_dets.csv` (Autoware on the node tiles, `zoo/probes_nuscenes.py --autoware-tiles`, 50 min CPU) and `y11n_fp32_dets.csv` (`--y11n-fp32`, 2.3 min GPU) with `probes_run_log.json`; node vehicle detections `y11n_int8_vehicle_dets.csv` (`zoo/node_vehicle_dets.py`, 7.6 min CPU); in `baseline_cache/` also `tiny_dets.csv` and `yolo_full_dets.csv` (`baseline/reference_detectors.py`, 3.7 min CPU and 5 min GPU); size ladder (`checks/size_ladder_dets.py`): `zoo_cache/y11s_fp32_dets.csv`, `y11m_fp32_dets.csv`, `y11n_fp32_rerun_dets.csv` (2.3 to 3.5 min GPU each) with `size_ladder_run_log.json`, and `models/yolo11/` (official YOLO11s/m weights via `--download`, sha256 in the run log, and 256 px ONNX exports via `--export-onnx`, 190 MB) |
| `M05_carla_node_layouts/placement/data/` | 31 MB | Prius mesh exported from the CARLA install (manual UE Viewer step, see `car_model.py`) |

`M05_carla_node_layouts/videos/` (3,661 MB) holds hard links to videos inside the two run folders above: no extra disk
space and no separate backup needed. Rebuild it after a restore with
`M03_offline_analysis/.venv/Scripts/python.exe M05_carla_node_layouts/carla_checks/make_video_index.py`.

**Backup:** `tools/backup_data.ps1 -Target <folder on an external drive>` copies section 1 with robocopy (additive,
re-run it to update; it never deletes anything at the target). About 72 GB; plan for a drive with at least 100 GB
free. `-IncludeDatasets` also copies section 2.

## 2. Downloadable or regenerable: backup optional

| Path | Size | How to get it back |
|---|---|---|
| `M02_autoware_nuscenes_replay/data/` | about 8.4 GB | nuScenes v1.0-mini (5.1 GB, nuscenes.org, own license), ROS 2 bags made from it by `nuscenes_to_bag`, Autoware YOLOX model; see `M02_autoware_nuscenes_replay/README.md` |
| `M01_cv_kitti_playground/data/` | about 2.5 GB | KITTI raw drive 2011_09_26_0005 and the KITTI depth selection set (cvlibs.net, own license); see `M01_cv_kitti_playground/README.md` |
| `M01_cv_kitti_playground/smart_sensor_thesis/weights/` | 115 MB | YOLO11n / YOLO11x weights (Ultralytics, downloaded on first use) |
| `M05_carla_node_layouts/carla_autoware/data/ml_models/` | 141 MB | Autoware models: `scripts/container.sh assets` (WSL) |
| `M04_carla_autoware_baseline/data/`, `*/maps/*/pointcloud_map.pcd` | 130 MB, 182 MB | same, `scripts/container.sh assets` |
| `M03_offline_analysis/.venv/` | 5,290 MB | Python environment: recreate with the commands in `M03_offline_analysis/README.md` |
| `*/ros2_ws/build`, `install`, `log` | small | `scripts/container.sh ws` (WSL) |

## 3. Outside the repository

| What | Where (author's laptop) | How to get it back |
|---|---|---|
| CARLA 0.9.16 | `D:\Sim\CARLA_0.9.16` | carla.org release package; set its folder in `*/carla_autoware/.env` |
| Docker image `carla-autoware-baseline:jazzy-cuda` | Docker Desktop (WSL), on D: | `scripts/container.sh build` (pulls the Autoware base image, about 28 GB) |
| Docker image `nusc-perception-sim:jazzy-cuda` | Docker Desktop (WSL) | `M02_autoware_nuscenes_replay/README.md` |
| Git bundle of the Node Placement Study before the merge | `D:\Uni\_backups\Node_Placement_Study_2026-11-23.bundle` | not needed: its history is in this repository |
