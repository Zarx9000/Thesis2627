# Inventory of earlier work

Compiled 2026-11-09 for the many-nodes study, without changing any existing file.
All paths are relative to the repository root `D:\Uni\Thesis`. Numbers below are copied from
the files named next to them (MEASURED in earlier runs) unless marked otherwise.

## Summary (what was already found, and with which settings)

1. **KITTI low-resolution sweep exists** (`M01_cv_kitti_playground/smart_sensor_thesis/sweep.py`, results in `.../output/sweep_kitti_0005/`): KITTI raw drive 2011_09_26_0005, all 154 frames, YOLO11n at imgsz 640 to 160 and SegFormer-B0 at input width 1024 to 128, run on the laptop CPU.
2. **Detection at low resolution, scored against YOLO11x at 1280 px (agreement, not true accuracy; KITTI raw has no box labels):** mAP50 0.345 at 640 px, 0.130 at 320 px, 0.078 at 256 px, 0.012 at 160 px. Small-object recall (box height < 25 px) is 0.112 at 640 px and 0.000 at 416 px and below. Large-object recall at 256 px is 0.249.
3. **Segmentation at low resolution:** occupancy mIoU against KITTI LiDAR 0.409 at 1024 px, 0.365 at 384 px, 0.318 at 256 px; mask agreement with Mask2Former 0.367, 0.302, 0.186. The README notes occupancy mIoU is noisy at the extremes (128 px scores higher than 192 px).
4. **Node time is an estimate, not a measurement:** GFLOPs / 30 GOPS (ASSUMED in `configs/default.yaml`, "GAP9 at ~20 % utilisation"), against a 100 ms frame budget. Under that assumption YOLO11n fits up to 640 px, SegFormer-B0 up to 384 px, both together only at about 256 px.
5. **Bytes per frame are small for all compact outputs:** 28 to 108 B for object lists, 85 to 1,316 B for RLE masks, 6,431 B for the grid, versus 138,595 B for the JPEG q90 baseline.
6. **No test at exactly 256x128 or 256x256 was found.** Because KITTI images are 1242x375, the sweep's actual network inputs are rectangular: YOLO11n imgsz 256 runs at 256x96, imgsz 320 at 320x128; SegFormer width 256 runs at 256x64, width 384 at 384x128 (computed from the resize code, see the table below).
7. **nuScenes v1.0-mini** (not full) is stored in `M02_autoware_nuscenes_replay/data/nuscenes/` (5.1 GB, 404 CAM_FRONT keyframes). ROS 2 bags of 10 scenes (two with LiDAR) are in `M02_autoware_nuscenes_replay/data/bags/` (3.2 GB).
8. **Autoware camera-only pipeline on nuScenes mini** (README, scene-0061, 6 cameras, INT8 YOLOX on the RTX 3060): lifted recall 24% / precision 42% within 50 m; the oracle error budget (`docs/03_error_budget.md`) raises recall from 23% to 43% with LiDAR range and to 34% with perfect 2D boxes.
9. **KITTI** is stored as one raw drive (`M01_cv_kitti_playground/data/kitti_raw/2011_09_26/2011_09_26_drive_0005_sync/`, 154 frames per camera) plus the KITTI depth selection set (`M01_cv_kitti_playground/data/depth_selection/`). No KITTI object detection split (with box labels) was found.
10. **KITTI-CARLA is not present**: only the paper PDF exists in the Zotero library. CARLA itself is not installed anywhere that was searched. `sensors/carla_camera.py` is a stub source for a later phase.

## Datasets and large data

| What | Path | Size | Notes |
|---|---|---|---|
| nuScenes v1.0-mini | `M02_autoware_nuscenes_replay/data/nuscenes/` (`v1.0-mini/`, `samples/`, `sweeps/`, `maps/`) | 5.1 GB | 404 CAM_FRONT keyframes, 1,938 CAM_FRONT sweeps; README: 10 scenes |
| nuScenes ROS 2 bags | `M02_autoware_nuscenes_replay/data/bags/` | 3.2 GB | scene-0061, -0103, -0553, -0655, -0757, -0796, -0916, -1077, -1094, -1100; `scene-0061_lidar`, `scene-0103_lidar` include LiDAR |
| Autoware YOLOX model | `M02_autoware_nuscenes_replay/data/ml_models/tensorrt_yolox/` | 80 MB | TensorRT INT8 engines |
| KITTI raw | `M01_cv_kitti_playground/data/kitti_raw/2011_09_26/2011_09_26_drive_0005_sync/` | 618 MB | image_00 to image_03, oxts, velodyne_points; 154 frames; image 1242x375 |
| KITTI depth selection | `M01_cv_kitti_playground/data/depth_selection/` | 1.9 GB | `val_selection_cropped`, `test_depth_completion_anonymous`, `test_depth_prediction_anonymous` |
| YOLO weights | `M01_cv_kitti_playground/smart_sensor_thesis/weights/yolo11n.pt`, `yolo11x.pt` | 115 MB | git-ignored |
| Sweep reference cache | `M01_cv_kitti_playground/smart_sensor_thesis/output/sweep_cache/kitti_2011_09_26_drive_0005/000000.npz` to `000153.npz` | | YOLO11x boxes and Mask2Former masks per frame |
| KITTI-CARLA | not present | | paper only: `C:\Users\Michiel de Jong\Zotero\storage\DYG9WJW7\` |
| Outside this repo | `D:\Uni\external\bevfusion\` | | BEVFusion source checkout (has nuScenes configs), not inspected further |

## Low-resolution KITTI tests: settings and results

Source: `M01_cv_kitti_playground/smart_sensor_thesis/output/sweep_kitti_0005/sweep_summary.csv`
(per-frame data in `sweep_frames.csv`, figure `sweep_report.png`, console log `../sweep_kitti_0005.log`).
Run settings from `configs/default.yaml` (`sweep:` and `node:` sections):

- Data: KITTI raw 2011_09_26_drive_0005, 154 frames at 10 Hz, camera image_02, 1242x375.
- Detector: YOLO11n (`weights/yolo11n.pt`, 2.62 M params), conf 0.25, imgsz 640, 512, 416, 320, 256, 192, 160.
- Segmenter: SegFormer-B0 `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (3.72 M params), input width 1024, 768, 512, 384, 256, 192, 128.
- Reference: YOLO11x at imgsz 1280, conf 0.4; Mask2Former `facebook/mask2former-swin-tiny-cityscapes-semantic`.
- Occupancy ground truth: KITTI Velodyne LiDAR grid.
- Recall size buckets by box height: small < 25 px, medium 25 to 40 px, large >= 40 px.
- Node time estimate: GFLOPs / `node_effective_gops` = 30 (ASSUMED), `frame_budget_ms` = 100. "laptop ms" is measured on the laptop CPU.
- Baseline: node sends JPEG q90, central runs the largest setting of both networks.

Network input (W x H) is computed from `representations/objects.py:60-67` and
`representations/segmentation.py:53-56` for a 1242x375 image.

| Config | Network input (W x H) | GFLOPs | laptop ms | est. node ms | bytes | mAP50 vs ref | recall S / M / L |
|---|---|---|---|---|---|---|---|
| det640 | 640x224 | 2.28 | 24.3 | 76 | 108 | 0.345 | 0.112 / 0.439 / 0.682 |
| det512 | 512x160 | 1.30 | 19.4 | 43 | 97 | 0.261 | 0.008 / 0.271 / 0.603 |
| det416 | 416x128 | 0.84 | 16.3 | 28 | 84 | 0.189 | 0.000 / 0.163 / 0.513 |
| det320 | 320x128 | 0.65 | 14.9 | 22 | 75 | 0.130 | 0.000 / 0.080 / 0.405 |
| det256 | 256x96 | 0.39 | 12.8 | 13 | 52 | 0.078 | 0.000 / 0.028 / 0.249 |
| det192 | 192x64 | 0.19 | 10.2 | 6 | 33 | 0.027 | 0.000 / 0.000 / 0.096 |
| det160 | 160x64 | 0.16 | 9.6 | 5 | 28 | 0.012 | 0.000 / 0.000 / 0.050 |

| Config | Network input (W x H) | GFLOPs | laptop ms | est. node ms | bytes (R4 mask) | occupancy mIoU | mask agreement |
|---|---|---|---|---|---|---|---|
| seg1024 | 1024x320 | 17.00 | 216.0 | 567 | 1,316 | 0.409 | 0.367 |
| seg768 | 768x224 | 8.92 | 104.4 | 297 | 869 | 0.399 | 0.352 |
| seg512 | 512x160 | 4.25 | 52.5 | 142 | 525 | 0.384 | 0.329 |
| seg384 | 384x128 | 2.55 | 35.5 | 85 | 388 | 0.365 | 0.302 |
| seg256 | 256x64 | 0.85 | 18.3 | 28 | 190 | 0.318 | 0.186 |
| seg192 | 192x64 | 0.64 | 15.6 | 21 | 164 | 0.282 | 0.158 |
| seg128 | 128x32 | 0.21 | 12.2 | 7 | 85 | 0.332 | 0.046 |

Baseline (JPEG q90, central at full settings): 138,595 B, occupancy mIoU 0.420, mask agreement
0.374, mAP50 vs ref 0.344, recall S / M / L 0.112 / 0.428 / 0.685. Bundles (R2+R3) are in the CSV.

Other earlier KITTI single-node results:
- `M01_cv_kitti_playground/smart_sensor_thesis/output/kitti_0005_full/summary.csv` and two timestamped runs (`kitti_2011_09_26_drive_0005_20261010_161432/`, `..._162347/`): per-representation benchmark from `main.py --no-gui`.
- `M01_cv_kitti_playground/bev_sim/output/compare_2011_09_26_drive_0005_sync.csv`: BEV simulation, bytes per frame, occupancy F1, free IoU, nearest-obstacle error and recall per mode.
- `M01_cv_kitti_playground/output/kitti_depth_weekend/example_000.png`, `example_001.png`: depth examples.

## nuScenes / Autoware results

- `M02_autoware_nuscenes_replay/data/results/eval_20261018_*.csv|json`: evaluator outputs of pipeline runs.
- `M02_autoware_nuscenes_replay/data/results/error_budget/`: oracle runs (modes A to D) for scene-0061 and debug runs, `.json` + `.log`.
- `M02_autoware_nuscenes_replay/docs/03_error_budget.md`: tables built from those runs (recall/precision per range bin, radial/lateral error split, YOLOX 2D recall).
- `M02_autoware_nuscenes_replay/README.md`, section "Measured on this laptop": throughput, latency, GPU load, bandwidth per output type, accuracy.
- `M02_autoware_nuscenes_replay/docs/logbook/01_*.png` to `08_*.png`: dashboard screenshots.

## Scripts

`M01_cv_kitti_playground/`
- `depth/`: `depth_education.py`, `depth_live.py`, `kitti_depth_weekend.py`, `learn_depth_kitti.py`
- `segmentation/`: `learn_seg_kitti.py`, `seg_live.py`
- `bev_sim/`: `run_sim.py`, `bev.py`, `kitti_raw.py`, `node.py`, `perception.py`, `selftest.py`
- `smart_sensor_thesis/`: `main.py`, `sweep.py`, `simulation.py`, `export_explorer.py`, `selftest.py`, `config.py`
  - `central_unit/` (`bus.py`, `central_unit.py`, `pipelines.py`), `metrics/` (`accuracy.py`, `links.py`, `logger.py`)
  - `representations/` (`events.py`, `objects.py`, `occupancy.py`, `segmentation.py`, `wire.py`)
  - `sensors/` (`base.py`, `bdd100k.py`, `carla_camera.py`, `cityscapes.py`, `dsec.py`, `image_folder.py`, `kitti_raw.py`, `smart_sensor_node.py`)
  - `visualizations/` (`dashboard.py`, `pipeline_diagram.py`, `report.py`, `sweep_report.py`, `explorer_template.html`)

`M02_autoware_nuscenes_replay/`
- `run.sh`, `docker/` (`Dockerfile`, `compose.yaml`, `cyclonedds.xml`)
- `tools/`: `error_budget_runs.sh`, `error_budget_table.py`, `lidar_depth_stats.py`
- `ros2_ws/src/nusc_perception_sim/nusc_perception_sim/`: `nuscenes_to_bag.py`, `camera_object_lifter.py`, `camera_occupancy_grid.py`, `simple_predictor.py`, `evaluator.py`, `dashboard_node.py`, `geometry.py`, `labels.py`, `common.py`
- `ros2_ws/src/nusc_perception_sim/launch/`: `camera_perception.launch.py`, `full_pipeline.launch.py`, `tracker.launch.py`

No Jupyter notebooks were found.

## Configs

- `M01_cv_kitti_playground/smart_sensor_thesis/configs/default.yaml` (sources, node models, sweep, links, metrics)
- `M01_cv_kitti_playground/requirements.txt`
- `M02_autoware_nuscenes_replay/ros2_ws/src/nusc_perception_sim/config/cameras.yaml`, `tracker_input_channels.yaml`
- `M02_autoware_nuscenes_replay/ros2_ws/src/nusc_perception_sim/rviz/pipeline.rviz`, `ego_car.urdf`

## Notes and documents

- `README.md` (root), `M01_cv_kitti_playground/README.md`, `M01_cv_kitti_playground/smart_sensor_thesis/README.md` (includes the sweep findings), `M01_cv_kitti_playground/smart_sensor_thesis/datasets/README.md`
- `M01_cv_kitti_playground/thesis-handoff.md` (git-ignored; thesis scope, RQ1 to RQ4, hypotheses H1 to H4; written when GAP9 was the planned MCU)
- `M02_autoware_nuscenes_replay/README.md`, `docs/01_concepts.md`, `docs/02_interfaces.md`, `docs/03_error_budget.md`
- `MCU_Selection/MCU_Selection_Matrix.xlsx`, `Smart_node_Alif_Ensemble_E8.docx`, `Smart_node_Infineon_PSOC_Edge_E84.docx`, `Smart_node_NXP_iMX93.docx`
- `Research_docs/`: 9 PDFs (Autoware papers and docs, automotive radar and companion-MCU whitepapers, a patent, arXiv 2605.30001)
- `Research_graphics/IOAndBaseline.af` (Affinity document, not opened)
