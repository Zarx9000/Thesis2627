# Provenance of copied content

Copied on 2026-11-18 at the author's explicit request (exception to the Thesis repo rule "reference, never copy"; the
original folders are untouched).

| Here | Source | Source commit (Thesis2627) |
|---|---|---|
| `carla_autoware/` | `../M04_carla_autoware_baseline/` without `results/` and ROS build folders; `data/ml_models` included (git-ignored) | 2793495eedd1b36372506abb05a647a50783eb7d (last commit touching that folder) |
| `placement/` | `../M03_offline_analysis/placement_study/` (moved; history before the move is in commits d2e476a to b9061d2) | de7efbb .. b9061d2 and later commits of 2026-11-18 |

`carla_autoware/` has since been adapted for the node layouts (layout-driven cameras, node ROI emulator, 128-channel
LiDAR mappings, fusion timing fixes A14/A15, speed cap and monitor overlays, own container `nodeplace` and ROS domain
44); `../M04_carla_autoware_baseline/` stays as the frozen original.

Still used read-only from the rest of the repository (never copied): `../M03_offline_analysis/common.py`, `sim/`,
`results/calibration/` (MEASURED recall curves), `results/sim/` (for the Monte Carlo reproduction check) and the
`.venv` there; YOLO11n weights from `../M01_cv_kitti_playground/smart_sensor_thesis/weights/`.

Reproduction check after the move (2026-11-18): `placement_check.py`, `export_layout.py` and `mc_sim.py` run from
the new location produced byte-identical `check_summary.csv`, `check_coverage.csv`, `check_pods.csv`,
`mc_summary.csv` and all five `layouts/*.yaml`.

Merge into Thesis2627 (2026-11-23): the folder moved from `D:/Uni/Node_Placement_Study` (own repository, no remote)
to `Node_Placement_Study/` (renamed `M05_carla_node_layouts/` on 2026-11-29) in this repository with its full history. Paths became repository-relative
(`carla_checks/paths.*`, `placement/scripts/ps_paths.py`). Checks after the move: `export_layout.py` gives identical
layouts, `baseline_summary.py` regenerates `baseline1_summary.md` byte-identical, the container was recreated on the
new mounts and the workspace builds with all unit tests passing.
