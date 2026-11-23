# Provenance of copied content

Copied on 2026-11-18 at the author's explicit request (exception to the Thesis repo rule "reference, never copy"; the original folders are untouched).

| Here | Source | Source commit (Thesis repo, github Zarx9000/Thesis2627) |
|---|---|---|
| `carla_autoware/` | `D:/Uni/Thesis/CARLA_Autoware_Baseline/` without `results/` and ROS build folders; `data/ml_models` included | 2793495eedd1b36372506abb05a647a50783eb7d (last commit touching that folder) |
| `placement/` | `D:/Uni/Thesis/many_nodes_study/placement_study/` (moved; history before the move is in the Thesis repo) | de7efbb .. b9061d2 and later commits of 2026-11-18 |

Still referenced read-only from the Thesis repo (never copied): `D:/Uni/Thesis/many_nodes_study/common.py`, `sim/`, `results/calibration/` (MEASURED recall curves), `results/sim/` (for the Monte Carlo reproduction check), and the `.venv` there.

Reproduction check after the move (2026-11-18): `placement_check.py`, `export_layout.py` and `mc_sim.py` run from the new location produce byte-identical `check_summary.csv`, `check_coverage.csv`, `check_pods.csv`, `mc_summary.csv` and all five `layouts/*.yaml`.
