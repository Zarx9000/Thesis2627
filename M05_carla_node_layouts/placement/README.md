# Placement study: where to put many low-resolution camera nodes on the car

Part of the Node Placement Study ([README](../README.md)). Question: which physical layout of many 256x256 camera nodes (real,
purchasable modules) around the CARLA Toyota Prius gives enough pixels per degree, which overlap, and which
pixel-density distribution, so that it can be compared in CARLA against the nuScenes 6-camera rig (LiDAR and radar
unchanged).

Everything of this part lives in this folder. It imports [`M03_offline_analysis/common.py`](../../M03_offline_analysis/common.py), `sim/` and the MEASURED
recall curves read-only and never writes outside this folder. Its output for the simulation tests is
`layouts/*.yaml` (read by `../carla_checks/` and, read-only, by the Autoware container).

Progress log: [PROGRESS.md](PROGRESS.md). Plan phases: 0 literature, 1 camera catalogue / car mesh / requirements, 2 proposals and
pixel-density profiles, 3 geometric checks on the car mesh and Monte Carlo, 4 dimensioned 3D models and a review gate.
Design decisions with reasons: [reports/design_decisions.md](reports/design_decisions.md).

## Folders

| Folder | Content |
|---|---|
| `configs/` | SOURCED inputs: published rigs (`literature_rigs.yaml`), camera catalogue, requirements |
| `scripts/` | analysis scripts (table below); `ps_paths.py` holds the folder layout |
| `results/` | CSV outputs |
| `figures/` | PNG figures |
| [`reports/`](reports/) | write-ups, table below |
| `layouts/` | the chosen layouts in a simulator-neutral format (`export_layout.py`, loaded with `layout_io.py`) |
| `models_3d/` | dimensioned 3D models of every proposal (`.glb`) |
| `viewer/` | interactive 3D viewer of all proposals (it loads `viewer_data.json`, so serve it: `python -m http.server -d M05_carla_node_layouts/placement/viewer`, then open `http://localhost:8000/placement_viewer.html`) |
| `research_notes/` | source notes; downloaded PDFs in `*/src*/` are git-ignored |
| `data/` | large local assets (git-ignored): the Prius mesh exported from the CARLA install with UE Viewer (steps in the [`car_model.py`](scripts/car_model.py) header) and the ego-frame mesh `car_model.py` makes from it |

## Reports

| Report | Purpose |
|---|---|
| [camera_layouts_literature.md](reports/camera_layouts_literature.md) | Phase 0: multi-camera layouts in the literature as precedents for many low-resolution nodes |
| [camera_catalogue.md](reports/camera_catalogue.md) | Phase 1.1: camera module catalogue and how far it can be trusted |
| [car_model.md](reports/car_model.md) | Phase 1.2: the ego car, the CARLA Toyota Prius mesh (source, extraction, dimensions) |
| [requirements.md](reports/requirements.md) | Phase 1.3: perception requirements for town and intercity driving up to 50 km/h, rebuilt 25 Nov 2026 on Euro NCAP 2026 and ISO 17387 |
| [proposals.md](reports/proposals.md) | Node placement proposals on the Prius: design, geometric checks and 3D models |
| [monte_carlo.md](reports/monte_carlo.md) | Step 3: Monte Carlo street scenes, node layouts against the nuScenes rig |
| [design_decisions.md](reports/design_decisions.md) | Decisions fixed on 18 Nov 2026 (baseline, detection criterion, ...) with their basis |

## Scripts (in pipeline order)

| Script | Role |
|---|---|
| `literature_rigs.py` | published multi-camera rigs as precedents |
| `camera_catalogue.py` | SOURCED module catalogue to node operating modes |
| `car_model.py` | the CARLA Prius mesh as the geometric reference (ego frame, measured dimensions) |
| `requirements.py` | one requirement envelope for the whole ODD (town and intercity) |
| `placement.py` | geometry core: mount zones on the mesh, pods, camera poses |
| `proposals.py` | the layout proposals, built on the real Prius body |
| `density_profiles.py` | equal-budget pixel-density profiles |
| `placement_check.py` | geometric validation of every proposal on the mesh (uses `gpu_ray.py`, a torch ray caster) |
| `mc_sim.py` | Monte Carlo street scenes for the layouts, always against the baseline |
| `model_3d.py` | dimensioned 3D models and drawings |
| `viewer_data.py` | data file of the 3D viewer |
| `export_layout.py` | write `layouts/*.yaml` (round-trip checked) |
| `layout_io.py` | load a layout; ego frame to CARLA frame |

Run from the repository root with the many-nodes venv, for example:

```
M03_offline_analysis/.venv/Scripts/python.exe M05_carla_node_layouts/placement/scripts/export_layout.py
```
