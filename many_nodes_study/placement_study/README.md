# Placement study: where to put many low-resolution camera nodes on the car

Sub-study of the many-nodes study. Question: which physical layout of many 256x256 camera nodes (real, purchasable modules) around the CARLA Toyota Prius gives enough pixels per degree, which overlap, and which pixel-density distribution, so that it can later be compared in CARLA against the nuScenes 6-camera rig (LiDAR and radar unchanged).

Everything of this study lives in this folder. It imports `../common.py` and reuses analytic results of the parent study, but never writes outside this folder. It is independent of `CARLA_Autoware_Baseline/` (only the car choice, vehicle.toyota.prius, is shared).

Progress log: `PROGRESS.md` (this folder). Plan phases: 0 literature, 1 camera catalogue / car mesh / requirements, 2 proposals and pixel-density profiles, 3 geometric checks on the car mesh, 4 dimensioned 3D models and a review gate. No simulation test runs before the 3D models are reviewed.

| Folder | Content |
|---|---|
| `configs/` | SOURCED inputs: `literature_rigs.yaml` (published rigs), camera catalogue, requirements |
| `scripts/` | analysis scripts; `ps_paths.py` holds the folder layout |
| `results/` | CSV outputs |
| `figures/` | PNG figures |
| `reports/` | write-ups (`camera_layouts_literature.md`) |
| `research_notes/` | source notes; downloaded PDFs in `*/src*/` are git-ignored |
| `data/` | large local assets such as the extracted car mesh (git-ignored) |
| `models_3d/` | 3D models of the proposals (later) |

Run from the repository root, e.g. `many_nodes_study/.venv/Scripts/python.exe many_nodes_study/placement_study/scripts/literature_rigs.py`.
