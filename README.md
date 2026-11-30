# Thesis2627

Master's thesis 2026-2027, KU Leuven (EAVISE): **Integration of Smart Sensor Nodes in Software-Defined Vehicles**,
node track.

Smart sensor nodes on low-power MCUs or MPUs (target device not yet chosen, see [`MCU_Selection/`](MCU_Selection/))
pre-process camera data and send compact outputs (boxes, masks, object lists) to a central computer instead of raw
pixels. The central question: **can many cheap low-resolution smart camera nodes replace a conventional
software-defined-vehicle sensor suite without losing perception or end-to-end driving performance?**

## Start here

Every study has its own folder, numbered per author in the order the studies were started: **M** for Michiel,
**K** for Kian. The current studies of the node track are **M03** (offline analysis with Python on recorded
datasets: analytic models, Monte Carlo, node emulation on KITTI and nuScenes), **M05** (where the nodes go on a
car, tested in the CARLA simulator with Autoware driving) and **M06** (the node's own perception model, against
Autoware's detector). How to add a study: "Working together" below.

| I want to... | Read |
|---|---|
| Understand the question, methods and all numbers so far | [`M03_offline_analysis/meeting_brief.md`](M03_offline_analysis/meeting_brief.md), then [`M03_offline_analysis/report.md`](M03_offline_analysis/report.md) |
| See the current CARLA work and its open problems | [`M05_carla_node_layouts/docs/ROADMAP.md`](M05_carla_node_layouts/docs/ROADMAP.md) ("State at handoff") |
| See where the cameras go on the car | [`M05_carla_node_layouts/placement/README.md`](M05_carla_node_layouts/placement/README.md) (3D viewer, proposals, layouts) |
| Follow what happened, day by day | [`M03_offline_analysis/PROGRESS.md`](M03_offline_analysis/PROGRESS.md), [`M05_carla_node_layouts/docs/PROGRESS.md`](M05_carla_node_layouts/docs/PROGRESS.md) |
| Find any script | the README of its study (tables of scripts by role) |
| Know what data exists outside git, and back it up | [`DATA.md`](DATA.md) |
| Reproduce something | "Environments" below, then the study README |

## Studies

In the order they were started (date of the first commit). Frozen studies are finished: read and reuse them, never
edit them.

| # | Folder | Author | Started | What | State | Entry point |
|---|---|---|---|---|---|---|
| M01 | [`M01_cv_kitti_playground/`](M01_cv_kitti_playground/) | Michiel | 2026-10-06 | Computer vision on KITTI: depth, segmentation, low-resolution detector sweeps, an interactive camera-node to bird's-eye-view simulation | frozen; its weights and KITTI data are reused by M03 and M05 | [README](M01_cv_kitti_playground/README.md) |
| M02 | [`M02_autoware_nuscenes_replay/`](M02_autoware_nuscenes_replay/) | Michiel | 2026-10-19 | nuScenes 6-camera replay through Autoware perception (YOLOX, tracker) to objects and an occupancy grid, with a live web dashboard | frozen; its nuScenes data is reused by M03 | [README](M02_autoware_nuscenes_replay/README.md) |
| M03 | [`M03_offline_analysis/`](M03_offline_analysis/) | Michiel | 2026-11-09 | The "many-nodes study": analytic models per hypothesis, a geometric Monte Carlo simulator, node emulation with small YOLO models on KITTI and nuScenes, fusion studies (what nodes should send, how Autoware fuses it, central compute), node detector comparison | **active**; results in `report.md` | [README](M03_offline_analysis/README.md), [PROGRESS](M03_offline_analysis/PROGRESS.md), [INVENTORY](M03_offline_analysis/INVENTORY.md) |
| M04 | [`M04_carla_autoware_baseline/`](M04_carla_autoware_baseline/) | Michiel | 2026-11-17 | CARLA 0.9.16 + Autoware 0.52 closed-loop harness with the nuScenes sensor suite | frozen (2026-11-17); M05 uses an adapted copy in `M05_carla_node_layouts/carla_autoware/` | [README](M04_carla_autoware_baseline/README.md) |
| M05 | [`M05_carla_node_layouts/`](M05_carla_node_layouts/) | Michiel | 2026-11-18 | The "Node Placement Study": layout design of many camera nodes on the CARLA Prius, then tests in CARLA + Autoware against the nuScenes 6-camera baseline (open loop, emergency brake, Autoware end to end) | **active**; REF baseline under review | [README](M05_carla_node_layouts/README.md), [ROADMAP](M05_carla_node_layouts/docs/ROADMAP.md), [PROGRESS](M05_carla_node_layouts/docs/PROGRESS.md) (latest result 2026-11-27: Cb penalty mostly an evaluation artefact) |
| M06 | [`M06_node_perception_model/`](M06_node_perception_model/) | Michiel | 2026-11-30 | One int8 node model (Autoware's 8 classes, free space, traffic-light requests) on an STM32N6-class NPU, characterised against Autoware's YOLOX-s+ | **active**; steps 1 and 2 done (Autoware baseline, zoo models at node px/deg), step 3 next | [README](M06_node_perception_model/README.md), [PLAN](M06_node_perception_model/docs/PLAN.md), [PROGRESS](M06_node_perception_model/PROGRESS.md) |
| K01 | [`K01_carla_six_camera_rig/`](K01_carla_six_camera_rig/) | Kian | 2026-11-17 | Stand-alone six-camera RGB rig script for CARLA | early experiment | [README](K01_carla_six_camera_rig/README.md) |

### Shared folders (not studies; both authors may edit)

| Folder | What | Entry point |
|---|---|---|
| [`MCU_Selection/`](MCU_Selection/) | Comparison matrix and per-candidate notes for the node processor (open decision) | [README](MCU_Selection/README.md) |
| [`Research_docs/`](Research_docs/) | Reference papers, whitepapers and datasheets (PDF) | [README](Research_docs/README.md) |
| [`Research_graphics/`](Research_graphics/) | Diagram sources (Affinity) | |
| [`tools/`](tools/) | Repository tools: `backup_data.ps1` (data backup, see `DATA.md`) | |

### How the studies connect

```
M01 (KITTI data, YOLO weights) ----+
                                   +--> M03 offline analysis
M02 (nuScenes mini, YOLOX model) --+         |
                                             | common.py, sim/, recall curves, Python venv (read-only)
                                             v
M04 CARLA + Autoware harness --copied and adapted (2026-11-18)--> M05 CARLA node layouts
                                                                  placement/ --layouts/*.yaml--> carla_checks/ + carla_autoware/
```

## Environments

| Used by | Environment | Setup |
|---|---|---|
| `M03_offline_analysis`, `M05_carla_node_layouts` (Windows side) | Python 3.12 venv `M03_offline_analysis/.venv` with CUDA PyTorch | [`M03_offline_analysis/README.md`](M03_offline_analysis/README.md#environment) |
| `M01_cv_kitti_playground` | `pip install -r requirements.txt` | [its README](M01_cv_kitti_playground/README.md) |
| Autoware (both CARLA stacks, `M02_autoware_nuscenes_replay`) | Docker Desktop with WSL 2 (Ubuntu), Autoware Jazzy CUDA images | each project's README / `docs/SETUP.md` |
| CARLA tests | CARLA 0.9.16 on Windows | [`M04_carla_autoware_baseline/docs/SETUP.md`](M04_carla_autoware_baseline/docs/SETUP.md) |

Hardware the results were produced on: laptop with RTX 3060 Laptop GPU (6 GB VRAM). Clone to a path without spaces:
the shell scripts do not quote every path.

```
git clone https://github.com/Zarx9000/Thesis2627.git
```

Datasets, run outputs and models are not in the repository: see [`DATA.md`](DATA.md).

## Conventions

- Every number in the documents is labelled **MEASURED** (our runs), **SOURCED [n]** (IEEE reference), **DERIVED**
  (computed from labelled inputs) or **ASSUMED**.
- Each study keeps a dated `PROGRESS.md` log; decisions and fixed test designs are written down before the runs
  (`M05_carla_node_layouts/docs/PREREGISTRATION.md`).
- Every script starts with a docstring or header comment (purpose, inputs, outputs, usage) and finds its folders
  relative to its own location.
- Claude Code works under the rules in [`CLAUDE.md`](CLAUDE.md); its reviewer, promotor and housekeeper agents are
  defined in [`.claude/agents/`](.claude/agents/).
- Code outside the active study is not edited; it is imported or referenced. Copies are recorded with their source
  commit (`M05_carla_node_layouts/COPIED_FROM.md`).

## Working together

Two authors share this repository: Michiel (node track, prefix **M**) and Kian (system track, prefix **K**).

- **A new study** gets the next number of its author, a short lowercase name and its own folder at the root:
  `K02_central_ros2_pipeline/`, `M06_...`. Numbers are never reused or changed; a study keeps its number when it is
  frozen.
- **Every study folder** has a `README.md` (question, how to run, scripts by role) and a dated `PROGRESS.md`; add a
  row to the "Studies" table above in the same commit.
- **Ownership:** edit your own studies freely. Change the other author's study only after asking; to build on it,
  import or reference its files (or copy with a `COPIED_FROM.md` note).
- **Shared folders** (`MCU_Selection/`, `Research_docs/`, `Research_graphics/`, `tools/`) and the root documents
  may be edited by both; say so in the commit message.
- **Paths:** scripts find other folders relative to their own location, so a folder can be renamed by editing a
  single path helper. Never hard-code `D:/...`.
- Pull before you start; use a branch for larger changes and merge it to `main` when the step is done.

## History

M05 was developed as a separate local repository from 2026-11-18 and merged here on 2026-11-23 as
`Node_Placement_Study/`, with its full history (merge commit 21ff2c3; `git log 21ff2c3^2` shows the study's own
commits).

Folders renamed on 2026-11-29 to number the studies: `Playground_ComputerVison_1/` became M01, `Playground_Autoware_2/`
M02, `many_nodes_study/` M03, `CARLA_Autoware_Baseline/` M04, `Node_Placement_Study/` M05 and `CARLA_Sims/` K01.
Older logs, Notion pages, run configs and commit messages use the old names; `git log --follow <file>` shows a file's
history across the rename.
