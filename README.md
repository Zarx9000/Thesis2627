# Thesis2627

Master's thesis 2026-2027, KU Leuven (EAVISE): **Integration of Smart Sensor Nodes in Software-Defined Vehicles**,
node track.

Smart sensor nodes on low-power MCUs or MPUs (target device not yet chosen, see [`MCU_Selection/`](MCU_Selection/))
pre-process camera data and send compact outputs (boxes, masks, object lists) to a central computer instead of raw
pixels. The central question: **can many cheap low-resolution smart camera nodes replace a conventional
software-defined-vehicle sensor suite without losing perception or end-to-end driving performance?**

## Start here

| I want to... | Go to |
|---|---|
| Understand the question, methods and all numbers so far | [`many_nodes_study/meeting_brief.md`](many_nodes_study/meeting_brief.md), then [`many_nodes_study/report.md`](many_nodes_study/report.md) |
| See the current work (CARLA + Autoware tests of node layouts) and its open problems | [`Node_Placement_Study/docs/ROADMAP.md`](Node_Placement_Study/docs/ROADMAP.md) ("State at handoff") |
| See where the cameras go on the car | [`Node_Placement_Study/placement/README.md`](Node_Placement_Study/placement/README.md) (3D viewer, proposals, layouts) |
| Find any script | the README of its project (tables of scripts by role) |
| Know what data exists outside git, and back it up | [`DATA.md`](DATA.md) |
| Know what the supervisors said and asked for | [`SUPERVISOR_FEEDBACK.md`](SUPERVISOR_FEEDBACK.md) |
| Reproduce something | "Environments" below, then the project README |

## Projects

In the order the work happened; the first two are the current studies.

| Folder | What | State | Entry point |
|---|---|---|---|
| [`many_nodes_study/`](many_nodes_study/) | Main study: analytic models per hypothesis, a geometric Monte Carlo simulator, node emulation with small YOLO models on KITTI and nuScenes, fusion studies (what nodes should send, how Autoware fuses it, central compute) | active; results in `report.md` | [README](many_nodes_study/README.md), [PROGRESS](many_nodes_study/PROGRESS.md), [INVENTORY](many_nodes_study/INVENTORY.md) |
| [`Node_Placement_Study/`](Node_Placement_Study/) | Layout design of many camera nodes on the CARLA Prius, then tests in CARLA + Autoware against the nuScenes 6-camera baseline (open loop, emergency brake, Autoware end to end) | active; REF baseline under review | [README](Node_Placement_Study/README.md), [ROADMAP](Node_Placement_Study/docs/ROADMAP.md), [PROGRESS](Node_Placement_Study/docs/PROGRESS.md) (latest result 2026-11-27: Cb penalty mostly an evaluation artefact) |
| [`CARLA_Autoware_Baseline/`](CARLA_Autoware_Baseline/) | Original CARLA 0.9.16 + Autoware 0.52 closed-loop harness with the nuScenes sensor suite | frozen (2026-11-17); the study uses an adapted copy in `Node_Placement_Study/carla_autoware/` | [README](CARLA_Autoware_Baseline/README.md) |
| [`Playground_Autoware_2/`](Playground_Autoware_2/) | nuScenes 6-camera replay through Autoware perception (YOLOX, tracker) to objects and an occupancy grid, with a live web dashboard | finished exploration (October 2026) | [README](Playground_Autoware_2/README.md) |
| [`Playground_ComputerVison_1/`](Playground_ComputerVison_1/) | Computer vision on KITTI: depth, segmentation, low-resolution detector sweeps and an interactive camera-node to bird's-eye-view simulation | finished exploration (October 2026); its weights and KITTI data are reused | [README](Playground_ComputerVison_1/README.md) |
| [`CARLA_Sims/`](CARLA_Sims/) | Stand-alone six-camera RGB rig script for CARLA | early experiment | [README](CARLA_Sims/README.md) |
| [`MCU_Selection/`](MCU_Selection/) | Comparison matrix and per-candidate notes for the node processor | open decision | [README](MCU_Selection/README.md) |
| [`Research_docs/`](Research_docs/) | Reference papers, whitepapers and datasheets (PDF) | reference | [README](Research_docs/README.md) |
| [`Research_graphics/`](Research_graphics/) | Diagram sources (Affinity) | reference | |
| [`tools/`](tools/) | Repository tools: `backup_data.ps1` (data backup, see `DATA.md`) | | |

### How the projects connect

```
Playground_ComputerVison_1  --KITTI data, YOLO weights-->  many_nodes_study  <--nuScenes mini--  Playground_Autoware_2
                                                                  |
                                common.py, sim/, recall curves, Python venv (read-only)
                                                                  v
CARLA_Autoware_Baseline  --copied and adapted (2026-11-18)-->  Node_Placement_Study
                                                               placement/  --layouts/*.yaml-->  carla_checks/ + carla_autoware/
```

## Environments

| Used by | Environment | Setup |
|---|---|---|
| `many_nodes_study`, `Node_Placement_Study` (Windows side) | Python 3.12 venv `many_nodes_study/.venv` with CUDA PyTorch | [`many_nodes_study/README.md`](many_nodes_study/README.md#environment) |
| `Playground_ComputerVison_1` | `pip install -r requirements.txt` | [its README](Playground_ComputerVison_1/README.md) |
| Autoware (both CARLA stacks, `Playground_Autoware_2`) | Docker Desktop with WSL 2 (Ubuntu), Autoware Jazzy CUDA images | each project's README / `docs/SETUP.md` |
| CARLA tests | CARLA 0.9.16 on Windows | [`CARLA_Autoware_Baseline/docs/SETUP.md`](CARLA_Autoware_Baseline/docs/SETUP.md) |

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
  (`Node_Placement_Study/docs/PREREGISTRATION.md`).
- Every script starts with a docstring or header comment (purpose, inputs, outputs, usage) and finds its folders
  relative to its own location.
- Claude Code works under the rules in [`CLAUDE.md`](CLAUDE.md); its reviewer, promotor and housekeeper agents are
  defined in [`.claude/agents/`](.claude/agents/).
- Code outside the active study is not edited; it is imported or referenced. Copies are recorded with their source
  commit (`Node_Placement_Study/COPIED_FROM.md`).

## History

`Node_Placement_Study/` was developed as a separate local repository from 2026-11-18 and merged here on 2026-11-23
with its full history (merge commit 21ff2c3; `git log 21ff2c3^2` shows the study's own commits).
