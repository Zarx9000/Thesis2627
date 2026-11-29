# M05: CARLA node layouts (the "Node Placement Study": layout design, CARLA + Autoware tests)

Can many low-resolution camera nodes, each running YOLO at the edge (MCU or MPU with NPU, device not yet chosen), replace
or beat the conventional suite of 6 high-resolution cameras processed centrally, in perception, redundancy and central
compute, when both feed Autoware and are fused with the LiDAR? Every result is measured against that baseline (REF:
the nuScenes 6-camera rig on the same CARLA Prius, with the same LiDAR and radars).

The study has two parts:
1. **Layout design** (`placement/`): where to put the nodes on the car, from real purchasable camera modules, with
   geometric checks on the Prius mesh, Monte Carlo coverage, 3D models and an interactive viewer. Output: the node
   layouts in `placement/layouts/*.yaml`.
2. **Simulation tests** (`carla_checks/`, `carla_autoware/`): those layouts against REF in CARLA, in three tiers
   (open-loop perception, a shared emergency brake, Autoware end to end).

This folder ran as its own git repository from 2026-11-18 and was merged into Thesis2627 on 2026-11-23 with its full
history (merge commit 21ff2c3; the study's own commits are reachable through its second parent).

## Where to find what

| I want to... | Go to |
|---|---|
| **Read the plan, state and next steps** | [`docs/ROADMAP.md`](docs/ROADMAP.md) |
| **Read the latest results** | [`docs/FUSION_FIX.md`](docs/FUSION_FIX.md) (REF baseline and camera-LiDAR fusion, up to 2026-11-23), [`docs/NIGHT1_RESULTS.md`](docs/NIGHT1_RESULTS.md) (section 6: the 2026-11-27 re-examination, the Cb penalty is mostly an evaluation artefact) (Tier 1/2 and probes), night summaries in `carla_checks/runs/<night>/<night>_summary.md` |
| **Understand the setup** (tiers, arms, scenarios, literature anchors) | [`docs/SETUP_AND_PILOT.md`](docs/SETUP_AND_PILOT.md) |
| **See the fixed test design** (metrics, rules, amendments A0 to A15) | [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) |
| **Look up what happened when** (dated log of every step, bug and fix) | [`docs/PROGRESS.md`](docs/PROGRESS.md) |
| **Find a test script** | [`carla_checks/README.md`](carla_checks/README.md) (scripts grouped by role) |
| **Run a night** | "How to run a night" in [`docs/ROADMAP.md`](docs/ROADMAP.md) |
| **Watch the videos** | `videos/INDEX.md` (videos themselves are in the data backup, not in git) |
| **Layout design** (requirements, proposals, Monte Carlo, 3D models, viewer) | [`placement/README.md`](placement/README.md) |
| **Set up the Autoware container** | [`carla_autoware/README.md`](carla_autoware/README.md) and its `docs/SETUP.md` |

## Folders

| Folder | Content |
|---|---|
| `docs/` | The study documents listed above |
| `placement/` | Layout design study (own README and PROGRESS); `layouts/` is the interface to the simulation tests |
| `carla_checks/` | Test code for all three tiers, night queues, analysis and video scripts (own README) |
| `carla_checks/runs/` | Tier 1/2 outputs and night logs; only summaries, metrics and configs are in git |
| [`carla_autoware/`](carla_autoware/README.md) ([PROGRESS](carla_autoware/PROGRESS.md)) | CARLA 0.9.16 + Autoware 0.52 closed-loop stack, adapted from `../M04_carla_autoware_baseline/` (provenance in `COPIED_FROM.md`): bridge (`ros2_ws/`), run tools (`tools/`), container (`docker/`, `scripts/`), maps. Autoware run folders in `results/raw/` |
| `reports/` | Generated slide decks (git-ignored, shared outside git) |
| [`COPIED_FROM.md`](COPIED_FROM.md) | Provenance of the copied code: source folder and commit of every copy |
| `videos/` | Every video sorted by test type (hard links to the files next to their data; rebuild with `carla_checks/make_video_index.py`) |

## Environment

| What | Where |
|---|---|
| Python (Windows, Tier 1/2, analysis) | venv of the many-nodes study, `../M03_offline_analysis/.venv` (setup in [`../M03_offline_analysis/README.md`](../M03_offline_analysis/README.md)) |
| CARLA 0.9.16 | installed on Windows; its folder is set in `carla_autoware/.env` (template `.env.example`) |
| Autoware 0.52 | Docker image `carla-autoware-baseline:jazzy-cuda`, container `nodeplace`, managed from WSL with `carla_autoware/scripts/container.sh`; after a fresh clone run `carla_checks/wsl/setup_check.sh` |
| Large data | not in git: run frames, per-frame streams, logs, videos, ML models; see [`../DATA.md`](../DATA.md) |

Hardware used: RTX 3060 Laptop (6 GB VRAM). CARLA and the Autoware stack share the GPU, so never run another GPU job
during a night.
