# Node Placement Study

Can many low-resolution camera nodes, each running YOLO at the edge (STM32N6-class MCU), replace or beat the
conventional suite of 6 high-resolution cameras processed centrally, in perception, redundancy and central compute,
when both feed Autoware and are fused with the LiDAR? Every result is measured against that baseline (the nuScenes
6-camera rig on the same CARLA Prius, with the same LiDAR and radars).

## Where to find what

| I want to... | Go to |
|---|---|
| **Read the plan and next steps** | `docs/ROADMAP.md` |
| **Read the latest results** | `docs/NIGHT1_RESULTS.md` |
| **Understand the camera-LiDAR fusion fixes and open problems** | `docs/FUSION_FIX.md` |
| **Understand the setup** (tiers, setups, scenarios, literature anchors) | `docs/SETUP_AND_PILOT.md` |
| **Look up what happened when** (dated log of every step, bug, fix) | `docs/PROGRESS.md` |
| **See the fixed test design** (metrics, rules, amendments A0-A13) | `docs/PREREGISTRATION.md` |
| **Watch the videos** | `videos/` (start with `videos/INDEX.md`) |
| **Get the raw night data** | `carla_checks/runs/night1/` (Tier 1 episodes, `aeb/` Tier 2, `logs/`, summaries) and `carla_autoware/results/raw/n1p_*` (Autoware probes) |
| **Run a night** | `carla_checks/night1_start.ps1` (see "How to run a night" in `docs/ROADMAP.md`) |
| **Layout design** (camera placement, requirements, Monte Carlo, 3D models, viewer) | `placement/` (`placement/README.md`) |

## Folders

| Folder | Content |
|---|---|
| `docs/` | The CARLA-test documents above (Markdown) |
| `videos/` | Every video, sorted by test type: `1_open_loop_perception/`, `2_braking_aeb/`, `3_autoware_driving/`, `4_pilot_and_tests/`. Hard links to the files next to their data (no extra disk space). Rebuild with `python carla_checks/make_video_index.py` |
| `carla_checks/` | Test code: scenarios (`scenarios.py`), Tier 1 (`run_open_loop.py`, `detect_offline.py`, `metrics.py`), Tier 2 (`run_aeb.py`), Tier 3 episode runner (`t3_episode.sh`), analysis (`probe_report.py`, `compute_scaling.py`, `wp0_perception_eval.py`, `night1_summary.py`), videos (`render_*.py`, `replay_multiview.py`, `make_video_index.py`), night queue (`night1*.sh/.ps1`), container helpers (`wsl/`). `archive/` = superseded one-off scripts |
| `carla_checks/runs/` | Run outputs: `night1/` (current), `archive/` (pilot 2026-11-18, smoke tests and rehearsal 2026-11-19) |
| `carla_autoware/` | Copy of the CARLA 0.9.16 + Autoware 0.52 closed-loop stack (`COPIED_FROM.md`), adapted for the node layouts: bridge (`ros2_ws/`), run tools (`tools/`), container (`docker/`, `scripts/`), maps. Autoware run folders in `results/raw/` (`archive/` = older runs) |
| `placement/` | Layout design study (separate README and PROGRESS) |

Python: `D:/Uni/Thesis/many_nodes_study/.venv` (shared with the parent study; set `MANY_NODES_STUDY` if it moves).
