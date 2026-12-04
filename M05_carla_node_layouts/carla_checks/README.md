# carla_checks: test code of the CARLA node-layout study

All tests compare camera layouts (`../placement/layouts/*.yaml`) against the REF baseline (the nuScenes 6-camera rig)
on the CARLA Prius in Town01, in three tiers. The fixed test design is in `../docs/PREREGISTRATION.md`, the setup
explained for readers in `../docs/SETUP_AND_PILOT.md`.

| Tier | What it measures | Where it runs |
|---|---|---|
| 1 Open loop | detection range, rendered images + real YOLO11n, identical scripted trajectories | Windows Python + CARLA |
| 2 AEB | the same cells closed loop with one shared rule-based emergency brake | Windows Python + CARLA |
| 3 Autoware | end to end through Autoware 0.52 with camera-LiDAR fusion | `nodeplace` container (WSL) + CARLA |

Every script starts with a docstring or header comment: purpose, inputs, outputs and usage. Paths come from
`paths.py` / `paths.sh` / `paths.ps1`, so nothing depends on where the repository is cloned (use a path without
spaces). Python: the venv of the many-nodes study, `../../M03_offline_analysis/.venv` (see its README).

## Scripts by role

**Shared**

| Script | Role |
|---|---|
| `paths.py`, `paths.sh`, `paths.ps1` | folder layout of the study for Python, Git Bash and PowerShell |
| `cc.py` | CARLA connection, ego Prius, layout to CARLA cameras with the crop rendering rules, GT projection |
| `scenarios.py` | the scenario catalogue S0 to S10 (deterministic, pre-registered) on the Town01 lane geometry |

**Tier 1 and 2**

| Script | Role |
|---|---|
| `run_open_loop.py` | Tier 1: render one scenario episode for one arm (images, ground truth) |
| `detect_offline.py` | run the pre-registered detectors on saved Tier 1 images (GPU, CARLA stopped) |
| `metrics.py` | Tier 1 scoring across arms (range at first confirmation, redundancy rescoring) |
| `run_aeb.py` | Tier 2: closed loop with the shared AEB |
| `fit_curves.py` | recall-vs-pixels curves fitted on the CARLA detections |
| `compute_scaling.py` | central compute and data rate per architecture against the number of cameras |

**Tier 3 (Autoware)**

| Script | Role |
|---|---|
| `t3_episode.sh` | one Autoware episode from Git Bash: fresh CARLA, run in the container, watchdog, video |
| `wsl/tier3_run.sh` | the container side of one run (calls `carla_autoware/tools/run_one.sh`) |
| `probe_report.py` | detection-range probe: where in Autoware's pipeline each standing object is lost |
| `wp0_perception_eval.py` | Autoware's object output against CARLA ground truth per range band |
| `stage_trace.py`, `target_stage_trace.py` | when a road user or the scenario target appears in each perception stage |
| `stage_rates.py`, `topic_clock_rate.py`, `roi_latency.py`, `stamp_audit.py`, `tracker_channel_latency.py` | live audits of rates, stamps and latencies in the running stack |
| `coverage_by_phase.py` | is the scenario pedestrian in Autoware's final output, split by walking / standing ahead / standing behind (MEASURED) |
| `centerpoint_recall.py` | LiDAR-only detector recall per arm (is the LiDAR path equal in both arms?) |
| `fusion_geometry_check.py`, `lidar_silhouette_check.py`, `lidar_count_check.py`, `conv_equiv_test.py` | checks behind the camera-LiDAR fusion fixes (`../docs/FUSION_FIX.md`) |
| `multicrop_rate_check.py`, `plot_multicrop_rate_check.py` | is the Cb (multi-crop) penalty a rate effect or a scoring and tracker artefact? Offline rescoring of the night-1 recordings, and its figure |
| `tier3_emu_selftest.py`, `tier3_fusion_probe.py`, `tier3_motion_probe.py` | emulator and stack self-tests and live diagnosis |
| `walker_gallery.py`, `dump_spawn_points.py` | one picture per CARLA walker model; Town01 spawn points |

**Night queues (unattended runs)**

| Script | Role |
|---|---|
| `queue_start.ps1` | start a queue under `queue_supervisor.ps1` (keep-awake, Docker and container recovery, restarts) |
| `queue_status.ps1` | progress of a queue and a rough time left |
| `queue_after.ps1` | start a queue once another one has finished |
| `baseline_night.sh`, `baseline_night_b.sh` | REF baseline night and its follow-up (2026-11-22) |
| `baseline_night_c.sh` | third baseline queue (2026-11-23): S1E with the fixed scenario, junction diagnostic with core dumps; about 4 h (ESTIMATE) |
| `night1.sh`, `night1_start.ps1`, `night1_supervisor.ps1` | night 1 (2026-11-19), with its own older supervisor |
| `night1_summary.py`, `baseline_summary.py` | night summaries (Markdown) from the run folders |

**Videos**

| Script | Role |
|---|---|
| `render_scenario_video.py`, `render_aeb_video.py` | Tier 1 and Tier 2 side-by-side videos |
| `render_episode_video.py`, `render_fusion_video.py`, `replay_multiview.py` | Tier 3 driving, fusion and multi-camera videos |
| `render_bev_compare.py` | side-by-side bird's-eye video of two Tier 3 runs of the same cell (e.g. REF vs NOCAM), aligned on the scenario trigger |
| `make_week8_figures.py` | graphs, tables and video copies for the REF / C / C90 results, written to `../reports/week8_logbook/` (git-ignored) |
| `make_week8_media.py` | readable stills and videos for the week-8 reply (plain labels, title and outcome cards, slow motion, the track that triggered each brake marked, all on the scenario clock), written to `../reports/week8_logbook/media/` (git-ignored) with `facts.json` |
| `make_video_index.py` | hard links of every video into `../videos/` and `../videos/INDEX.md` |

**Container helpers** (`wsl/`, run from WSL): `recreate.sh` (container up), `rebuild.sh` (rebuild the bridge and test),
`setup_check.sh` (build, tests, mounts and imports after a fresh clone), `emu_selftest.sh`, `tier3_run.sh`.

`archive/` and `wsl/archive/` hold superseded one-off scripts, each listed in its own README:

- [archive/README.md](archive/README.md): superseded one-off scripts of `carla_checks/`.
- [wsl/archive/README.md](wsl/archive/README.md): superseded one-off scripts of `wsl/`.

## Outputs

`runs/` (git-ignored except the results digest: summaries, metrics, configs): `night1/`, `baseline1/`,
`baseline1b/`, `fusion_fix/`, `archive/` (pilot, smoke tests, rehearsal). Autoware run folders are in
`../carla_autoware/results/raw/`. Raw frames, per-frame streams and logs are only in the data backup
(`../../DATA.md`).

## Running a queue

From the repository root (PowerShell):

```
powershell -ExecutionPolicy Bypass -File M05_carla_node_layouts\carla_checks\queue_start.ps1 -Queue baseline_night.sh -Name baseline1
powershell -ExecutionPolicy Bypass -File M05_carla_node_layouts\carla_checks\queue_status.ps1 -Name baseline1
DRY=1 bash M05_carla_node_layouts/carla_checks/baseline_night.sh      # Git Bash: list the planned runs only
```

Needs CARLA 0.9.16 on Windows, Docker Desktop with the `nodeplace` container (see `../carla_autoware/README.md`), the
PC on mains power and the user logged in. A night is only started on an explicit go from the author.
