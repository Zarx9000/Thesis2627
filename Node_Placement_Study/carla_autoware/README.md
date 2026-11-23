# CARLA + Autoware baseline (nuScenes sensor suite)

> **This is the Node Placement Study's adapted copy** of `../../CARLA_Autoware_Baseline/` (provenance in
> `../COPIED_FROM.md`). The text below is the original README of 2026-11-17 and still describes setup and tooling
> correctly. Differences in this copy: container `nodeplace` and ROS domain 44 (`.env`), camera rigs from the node
> layouts (`../placement/layouts/`), the node ROI emulator (`tools/node_roi_emulator.py`), 128-channel LiDAR mappings,
> the camera-LiDAR fusion timing fixes (A14/A15, `../docs/FUSION_FIX.md`) and the speed-cap / fusion / monitor
> overlays in `docker/overlay/`. Runs are started through `../carla_checks/` (see its README), not `run_matrix`.
> Its "Status" section is the original baseline's; the study's state is in `../docs/ROADMAP.md`.

Closed-loop driving tests of **Autoware 0.52** in **CARLA 0.9.16** (Town01), with the car
seeing the world through the **nuScenes sensor suite**: 6 cameras, 1 roof LiDAR, 5 radars,
mounted at the real nuScenes positions. It measures how often a conventional AD stack fails
(collisions, red-light crossings, emergency stops, getting stuck) on fixed routes with
varying traffic, as an end-to-end baseline for the thesis question "can many cheap smart
sensor nodes replace a conventional sensor suite?".

Two perception modes:
- **full**: Autoware's own camera + LiDAR + radar fusion (CenterPoint, 6x YOLOX, radar objects).
- **gt**: ground-truth objects from CARLA (upper bound: planning and control only).

The laptop it was built on (RTX 3060 Laptop 6 GB) cannot run this in real time, so the
simulation runs in **slow motion**: CARLA steps in fixed 0.05 s ticks and every Autoware node
follows CARLA's clock, so results do not depend on how fast the PC is.

![demo frame](docs/img/demo_frame.jpg)

*One frame of the demo video: passenger view, chase view, top view (LiDAR, tracked objects,
planned path), the 6 nuScenes cameras with YOLOX boxes, and Autoware's controls.*

## Status (2026-11-17)

| | |
|---|---|
| Setup, bridge, sensor kit, maps, run tooling | working |
| Demo drive, full perception, route A, light traffic | arrived, 0 collisions, 7 short emergency stops |
| Baseline matrix (`scenarios/matrix.json`) | **not run yet**: needs the two open decisions below and an explicit go |

Open decisions before the baseline runs (details in [PROGRESS.md](PROGRESS.md)):
1. Keep Autoware's stock 15 km/h speed cap, or raise it to the town's 30 km/h?
2. Keep the stock "wait until steering settles" check at departure (35 s delay at start), or disable it?

## Quick start

Full instructions, prerequisites and timings: **[docs/SETUP.md](docs/SETUP.md)**.

```bash
# WSL (Ubuntu), in the project folder
cp .env.example .env            # edit CARLA paths if CARLA is not in D:\Sim\CARLA_0.9.16
scripts/container.sh build      # Docker image (pulls ~28 GB the first time)
scripts/container.sh up         # long-running container
scripts/container.sh assets     # maps + models, checksum-verified (~300 MB)
scripts/container.sh ws         # build the ROS 2 packages
scripts/container.sh engines    # TensorRT engine for YOLOX, once (~8 min)
scripts/container.sh test       # unit tests
```
```powershell
# Windows PowerShell
scripts\start_carla.ps1
```
```bash
# WSL: one demo drive with video (~1 h on an RTX 3060 Laptop)
scripts/container.sh exec tools/demo.sh mydemo full
```

What to run next: **[docs/RUNNING.md](docs/RUNNING.md)**. How it works:
**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** and the illustrated
[pipeline page](docs/pipeline.html). When something breaks:
**[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)**.

## Folder map

| Path | What |
|---|---|
| `scripts/` | **Entry points** you run: `container.sh` (WSL), `start_carla.ps1`, `run_matrix.ps1` (Windows) |
| `tools/` | Run machinery used inside the container: `stack.sh`, `run_one.sh`, `run_scenario.py`, `demo.sh`, recorder, renderer, analysis |
| `tools/offline/` | One-time generators (sensor calibration, traffic lights, routes) and CARLA smoke/load tests |
| `ros2_ws/src/nusc_carla_bridge/` | The CARLA-Autoware bridge extension, sensor mappings, launch files |
| `ros2_ws/src/nuscenes_sensor_kit_*` | Autoware sensor kit: nuScenes extrinsics, URDF, sensing launch |
| `maps/Town01/` | Lanelet2 map with 36 added traffic lights; point cloud map (downloaded) |
| `scenarios/` | Routes A and B (~1 km each), test matrix, smoke matrix |
| `docker/` | Image (Autoware pinned by digest + CARLA client), compose file, DDS config |
| `tests/` | Unit tests for the coordinate conventions |
| `docs/` | Setup, running, architecture, troubleshooting, pipeline page |
| `PROGRESS.md` | Dated lab notebook: every measurement and decision |
| `data/`, `results/` | Models and run outputs (not in git) |

## Conventions

Numbers in docs and results are labelled **MEASURED** (this setup), **SOURCED** [ref] or
**ASSUMED**. References in IEEE style. No em dashes in thesis text.

Exception to the thesis-wide rules in `../CLAUDE.md`, agreed 2026-11-17 for this folder
only: running Autoware, running CARLA together with GPU jobs (Autoware perception), and
models with inputs larger than 256x256 are allowed here. All other rules hold.

## References
[1] Autoware Foundation, "autoware_carla_interface," Autoware Universe, v0.52.0, https://autowarefoundation.github.io/autoware_universe/main/simulator/autoware_carla_interface/
[2] CARLA Team, "autoware-contents: maps," https://bitbucket.org/carla-simulator/autoware-contents
[3] H. Caesar et al., "nuScenes: A multimodal dataset for autonomous driving," in Proc. CVPR, 2020.
[4] CARLA Team, "CARLA 0.9.16 Release," Sep. 2025, https://carla.org/2025/09/16/release-0.9.16
[5] CARLA Team, "CARLA Autonomous Driving Leaderboard," https://leaderboard.carla.org/
