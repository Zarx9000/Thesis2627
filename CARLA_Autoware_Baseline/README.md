# CARLA + Autoware baseline (nuScenes sensor suite)

Side project, separate from `many_nodes_study/`. Goal: an end-to-end baseline of how often
a conventional AD stack (Autoware 0.52) fails on fixed CARLA courses under varying traffic
when it sees the world through the **nuScenes sensor suite** (6 cameras, 1 LiDAR, 5 radars),
plus a **ground-truth perception** run as upper bound.

## Rule exception (agreed 2026-11-17)
For this folder only, three CLAUDE.md rules are lifted: running Autoware, running CARLA
together with GPU jobs (Autoware perception), and models larger than 256x256 input.
All other rules hold (number labels, IEEE refs, no em dashes, read-only outside this folder).

## Layout
| Path | What |
|---|---|
| `D:\Sim\CARLA_0.9.16\` | CARLA server, native Windows (outside git, 18.1 GB) |
| `docker/` | image `carla-autoware-baseline:jazzy-cuda` = Autoware jazzy-cuda + `carla==0.9.16` |
| `run.sh` | shell in the container (run from WSL) |
| `maps/Town01/` | y-inverted CARLA Lanelet2 map + point cloud map [2] (pcd gitignored) |
| `ros2_ws/src/nuscenes_sensor_kit_description/` | nuScenes extrinsics in ROS base_link |
| `tools/` | smoke tests, extrinsics generator, CARLA start script |
| `_upstream_ref/` | read-only copy of the installed upstream bridge, for reading (gitignored) |

## Quick start
```powershell
D:\Uni\Thesis\CARLA_Autoware_Baseline\tools\start_carla.ps1          # Windows
```
```bash
cd /mnt/d/Uni/Thesis/CARLA_Autoware_Baseline && ./run.sh           # WSL
python3 tools/carla_smoke.py Town01 200
```

## Running the baseline
```bash
# WSL, once: start the persistent container and build the workspace
cd /mnt/d/Uni/Thesis/CARLA_Autoware_Baseline
docker compose -f docker/compose.yaml run -d --name cab autoware sleep infinity
docker exec -u aw cab bash -lc "cd /home/aw/baseline/ros2_ws && source /opt/autoware/setup.bash && colcon build --symlink-install"
```
```powershell
# Windows: run the matrix (restarts CARLA before every run, resumable)
D:\Uni\Thesis\CARLA_Autoware_Baseline\tools\run_matrix.ps1 -Matrix scenarios/matrix.json
# then, in the container: python3 tools/analyse.py  -> results/summary.csv, results/results.md
```
One run = `tools/run_one.sh` (stack up, `tools/run_scenario.py` drives the AD API, stack down).
Modes: `gt` = ground-truth objects from CARLA (LiDAR still used for localisation and
obstacle segmentation); `full` = camera + LiDAR + radar fusion (CenterPoint, 6x YOLOX in
one container via `camera_detector.launch.py`, clustered radar objects).
Traffic lights are ground truth in both modes (no TL recognition models).

## Deviations from the real nuScenes suite
| Item | nuScenes | Here | Why |
|---|---|---|---|
| Ego vehicle | Renault Zoe | CARLA Toyota Prius | bridge actuation maps are calibrated for the Prius [1] |
| LiDAR yaw | -90 deg | 0 deg | relabels azimuth only for a 360 deg LiDAR |
| LiDAR returns | HDL-32E dual return | single return, 0.7 M pts/s | CARLA ray-cast LiDAR |
| Radar output | ARS408 clusters/objects | CARLA radar points, clustered by our bridge | CARLA has no object-level radar |
| Traffic lights | n/a | 36 lights added to the Town01 map from CARLA's light actors (the map had none [1]); states are CARLA ground truth, no camera recognition | GPU budget; recognition models not run |
| Ego speed | n/a | stock Autoware cap 4.17 m/s (15 km/h) | `max_vel` in autoware_launch common.param.yaml |

## References
[1] Autoware Foundation, "autoware_carla_interface," Autoware Universe docs, v0.52.0.
[2] CARLA Team, "autoware-contents: maps," Bitbucket, https://bitbucket.org/carla-simulator/autoware-contents
[3] H. Caesar et al., "nuScenes: A multimodal dataset for autonomous driving," in Proc. CVPR, 2020.
[4] CARLA Team, "CARLA 0.9.16 Release," Sep. 2025, https://carla.org/2025/09/16/release-0.9.16

## Demo video (not a baseline run)
```bash
# in the container, CARLA running:
bash tools/demo.sh demo1_full_A full nuscenes_800x450 0.40 20 10 0 A
```
```bash
# render (Windows venv or container), then shrink to H.264 with the container's ffmpeg:
.venv/Scripts/python tools/render_demo.py results/demo/demo1_full_A results/demo/demo1_full_A.mp4
ffmpeg -i in.mp4 -c:v libx264 -preset veryfast -crf 26 -pix_fmt yuv420p out.mp4
```
Pipeline explainer: `docs/pipeline.html`.
