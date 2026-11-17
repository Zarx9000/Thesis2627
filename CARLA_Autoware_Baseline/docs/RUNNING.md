# Running drives and experiments

All commands assume the container is up (`scripts/container.sh up`) and, unless stated
otherwise, CARLA is running (`scripts\start_carla.ps1`). `scripts/container.sh exec ...`
runs a command inside the container from the project root.

## Three ways to drive

| What | Command | Output | Use for |
|---|---|---|---|
| Demo with video | `scripts/container.sh exec tools/demo.sh <name> <gt\|full> [mapping] [pacing] [vehicles] [walkers] [seed] [route]` | `results/demo/<name>/` incl. `<name>.mp4` | seeing what happens |
| One measured run | `scripts/container.sh exec tools/run_one.sh <id> <A\|B> <gt\|full> <mapping> <pacing> <vehicles> <walkers> <seed> <weather>` | `results/raw/<id>/` | debugging one condition |
| A whole matrix | `scripts\run_matrix.ps1 -Matrix scenarios/matrix.json` (PowerShell) | one `results/raw/<id>/` per run | the baseline |

`run_matrix.ps1` restarts CARLA before every run and is resumable: stop it any time with
Ctrl+C, start it again and it skips runs that have a `summary.json`. Use
`-Matrix scenarios/smoke.json` (one ground-truth run of route A without traffic, roughly
15 to 20 min) to test the chain first.

> The baseline matrix itself is not run yet. Agree on the open decisions in
> [PROGRESS.md](../PROGRESS.md) first, and run it only on purpose: the 60 runs take about
> 37 h on the development laptop (ASSUMED from one demo run).

## Parameters

| Parameter | Values | Meaning |
|---|---|---|
| mode | `full`, `gt` | `full`: Autoware camera + LiDAR + radar perception. `gt`: CARLA ground-truth objects (LiDAR still used for localisation and obstacle points) |
| mapping | `nuscenes_800x450`, `nuscenes_1600x900`, `nuscenes_no_cameras` | sensor set in CARLA (`ros2_ws/src/nusc_carla_bridge/config/`) |
| pacing | seconds of wall time per 0.05 s tick | 0.10 = 0.5x real time (enough for `gt`), 0.40 = 0.125x (used for `full`) |
| vehicles, walkers | integers | background traffic (CARLA Traffic Manager, seeded) |
| seed | integer | traffic spawn and behaviour seed |
| route | `A`, `B` | `scenarios/routes.json`, ~1 km and 6 junction turns each |
| weather | CARLA preset name | e.g. `ClearNoon`, `WetCloudySunset` |

Pacing only sets a minimum: if CARLA plus Autoware need longer per tick, the run is slower.
Cost of the sensor set alone (CARLA, no Autoware, MEASURED): 6 cameras at 800x450 = 151 ms
per tick, at 1600x900 = 530 ms per tick.

## What a run produces

`results/raw/<id>/`:

| File | Content |
|---|---|
| `summary.json` | outcome, route completion, infractions, driving score, km, sim and wall time, real-time factor, VRAM |
| `events.jsonl` | every collision, lane invasion, red-light crossing and emergency stop (MRM), with sim time and position |
| `track.csv` | ego position and speed at 1 Hz sim time |
| `gpu.csv` | `nvidia-smi` samples every 2 s |
| `config.json`, `scenario.json` | exactly what was run |
| `bridge.log`, `autoware.log`, `runner.log`, `stack.log` | logs |

Outcomes: `arrived`, `stuck` (below 0.1 m/s for 120 s sim), `timeout` (route length / 2 m/s
+ 60 s), `left_autonomous`, `wall_timeout`, or a setup failure (`localization_failed`,
`route_failed`, `autonomous_unavailable`, `engage_not_confirmed`).

Metrics follow the CARLA Leaderboard [1]: driving score = route completion x infraction
penalty, with penalties 0.50 per pedestrian collision, 0.60 per vehicle collision, 0.65 per
static collision, 0.70 per red-light crossing (SOURCED [1]). Lane invasions and MRM events are
counted but not penalised.

## Analysis

```bash
scripts/container.sh exec python3 tools/analyse.py
```
writes `results/summary.csv` (one row per run) and `results/results.md` (per mode and traffic
level: arrivals, mean route completion, mean driving score with 95% CI, collisions and red
lights per km, MRM count, real-time factor, VRAM peak).

## Watching live

`scripts\start_carla.ps1 -Restart -Windowed` opens CARLA in a 1280x720 window; the bridge
moves CARLA's camera behind the ego during demos (`spectator:=chase`). RViz:
add `true` as the 9th argument of `demo.sh` (rviz). Both cost GPU and CPU; do not use them
for measured runs.

## Changing things

| To change | Edit |
|---|---|
| Routes | `tools/offline/make_routes.py` (spawn point pairs), re-run it to regenerate `scenarios/routes.json` |
| Traffic levels, seeds, modes | `scenarios/matrix.json` |
| Sensor resolution, rates, radar/LiDAR settings | `ros2_ws/src/nusc_carla_bridge/config/sensor_mapping_*.yaml`, then `scripts/container.sh ws` |
| Sensor positions | regenerate `sensor_kit_calibration.yaml` with `tools/offline/nuscenes_extrinsics.py` |
| Another town | download its y-inverted Lanelet2 map and point cloud [2], run `tools/offline/add_traffic_lights.py`, make routes |

[1] CARLA Team, "CARLA Autonomous Driving Leaderboard," https://leaderboard.carla.org/
[2] CARLA Team, "autoware-contents: maps," https://bitbucket.org/carla-simulator/autoware-contents
