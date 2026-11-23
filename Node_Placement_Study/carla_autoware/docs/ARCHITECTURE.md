# Architecture

A picture-first walk through one control cycle is in [pipeline.html](pipeline.html). This page
is the technical reference: processes, data flow, the bridge patches, and why things are
built the way they are.

## Processes

```mermaid
flowchart LR
  subgraph WIN["Windows"]
    CARLA["CARLA 0.9.16 server<br/>(UE4, GPU)"]
    PS["scripts/run_matrix.ps1<br/>restarts CARLA per run"]
  end
  subgraph CT["Docker container (WSL2), ROS 2 Jazzy, sim time"]
    BR["nusc_carla_bridge<br/>(the only CARLA client)"]
    AW["Autoware 0.52<br/>e2e_simulator.launch.xml"]
    YX["camera_detector.launch.py<br/>6x YOLOX, one process"]
    RUN["tools/run_scenario.py<br/>AD API driver + metrics"]
    REC["tools/demo_recorder.py<br/>(demos only)"]
  end
  CARLA <-- "TCP 2000-2001<br/>sensor data / control" --> BR
  BR -- "/clock, sensors, vehicle status,<br/>GT lights, events" --> AW
  YX -- "rois0..5" --> AW
  AW -- "actuation_cmd" --> BR
  RUN -- "AD API: localize, route, engage" --> AW
  BR -- "/baseline/events, tick_stats" --> RUN
  PS -. "docker exec" .-> RUN
```

`tools/stack.sh` starts the bridge first (it loads the world and starts `/clock`), then
Autoware and, in full mode, the camera detector. `tools/run_one.sh` wraps stack + runner +
clean stop for one run; `tools/demo.sh` adds recording and the video.

## Simulation time

CARLA runs in synchronous mode with `fixed_delta_seconds = 0.05`. The bridge ticks the world,
publishes `/clock` and sleeps until at least `max_real_delta_seconds` of wall time have passed
per tick (the pacing). All Autoware nodes run with `use_sim_time`, so their timers, timeouts
and latencies are in simulated time: a slow PC slows everything equally.

Limitation: pacing gives Autoware extra wall time but does not wait for it. The bridge has a
**lockstep** option (`lockstep:=true`) that holds each tick until Autoware's objects,
trajectory and control command are no older than a set lag in sim time. It is implemented but
not yet used in any run.

## The bridge (`ros2_ws/src/nusc_carla_bridge/nusc_carla_bridge/bridge.py`)

It imports Autoware's `autoware_carla_interface` (v0.52, installed in the image) and patches it
at import time; no upstream file is edited. Patches:

| # | Patch | Why |
|---|---|---|
| 1 | Sensor poses read in ROS `base_link` convention (y left) and converted to CARLA (y right, clockwise yaw) | upstream stores CARLA coordinates in the same file that feeds the URDF, which mirrors left and right in TF |
| 2 | Every key in a sensor's `parameters` that the blueprint knows is applied (`sensor_tick`, radar FOV, ...) | upstream sets only a fixed subset; rates are now set in CARLA so it renders only frames that are used |
| 3 | Radar: CARLA returns are ego-motion compensated (`compensated_radial_speed`), clustered (2.5 m) and published as `DetectedObjects` on `/sensing/radar/detected_objects` | upstream 0.52 has no radar; the nuScenes ARS408 radars also output objects |
| 4 | Ground truth: `PredictedObjects` of all vehicles/walkers within 120 m with constant-velocity paths (gt mode); traffic-light states as `TrafficLightGroupArray` (both modes) | gt mode and red-light handling |
| 5 | Scenario world: weather, seeded Traffic Manager vehicles and walkers, ego spawn, from `scenario.json` | keeps a single CARLA client (see decisions) |
| 6 | Event sensors: collisions, lane invasions, red-light crossings on `/baseline/events`; timing on `/baseline/tick_stats` | metrics |
| 7 | Optional lockstep, demo cameras, spectator following the ego | see above |

Its launch file replaces upstream's: same node parameters plus ours, without upstream's 7
image-compression nodes and camera combiner (RViz only, CPU heavy).

## Sensor suite

`ros2_ws/src/nuscenes_sensor_kit_description/config/sensor_kit_calibration.yaml` is generated
from the nuScenes v1.0-mini calibration of scene-0061 (`tools/offline/nuscenes_extrinsics.py`).
The nuScenes ego frame (rear axle centre on the ground) equals Autoware's `base_link`.

| Sensor | nuScenes [1] | Here | Label |
|---|---|---|---|
| 6 cameras | 1600x900, 12 Hz, hFOV 64 to 65 deg (back 89 deg) | same poses and FOV, 12 Hz; 800x450 by default (1600x900 available) | SOURCED / deviation |
| LIDAR_TOP | HDL-32E, 20 Hz, 32 beams, +10.67/-30.67 deg | CARLA ray cast, same, 70 m, single return 0.7 M pts/s | SOURCED / ASSUMED range |
| 5 radars | ARS408-21, 13 Hz, objects | CARLA radar points, ±45 deg, 100 m, clustered by the bridge | ASSUMED cone |
| IMU, GNSS | not part of the perception suite | at base_link, noise-free | ASSUMED |

Camera topics are `/sensing/camera/camera0..5` = FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT,
BACK_RIGHT (Autoware's perception input names).

## Deviations from a real nuScenes car

| Item | Real | Here | Why |
|---|---|---|---|
| Ego vehicle | Renault Zoe | CARLA Toyota Prius | the bridge's actuation maps are calibrated for the Prius |
| Camera resolution | 1600x900 | 800x450 (default) | 3.5x faster CARLA rendering (151 vs 530 ms/tick, MEASURED) |
| LiDAR yaw | -90 deg | 0 deg | only relabels azimuth for a 360 deg LiDAR |
| Radar | object output, near+far beams | clustered points, one ±45 deg cone | CARLA has no object radar |
| Traffic lights | perceived | CARLA ground truth | GPU budget; no recognition models |
| Speed cap | n/a | Autoware stock 4.17 m/s | `max_vel`, autoware_launch `common.param.yaml` |

## Map and routes

The y-inverted CARLA Town01 Lanelet2 map [2] had no traffic lights. 
`tools/offline/add_traffic_lights.py` added one regulatory element with stop line per CARLA
light (36) from CARLA's own stop waypoints; `maps/Town01/traffic_light_id_map.json` maps CARLA
OpenDRIVE light ids to them. Routes A and B (`scenarios/routes.json`) are CARLA route-planner
polylines; the runner sends them to Autoware as waypoints every 40 m so both use the same path.

## Design decisions and why

| Decision | Reason |
|---|---|
| CARLA on Windows, Autoware in Docker | CARLA's Windows package runs natively on the GPU (running Unreal inside WSL/Docker was not tried); Autoware ships as a CUDA image |
| CARLA 0.9.16, not 0.9.15 | the Jazzy image uses Python 3.12; 0.9.16 is the first CARLA with a cp312 client wheel |
| One CARLA client (the bridge) | CARLA's streaming layer crashed once on a client disconnect (`MultiStreamState.h` assertion); with traffic, events and GT inside the bridge there are no other clients to connect or disconnect |
| Restart CARLA before every run | reloading a world in a running server crashed it (access violation) |
| Clean the container before every run | an orphaned node with the same name blocks Autoware's autonomous mode |
| 6 YOLOX in one container process | 6 processes needed ~1.8 GB RAM each and swapped the 12 GB WSL VM |
| Pinned Autoware image digest | the bridge patches internals of exactly v0.52 |

[1] H. Caesar et al., "nuScenes: A multimodal dataset for autonomous driving," in Proc. CVPR, 2020.
[2] CARLA Team, "autoware-contents: maps," https://bitbucket.org/carla-simulator/autoware-contents
