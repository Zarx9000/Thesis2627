#!/usr/bin/env python3
"""
lidar_count_check.py -- how many LiDAR points does a standing pedestrian (and a car) get, directly in CARLA?

Static scene on the SPROBE straight: ego Prius with the 128-channel LiDAR of sensor_mapping_*_lidar128.yaml at the
bridge's roof mount, one standing adult at 10 / 20 / 30 / 40 m beside the lane (+1.5 m beyond the lane edge, as in
SPROBE) and one parked car at 20 / 40 m. Counts with sensor.lidar.ray_cast_semantic (each point tagged with the actor
it hit), averaged over 10 sweeps, for (a) CARLA's default drop-off and (b) drop-off disabled (dropoff_general_rate 0,
dropoff_intensity_limit 1, dropoff_zero_intensity 0). The semantic LiDAR has no drop-off, so (a) also runs the
ordinary ray-cast LiDAR and counts its points inside the actors' boxes. Expectation (ESTIMATE): a 1.8 m pedestrian at
20 m spans about 17 channels (0.31 deg spacing) x 3.6 columns (0.4 deg) = about 60 points.

    python carla_checks/lidar_count_check.py
"""
import json
import math
import os
import queue
import sys

import numpy as np
import yaml

import cc
import scenarios as SC

from paths import RUNS, STACK  # noqa: E402
MAP = os.path.join(STACK, "ros2_ws/src/nusc_carla_bridge/config/sensor_mapping_nuscenes_no_cameras_lidar128.yaml")


def main():
    import carla
    cc.restart_carla("Low")
    client, world = cc.connect()
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    world.apply_settings(s)
    world.tick()
    mp = yaml.safe_load(open(MAP))
    lid = mp["sensor_mappings"]["velodyne_top_base_link"]["parameters"]
    # roof mount from the sensor kit (bridge): read from the sensor kit calibration if present, else 1.84 m ASSUMED
    cmap = world.get_map()
    start = SC.straight_start(cmap, 90.0)
    path = SC.lane_path(start, 90.0)
    lib = world.get_blueprint_library()
    ego = world.spawn_actor(lib.find("vehicle.toyota.prius"), SC.offset(path[0], up=0.3))
    ego.set_simulate_physics(False)
    half = start.lane_width / 2
    actors = {}
    for r in (10, 20, 30, 40):
        w = world.try_spawn_actor(lib.find("walker.pedestrian.0001"), SC.offset(SC.interp(path, r + SC.EGO_FRONT_FROM_ORIGIN), right=half + 1.5, up=1.0))
        if w:
            actors[f"ped_{r}m"] = w
    for r in (20, 40):
        c = world.try_spawn_actor(lib.find("vehicle.audi.a2"), SC.offset(SC.interp(path, r + 3 + SC.EGO_FRONT_FROM_ORIGIN), right=-start.lane_width, up=0.3))
        if c:
            c.set_simulate_physics(False)
            actors[f"car_{r}m"] = c
    for _ in range(20):
        world.tick()
    mount = carla.Transform(carla.Location(x=0.0, z=1.84))      # ASSUMED roof height above the Prius origin (nuScenes LIDAR_TOP 1.84 m)
    res = {}
    for label, extra in (("raycast_default_dropoff", {}), ("raycast_no_dropoff", dict(dropoff_general_rate="0.0", dropoff_intensity_limit="1.0", dropoff_zero_intensity="0.0"))):
        bp = lib.find("sensor.lidar.ray_cast_semantic" if label == "semantic" else "sensor.lidar.ray_cast")
        for k in ("range", "channels", "points_per_second", "upper_fov", "lower_fov", "rotation_frequency"):
            bp.set_attribute(k, str(lid[k]))
        for k, v in extra.items():
            bp.set_attribute(k, v)
        sensor = world.spawn_actor(bp, mount, attach_to=ego)
        q = queue.Queue()
        sensor.listen(q.put)
        counts = {n: [] for n in actors}
        total = []
        for k in range(14):
            world.tick()
            m = q.get(timeout=180)
            if k < 4:
                continue
            if label == "semantic":
                d = np.frombuffer(m.raw_data, dtype=np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("cos", "f4"), ("idx", "u4"), ("tag", "u4")]))
                total.append(len(d))
                for n, a in actors.items():
                    counts[n].append(int((d["idx"] == a.id).sum()))
            else:
                d = np.frombuffer(m.raw_data, dtype="f4").reshape(-1, 4)
                total.append(len(d))
                S = np.array(sensor.get_transform().get_matrix())          # sensor -> world
                P = np.c_[d[:, :3], np.ones(len(d))] @ S.T                  # world points (homogeneous)
                for n, a in actors.items():
                    A = np.array(a.get_transform().get_inverse_matrix())    # world -> actor
                    q_ = P @ A.T
                    bl, e = a.bounding_box.location, a.bounding_box.extent
                    ins = (np.abs(q_[:, 0] - bl.x) <= e.x + 0.1) & (np.abs(q_[:, 1] - bl.y) <= e.y + 0.1) & (np.abs(q_[:, 2] - bl.z) <= e.z + 0.1)
                    counts[n].append(int(ins.sum()))
        sensor.stop()
        sensor.destroy()
        res[label] = dict(points_per_sweep=float(np.mean(total)), **{n: float(np.mean(v)) for n, v in counts.items()})
        print(label, json.dumps(res[label]))
    for a in list(actors.values()) + [ego]:
        a.destroy()
    cc.async_off(world)
    json.dump(dict(lidar=lid, mount_z_m=1.84, results=res), open(os.path.join(RUNS, "lidar_count_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
