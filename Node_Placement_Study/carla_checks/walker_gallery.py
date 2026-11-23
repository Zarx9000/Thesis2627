#!/usr/bin/env python3
"""
walker_gallery.py -- one picture of every CARLA walker model (A14, 2026-11-20), to see what sets walker 0005 apart
(CenterPoint never detected it, MEASURED in the SPROBE runs).

Per model, one panel: (left) RGB camera at 1.5 m height, 6 m in front of the walker; (right) the returns of the
128-channel LiDAR of our mappings (1.84 m roof height, 0.2 deg horizontal, same FOV) on that walker from 15 m, drawn
in front view (lateral x height, 1 px = 1 cm), with the point count, the CARLA bounding-box size (w x d x h, m) and the
blueprint attributes (age, gender, generation). The four models used in the scenarios until now are marked.
Output: carla_checks/runs/walker_gallery.png (+ walker_gallery.json with the numbers). One CARLA session, no Autoware.

    python carla_checks/walker_gallery.py
"""
import json
import math
import os
import queue
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS  # noqa: E402
import cc  # noqa: E402
import carla  # noqa: E402

OUT = os.path.join(RUNS, "walker_gallery")
USED = {"walker.pedestrian.0001", "walker.pedestrian.0002", "walker.pedestrian.0005", "walker.pedestrian.0015"}
SEM = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("cos", "<f4"), ("idx", "<u4"), ("tag", "<u4")])
CW, CH = 240, 360          # camera panel
LW = 200                   # lidar panel width (2 m), height = CH (3.6 m)


def main():
    cc.restart_carla("Epic")
    client, world = cc.connect()
    s = world.get_settings(); s.synchronous_mode, s.fixed_delta_seconds = True, 0.05; world.apply_settings(s)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    lib = world.get_blueprint_library()
    sp = world.get_map().get_spawn_points()[10]
    f, r = sp.get_forward_vector(), sp.get_right_vector()
    spot = sp.location + f * 20.0
    # camera 6 m in front of the walker, looking back at it; LiDAR 15 m in front at roof height
    cam_loc = spot + f * 6.0 + carla.Location(z=1.5)
    cam_tf = carla.Transform(cam_loc, carla.Rotation(yaw=sp.rotation.yaw + 180, pitch=-2))
    cb = lib.find("sensor.camera.rgb")
    for k, v in dict(image_size_x=str(CW), image_size_y=str(CH), fov="24").items():
        cb.set_attribute(k, v)
    cam = world.spawn_actor(cb, cam_tf)
    lb = lib.find("sensor.lidar.ray_cast_semantic")
    for k, v in dict(channels="128", points_per_second="4608000", rotation_frequency="20", range="200",
                     upper_fov="15", lower_fov="-25", sensor_tick="0.0").items():
        lb.set_attribute(k, v)
    lid_tf = carla.Transform(spot + f * 15.0 + carla.Location(z=1.84 - 0.0), carla.Rotation(yaw=sp.rotation.yaw + 180))
    lid = world.spawn_actor(lb, lid_tf)
    qc, ql = queue.Queue(), queue.Queue()
    cam.listen(qc.put); lid.listen(ql.put)
    panels, rows = [], []
    bps = sorted(lib.filter("walker.pedestrian.*"), key=lambda b: b.id)
    for bp in bps:
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        w = world.try_spawn_actor(bp, carla.Transform(spot + carla.Location(z=1.0), carla.Rotation(yaw=sp.rotation.yaw)))
        if w is None:
            continue
        for _ in range(12):                                      # settle on the ground, idle pose
            world.tick()
        while not qc.empty(): qc.get()
        while not ql.empty(): ql.get()
        world.tick()
        img, lm = qc.get(timeout=10), ql.get(timeout=10)
        rgb = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(CH, CW, 4)[:, :, :3].copy()
        d = np.frombuffer(lm.raw_data, dtype=SEM)
        d = d[d["idx"] == w.id]
        # LiDAR sensor frame: x forward (towards the walker), y right, z up -> front view (y lateral, z height)
        pan = np.full((CH, LW, 3), 30, np.uint8)
        ground_z = -1.84 - (w.get_transform().location.z - w.bounding_box.extent.z - lid_tf.location.z + 1.84) * 0
        for p in d:
            u = int(LW / 2 + p["y"] * 100)
            v = int(CH - (p["z"] + 1.84 + (lid_tf.location.z - 1.84 - spot.z)) * 100)
            if 0 <= u < LW and 0 <= v < CH:
                cv2.circle(pan, (u, v), 2, (80, 220, 255), -1)
        ext = w.bounding_box.extent
        attrs = {k: (str(bp.get_attribute(k).as_int()) if k == "generation" else bp.get_attribute(k).as_str()) for k in ("age", "gender", "generation") if bp.has_attribute(k)}
        row = dict(blueprint=bp.id, lidar_points_15m=int(len(d)), bbox_w_d_h_m=[round(2 * ext.y, 2), round(2 * ext.x, 2), round(2 * ext.z, 2)],
                   lidar_extent_lat_m=round(float(d["y"].max() - d["y"].min()), 2) if len(d) else None,
                   lidar_extent_h_m=round(float(d["z"].max() - d["z"].min()), 2) if len(d) else None, **attrs)
        rows.append(row)
        panel = np.concatenate([rgb, pan], axis=1)
        panel = np.concatenate([np.full((52, CW + LW, 3), 255, np.uint8), panel], axis=0)
        name = bp.id.replace("walker.pedestrian.", "")
        col = (0, 0, 200) if bp.id == "walker.pedestrian.0005" else ((0, 120, 0) if bp.id in USED else (0, 0, 0))
        cv2.putText(panel, f"{name}  {attrs.get('age', '')} {attrs.get('gender', '')} gen{attrs.get('generation', '')}" + ("  [used]" if bp.id in USED else ""),
                    (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        cv2.putText(panel, f"LiDAR@15m {len(d)} pts  box {row['bbox_w_d_h_m'][0]}x{row['bbox_w_d_h_m'][1]}x{row['bbox_w_d_h_m'][2]} m",
                    (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
        if bp.id == "walker.pedestrian.0005":
            cv2.rectangle(panel, (0, 0), (panel.shape[1] - 1, panel.shape[0] - 1), (0, 0, 255), 4)
        panels.append(panel)
        print(json.dumps(row))
        w.destroy()
        world.tick()
    cam.stop(); lid.stop(); cam.destroy(); lid.destroy()
    cc.async_off(world)
    ncol = 6
    blank = np.full_like(panels[0], 255)
    while len(panels) % ncol:
        panels.append(blank)
    grid = np.concatenate([np.concatenate(panels[i:i + ncol], axis=1) for i in range(0, len(panels), ncol)], axis=0)
    cv2.imwrite(OUT + ".png", grid)
    json.dump(rows, open(OUT + ".json", "w"), indent=1)
    print("written", OUT + ".png", grid.shape)


if __name__ == "__main__":
    main()
