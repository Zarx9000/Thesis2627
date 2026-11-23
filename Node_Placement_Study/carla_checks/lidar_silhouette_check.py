#!/usr/bin/env python3
"""
lidar_silhouette_check.py -- do CARLA's LiDAR returns on an actor stay inside the actor's rendered silhouette?
(A14, 2026-11-20)

roi_cluster_fusion only labels a cluster if ALL its points project inside the camera box (scaled by 1.1). On a real
vehicle camera and LiDAR see the same surface, so the points lie inside the silhouette. In CARLA the ray-cast LiDAR
may hit collision geometry that is larger than the rendered mesh. This script measures it directly: a semantic LiDAR
(object id per point, same settings as the 128-channel mapping) and an instance-segmentation camera at the CAM_FRONT
pose; for each test actor the bounding box of its projected LiDAR points is compared with the bounding box of its
pixels in the instance mask. Output per actor and range: points, mask box, LiDAR box, overflow on each side in
pixels and as a share of the mask box size, and whether the 1.1-scaled mask box contains all points. MEASURED.

    python carla_checks/lidar_silhouette_check.py
"""
import json
import math
import os
import queue
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS  # noqa: E402
import cc  # noqa: E402
import carla  # noqa: E402

W, H, FOV = 800, 450, 70.0               # CAM_FRONT of the 800x450 mapping (ASSUMED equal; checked below)
CAM = carla.Transform(carla.Location(x=1.5, z=1.55))
LID = carla.Transform(carla.Location(z=1.84))
ACTORS = [("walker.pedestrian.0001", 10), ("walker.pedestrian.0015", 20), ("walker.pedestrian.0005", 30),
          ("vehicle.gazelle.omafiets", 12), ("vehicle.bh.crossbike", 22), ("vehicle.yamaha.yzf", 15),
          ("vehicle.kawasaki.ninja", 25), ("vehicle.audi.a2", 35)]
SEM = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("cos", "<f4"), ("idx", "<u4"), ("tag", "<u4")])


def main():
    cc.restart_carla("Low")
    client, world = cc.connect()
    s = world.get_settings(); s.synchronous_mode, s.fixed_delta_seconds = True, 0.05; world.apply_settings(s)
    lib = world.get_blueprint_library()
    sp = world.get_map().get_spawn_points()[10]
    ego = world.spawn_actor(lib.find("vehicle.toyota.prius"), sp)
    f, r = sp.get_forward_vector(), sp.get_right_vector()
    acts = []
    for k, (bp, d) in enumerate(ACTORS):
        lat = (-2.5, 0.0, 2.5)[k % 3]
        loc = sp.location + f * d + r * lat + carla.Location(z=1.0 if bp.startswith("walker") else 0.3)
        a = world.try_spawn_actor(lib.find(bp), carla.Transform(loc, carla.Rotation(yaw=sp.rotation.yaw + 90 * (k % 2))))
        if a:
            acts.append((a, bp, d, lat))
    lb = lib.find("sensor.lidar.ray_cast_semantic")
    for k, v in dict(channels="128", points_per_second="4608000", rotation_frequency="20", range="200",
                     upper_fov="15", lower_fov="-25", sensor_tick="0.0").items():
        lb.set_attribute(k, v)
    cb = lib.find("sensor.camera.instance_segmentation")
    for k, v in dict(image_size_x=str(W), image_size_y=str(H), fov=str(FOV)).items():
        cb.set_attribute(k, v)
    lid = world.spawn_actor(lb, LID, attach_to=ego)
    cam = world.spawn_actor(cb, CAM, attach_to=ego)
    ql, qc = queue.Queue(), queue.Queue()
    lid.listen(ql.put); cam.listen(qc.put)
    for _ in range(30):                                            # let walkers and vehicles settle
        world.tick()
    while not ql.empty(): ql.get()
    while not qc.empty(): qc.get()
    world.tick()
    lm, im = ql.get(timeout=10), qc.get(timeout=10)
    d = np.frombuffer(lm.raw_data, dtype=SEM)
    img = np.frombuffer(im.raw_data, dtype=np.uint8).reshape(H, W, 4)        # BGRA: R = tag, G + B * 256 = actor id
    inst = img[:, :, 1].astype(np.int64) + img[:, :, 0].astype(np.int64) * 256
    # LiDAR points (sensor frame, UE: x fwd, y right, z up) -> world -> camera (x fwd, y right, z up) -> pixels
    Lw = np.array(lid.get_transform().get_matrix())
    Cinv = np.array(cam.get_transform().get_inverse_matrix())
    fpx = W / (2 * math.tan(math.radians(FOV) / 2))
    out = []
    for a, bp, dist, lat in acts:
        sel = d["idx"] == a.id
        pts = np.stack([d["x"][sel], d["y"][sel], d["z"][sel], np.ones(sel.sum())], 1)
        c = (Cinv @ Lw @ pts.T).T
        c = c[c[:, 0] > 0.3]
        u = W / 2 + fpx * c[:, 1] / c[:, 0]
        v = H / 2 - fpx * c[:, 2] / c[:, 0]
        mask = inst == (a.id & 0xFFFF)
        row = dict(actor=bp, range_m=dist, lateral_m=lat, lidar_points=int(sel.sum()), mask_pixels=int(mask.sum()))
        if mask.sum() and len(u):
            ys, xs = np.nonzero(mask)
            mb = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            lb_ = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
            mw, mh = mb[2] - mb[0], mb[3] - mb[1]
            ov = dict(left=mb[0] - lb_[0], top=mb[1] - lb_[1], right=lb_[2] - mb[2], bottom=lb_[3] - mb[3])
            ox, oy = 0.05 * mw, 0.05 * mh
            row.update(mask_box=mb, lidar_box=[round(x, 1) for x in lb_],
                       overflow_px={k: round(x, 1) for k, x in ov.items()},
                       overflow_share={k: round(x / (mw if k in ("left", "right") else mh), 2) for k, x in ov.items()},
                       inside_1p1=bool(ov["left"] <= ox and ov["right"] <= ox and ov["top"] <= oy and ov["bottom"] <= oy),
                       points_outside_mask_pixels=int(sum(1 for uu, vv in zip(u.astype(int), v.astype(int))
                                                          if not (0 <= uu < W and 0 <= vv < H and mask[vv, uu]))))
        out.append(row)
        print(json.dumps(row))
    json.dump(out, open(os.path.join(RUNS, "fusion_fix", "lidar_silhouette_check.json"), "w"), indent=1)
    lid.stop(); cam.stop(); lid.destroy(); cam.destroy()
    for a, *_ in acts:
        a.destroy()
    ego.destroy()
    cc.async_off(world)


if __name__ == "__main__":
    main()
