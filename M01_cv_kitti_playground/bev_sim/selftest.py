#!/usr/bin/env python3
"""
selftest.py -- Checks the BEV geometry on a synthetic scene. Needs no KITTI data and no models.

Scene: flat road (sidewalk for x > 4 m), sky above the horizon, and a 2 m wide,
1.5 m high "car" face at z = 15 m straight ahead.

HOW TO RUN:
    python bev_sim/selftest.py
"""

import os
import tempfile

import numpy as np

import bev
from bev import CAM_HEIGHT, CELL_X, CELL_Z, Fov, GROUND, ROAD, SKY, UNKNOWN, VEHICLE
from kitti_raw import load_calib
from node import MODES, N_SECTORS, central_bev, node_encode

# KITTI 2011_09_26 camera 2 intrinsics and image size
K = np.array([[721.5377, 0.0, 609.5593],
              [0.0, 721.5377, 172.854],
              [0.0, 0.0, 1.0]])
H, W = 375, 1242
CAR_Z, CAR_HALF_W, CAR_H = 15.0, 1.0, 1.5


def synthetic_scene(car=True):
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    depth = np.full((H, W), 80.0)                  # the depth model gives sky a large depth
    groups = np.full((H, W), SKY, np.uint8)

    below = v > K[1, 2] + 0.5
    z = np.where(below, CAM_HEIGHT * K[1, 1] / np.maximum(v - K[1, 2], 1e-6), 0)
    x = (u - K[0, 2]) * z / K[0, 0]
    depth[below] = z[below]
    groups[below] = ROAD
    groups[below & (x > 4.0)] = GROUND

    if car:
        xs = (u - K[0, 2]) * CAR_Z / K[0, 0]
        hs = CAM_HEIGHT - (v - K[1, 2]) * CAR_Z / K[1, 1]
        hit = (np.abs(xs) < CAR_HALF_W) & (hs > 0) & (hs < CAR_H)
        depth[hit] = CAR_Z
        groups[hit] = VEHICLE
    return depth.astype(np.float32), groups


def lidar_from(depth, groups, step=3):
    """Pretend LiDAR: back-project every step-th pixel that is not sky."""
    x, y, z = bev.unproject(depth, K)
    keep = (groups.ravel() != SKY)
    keep &= (np.arange(keep.size) % step) == 0
    return np.stack([x[keep], y[keep], z[keep]], 1)


def cell(bev_map, x, z):
    idx, _ = bev.cell_index(np.array([x]), np.array([z]))
    return bev_map.ravel()[idx[0]]


def check(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    return bool(cond)


def main():
    fov = Fov(K, (H, W))
    ok = True
    print(f"FoV {np.degrees(fov.a_max - fov.a_min):.1f} deg, road visible from z = {fov.z_near:.2f} m\n")

    print("1. Empty road")
    d, g = synthetic_scene(car=False)
    b = bev.lift(d, g, K, fov)
    ok &= check("no obstacle cells", not np.isin(b, bev.OCCUPIED).any())
    seen = fov.seen & (bev.CELL_R < 38)
    ok &= check(f"visible road is free ({np.isin(b[seen], bev.FREE_STATES).mean():.1%})",
                np.isin(b[seen], bev.FREE_STATES).mean() > 0.95)
    ok &= check("road at (0, 20) labelled road", cell(b, 0, 20) == ROAD)
    ok &= check("sidewalk at (8, 20) labelled sidewalk", cell(b, 8, 20) == GROUND)
    ok &= check("blind zone (0, 2) unknown", cell(b, 0, 2) == UNKNOWN)

    print("\n2. Car at 15 m")
    d, g = synthetic_scene(car=True)
    b = bev.lift(d, g, K, fov)
    occ = np.isin(b, bev.OCCUPIED)
    ok &= check("obstacle cells exist", occ.any())
    ok &= check(f"obstacles at z = {CELL_Z[occ].min():.1f}..{CELL_Z[occ].max():.1f} m",
                occ.any() and CELL_Z[occ].min() > CAR_Z - 0.5 and CELL_Z[occ].max() < CAR_Z + 0.5)
    ok &= check("obstacles within the car width",
                occ.any() and np.abs(CELL_X[occ]).max() <= CAR_HALF_W + 0.3)
    ok &= check("obstacle labelled vehicle", occ.any() and (b[occ] == VEHICLE).all())
    ok &= check("in front of the car (0, 10) is road", cell(b, 0, 10) == ROAD)
    ok &= check("behind the car (0, 25) is occluded", cell(b, 0, 25) == UNKNOWN)

    print("\n3. Node modes")
    rgb = np.zeros((H, W, 3), np.uint8)
    centre = fov.bins(np.array(0.0), N_SECTORS)
    gt = bev.gt_bev(lidar_from(d, g), K, (H, W), fov)
    for mode in MODES:
        p = node_encode(mode, rgb, d, g, K, fov)
        b = central_bev(p, K, fov)
        near = bev.nearest_per_sector(b, fov, N_SECTORS)[centre]
        m = bev.compare(b, gt, fov)
        ok &= check(f"{mode:<7} {p.n_bytes:>9,} B   nearest ahead {near:5.2f} m   "
                    f"occF1 {m['occ_f1']:.2f}  freeIoU {m['free_iou']:.2f}",
                    abs(near - CAR_Z) < 0.7 and cell(b, 0, 25) == UNKNOWN)

    print("\n4. LiDAR ground truth vs full-res lift")
    m = bev.compare(bev.lift(d, g, K, fov), gt, fov)
    ok &= check(f"occF1 {m['occ_f1']:.2f}, freeIoU {m['free_iou']:.2f}, nearRecall {m['near_recall']:.2f}",
                m["occ_f1"] > 0.9 and m["free_iou"] > 0.8 and m["near_recall"] > 0.9)

    print("\n5. Calibration parsing")
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "calib_cam_to_cam.txt"), "w") as f:
            f.write("calib_time: 09-Jan-2012 13:57:47\n"
                    "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
                    "P_rect_02: 721.5377 0 609.5593 44.85728 0 721.5377 172.854 0.2163791 0 0 1 0.002745884\n")
        with open(os.path.join(tmp, "calib_velo_to_cam.txt"), "w") as f:
            f.write("calib_time: 15-Mar-2012 11:37:16\n"
                    "R: 7.533745e-03 -9.999714e-01 -6.166020e-04 1.480249e-02 7.280733e-04 "
                    "-9.998902e-01 9.998621e-01 7.523790e-03 1.480755e-02\n"
                    "T: -4.069766e-03 -7.631618e-02 -2.717806e-01\n")
        Kc, T = load_calib(tmp)
    ahead = T @ np.array([10.0, 0, 0, 1])          # 10 m in front of the Velodyne
    ok &= check("K from P_rect_02", np.allclose(Kc, K))
    ok &= check(f"Velodyne (10,0,0) -> camera ({ahead[0]:.2f}, {ahead[1]:.2f}, {ahead[2]:.2f})",
                abs(ahead[0]) < 0.3 and abs(ahead[1]) < 0.3 and 9.5 < ahead[2] < 10.0)

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
