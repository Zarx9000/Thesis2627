#!/usr/bin/env python3
"""
selftest.py -- Checks that need no dataset and no network:

  1. every wire message decodes back to what was encoded (within its quantisation)
  2. occupancy geometry: a flat road with a wall at a known distance lands in the right cells
  3. LiDAR ground truth of the same scene agrees with the camera grid
  4. the event emulator fires the right polarity where the image got brighter / darker
  5. AP of a perfect detector is 1, of a detector with only false positives is 0
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from metrics.accuracy import average_precision, match, occupancy_miou   # noqa: E402
from representations import wire                                         # noqa: E402
from representations.events import EventEmulator                         # noqa: E402
from representations.occupancy import GridSpec, grid_from_lidar, grid_from_mask, occupancy_rep  # noqa: E402
from sensors.base import Camera                                          # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def test_wire():
    print("wire format")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (40, 60, 3), np.uint8)
    for codec in ("raw", "png"):
        r = wire.decode(wire.encode({"type": "rgb", "image": img}, 7, 1.5, rgb_codec=codec))
        check(f"rgb {codec}", np.array_equal(r["image"], img) and r["frame_id"] == 7 and r["t"] == 1.5)

    ev = np.zeros(5, dtype=[("x", "<u2"), ("y", "<u2"), ("t", "<i8"), ("p", "i1")])
    ev["x"], ev["y"], ev["t"], ev["p"] = [1, 2, 3, 4, 5], [9, 8, 7, 6, 5], [100, 150, 200, 250, 300], [1, -1, 1, -1, 1]
    r = wire.decode(wire.encode({"type": "events", "events": ev, "shape": (10, 10), "t0_us": 100}, 0, 0))
    check("events", all(np.array_equal(r["events"][k], ev[k]) for k in ("x", "y", "t", "p")),
          f"({len(wire.encode({'type': 'events', 'events': ev, 'shape': (10, 10), 't0_us': 100}, 0, 0))} B for 5 events)")

    objs = [{"class": "car", "bbox": [10.2, 20.7, 30.0, 15.4], "confidence": 0.91}]
    r = wire.decode(wire.encode({"type": "objects", "objects": objs}, 0, 0))
    o = r["objects"][0]
    check("objects", o["class"] == "car" and o["bbox"] == [10, 21, 30, 15] and abs(o["confidence"] - 0.91) < 0.005)

    spec = GridSpec()
    g = rng.integers(-1, 2, (spec.nz, spec.nx)).astype(np.int8)
    for codec in ("int8", "2bit", "2bit_zlib"):
        buf = wire.encode(occupancy_rep(g, spec), 0, 0, occ_codec=codec)
        check(f"occupancy {codec}", np.array_equal(wire.decode(buf)["grid"], g), f"({len(buf)} B)")

    m = rng.integers(0, 19, (30, 50)).astype(np.uint8)
    r = wire.decode(wire.encode({"type": "mask", "mask": m, "src_shape": (120, 200)}, 0, 0, mask_codec="zlib"))
    check("mask", np.array_equal(r["mask"], m) and r["src_shape"] == (120, 200))

    f = [rng.normal(size=(4, 6, 8)).astype(np.float32), rng.normal(size=(2, 3, 4)).astype(np.float32)]
    r = wire.decode(wire.encode({"type": "features", "tensors": f, "src_shape": (24, 32)}, 0, 0))
    err = max(np.abs(a - b).max() / np.abs(a).max() for a, b in zip(f, r["tensors"]))
    check("features int8", err < 1 / 127 + 1e-6, f"(max rel. error {err:.4f})")


def synthetic_scene(wall_z=15.0):
    """KITTI-like camera, flat road, a wall across the road at wall_z metres."""
    K = np.array([[720.0, 0, 620], [0, 720.0, 180], [0, 0, 1]])
    cam = Camera(K, (375, 1240), 1.65)
    mask = np.full(cam.shape, 10, np.uint8)                       # sky
    v_road = int(np.ceil(cam.horizon_v)) + 1
    mask[v_road:] = 0                                             # road below the horizon
    v_wall_bottom = cam.cy + cam.fy * cam.height / wall_z         # where the wall meets the road
    v_wall_top = cam.cy - cam.fy * (2.0 - cam.height) / wall_z    # wall 2 m tall
    mask[int(v_wall_top):int(v_wall_bottom)] = 2                  # building
    # LiDAR: road points and wall points
    xs = np.linspace(-15, 15, 300)
    road = np.stack(np.meshgrid(xs, np.linspace(5, wall_z - 0.1, 60)), -1).reshape(-1, 2)
    road_pts = np.column_stack([road[:, 0], np.full(len(road), cam.height), road[:, 1]])
    wall_pts = np.column_stack([np.repeat(xs, 10), np.tile(np.linspace(cam.height - 0.5, cam.height - 2.0, 10), 300),
                                np.full(3000, wall_z)])
    return cam, mask, np.vstack([road_pts, wall_pts]).astype(np.float32)


def test_occupancy():
    print("occupancy geometry")
    spec = GridSpec()
    wall_z = 15.0
    cam, mask, lidar = synthetic_scene(wall_z)
    g = grid_from_mask(mask, cam, spec)
    xs, zs = spec.centres()
    centre = np.abs(xs) < 1.0
    occ_z = zs[centre & (g == 1)]
    # tolerance: one grid cell plus two image rows (one row covers z^2 / (h * fy) metres of road)
    tol = spec.res + 2 * wall_z ** 2 / (cam.height * cam.fy)
    check("wall becomes occupied at its distance", occ_z.size > 0 and abs(occ_z.min() - wall_z) < tol,
          f"(nearest occupied cell {occ_z.min():.2f} m, wall at {wall_z} m, tolerance {tol:.2f} m)")
    check("road before the wall is free", np.all(g[centre & (zs > 7) & (zs < wall_z - 0.5)] == 0))
    check("behind the wall is unknown", np.all(g[centre & (zs > wall_z + 1.5)] == -1))
    gt = grid_from_lidar(lidar, cam, spec)
    miou, f_iou, o_iou = occupancy_miou(g, gt)
    check("camera grid matches LiDAR grid", miou > 0.85, f"(mIoU {miou:.2f}, free {f_iou:.2f}, occupied {o_iou:.2f})")


def test_events():
    print("event emulator")
    a = np.full((20, 20, 3), 80, np.uint8)
    b = a.copy()
    b[:, :10] = 160            # left half brighter (log ratio 0.69 -> 2 events at C = 0.25)
    b[:, 10:] = 40             # right half darker
    ev, shape, t0 = EventEmulator(0.25)(a, 0.0, b, 0.1)
    left, right = ev[ev["x"] < 10], ev[ev["x"] >= 10]
    check("polarity", np.all(left["p"] == 1) and np.all(right["p"] == -1))
    check("count", len(left) == 200 * 2 and len(right) == 200 * 2, f"({len(ev)} events)")
    check("timestamps inside the frame interval", ev["t"].min() > 0 and ev["t"].max() < 100000)


def test_ap():
    print("detection scores")
    gt = [{"class": "car", "bbox": [0, 0, 10, 10]}, {"class": "car", "bbox": [50, 50, 10, 10]}]
    perfect = [{**g, "confidence": 0.9} for g in gt]
    recs, n = match(perfect, gt)
    check("perfect AP = 1", average_precision([(c, t) for _, c, t in recs], n["car"]) == 1.0)
    recs, n = match([{"class": "car", "bbox": [200, 200, 5, 5], "confidence": 0.9}], gt)
    check("false positives only AP = 0", average_precision([(c, t) for _, c, t in recs], n["car"]) == 0.0)


if __name__ == "__main__":
    test_wire()
    test_occupancy()
    test_events()
    test_ap()
    print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
