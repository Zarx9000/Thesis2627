"""
scene.py -- Random street scenes for the geometric simulator.

World = ego frame: x forward, y left, origin at the rear axle. A scene is a list of occluders,
each an axis-aligned box (x0, x1, y0, y1, height). All dimensions and densities are ASSUMED:

    parked cars  4.5 x 1.9 x 1.5 m and vans 5.5 x 2.0 x 2.2 m along both kerbs (|y| about 4.4 m)
    traffic      cars in the neighbouring lanes and, sometimes, a lead vehicle in the ego lane

Two layouts: "urban" (dense parking, 60 % of kerb slots taken) and "highway" (no parking, only
traffic). Targets are not part of the scene: the simulator probes every grid cell with a
standing pedestrian or a car and asks whether the sensors would detect it there.
"""

import numpy as np

CAR = (4.5, 1.9, 1.5)
VAN = (5.5, 2.0, 2.2)
EGO = (-0.9, 3.7, -1.1, 1.1)             # ego footprint with margin; nothing spawns inside


def _box(xc, yc, dims):
    L, W, H = dims
    return (xc - L / 2, xc + L / 2, yc - W / 2, yc + W / 2, H)


def _overlaps(b, others, margin=0.5):
    return any(b[0] < o[1] + margin and b[1] > o[0] - margin and b[2] < o[3] + margin and b[3] > o[2] - margin
               for o in others)


def make_scene(rng, layout="urban", x_range=(-40, 120)):
    boxes = []
    if layout == "urban":
        for side in (-1, 1):                                  # parked vehicles in 6.5 m slots along each kerb
            for x in np.arange(x_range[0], x_range[1], 6.5):
                if rng.random() < 0.6:
                    dims = VAN if rng.random() < 0.25 else CAR
                    boxes.append(_box(x + rng.uniform(-0.5, 0.5), side * (4.4 + rng.uniform(-0.2, 0.2)), dims))
        n_traffic, lanes = 4, (-3.4, 0.0, 3.4)
    else:
        n_traffic, lanes = 6, (-3.6, 0.0, 3.6)
    tries = 0
    ego = (EGO[0] - 4, EGO[1] + 6, EGO[2], EGO[3], 0)         # keep 6 m free in front of the ego car
    while n_traffic and tries < 200:
        tries += 1
        b = _box(rng.uniform(*x_range), rng.choice(lanes) + rng.uniform(-0.3, 0.3), VAN if rng.random() < 0.2 else CAR)
        if not _overlaps(b, boxes + [ego]):
            boxes.append(b)
            n_traffic -= 1
    return np.array(boxes, float)


def grid(x_range=(-40, 120), y_range=(-40, 40), step=1.0):
    xs = np.arange(x_range[0] + step / 2, x_range[1], step)
    ys = np.arange(y_range[0] + step / 2, y_range[1], step)
    X, Y = np.meshgrid(xs, ys)
    return xs, ys, np.column_stack([X.ravel(), Y.ravel()])


def inside_any(points, boxes, margin=0.3):
    """bool per point: inside an occluder footprint (a target cannot stand there)."""
    m = np.zeros(len(points), bool)
    for x0, x1, y0, y1, _ in boxes:
        m |= (points[:, 0] > x0 - margin) & (points[:, 0] < x1 + margin) & (points[:, 1] > y0 - margin) & (points[:, 1] < y1 + margin)
    return m
