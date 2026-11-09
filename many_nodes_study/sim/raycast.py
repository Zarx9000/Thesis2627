"""
raycast.py -- Line of sight from one sensor to many target points past box occluders (numpy).

For every target the sight line from the sensor (height zs) is tested against every occluder
footprint with the slab method. Where the line crosses a footprint between parameters t0 and t1
(0 = sensor, 1 = target), the occluder of height Ho hides the target below the height

    z_hidden = zs + (Ho - zs) / t        evaluated at t0 and t1 (the two grazing rays)

so the visible part of a target of height Ht is (Ht - max z_hidden) / Ht, clipped to [0, 1].
A roof sensor can therefore look over a car at a tall target, a bumper sensor cannot.
"""

import numpy as np


def visible_fraction(sensor_xy, sensor_z, targets, target_h, boxes):
    """Fraction of each target's height that is in line of sight. targets (N, 2), boxes (M, 5)."""
    n = len(targets)
    hidden = np.zeros(n)                                       # height below which the target is hidden
    if len(boxes) == 0:
        return np.ones(n)
    d = targets - np.asarray(sensor_xy)[None, :]               # (N, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        for x0, x1, y0, y1, Ho in boxes:
            tx0, tx1 = (x0 - sensor_xy[0]) / d[:, 0], (x1 - sensor_xy[0]) / d[:, 0]
            ty0, ty1 = (y0 - sensor_xy[1]) / d[:, 1], (y1 - sensor_xy[1]) / d[:, 1]
            # parallel rays: inside the slab -> (-inf, inf), outside -> no hit
            par_x, par_y = np.abs(d[:, 0]) < 1e-9, np.abs(d[:, 1]) < 1e-9
            in_x = (sensor_xy[0] >= x0) & (sensor_xy[0] <= x1)
            in_y = (sensor_xy[1] >= y0) & (sensor_xy[1] <= y1)
            lo_x = np.where(par_x, -np.inf if in_x else np.inf, np.minimum(tx0, tx1))
            hi_x = np.where(par_x, np.inf if in_x else -np.inf, np.maximum(tx0, tx1))
            lo_y = np.where(par_y, -np.inf if in_y else np.inf, np.minimum(ty0, ty1))
            hi_y = np.where(par_y, np.inf if in_y else -np.inf, np.maximum(ty0, ty1))
            t0 = np.maximum(np.maximum(lo_x, lo_y), 1e-6)
            t1 = np.minimum(np.minimum(hi_x, hi_y), 1.0)
            hit = t0 < t1
            z = np.maximum(sensor_z + (Ho - sensor_z) / t0, sensor_z + (Ho - sensor_z) / t1)
            hidden = np.where(hit, np.maximum(hidden, z), hidden)
    return np.clip((target_h - hidden) / target_h, 0.0, 1.0)
