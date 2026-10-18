"""
occupancy.py -- R3 occupancy grid: a top-down map of free / occupied / unknown cells.

From a class mask (node or central side), no depth network:
  1. Classes are grouped as in the thesis plan:
        road, sidewalk, terrain                    -> free
        vehicle, person, building, pole, vegetation -> occupied
        sky, void                                  -> unknown
  2. Each image column is a ray along the ground. Scanning it from the bottom of the
     image upward, free space ends at the first non-free run of min_obstacle_rows pixels.
  3. Flat road: the image row where free space ends gives its forward distance
        z = camera_height * fy / (v - v_horizon)
  4. Cells before that distance are free, the next obstacle_thickness metres are
     occupied (if an obstacle ended the ray), everything behind is unknown (occluded).

The same ray model turns LiDAR points into the ground-truth grid (KITTI), so the two
grids are directly comparable.

Grid layout: row 0 = farthest row (z_max), column 0 = leftmost (x_min). Values int8:
    0 free, 1 occupied, -1 unknown
"""

from dataclasses import dataclass

import numpy as np

FREE, OCCUPIED, UNKNOWN = 0, 1, -1

FREE_IDS = np.array([0, 1, 9])                                       # road, sidewalk, terrain
OCCUPIED_IDS = np.array([2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18])
MIN_H, MAX_H = 0.3, 2.5     # LiDAR point is an obstacle between these heights above the road (m)


@dataclass
class GridSpec:
    x_min: float = -20.0
    x_max: float = 20.0
    z_min: float = 0.0
    z_max: float = 40.0
    res: float = 0.25

    @classmethod
    def from_cfg(cls, c):
        return cls(c["x_range"][0], c["x_range"][1], c["z_range"][0], c["z_range"][1], c["res"])

    @property
    def nx(self):
        return int(round((self.x_max - self.x_min) / self.res))

    @property
    def nz(self):
        return int(round((self.z_max - self.z_min) / self.res))

    def centres(self):
        xs = self.x_min + (np.arange(self.nx) + 0.5) * self.res
        zs = self.z_max - (np.arange(self.nz) + 0.5) * self.res
        return np.meshgrid(xs, zs)

    @property
    def extent(self):
        """For matplotlib imshow."""
        return (self.x_min, self.x_max, self.z_min, self.z_max)


def column_rays(mask, camera, min_rows=3):
    """
    Per image column: (z_end, obstacle). z_end is the forward distance (m) where free
    space ends (inf if free up to the horizon); obstacle says whether an obstacle
    class ended it (otherwise sky / void, so what lies behind is unknown).
    """
    H, W = mask.shape
    v_top = max(int(np.floor(camera.horizon_v)) + 1, 0)
    v_bot = H - int(camera.hood_rows)
    if v_bot <= v_top:
        return np.zeros(W), np.zeros(W, bool)
    sub = mask[v_top:v_bot][::-1]                     # row 0 = bottom of the visible road
    notfree = ~np.isin(sub, FREE_IDS)
    run = notfree.copy()
    for k in range(1, min_rows):
        run[:-k] &= notfree[k:]
    has = run.any(axis=0)
    first = run.argmax(axis=0)
    v = v_bot - 1 - first                             # image row where free space ends
    cls = sub[first, np.arange(W)]
    z_end = np.where(has, camera.ground_z(v + 0.5), np.inf)
    obstacle = has & np.isin(cls, OCCUPIED_IDS)
    return z_end, obstacle


def _bin_min(z_end, obstacle, col_bin):
    """Combine col_bin neighbouring columns into one ray: nearest end wins."""
    W = len(z_end)
    nb = int(np.ceil(W / col_bin))
    pad = nb * col_bin - W
    z = np.concatenate([z_end, np.full(pad, np.inf)]).reshape(nb, col_bin)
    o = np.concatenate([obstacle, np.zeros(pad, bool)]).reshape(nb, col_bin)
    k = z.argmin(axis=1)
    return z[np.arange(nb), k], o[np.arange(nb), k]


def rays_to_grid(z_end, obstacle, camera, spec, col_bin=4, thickness=1.0):
    """Per-ray free-space ends -> occupancy grid (int8, see module docstring)."""
    H, W = camera.shape
    xs, zs = spec.centres()
    u = camera.cx + camera.fx * xs / zs
    b = np.clip(np.floor(u / col_bin).astype(np.int64), 0, len(z_end) - 1)
    z_near = float(camera.ground_z(H - camera.hood_rows - 0.5))     # blind zone behind the bonnet
    seen = (u >= 0) & (u < W) & (zs >= z_near)
    ze, ob = z_end[b], obstacle[b]
    grid = np.full(zs.shape, UNKNOWN, np.int8)
    grid[seen & (zs < ze)] = FREE
    grid[seen & ob & (zs >= ze) & (zs < ze + thickness)] = OCCUPIED
    return grid


def grid_from_mask(mask, camera, spec, col_bin=4, min_rows=3, thickness=1.0):
    """Class mask (H, W) Cityscapes trainId at the camera resolution -> occupancy grid."""
    z_end, obstacle = column_rays(mask, camera, min_rows)
    z_end, obstacle = _bin_min(z_end, obstacle, col_bin)
    return rays_to_grid(z_end, obstacle, camera, spec, col_bin, thickness)


def grid_from_lidar(points, camera, spec, col_bin=4, thickness=1.0, min_pts=2):
    """
    Ground-truth grid from LiDAR points (N, 3) in the camera frame, with the same rays
    as the camera grid: free up to the nearest obstacle point of each ray (or up to the
    farthest ground return if the ray has no obstacle), occupied for thickness behind it.
    """
    H, W = camera.shape
    nb = int(np.ceil(W / col_bin))
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    ok = z > 0.5
    x, y, z = x[ok], y[ok], z[ok]
    u = camera.cx + camera.fx * x / z
    inside = (u >= 0) & (u < W)
    x, y, z, u = x[inside], y[inside], z[inside], u[inside]
    b = (u // col_bin).astype(np.int64)
    h = camera.height - y

    obs = (h > MIN_H) & (h < MAX_H) & (z < spec.z_max + thickness)
    z_obs = np.full(nb, np.inf)
    cnt = np.bincount(b[obs], minlength=nb)
    np.minimum.at(z_obs, b[obs], z[obs])
    has_obs = cnt >= min_pts

    gnd = h <= MIN_H
    z_gnd = np.zeros(nb)
    np.maximum.at(z_gnd, b[gnd], z[gnd])

    z_end = np.where(has_obs, z_obs, z_gnd)
    return rays_to_grid(z_end, has_obs, camera, spec, col_bin, thickness)


def occupancy_rep(grid, spec):
    return {"type": "occupancy", "grid": grid, "res": spec.res, "x_min": spec.x_min, "z_min": spec.z_min}
