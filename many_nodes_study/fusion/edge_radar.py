"""
edge_radar.py -- Radar at its two available interface levels.

    L1 points   the nuScenes radar point cloud of the 5 radars (Continental ARS408 cluster output: already
                processed in the sensor, so this is NOT raw radar data), filtered with the devkit defaults
                and moved to the reference frame with ego-motion compensated velocity (data.radar_points)
    L3 objects  points grouped in the ground plane (single linkage, 2.0 m) when their compensated velocities
                differ by less than 1.5 m/s; object = mean position and velocity. Class unknown: the ARS408
                point cloud has no reliable class, and a size-based class needs extent that radar points lack.
                Clustering parameters ASSUMED.

Radar velocity is the RADIAL component only (projected onto the line of sight): a car crossing in front
reads close to 0 m/s. That limitation is kept on purpose; fusion can only use what the sensor gives.
"""

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

LINK = 2.0
DV = 1.5
MAX_RANGE = 60.0


def objects(pts):
    """L3 radar objects from N x 7 points (x, y, z, vx, vy, rcs, sensor)."""
    p = pts[np.hypot(pts[:, 0], pts[:, 1]) <= MAX_RANGE]
    if len(p) == 0:
        return []
    pairs = cKDTree(p[:, :2]).query_pairs(LINK, output_type="ndarray")
    if len(pairs):
        dv = np.hypot(*(p[pairs[:, 0], 3:5] - p[pairs[:, 1], 3:5]).T)
        pairs = pairs[dv < DV]
    n = len(p)
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    _, lab = connected_components(adj, directed=False)
    out = []
    for k in np.unique(lab):
        q = p[lab == k]
        x, y = q[:, 0].mean(), q[:, 1].mean()
        r = math.hypot(x, y)
        out.append(dict(x=x, y=y, z=0.5, l=1.0, w=1.0, h=1.0, yaw=0.0, group="unknown",
                        score=min(1.0, len(q) / 3.0), vx=float(q[:, 3].mean()), vy=float(q[:, 4].mean()),
                        n_points=len(q), rcs=float(q[:, 5].max()),
                        sigma_r=0.4, sigma_t=max(0.5, r * math.radians(1.0)), src="radar"))
    return out
