#!/usr/bin/env python3
"""Sample the fixed test routes once with CARLA's GlobalRoutePlanner (2 m spacing) and store
them in ROS map coordinates, so the scenario runner can measure route completion without
being a second CARLA client.

Usage (CARLA running Town01):
  scripts/container.sh exec PYTHONPATH=/home/aw/carla_pythonapi python3 tools/offline/make_routes.py scenarios/routes.json
"""
import json
import math
import os
import sys

import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner

# start / goal = CARLA Town01 spawn point indices; chosen as ~1 km routes with 6 junction
# turns (search over spawn-point pairs, see PROGRESS.md 2026-11-17)
ROUTES = {"A": (88, 246), "B": (32, 42)}

c = carla.Client(os.environ.get("CARLA_HOST", "localhost"), 2000)
c.set_timeout(60)
m = c.get_world().get_map()
sp = m.get_spawn_points()
g = GlobalRoutePlanner(m, 2.0)
out = {}
for name, (i, j) in ROUTES.items():
    r = g.trace_route(sp[i].location, sp[j].location)
    pts = [(round(w.transform.location.x, 2), round(-w.transform.location.y, 2)) for w, _ in r]
    length = sum(math.dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))
    s, gl = sp[i], sp[j]
    out[name] = dict(
        start_spawn_index=i, goal_spawn_index=j, length_m=round(length, 1),
        ego_spawn_carla=[s.location.x, s.location.y, s.location.z, s.rotation.roll, s.rotation.pitch, s.rotation.yaw],
        goal_map=[gl.location.x, -gl.location.y, -math.radians(gl.rotation.yaw)],
        turns=[o.name for k, (_, o) in enumerate(r) if o.name in ("LEFT", "RIGHT") and (k == 0 or r[k - 1][1].name != o.name)],
        polyline_map=pts)
    print(name, out[name]["length_m"], "m", out[name]["turns"])
json.dump(out, open(sys.argv[1], "w"), indent=0)
