#!/usr/bin/env python3
"""
make_episode.py -- turn a pre-registered scenario (carla_checks/scenarios.py) into an Autoware episode (WP T3).

Runs inside the container against the freshly started CARLA, before the bridge (a short-lived client without
sensors). Writes into <run_dir>:
    episode_route.json  {"EP": route entry in the routes.json format}: ego spawn (CARLA), goal and reference
                        polyline (map frame = CARLA x, -y), so run_scenario.py drives it like a route
    episode.json        the scripted actors for the bridge's episode hook (statics, walkers, vehicles), each with
                        its trigger, plus the conflict point and the scenario's metadata

The ego path gets a run-up of RUNUP_M before the scenario's own start (Autoware starts from standstill) and
TAIL_M beyond its end (so Autoware is not braking for the goal at the conflict point). Both ASSUMED.

Triggers (closed loop: Autoware sets the ego speed, so actor timing follows the ego's position):
    ttc      the actor starts when the ego front's time to the conflict point, at its current speed, falls to
             the actor's own time to the conflict point (+ the seed's jitter) -- Euro NCAP-style timing:
             without braking, the VRU reaches the ego path when the ego front arrives
    moving   the actor starts when the ego first moves faster than 0.5 m/s (S3: crossing car at the junction)
    none     static from the start

    python3 make_episode.py <run_dir> <S1|S3|S10|...> [key=value ...] [--seed N]
"""
import argparse
import json
import math
import sys

import carla

sys.path.insert(0, "/home/aw/carla_checks")
import scenarios as SC  # noqa: E402

RUNUP_M = 120.0       # ASSUMED: Autoware reaches 50 km/h from standstill in well under 120 m
TAIL_M = 100.0        # ASSUMED
EGO_FRONT = SC.EGO_FRONT_FROM_ORIGIN

BUILD = SC.REGISTRY
XODR = "/home/aw/baseline/maps/Town01/Town01.xodr"          # copy of CARLA 0.9.16's Town01.xodr
SPAWNS = "/home/aw/carla_checks/town01_spawn_points.json"


class OfflineMap:
    """carla.Map built from OpenDRIVE, plus the server's recommended spawn points from the saved file."""

    def __init__(self, m, spawn_file):
        self._m = m
        sp = json.load(open(spawn_file))["spawn_points"]
        self._sp = [carla.Transform(carla.Location(x=p[0], y=p[1], z=p[2]), carla.Rotation(roll=p[3], pitch=p[4], yaw=p[5])) for p in sp]

    def get_spawn_points(self):
        return list(self._sp)

    def __getattr__(self, name):
        return getattr(self._m, name)


def tf_list(t):
    return [round(t.location.x, 3), round(t.location.y, 3), round(t.location.z, 3),
            round(t.rotation.roll, 2), round(t.rotation.pitch, 2), round(t.rotation.yaw, 3)]


def extend(cmap, path, runup_m=RUNUP_M):
    """Run-up before and tail after the scenario's ego path (0.5 m spacing)."""
    w0 = cmap.get_waypoint(path[0].location)
    pre, w, d = [], w0, 0.0
    while d < runup_m:
        p = w.previous(0.5)
        if not p:
            break
        w = p[0]
        pre.append(w.transform)
        d += 0.5
    post = SC.lane_path(cmap.get_waypoint(path[-1].location), TAIL_M)[1:]
    return list(reversed(pre)) + list(path) + post, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("scenario")
    ap.add_argument("params", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="host.docker.internal")
    ap.add_argument("--live", action="store_true", help="use the running CARLA's map (old behaviour) instead of the offline map")
    a = ap.parse_args()
    params = {}
    for kv in a.params:
        k, v = kv.split("=", 1)
        params[k] = True if v.lower() == "true" else False if v.lower() == "false" else float(v) if v.replace(".", "", 1).lstrip("-").isdigit() else v
    if a.live:
        client = carla.Client(a.host, 2000)
        client.set_timeout(120.0)
        world = client.get_world()
        if "Town01" not in world.get_map().name:
            world = client.load_world("Town01")
        cmap = world.get_map()
    else:
        # offline (default): no CARLA client -- a short-lived client's disconnect set off CARLA's MultiStreamState
        # assertion (modal dialog, frozen server, 2026-11-19). The OpenDRIVE map gives the same lanes and waypoints;
        # the recommended spawn points are server-side data, saved once by carla_checks/dump_spawn_points.py.
        cmap = OfflineMap(carla.Map("Town01", open(XODR).read()), SPAWNS)
    sc = BUILD[a.scenario](cmap, seed=a.seed, **params)
    ego = sc["ego"]
    if "path" in ego:
        base = ego["path"]
        v_ego = float(ego["v"])
    else:                                         # S3: ego starts at the stem stop line and turns onto the through road
        base = SC.lane_path(cmap.get_waypoint(ego["tf"].location), 60.0)
        v_ego = float(sc["params"].get("v_ego_kmh", 30.0)) / 3.6
    path, runup = extend(cmap, base, sc.get("runup_m", RUNUP_M))     # SPROBE: 0 (the ego stands at the start)
    poly = [[round(t.location.x, 2), -round(t.location.y, 2)] for t in path[::4]]   # map frame, 2 m spacing
    g = path[-1]
    route = {"EP": dict(ego_spawn_carla=[path[0].location.x, path[0].location.y, path[0].location.z + 0.3, 0.0, 0.0, path[0].rotation.yaw],
                        goal_map=[g.location.x, -g.location.y, -math.radians(g.rotation.yaw)],
                        polyline_map=poly, length_m=round(0.5 * (len(path) - 1), 1), turns=[],
                        start_spawn_index=-1, goal_spawn_index=-1)}
    actors = []
    conflict = sc.get("conflict")
    for act in sc["actors"]:
        d = dict(id=act["id"], kind=act["kind"], bp=act["bp"])
        if "tf" in act:
            d["tf"] = tf_list(act["tf"])
        if "path" in act:
            d["path"] = [tf_list(t) for t in act["path"]]
        if act["kind"] == "walker" and (conflict is None or not act.get("speed")):
            d.update(speed=0.0, direction=list(act.get("direction", (0.0, 0.0))), walk_s=0.0)   # standing (SPROBE)
            d["trigger"] = dict(kind="none")
        elif act["kind"] == "walker":
            d.update(speed=act["speed"], direction=list(act["direction"]), walk_s=act["walk_s"])
            # time the VRU needs to reach the ego path; the scripted start is t0 = t_front_at_conflict - t_walk + jitter
            st = act["tf"].location
            t_walk = math.hypot(st.x - conflict[0], st.y - conflict[1]) / act["speed"]
            t_front = act.get("t_front", sc["duration_s"] - 1.0)          # S1: ego front reaches the conflict point at lead / v
            d["trigger"] = dict(kind="ttc", t_actor=round(t_walk, 3), jitter=round(act["t0"] - (t_front - t_walk), 3))
        elif act["kind"] == "vehicle":
            d.update(speed=act["speed"])
            if "t_conflict" in act and conflict is not None:     # crossing vehicle (S2 cyclist): Euro NCAP-style timing
                d["trigger"] = dict(kind="ttc", t_actor=round(act["t_conflict"], 3),
                                    jitter=round(act["t0"] - (act["t_front"] - act["t_conflict"]), 3))
            else:                                                # S3: crossing car starts when the ego moves off
                d["trigger"] = dict(kind="moving", delay=act.get("t0", 0.0))
        else:
            d["trigger"] = dict(kind="none")
        actors.append(d)
    ep = dict(id=sc["id"], params=sc["params"], seed=a.seed, v_ego=v_ego, runup_m=runup,
              conflict=list(conflict) if conflict else None, requirement_m=sc.get("requirement_m"),
              targets=sc.get("targets", []), actors=actors, duration_after_trigger_s=12.0)
    json.dump(route, open(f"{a.run_dir}/episode_route.json", "w"), indent=1)
    json.dump(ep, open(f"{a.run_dir}/episode.json", "w"), indent=1)
    print(f"episode {sc['id']} {sc['params']}: route {route['EP']['length_m']} m (run-up {runup:.0f} m), "
          f"{len(actors)} actors, v_ego {v_ego:.2f} m/s, conflict {conflict}")


if __name__ == "__main__":
    main()
