#!/usr/bin/env python3
"""dump_spawn_points.py -- save Town01's recommended spawn points (server-side map data, not in the OpenDRIVE file) to
carla_checks/town01_spawn_points.json, so tools/make_episode.py can build episodes offline from the OpenDRIVE map
without a CARLA client (a short-lived client's disconnect triggered CARLA's MultiStreamState assertion, 2026-11-19).
Run once against a fresh CARLA:  python carla_checks/dump_spawn_points.py"""
import json
import os

import cc


def main():
    client, world = cc.connect()
    sps = [[t.location.x, t.location.y, t.location.z, t.rotation.roll, t.rotation.pitch, t.rotation.yaw] for t in world.get_map().get_spawn_points()]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "town01_spawn_points.json")
    json.dump(dict(map=world.get_map().name, spawn_points=sps), open(out, "w"), indent=0)
    print(out, len(sps))
    cc.async_off(world)


if __name__ == "__main__":
    main()
