#!/usr/bin/env python3
"""
tier3_emu_selftest.py -- self-test of tools/node_roi_emulator.py against a live CARLA (run inside the container).

Scene (Town01, asynchronous world): ego Prius with role ego_vehicle at a spawn point, a car 20 m ahead in the lane,
a walker 10 m ahead 1.5 m to the right, a car 15 m behind. The real Emulator class runs for 2 s of fake clock; the
test prints the ROI boxes per pod and the stats, and fails when the car ahead or the walker is never published.

    python3 /home/aw/carla_checks/tier3_emu_selftest.py --layout /home/aw/placement/layouts/C90_mixed_native_sides.yaml
"""
import argparse
import importlib.util
import sys
import time

import carla
import rclpy
from rosgraph_msgs.msg import Clock

spec = importlib.util.spec_from_file_location("emu", "/home/aw/baseline/tools/node_roi_emulator.py")
emu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(emu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--model", default="/home/aw/carla_checks/perception_model.json")
    ap.add_argument("--host", default="host.docker.internal")
    a = ap.parse_args()
    client = carla.Client(a.host, 2000)
    client.set_timeout(60.0)
    world = client.get_world()
    if "Town01" not in world.get_map().name:
        world = client.load_world("Town01")
    s = world.get_settings()
    s.synchronous_mode = False
    world.apply_settings(s)
    bp = world.get_blueprint_library()
    sp = world.get_map().get_spawn_points()[88]
    actors = []
    try:
        ego_bp = bp.find("vehicle.toyota.prius")
        ego_bp.set_attribute("role_name", "ego_vehicle")
        ego = world.spawn_actor(ego_bp, sp)
        actors.append(ego)
        f, r = sp.get_forward_vector(), sp.get_right_vector()

        def at(d, lat, z=0.3):
            return carla.Transform(carla.Location(sp.location.x + f.x * d + r.x * lat, sp.location.y + f.y * d + r.y * lat,
                                                  sp.location.z + z), sp.rotation)
        car = world.spawn_actor(bp.find("vehicle.audi.a2"), at(20, 0))
        back = world.spawn_actor(bp.find("vehicle.audi.a2"), at(-15, 0))
        walker = world.spawn_actor(bp.filter("walker.pedestrian.0001")[0], at(10, 1.5, 1.0))
        actors += [car, back, walker]
        for x in actors:
            if x.type_id.startswith("vehicle."):
                x.set_simulate_physics(False)
        time.sleep(1.0)
        rclpy.init(args=[])
        node = emu.Emulator(argparse.Namespace(layout=a.layout, model=a.model, seed=0, host=a.host))
        got = {}
        for p in node.pods:
            def cap(msg, i=p["i"]):
                for fo in msg.feature_objects:
                    got.setdefault(i, []).append((fo.object.classification[0].label, fo.feature.roi.x_offset,
                                                  fo.feature.roi.y_offset, fo.feature.roi.width, fo.feature.roi.height))
            node.pub_roi[p["i"]].publish = cap
        for k in range(61):
            m = Clock()
            t = 100.0 + k / 30.0
            m.clock.sec, m.clock.nanosec = int(t), int((t % 1) * 1e9)
            node.on_clock(m)
        print("stats", node.stats)
        import numpy as np
        etf = ego.get_transform(); E = np.array(etf.get_matrix())
        cw = [np.array([v.x, v.y, v.z]) for v in walker.bounding_box.get_world_vertices(walker.get_transform())]
        c = np.mean(cw, axis=0); top, bot = max(v[2] for v in cw), min(v[2] for v in cw)
        cam = node.ego_to_world(E, node.cams[0]["pose_xyz_rpy"][:3])
        print("walker loc", walker.get_location(), "bb", walker.bounding_box, "cam", node.cams[0]["name"], cam.round(2), "bot/top", round(bot, 2), round(top, 2))
        for frac in (0.25, 0.5, 0.85):
            tgt = carla.Location(float(c[0]), float(c[1]), float(bot + frac * (top - bot)))
            hits = world.cast_ray(carla.Location(*map(float, cam)), tgt)
            print(frac, [(str(h.label), round(h.location.x, 2), round(h.location.y, 2), round(h.location.z, 2),
                          node.grown(ego.bounding_box, 0.3).contains(h.location, etf),
                          node.grown(walker.bounding_box, 0.3).contains(h.location, walker.get_transform())) for h in hits][:6])
        ids = {car.id: "car_ahead", back.id: "car_behind", walker.id: "walker"}
        for i, rois in sorted(got.items()):
            labs = {}
            for lab, *_ in rois:
                labs[lab] = labs.get(lab, 0) + 1
            print(f"pod{i} {node.pods[i]['name']}: {len(rois)} boxes, labels {labs}, first {rois[0][1:]}")
        n_car = sum(1 for rois in got.values() for r in rois if r[0] == 1)
        n_ped = sum(1 for rois in got.values() for r in rois if r[0] == 7)
        ok = n_car > 0 and n_ped > 0
        print("SELFTEST", "PASS" if ok else "FAIL", f"car boxes {n_car}, pedestrian boxes {n_ped}")
        sys.exit(0 if ok else 1)
    finally:
        for x in actors:
            x.destroy()


if __name__ == "__main__":
    main()
