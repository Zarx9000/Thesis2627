#!/usr/bin/env python3
"""
run_open_loop.py -- Tier 1: render one scripted scenario episode for one arm (deterministic playback).

The world is reloaded for every episode (identical start state), synchronous mode at 1/60 s, weather set
explicitly. Ego and vehicles move kinematically along precomputed paths; walkers walk with WalkerControl.
Every camera of the arm is rendered (RGB + instance segmentation) and post-processed into the node's network
image (cc.postprocess). Images are matched to the logged poses by their CARLA frame number.

Output: carla_checks/runs/<run>/<scenario>_<params>_s<seed>/<arm>/
    meta.json        scenario, parameters, arm, layout SHA-256, git commit, CARLA quality, weather, seed, timing
    poses.jsonl      per tick: frame, time, ego and every scripted actor (id, CARLA id, transform, bbox)
    gt.jsonl         per image: camera, frame, timestamp, visible instance boxes {actor id: [x0, y0, x1, y1, px]}
    img/<camera>/<frame>.jpg   network image (JPEG q95)
    sem/<camera>/<frame>.png   semantic tags in the network image (nearest)

    python carla_checks/run_open_loop.py --scenario S1 --arm C90_mixed_native_sides --seed 0 --param v_kmh=50
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np

import cc
import scenarios as SC

ACTOR_TAGS = {12, 13, 14, 15, 16, 17, 18, 19}                 # CARLA 0.9.16 tags: pedestrian, rider, car, truck, bus, train, motorcycle, bicycle


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", cc.ROOT, "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def tf_list(t):
    return [round(t.location.x, 4), round(t.location.y, 4), round(t.location.z, 4), round(t.rotation.roll, 3),
            round(t.rotation.pitch, 3), round(t.rotation.yaw, 3)]


def build(name, cmap, seed, params):
    fn = SC.REGISTRY[name]
    return fn(cmap, seed=seed, **params)


def main():
    import carla
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--param", action="append", default=[], help="key=value (python literal)")
    ap.add_argument("--run", default="pilot")
    ap.add_argument("--weather", default="ClearNoon")
    ap.add_argument("--quality", default="Epic", help="recorded in meta.json (set when CARLA is started)")
    ap.add_argument("--max-s", type=float, default=None, help="cap the episode length (development)")
    ap.add_argument("--no-restart", action="store_true", help="reuse the running CARLA (development only)")
    ap.add_argument("--rate", type=float, default=None, help="camera rate override (REF30: --rate 30)")
    ap.add_argument("--skip-done", action="store_true", help="exit if this episode / arm already has meta.json (resumable queues)")
    a = ap.parse_args()
    params = {}
    for kv in a.param:
        k, v = kv.split("=", 1)
        params[k] = eval(v, {}, {})
    _tag = "_".join(f"{k}{v}" for k, v in sorted(params.items())) or "default"
    _out = os.path.join(cc.RUNS, a.run, f"{a.scenario}_{_tag}_s{a.seed}", a.arm + (f"_r{int(a.rate)}" if a.rate else ""))
    if a.skip_done and os.path.exists(os.path.join(_out, "meta.json")):
        print(f"done, skipped: {_out}")
        return
    if not a.no_restart:
        cc.restart_carla(a.quality)                           # fresh server per episode (crash-safe, identical start state)
    client, world = cc.connect(weather=a.weather)
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, cc.TICK
    world.apply_settings(s)
    cc.set_weather(world, a.weather)
    world.tick()
    cmap = world.get_map()
    sc = build(a.scenario, cmap, a.seed, params)
    tag = "_".join(f"{k}{v}" for k, v in sorted(params.items())) or "default"
    arm_dir = a.arm + (f"_r{int(a.rate)}" if a.rate else "")
    out = os.path.join(cc.RUNS, a.run, f"{a.scenario}_{tag}_s{a.seed}", arm_dir)
    os.makedirs(out, exist_ok=True)
    lib = world.get_blueprint_library()
    spawned, scripted = [], []
    t_wall = time.time()
    try:
        # ego
        ego_tf0 = sc["ego"]["tf"] if "tf" in sc["ego"] else sc["ego"]["path"][0]
        ego = cc.spawn_ego(world, SC.offset(ego_tf0, up=120.0))   # spawn clear of everything, then place exactly
        ego.set_transform(SC.offset(ego_tf0, up=0.04))
        spawned.append(ego)
        # scenario actors
        for act in sc["actors"]:
            bp = lib.find(act["bp"])
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            tf0 = act["tf"] if "tf" in act else act["path"][0]
            # kinematic actors: spawn far above the map (always free), then place exactly; walkers spawn in place
            sp_tf = SC.offset(tf0, up=150.0 + 10.0 * len(scripted)) if act["kind"] != "walker" else tf0
            x = world.try_spawn_actor(bp, sp_tf)
            if x is None:
                raise RuntimeError(f"could not spawn {act['id']} ({act['bp']})")
            spawned.append(x)
            if act["kind"] in ("vehicle", "static"):
                x.set_simulate_physics(False)
                x.set_transform(SC.offset(tf0, up=0.05))
            scripted.append((act, x))
        specs = cc.camera_specs(a.arm, rate_override=a.rate)
        sensors = cc.attach_cameras(world, ego, specs)
        spawned += [q[2] for q in sensors]
        for sp in specs:
            os.makedirs(os.path.join(out, "img", sp["name"]), exist_ok=True)
            os.makedirs(os.path.join(out, "sem", sp["name"]), exist_ok=True)
        fpos = open(os.path.join(out, "poses.jsonl"), "w")
        fgt = open(os.path.join(out, "gt.jsonl"), "w")
        dur = sc["duration_s"] if a.max_s is None else min(sc["duration_s"], a.max_s)
        n_ticks = int(round(dur / cc.TICK))
        frame0 = None
        pending = {}                                           # (camera, frame) -> {"rgb": img, "inst": img}

        def handle(sp, kind, img):
            key = (sp["name"], img.frame)
            d = pending.setdefault(key, {})
            d[kind] = img
            if "rgb" in d and "inst" in d:
                rgb = cc.postprocess(sp, cc.to_array(d["rgb"]))
                sem, ids = cc.inst_ids(d["inst"])
                sem, ids = cc.postprocess(sp, sem, nearest=True), cc.postprocess(sp, ids, nearest=True)
                cv2.imwrite(os.path.join(out, "img", sp["name"], f"{img.frame}.jpg"), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(os.path.join(out, "sem", sp["name"], f"{img.frame}.png"), sem.astype(np.uint8))
                boxes = {}
                act = np.isin(sem, list(ACTOR_TAGS))
                for iid in np.unique(ids[act]):
                    ys, xs = np.where(act & (ids == iid))
                    boxes[int(iid)] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, int(len(xs))]
                fgt.write(json.dumps(dict(camera=sp["name"], frame=img.frame, t=round(img.timestamp, 5), boxes=boxes)) + "\n")
                del pending[key]

        for k in range(n_ticks):
            t = k * cc.TICK
            cmds = []                                          # applied synchronously BEFORE the tick (no race)
            if "path" in sc["ego"]:
                sdist = max(0.0, sc["ego"]["v"] * (t - sc["ego"]["t0"]))
                cmds.append(carla.command.ApplyTransform(ego.id, SC.offset(SC.interp(sc["ego"]["path"], sdist), up=0.04)))
            for act, x in scripted:
                if act["kind"] == "vehicle":
                    sdist = max(0.0, act["speed"] * (t - act["t0"]))
                    cmds.append(carla.command.ApplyTransform(x.id, SC.offset(SC.interp(act["path"], sdist), up=0.05)))
                elif act["kind"] == "walker":
                    walked = act["speed"] * max(0.0, t - act["t0"])
                    on = act["t0"] <= t and walked <= act["walk_s"]
                    dx, dy = act["direction"]
                    cmds.append(carla.command.ApplyWalkerControl(x.id, carla.WalkerControl(direction=carla.Vector3D(dx, dy, 0.0),
                                                                                            speed=act["speed"] if on else 0.0)))
            if cmds:
                errs = [r.error for r in client.apply_batch_sync(cmds, False) if r.error]
                if errs:
                    raise RuntimeError(errs[0])
            frame = world.tick()
            frame0 = frame if frame0 is None else frame0
            rec = dict(frame=frame, t=round(t, 5), ego=tf_list(ego.get_transform()),
                       actors={act["id"]: dict(carla_id=x.id, tf=tf_list(x.get_transform()),
                                               bbox=[round(x.bounding_box.extent.x * 2, 3), round(x.bounding_box.extent.y * 2, 3),
                                                     round(x.bounding_box.extent.z * 2, 3)],
                                               bbox_loc=[round(x.bounding_box.location.x, 3), round(x.bounding_box.location.y, 3),
                                                         round(x.bounding_box.location.z, 3)])
                               for act, x in scripted})
            fpos.write(json.dumps(rec) + "\n")
            for sp, kind, actor, q in sensors:
                while not q.empty():
                    handle(sp, kind, q.get())
        time.sleep(2.0)
        for sp, kind, actor, q in sensors:
            while not q.empty():
                handle(sp, kind, q.get())
        fpos.close()
        fgt.close()
        meta = dict(scenario=sc["id"], params=sc["params"], seed=a.seed, arm=a.arm, arm_variant=arm_dir, layout_sha256=cc.layout_hash(a.arm),
                    git_commit=git_commit(), carla_quality=a.quality, weather=a.weather, tick_s=cc.TICK, ticks=n_ticks,
                    duration_s=dur, requirement_m=sc["requirement_m"], targets=sc["targets"],
                    target_carla_ids={act["id"]: x.id for act, x in scripted}, first_frame=frame0,
                    cameras=[dict(name=sp["name"], tier=sp["tier"], mode=sp["mode"], pod=sp["pod"], fov=sp["fov"], net=sp["net"],
                                  rate=sp["rate"], pose_ego=sp["pose_ego"]) for sp in specs],
                    unpaired_images=len(pending), wall_s=round(time.time() - t_wall, 1))
        json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
        print(json.dumps({k: meta[k] for k in ("scenario", "params", "arm", "ticks", "wall_s", "unpaired_images", "layout_sha256")}))
    finally:
        for x in spawned[::-1]:
            try:
                x.destroy()
            except Exception:
                pass
        cc.async_off(world)


if __name__ == "__main__":
    main()
