#!/usr/bin/env python3
"""
run_aeb.py -- Tier 2: closed loop with one rule-based emergency brake (AEB), identical for every arm.

Same scenarios and staging as Tier 1 (scenarios.py), same rendering (cc.camera_specs / postprocess), but the ego
reacts to its own perception:
    perception  YOLO11n (parent weights) on every rendered image of the arm, on the CPU (CARLA keeps the GPU);
                node arms at the node input size, REF at 1280 px
    ranging     ground point of each detection's box bottom-centre through the camera's lens model on a flat
                road (cc.pixel_ground_point), in the ego frame
    tracking    detections within 1.5 m (ASSUMED) of a track update it; a track is confirmed after detections in
                3 consecutive slots at the arm's rate (requirement constant)
    decision    brake if a confirmed track ahead of the front bumper within the stopping distance at the current speed
                (requirements.yaml constants) is in the ego corridor (|y| <= half width 0.945 + 0.5 m, ASSUMED), or (A8,
                shared crossing prediction, default on) its constant-velocity lateral path, from a least-squares fit
                over the track's last 0.3 s (ASSUMED, >= 3 detections spanning >= 0.1 s), crosses into the corridor
                before the ego front reaches it (y interval [y, y + vy * (x - x_front) / v] meets the corridor)
    actuation   after 0.5 s latency (ASSUMED) decelerate at 6 m/s^2 (ASSUMED) to standstill
Outcome: collision (ego footprint overlaps the target box), impact speed, minimum TTC, stopping distance left.
Output: <run>/aeb/<episode>/<arm>/outcome.json, poses.jsonl, tracks.jsonl.

    python carla_checks/run_aeb.py --scenario S1 --arm C90_mixed_native_sides --seed 0 --param v_kmh=50
"""
import argparse
import json
import math
import os
import time

import numpy as np

import cc
import scenarios as SC
from run_open_loop import build, git_commit, tf_list

LATENCY_S = 0.5
DECEL = 6.0
CORRIDOR = 0.945 + 0.5
ASSOC_M = 1.5
PRED_WIN_S = 0.3                                              # A8: lateral-velocity fit window (ASSUMED)
EGO_FRONT_X = 3.658                                           # front bumper in the ego frame (MEASURED)
WEIGHTS = "D:/Uni/Thesis/Playground_ComputerVison_1/smart_sensor_thesis/weights/yolo11n.pt"


def stopping(v):
    return SC.stopping(v, decel=DECEL)          # the stopping distance follows the braking deceleration (--decel)


def footprint(x, y, yaw_deg, L, Wd):
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + sx * L / 2 * c - sy * Wd / 2 * s, y + sx * L / 2 * s + sy * Wd / 2 * c) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def overlap(a, b):
    import placement as P                                     # separating-axis test of two quads
    return P._overlap(np.array(a), np.array(b))


def main():
    import carla
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--param", action="append", default=[])
    ap.add_argument("--run", default="pilot")
    ap.add_argument("--weather", default="ClearNoon")
    ap.add_argument("--quality", default="Epic")
    ap.add_argument("--gt-perception", action="store_true", help="perfect perception (controller validation)")
    ap.add_argument("--no-restart", action="store_true", help="reuse the running CARLA (development only)")
    ap.add_argument("--rate", type=float, default=None, help="camera rate override (REF30: --rate 30)")
    ap.add_argument("--no-predict", action="store_true", help="corridor-entry rule only (pre-A8 behaviour)")
    ap.add_argument("--decel", type=float, default=6.0, help="braking deceleration m/s^2 (L3 replication: 7.72, CarlaNCAP)")
    ap.add_argument("--skip-done", action="store_true", help="exit if this episode / arm already has outcome.json (resumable queues)")
    a = ap.parse_args()
    global DECEL
    DECEL = a.decel
    params = {k: eval(v, {}, {}) for k, v in (kv.split("=", 1) for kv in a.param)}
    _tag = "_".join(f"{k}{v}" for k, v in sorted(params.items())) or "default"
    _arm = a.arm + ("_GT" if a.gt_perception else "") + (f"_r{int(a.rate)}" if a.rate else "") + ("_nopred" if a.no_predict else "") + (f"_d{a.decel:g}" if a.decel != 6.0 else "")
    if a.skip_done and os.path.exists(os.path.join(cc.RUNS, a.run, "aeb", f"{a.scenario}_{_tag}_s{a.seed}", _arm, "outcome.json")):
        print(f"done, skipped: {a.scenario} {_tag} {_arm}")
        return
    if not a.no_restart:
        cc.restart_carla(a.quality)                           # fresh server per episode (crash-safe, identical start state)
    model = None if a.gt_perception else YOLO(WEIGHTS)
    client, world = cc.connect(weather=a.weather)
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, cc.TICK
    world.apply_settings(s)
    cc.set_weather(world, a.weather)
    world.tick()
    sc = build(a.scenario, world.get_map(), a.seed, params)
    tag = "_".join(f"{k}{v}" for k, v in sorted(params.items())) or "default"
    arm_name = a.arm + ("_GT" if a.gt_perception else "") + (f"_r{int(a.rate)}" if a.rate else "") + ("_nopred" if a.no_predict else "") + (f"_d{a.decel:g}" if a.decel != 6.0 else "")
    out = os.path.join(cc.RUNS, a.run, "aeb", f"{a.scenario}_{tag}_s{a.seed}", arm_name)
    os.makedirs(out, exist_ok=True)
    lib = world.get_blueprint_library()
    spawned, scripted = [], []
    t_wall = time.time()
    try:
        path, v0 = sc["ego"]["path"], sc["ego"]["v"]
        ego = cc.spawn_ego(world, SC.offset(path[0], up=120.0))
        ego.set_transform(SC.offset(path[0], up=0.04))
        spawned.append(ego)
        for act in sc["actors"]:
            bp = lib.find(act["bp"])
            tf0 = act["tf"] if "tf" in act else act["path"][0]
            x = world.try_spawn_actor(bp, SC.offset(tf0, up=150.0 + 10.0 * len(scripted)) if act["kind"] != "walker" else tf0)
            spawned.append(x)
            if act["kind"] in ("vehicle", "static"):
                x.set_simulate_physics(False)
                x.set_transform(SC.offset(tf0, up=0.05))
            scripted.append((act, x))
        specs = [] if a.gt_perception else cc.camera_specs(a.arm, rate_override=a.rate)
        sensors = cc.attach_cameras(world, ego, specs, kinds=("rgb",))
        spawned += [q[2] for q in sensors]
        rate = max(sp["rate"] for sp in specs) if specs else 30.0
        slot = 1.0 / rate
        tracks = []                                            # dict(x, y, slots=set(), last)
        sdist, v = 0.0, v0
        brake_cmd_t, brake_t = None, None
        min_ttc, collision, impact_v = math.inf, False, None
        fpos = open(os.path.join(out, "poses.jsonl"), "w")
        ftr = open(os.path.join(out, "tracks.jsonl"), "w")
        target = next(x for act, x in scripted if act["id"] == "target")
        n_ticks = int(round(sc["duration_s"] * 1.6 / cc.TICK))
        frame_prev = world.get_snapshot().frame
        for k in range(n_ticks):
            t = k * cc.TICK
            # actuation
            if brake_cmd_t is not None and t >= brake_cmd_t + LATENCY_S:
                brake_t = brake_t or t
                v = max(0.0, v - DECEL * cc.TICK)
            sdist += v * cc.TICK
            cmds = [carla.command.ApplyTransform(ego.id, SC.offset(SC.interp(path, sdist), up=0.04))]
            for act, x in scripted:
                if act["kind"] == "vehicle":
                    cmds.append(carla.command.ApplyTransform(x.id, SC.offset(SC.interp(act["path"], max(0.0, act["speed"] * (t - act["t0"]))), up=0.05)))
                elif act["kind"] == "walker":
                    walked = act["speed"] * max(0.0, t - act["t0"])
                    on = act["t0"] <= t and walked <= act["walk_s"]
                    cmds.append(carla.command.ApplyWalkerControl(x.id, carla.WalkerControl(direction=carla.Vector3D(*act["direction"], 0.0),
                                                                                            speed=act["speed"] if on else 0.0)))
            client.apply_batch_sync(cmds, False)
            frame = world.tick()
            frame_prev = frame - 1
            etf = ego.get_transform()
            ttf = target.get_transform()
            # ego frame of the target (x forward from the rear axle, y left)
            yaw = math.radians(etf.rotation.yaw)
            dxw, dyw = ttf.location.x - etf.location.x, ttf.location.y - etf.location.y
            tx_e = dxw * math.cos(yaw) + dyw * math.sin(yaw) + 1.3992
            ty_e = -(-dxw * math.sin(yaw) + dyw * math.cos(yaw))
            # perception
            dets = []
            if a.gt_perception:                                # perfect perception: the target's near edge (as a camera's box bottom sees it)
                half_len = target.bounding_box.extent.x
                if abs(ty_e) < 12 and tx_e > 0:
                    dets.append((tx_e - half_len, ty_e, t, 30.0))
            else:
                for sp, kind, actor, q in sensors:
                    while not q.empty():
                        img = q.get()
                        arr = cc.postprocess(sp, cc.to_array(img))
                        r = model.predict(arr[:, :, ::-1].copy(), imgsz=max(sp["net"]) if sp["net"][0] <= 320 else 1280, conf=0.25,
                                          iou=0.7, device="cpu", verbose=False)[0]
                        raw_n = 0
                        for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
                            if int(c) not in (0, 1, 2, 3, 5, 7):
                                continue
                            raw_n += 1
                            g = cc.pixel_ground_point(sp, (x0 + x1) / 2, y1)
                            inside_ego = g is not None and -0.9 < g[0] < EGO_FRONT_X + 0.2 and abs(g[1]) < 1.1   # own bonnet / body
                            if g is not None and 0 < g[0] < 150 and abs(g[1]) < 40 and not inside_ego:
                                t_img = t - (frame_prev + 1 - img.frame) * cc.TICK          # capture time of this image
                                dets.append((g[0], g[1], t_img, sp["rate"]))
                        if raw_n:
                            ftr.write(json.dumps(dict(t=round(t, 4), event="image", camera=sp["name"], img_frame=img.frame, shape=list(arr.shape),
                                                      raw=raw_n)) + chr(10))
            ks = int(t / slot)
            for gx, gy, tc, rc in dets:                        # tc = capture time, rc = rate of the camera that saw it
                best = min(tracks, key=lambda tr: math.hypot(tr["x"] - gx, tr["y"] - gy), default=None)
                if best is not None and math.hypot(best["x"] - gx, best["y"] - gy) <= ASSOC_M:
                    best.update(x=gx, y=gy, last=max(best["last"], tc))
                    best["times"].add(round(tc, 4))
                    best["hist"].append((tc, gx, gy))
                    best["rate"] = min(best["rate"], rc)
                else:
                    tracks.append(dict(x=gx, y=gy, times={round(tc, 4)}, last=tc, rate=rc, hist=[(tc, gx, gy)]))
            tracks = [tr for tr in tracks if t - tr["last"] <= 3.0 / tr["rate"] + 1e-6]
            for tr in tracks:
                tr["hist"] = [q for q in tr["hist"] if q[0] >= tr["last"] - 1.0]
            stop_d = stopping(v)
            if k % 6 == 0:
                ftr.write(json.dumps(dict(t=round(t, 4), event="tracks", ks=ks, true_target=[round(tx_e, 2), round(ty_e, 2)],
                                          v=round(v, 2), stop_d=round(stop_d, 2),
                                          tracks=[[round(tr["x"], 1), round(tr["y"], 1), len(tr["times"]), round(tr["last"], 3), tr["rate"],
                                                   round(tr["x"] - EGO_FRONT_X, 2)] for tr in tracks][:8])) + chr(10))
            for tr in tracks:
                # confirmed on RECEIVED data at the observing camera's own rate: 3 detections within 3 frame periods
                # of the slowest camera that saw the track (images arrive 1 to 2 ticks late; multi-crop nodes run at
                # 10 to 15 Hz, so fixed 30 Hz slots penalised them a second time)
                win = 3.0 / tr["rate"] + 1e-6
                conf = len([x for x in tr["times"] if x >= tr["last"] - win + 1.0 / tr["rate"] - 1e-6]) >= 3 and t - tr["last"] <= win
                in_corr = abs(tr["y"]) <= CORRIDOR
                vy, y_pred = None, None
                if not in_corr and not a.no_predict and v > 0 and tr["x"] > EGO_FRONT_X:
                    h = [q for q in tr["hist"] if q[0] >= tr["last"] - PRED_WIN_S - 1e-6]
                    if len(h) >= 3 and h[-1][0] - h[0][0] >= 0.1 - 1e-6:
                        ts = np.array([q[0] for q in h])
                        ys = np.array([q[2] for q in h])
                        vy = float(np.polyfit(ts - ts.mean(), ys, 1)[0])
                        y_pred = tr["y"] + vy * (tr["x"] - EGO_FRONT_X) / v
                        lo, hi = min(tr["y"], y_pred), max(tr["y"], y_pred)
                        in_corr = lo <= CORRIDOR and hi >= -CORRIDOR
                if conf and in_corr and 0 < tr["x"] - EGO_FRONT_X <= stop_d and brake_cmd_t is None and v > 0:
                    brake_cmd_t = t
                    ftr.write(json.dumps(dict(t=round(t, 4), event="brake_command", track=[round(tr["x"], 2), round(tr["y"], 2)],
                                              predicted=y_pred is not None, vy=None if vy is None else round(vy, 2),
                                              y_pred=None if y_pred is None else round(y_pred, 2),
                                              range_front_m=round(tr["x"] - EGO_FRONT_X, 2), stop_d=round(stop_d, 2))) + "\n")
            # outcome
            bb = ego.bounding_box
            efp = footprint(etf.location.x, etf.location.y, etf.rotation.yaw, bb.extent.x * 2, bb.extent.y * 2)
            tbb = target.bounding_box
            tfp = footprint(ttf.location.x, ttf.location.y, ttf.rotation.yaw, max(tbb.extent.x * 2, 0.5), max(tbb.extent.y * 2, 0.5))
            if not collision and overlap(efp, tfp):
                collision, impact_v = True, v
            if v > 0 and abs(ty_e) <= CORRIDOR and tx_e > EGO_FRONT_X:
                min_ttc = min(min_ttc, (tx_e - EGO_FRONT_X) / v)
            fpos.write(json.dumps(dict(frame=frame, t=round(t, 5), v=round(v, 3), ego=tf_list(etf), target=tf_list(ttf),
                                       brake=brake_t is not None)) + "\n")
            if v == 0 and brake_t is not None:
                break
            if collision and k > 0 and t > (brake_t or t) + 1.0:
                break
        fpos.close()
        ftr.close()
        res = dict(scenario=sc["id"], params=sc["params"], seed=a.seed, arm=arm_name, layout_sha256=cc.layout_hash(a.arm),
                   git_commit=git_commit(), weather=a.weather, quality=a.quality, collision=collision,
                   impact_speed_kmh=None if impact_v is None else round(impact_v * 3.6, 2),
                   brake_command_t=brake_cmd_t, brake_onset_t=brake_t, min_ttc_s=None if math.isinf(min_ttc) else round(min_ttc, 3),
                   final_speed_kmh=round(v * 3.6, 2), constants=dict(latency_s=LATENCY_S, decel_ms2=DECEL, corridor_m=CORRIDOR, assoc_m=ASSOC_M,
                                                                     predict=not a.no_predict, pred_window_s=PRED_WIN_S),
                   wall_s=round(time.time() - t_wall, 1))
        json.dump(res, open(os.path.join(out, "outcome.json"), "w"), indent=1)
        print(json.dumps(res))
    finally:
        for x in spawned[::-1]:
            try:
                x.destroy()
            except Exception:
                pass
        cc.async_off(world)


if __name__ == "__main__":
    main()
