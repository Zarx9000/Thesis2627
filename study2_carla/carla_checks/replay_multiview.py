#!/usr/bin/env python3
"""
replay_multiview.py -- multi-camera video of a recorded Tier 3 episode (CARLA recorder log, bridge 'carla_log').

The episode is replayed on a fresh CARLA (synchronous, 0.05 s ticks as recorded) and the cameras of any layout are
attached to the replayed ego, rendered exactly as in Tier 1 (cc.camera_specs: crop sizes, equisolid remap of wide
nodes). So node layouts, which drive on emulated ROIs in the loop, get their real camera views in the video.

Frame 1920x1080:
    top left    chase view (960x540)
    top right   FOCUS: the (up to 4) cameras that see the scenario target best right now (target nearest the image
                centre, larger image first), enlarged, target box in yellow; if no camera sees it, the 4 forward-most
    bottom      ALL cameras as tiles in azimuth order (left rear -> front -> right rear); tiles that see the target
                have a yellow frame, the focus tiles a white one
    header      run, layout + SHA-256 (short), episode, replay time, ego speed, distance to the target
Output: <run_dir>/video_multiview_<layout>.mp4 (20 fps = real time).

    python carla_checks/replay_multiview.py carla_autoware/results/raw/<run_id> [--layout C90_mixed_native_sides]
        [--start-before-trigger 6 --after 15 | --full] [--quality Low]
"""
import argparse
import json
import math
import os
import queue

import cv2
import numpy as np

import cc

W, H = 1920, 1080
YEL, WHITE = (0, 230, 255), (255, 255, 255)


def lbl(img, text, org, scale=0.5, col=WHITE):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (org[0] - 2, org[1] - th - 4), (org[0] + tw + 2, org[1] + 4), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def fit(img, w, h):
    """Letterbox img into w x h."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    r = cv2.resize(img, (max(1, int(iw * s)), max(1, int(ih * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out, s, x0, y0


def target_box(sp, cam, actor):
    pts = [cc.lens_point(sp, cam, v) for v in actor.bounding_box.get_world_vertices(actor.get_transform())]
    pts = [p for p in pts if p is not None]
    if len(pts) < 8:
        return None
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    Wn, Hn = sp["net"]
    b = (max(0, min(us)), max(0, min(vs)), min(Wn, max(us)), min(Hn, max(vs)))
    return b if b[2] - b[0] > 1 and b[3] - b[1] > 1 else None


def main():
    import carla
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--layout", default=None, help="camera layout to attach (default: the run's own layout)")
    ap.add_argument("--start-before-trigger", type=float, default=6.0)
    ap.add_argument("--after", type=float, default=15.0)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--quality", default="Low")
    a = ap.parse_args()
    run = os.path.abspath(a.run_dir)
    cfg = json.load(open(os.path.join(run, "config.json")))
    ep = json.load(open(os.path.join(run, "episode.json"))) if os.path.exists(os.path.join(run, "episode.json")) else None
    layout = a.layout or cfg.get("layout", "REF_nuscenes")
    log = os.path.join(run, "carla.log").replace("\\", "/")
    cc.restart_carla(a.quality)
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(120.0)
    info = client.show_recorder_file_info(log, False)
    dur = float(info.strip().splitlines()[-1].split(":")[-1].strip().split()[0]) if "Duration" in info else 600.0
    world = client.get_world()
    if not world.get_map().name.endswith("Town01"):
        world = client.load_world("Town01")
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    world.apply_settings(s)
    # trigger time in replay seconds: the bridge's event sim_time is game time; the recorder starts at the end of
    # the world setup, game time ~0, so replay time ~ game time (checked against the trigger actor starting to move)
    t_trig = None
    if os.path.exists(os.path.join(run, "events.jsonl")):
        for line in open(os.path.join(run, "events.jsonl")):
            e = json.loads(line)
            if e.get("type") == "episode_trigger":
                t_trig = e["sim_time"]
                break
    if a.full or t_trig is None:
        t0, t1 = 0.0, dur
    else:
        t0, t1 = max(0.0, t_trig - a.start_before_trigger), min(dur, t_trig + a.after)
    client.replay_file(log, t0, t1 - t0, 0, False)
    world.tick()
    world.tick()
    ego = next((x for x in world.get_actors().filter("vehicle.*") if x.attributes.get("role_name") == "ego_vehicle"), None)
    if ego is None:
        raise SystemExit("replayed ego (role_name ego_vehicle) not found")
    tgt_bp = next((x["bp"] for x in ep["actors"] if x["id"] in ep.get("targets", [])), None) if ep else None
    target = None
    if tgt_bp:
        cands = [x for x in world.get_actors() if x.type_id == tgt_bp]
        if ep.get("conflict") and cands:
            cx, cy = ep["conflict"]
            target = min(cands, key=lambda x: math.hypot(x.get_location().x - cx, x.get_location().y - cy))
        elif cands:
            target = cands[0]
    specs = cc.camera_specs(layout)
    for sp in specs:
        sp["rate"] = 20.0                                        # every replay tick (0.05 s)
    cams = cc.attach_cameras(world, ego, specs, kinds=("rgb",))
    lib = world.get_blueprint_library()
    cb = lib.find("sensor.camera.rgb")
    cb.set_attribute("image_size_x", "960")
    cb.set_attribute("image_size_y", "540")
    cb.set_attribute("fov", "90")
    chase = world.spawn_actor(cb, carla.Transform(carla.Location(x=-7.5, z=3.2), carla.Rotation(pitch=-14)), attach_to=ego)
    cq = queue.Queue()
    chase.listen(cq.put)
    order = sorted(range(len(specs)), key=lambda i: ((specs[i]["pose_ego"][5] + 180) % 360))   # rear-left .. front .. rear-right
    n = len(specs)
    rows = 1 if n <= 6 else 3
    cols = math.ceil(n / rows)
    tw = min(W // cols, 320 if n <= 6 else 200)
    th = int(tw * 9 / 16) if n <= 6 else tw
    sha = cc.layout_hash(layout)
    out = os.path.join(run, f"video_multiview_{layout}.mp4")
    raw = out.replace(".mp4", "_raw.mp4")
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
    prev, n_frames = None, 0
    try:
        last, last_chase, prev_focus = {}, None, []

        def frame_of(q, fid):
            """The image of world frame fid (images can arrive a tick late; waiting keeps every tile current --
            the first version drained the queues without waiting and showed one-frame dark flashes)."""
            img = None
            while True:
                try:
                    x = q.get(timeout=2.0)
                except queue.Empty:
                    return img
                img = x
                if x.frame >= fid:
                    return img

        for k in range(int((t1 - t0) / 0.05)):
            fid = world.tick()
            for sp, kind, actor, q in cams:
                img = frame_of(q, fid)
                if img is not None:
                    last[sp["name"]] = cv2.cvtColor(cc.postprocess(sp, cc.to_array(img)), cv2.COLOR_RGB2BGR)
            imgs = last
            ci = frame_of(cq, fid)
            if ci is not None:
                last_chase = np.frombuffer(ci.raw_data, np.uint8).reshape(540, 960, 4)[:, :, :3].copy()
            frame = np.full((H, W, 3), 12, np.uint8)
            if last_chase is not None:
                frame[0:540, 0:960] = last_chase
            et = ego.get_transform()
            v = 0.0 if prev is None else et.location.distance(prev) / 0.05
            prev = et.location
            # which cameras see the target, and how well
            # a camera "sees" the target when the target's centre projects into the crop and a ray from the camera to
            # the target (25 / 50 / 85 % of its height) reaches the target first (ego body and unlabelled geometry
            # skipped, as in node_roi_emulator.visible_share). Ranked by the visible target height in the crop
            # (clipped to the crop) times the clear-ray share, so a close, unoccluded, well-framed view comes first.
            seen = {}
            if target is not None:
                ttf = target.get_transform()
                verts = target.bounding_box.get_world_vertices(ttf)
                tc = carla.Location(sum(p.x for p in verts) / 8, sum(p.y for p in verts) / 8, 0.0)
                zlo, zhi = min(p.z for p in verts), max(p.z for p in verts)
                ego_bb = carla.BoundingBox(ego.bounding_box.location, ego.bounding_box.extent + carla.Vector3D(0.3, 0.3, 0.3))
                tgt_bb = carla.BoundingBox(target.bounding_box.location, target.bounding_box.extent + carla.Vector3D(0.3, 0.3, 0.3))
                vis_cache = {}
                for sp, kind, actor, q in cams:
                    Wn, Hn = sp["net"]
                    c = cc.lens_point(sp, actor, carla.Location(tc.x, tc.y, (zlo + zhi) / 2))
                    if c is None or not (0 <= c[0] < Wn and 0 <= c[1] < Hn):
                        continue
                    b = target_box(sp, actor, target)
                    if b is None:
                        continue
                    key = sp["pod"]
                    if key not in vis_cache:
                        cl = actor.get_location()
                        clear = 0
                        for f in (0.25, 0.5, 0.85):
                            hits = world.cast_ray(cl, carla.Location(tc.x, tc.y, zlo + f * (zhi - zlo)))
                            first = next((h.location for h in hits if not ego_bb.contains(h.location, et)
                                          and (h.label != carla.CityObjectLabel.NONE or tgt_bb.contains(h.location, ttf))), None)
                            clear += first is None or tgt_bb.contains(first, ttf)
                        vis_cache[key] = clear / 3.0
                    vis = vis_cache[key]
                    if vis <= 0:
                        continue
                    hpx = (b[3] - b[1]) / Hn                     # visible height as a share of the crop
                    seen[sp["name"]] = (b, -(min(hpx, 0.9) * vis))
            ranked = [nm for nm, _ in sorted(seen.items(), key=lambda kv: kv[1][1])]
            # hysteresis: a camera stays in its focus slot while it still sees the target (no jumping between
            # near-equal views); free slots go to the best-ranked new ones
            keep = [nm for nm in prev_focus if nm in seen]
            focus = (keep + [nm for nm in ranked if nm not in keep])[:4]
            slots = [nm if nm in focus else None for nm in prev_focus] + [None] * 4
            for nm in focus:
                if nm not in slots:
                    slots[slots.index(None)] = nm
            focus_slots = slots[:4]
            prev_focus = [nm for nm in focus_slots if nm]
            if not focus:
                focus = [specs[i]["name"] for i in sorted(range(n), key=lambda i: abs(((specs[i]["pose_ego"][5] + 180) % 360) - 180))[:4]]
                focus_slots = focus
            for j, nm in enumerate(focus_slots):
                if nm is None:
                    continue
                sp = next(x for x in specs if x["name"] == nm)
                if nm not in imgs:
                    continue
                img = imgs[nm].copy()
                if nm in seen:
                    b = seen[nm][0]
                    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), YEL, max(1, img.shape[1] // 256))
                tile, sc, x0, y0 = fit(img, 480, 270)
                r, c = divmod(j, 2)
                frame[r * 270:(r + 1) * 270, 960 + c * 480:960 + (c + 1) * 480] = tile
                lbl(frame, f"{nm} ({sp['tier']}, {sp['net'][0]}x{sp['net'][1]}, {sp['fov']:.0f} deg)", (965 + c * 480, 18 + r * 270), 0.42,
                    YEL if nm in seen else WHITE)
            for j, i in enumerate(order):
                sp = specs[i]
                r, c = divmod(j, cols)
                x0, y0 = c * tw, 560 + r * (th + 4)
                if sp["name"] in imgs:
                    tile, _, _, _ = fit(imgs[sp["name"]], tw - 2, th)
                    frame[y0:y0 + th, x0:x0 + tw - 2] = tile
                col = YEL if sp["name"] in seen else (WHITE if sp["name"] in focus else (60, 60, 60))
                cv2.rectangle(frame, (x0, y0), (x0 + tw - 3, y0 + th - 1), col, 2 if col != (60, 60, 60) else 1)
                cv2.putText(frame, sp["name"][-14:], (x0 + 3, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, WHITE, 1, cv2.LINE_AA)
            dist = target.get_location().distance(et.location) if target is not None else float("nan")
            lbl(frame, f"{cfg['id']} | drove with {cfg['mode']} ({cfg.get('layout')}) | cameras shown: {layout} sha {sha} | "
                       f"{ep['id'] + ' ' + json.dumps(ep['params']) if ep else ''}", (8, 20), 0.45)
            lbl(frame, f"replay t {t0 + k * 0.05:6.2f} s   ego {v * 3.6:5.1f} km/h   target {dist:5.1f} m   "
                       f"cameras seeing the target: {len(seen)} of {n}", (8, 44), 0.5, YEL if seen else WHITE)
            lbl(frame, "CHASE", (8, 532), 0.45)
            lbl(frame, "FOCUS: cameras that see the target best", (965, 536), 0.45, YEL)
            lbl(frame, "ALL CAMERAS (azimuth order, rear-left -> front -> rear-right; yellow = sees the target)", (8, 556), 0.45)
            vw.write(frame)
            n_frames += 1
    finally:
        vw.release()
        for sp, kind, actor, q in cams:
            actor.destroy()
        chase.destroy()
        client.stop_replayer(False)
        cc.async_off(world)
    try:
        import imageio_ffmpeg
        os.system(f'"{imageio_ffmpeg.get_ffmpeg_exe()}" -loglevel error -y -i "{raw}" -c:v libx264 -pix_fmt yuv420p -crf 24 "{out}"')
        os.remove(raw)
    except ImportError:
        os.replace(raw, out)
    print(out, n_frames, "frames")


if __name__ == "__main__":
    main()
