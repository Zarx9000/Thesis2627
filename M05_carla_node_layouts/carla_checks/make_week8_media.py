#!/usr/bin/env python3
"""
make_week8_media.py -- Readable stills and videos for the week-8 reply (setups REF, C, C90), from saved night-1 data.

Purpose: the night-1 videos are short, use internal names and show Cb; these versions are for a reader who has not
         seen the study: plain labels (REF 6 cameras / C 25 nodes / C90 35 nodes), a title card that says what is
         shown, slow motion around the event, and an end card with the measured outcome.
Inputs:  runs/night1/<cell>_s<seed>/<arm>/ (Tier 1: poses.jsonl with all actors, gt.jsonl, img/, detections)
         runs/night1/<cell>_s<seed>/metrics.json (first visibility, first confirmation, range)
         runs/night1/aeb/<cell>_s<seed>/<arm>/ (Tier 2: poses.jsonl ego + target, tracks.jsonl, outcome.json)
         town01_lanes.json (lane centre lines)
         ../reports/week8_logbook/videos/autoware_2_cameras_vs_lidar_only.mp4 (one frame for a still)
Outputs: ../reports/week8_logbook/media/ (git-ignored):
           braking_<n>_<cell>_s<seed>.mp4 + .png  Tier 2 top view, three setups side by side, half speed
           cameras_<n>_<cell>_s<seed>.mp4 + .png  Tier 1 camera views, three setups side by side, quarter speed
           scenario_<n>_<cell>.png                one still per mission: top view, REF camera, C90 node
           autoware_2_standing.png                REF vs no cameras while the pedestrian stands at the kerb
           facts.json                             every number written on the media, with its source file
Usage:   python carla_checks/make_week8_media.py        (venv of M03_offline_analysis; CPU only, no CARLA)
"""
import json
import math
import os
import shutil
import subprocess

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

import render_scenario_video as R

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
NIGHT = os.path.join(HERE, "runs", "night1")
OUT = os.path.join(STUDY, "reports", "week8_logbook", "media")
LANES = json.load(open(os.path.join(HERE, "town01_lanes.json")))["lanes"]
FONT = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
FONT_B = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))

# arm folder -> (label, short label, BGR colour as in the week-8 figures)
ARMS = [("REF_nuscenes", "REF: 6 cameras, central computer", "REF", (176, 114, 76)),
        ("C_mixed", "C: 25 camera nodes", "C", (82, 132, 221)),
        ("C90_mixed_native_sides", "C90: 35 camera nodes", "C90", (104, 168, 85))]
MISSIONS = [("1a", "S1_v_kmh50", "Scenario 1a: adult steps out from behind a parked van, car at 50 km/h"),
            ("1b", "S1_childTrue_v_kmh50", "Scenario 1b: child steps out from behind a parked van, car at 50 km/h"),
            ("2", "S1_extra_m2.5_v_kmh30_vanFalse", "Scenario 2: adult steps out between parked cars (no van), car at 30 km/h"),
            ("3", "SFP_v_kmh50", "Scenario 3: pedestrian crosses from the far side, unobstructed, car at 50 km/h"),
            ("4", "S2_v_kmh50", "Scenario 4: cyclist crosses from the right, car at 50 km/h"),
            ("5", "S2_farsideTrue_v_kmh50", "Scenario 5: cyclist crosses from the left, car at 50 km/h"),
            ("6", "S10_v_kmh50", "Scenario 6: stationary car in the lane, about 110 m ahead at the start, car at 50 km/h")]
TARGET_WORD = {"S1": "pedestrian", "SFP": "pedestrian", "S2": "cyclist", "S10": "car"}
EGO_HALF_L, EGO_HALF_W = 2.257, 1.0          # ego footprint around the actor origin (as render_scenario_video.py)
REAR_AXLE = 1.3992                           # run_aeb.py track frame: origin at the rear axle, y to the left
FACTS = {}


# ---------- drawing helpers ----------
def text(img, items):
    """items: (x, y, string, size, BGR colour, bold). Drawn with a TrueType font (cv2's font is hard to read)."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for x, y, s, size, col, bold in items:
        d.text((x, y), s, font=ImageFont.truetype(FONT_B if bold else FONT, size), fill=(col[2], col[1], col[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def view(ego, scale, cx, cy):
    return lambda x, y: R.world_to_view(x, y, ego, scale, cx, cy)


def draw_road(img, V, scale):
    for pts in LANES.values():
        p = np.array([V(a[0], a[1]) for a in pts], np.int32)
        cv2.polylines(img, [p], False, (78, 78, 84), max(1, int(pts[0][3] * scale * 0.97)))
    for pts in LANES.values():
        p = np.array([V(a[0], a[1]) for a in pts], np.int32)
        cv2.polylines(img, [p], False, (120, 120, 128), 1, cv2.LINE_AA)


def box(img, V, tf, L, W, col, filled=True):
    yaw = math.radians(tf[5])
    c = []
    for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        x = tf[0] + (sx * L / 2) * math.cos(yaw) - (sy * W / 2) * math.sin(yaw)
        y = tf[1] + (sx * L / 2) * math.sin(yaw) + (sy * W / 2) * math.cos(yaw)
        c.append(V(x, y))
    c = np.array(c, np.int32)
    cv2.fillPoly(img, [c], col) if filled else cv2.polylines(img, [c], True, col, 2, cv2.LINE_AA)
    return c.mean(0).astype(int)


def top_view(w, h, ego, actors, target_tf, scale, word, labels=True, ego_frac=0.80, tracks=None):
    """Ego-centred top view, heading up, everything to scale. actors: Tier 1 actor dict (static ones are used)."""
    img = np.full((h, w, 3), (36, 36, 40), np.uint8)
    cx, cy = w // 2, int(h * ego_frac)
    V = view(ego, scale, cx, cy)
    draw_road(img, V, scale)
    notes = []
    for name, a in actors.items():
        if name == "target":
            continue
        c = box(img, V, a["tf"], a["bbox"][0], a["bbox"][1], (150, 150, 150))
        if labels and name == "van":
            notes.append((c[0] + 14, c[1] - 10, "parked van", 15, (210, 210, 210), False))
    ta = actors["target"]
    if word == "car":
        c = box(img, V, target_tf, ta["bbox"][0], ta["bbox"][1], (0, 215, 255))
    else:
        c = V(target_tf[0], target_tf[1])
        cv2.circle(img, tuple(c), max(6, int(0.4 * scale)), (0, 215, 255), -1, cv2.LINE_AA)
    if labels:
        notes.append((c[0] + 12, c[1] - 22, word, 16, (0, 215, 255), True))
    if tracks:
        for x, y, n, *_ in tracks:                               # run_aeb.py frame: rear axle, y left
            fwd, left = x - REAR_AXLE, y
            px, py = int(cx - left * scale), int(cy - fwd * scale)
            cv2.rectangle(img, (px - 9, py - 9), (px + 9, py + 9), (0, 140, 255) if n >= 3 else (140, 140, 140), 2)
    cv2.rectangle(img, (int(cx - EGO_HALF_W * scale), int(cy - EGO_HALF_L * scale)),
                  (int(cx + EGO_HALF_W * scale), int(cy + EGO_HALF_L * scale)), (235, 235, 235), -1)
    return text(img, notes)


def encode(frames_iter, path, fps=30):
    """Pipe BGR frames into ffmpeg (H.264, yuv420p) so the file plays in a browser and on Drive."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    p = None
    for f in frames_iter:
        if p is None:
            h, w = f.shape[:2]
            p = subprocess.Popen([exe, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                                  "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", path],
                                 stdin=subprocess.PIPE)
        p.stdin.write(f.tobytes())
    if p is None:                                                  # no frames: nothing to write
        return
    p.stdin.close()
    p.wait()


def card(lines, w=1920, h=1080):
    img = np.full((h, w, 3), (24, 24, 26), np.uint8)
    y = 200
    items = []
    for s, size, col, bold in lines:
        items.append((120, y, s, size, col, bold))
        y += int(size * 1.6)
    return text(img, items)


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


# ---------- 1. braking (Tier 2) ----------
def braking(n, cell, seed, title):
    ep = f"{cell}_s{seed}"
    t1 = load_jsonl(os.path.join(NIGHT, ep, "REF_nuscenes", "poses.jsonl"))
    static = t1[0]["actors"]                                      # parked van / cars do not move
    word = TARGET_WORD[cell.split("_")[0]]
    runs = {}
    for arm, label, short, col in ARMS:
        d = os.path.join(NIGHT, "aeb", ep, arm)
        poses = load_jsonl(os.path.join(d, "poses.jsonl"))
        tracks = [r for r in load_jsonl(os.path.join(d, "tracks.jsonl")) if r.get("event") == "tracks"]
        out = json.load(open(os.path.join(d, "outcome.json")))
        last = poses[-1]
        tx, ty = last["target"][0], last["target"][1]
        e = last["ego"]
        yaw = math.radians(e[5])
        fwd = (tx - e[0]) * math.cos(yaw) + (ty - e[1]) * math.sin(yaw)
        right = -(tx - e[0]) * math.sin(yaw) + (ty - e[1]) * math.cos(yaw)
        # the track that triggered the brake, in world coordinates (run_aeb.py logs it in the ego frame of that moment)
        bc = next((r for r in load_jsonl(os.path.join(d, "tracks.jsonl")) if r.get("event") == "brake_command"), None)
        trig = None
        if bc:
            pb = min(poses, key=lambda p: abs(p["t"] - bc["t"]))
            eb, yb = pb["ego"], math.radians(pb["ego"][5])
            f_, r_ = bc["track"][0] - REAR_AXLE, -bc["track"][1]
            wx = eb[0] + f_ * math.cos(yb) - r_ * math.sin(yb)
            wy = eb[1] + f_ * math.sin(yb) + r_ * math.cos(yb)
            trig = dict(t=bc["t"], xy=(wx, wy), dist=math.hypot(wx - pb["target"][0], wy - pb["target"][1]))
        runs[arm] = dict(poses=poses, tracks=tracks, out=out, gap=fwd - EGO_HALF_L, lat=right, trig=trig)
    t_walk = next(p["t"] for p in runs["REF_nuscenes"]["poses"]
                  if math.hypot(p["target"][0] - runs["REF_nuscenes"]["poses"][0]["target"][0],
                                p["target"][1] - runs["REF_nuscenes"]["poses"][0]["target"][1]) > 0.05)
    t_end = max(r["poses"][-1]["t"] for r in runs.values())
    t0 = max(0.0, t_walk - 1.5)
    res = {}
    for arm, label, short, col in ARMS:
        o = runs[arm]["out"]
        res[short] = dict(collision=o["collision"], impact_kmh=o["impact_speed_kmh"],
                          brake_command_s_after_step_out=round(o["brake_command_t"] - t_walk, 2) if o["brake_command_t"] is not None else None,
                          stop_gap_m=None if o["collision"] else round(runs[arm]["gap"], 1),
                          target_lateral_at_end_m=round(runs[arm]["lat"], 1),
                          trigger_track_to_target_m=round(runs[arm]["trig"]["dist"], 1) if runs[arm]["trig"] else None)
    FACTS[f"braking_{n}_s{seed}"] = dict(source=f"carla_checks/runs/night1/aeb/{ep}/<arm>/outcome.json, poses.jsonl",
                                         step_out_t_s=round(t_walk, 2), setups=res)

    def outcome_txt(short):
        r = res[short]
        return (f"COLLISION at {r['impact_kmh']:.0f} km/h" if r["collision"]
                else f"stopped, {r['stop_gap_m']:.1f} m before the {word}")

    PW, PH, SC = 640, 900, 16.0

    def frame(t, final=False):
        img = np.full((1080, 1920, 3), (16, 16, 18), np.uint8)
        items = [(16, 10, f"{title}   (run {seed + 1} of 2)", 26, (240, 240, 240), True),
                 (16, 48, "Top view to scale, half speed. Same simple braking rule for all three; only the cameras differ.  "
                          "Orange square = object the setup has confirmed (3 detections in a row).", 18, (190, 190, 190), False)]
        for i, (arm, label, short, col) in enumerate(ARMS):
            r = runs[arm]
            k = min(len(r["poses"]) - 1, max(0, int(round(t / (1 / 60.0)))))
            p = r["poses"][k]
            tr = None
            for x in r["tracks"]:
                if x["t"] <= p["t"]:
                    tr = x
            panel = top_view(PW, PH, p["ego"], static, p["target"], SC, word, tracks=tr["tracks"] if tr else None)
            v = p["v"] * 3.6
            brake = p.get("brake")
            it = [(14, 12, label, 22, col, True),
                  (14, 46, f"{v:4.0f} km/h", 34, (200, 255, 200) if not brake else (80, 80, 255), True)]
            g = r["trig"]
            if g and p["t"] >= g["t"] - 1e-6:                     # mark the object that triggered the brake
                V = view(p["ego"], SC, PW // 2, int(PH * 0.80))
                c = V(*g["xy"])
                cv2.circle(panel, tuple(c), 22, (60, 60, 255), 3, cv2.LINE_AA)
                it.append((min(c[0] + 26, PW - 250), c[1] - 12, "brake triggered here", 17, (90, 90, 255), True))
                it.append((min(c[0] + 26, PW - 250), c[1] + 8, f"{g['dist']:.1f} m from the {word}", 17, (90, 90, 255), False))
            if brake:
                it.append((200, 52, "BRAKING", 26, (80, 80, 255), True))
            if final or k >= len(r["poses"]) - 1:
                it.append((14, 96, outcome_txt(short), 24, (80, 80, 255) if r["out"]["collision"] else (120, 230, 120), True))
            panel = text(panel, it)
            img[100:100 + PH, i * PW:(i + 1) * PW] = panel
            if i:
                cv2.line(img, (i * PW, 100), (i * PW, 100 + PH), (16, 16, 18), 4)
        items.append((16, 1040, f"t = {t - t_walk:+.2f} s from the moment the {word} starts walking", 20, (0, 200, 255), False))
        return text(img, items)

    intro = card([(title, 44, (240, 240, 240), True),
                  ("Emergency-braking test in CARLA (not Autoware), one run.", 30, (220, 220, 220), False),
                  ("Three camera setups drive the same scripted scene. Each brakes with the same simple rule:", 30, (220, 220, 220), False),
                  ("brake at 6 m/s^2, 0.5 s after a confirmed object is predicted to enter the car's path.", 30, (220, 220, 220), False),
                  ("Shown from above, to scale, at half speed. Yellow = the " + word + ", grey = parked vehicles,", 30, (220, 220, 220), False),
                  ("white = our car, orange square = object confirmed by that camera setup,", 30, (220, 220, 220), False),
                  ("red ring = the object that triggered the brake.", 30, (220, 220, 220), False),
                  ("Watch where the red ring appears: not every brake was triggered by the " + word + ".", 26, (0, 200, 255), False)])

    def trig_txt(arm):
        g = runs[arm]["trig"]
        return "no brake" if g is None else f"brake triggered {g['dist']:.1f} m from the {word}"
    endc = card([("Outcome of this run", 44, (240, 240, 240), True)]
                + [(f"{label}:  {outcome_txt(short)}  ({trig_txt(arm)})", 30, col, True) for arm, label, short, col in ARMS]
                + [("A brake triggered metres away from the " + word + " is a false trigger: the simple tracker", 26, (0, 200, 255), False),
                   ("predicted a parked vehicle to cross the road. So this test does not yet show which", 26, (0, 200, 255), False),
                   ("camera setup avoids the collision.", 26, (0, 200, 255), False)])

    def frames():
        for _ in range(150):
            yield intro
        t = t0
        while t <= t_end + 1e-6:
            yield frame(t)
            t += 1 / 60.0                                          # 60 Hz ticks at 30 fps = half speed
        last = frame(t_end, final=True)
        for _ in range(90):
            yield last
        for _ in range(150):
            yield endc

    name = f"braking_{n}_{cell}_s{seed}"
    encode(frames(), os.path.join(OUT, name + ".mp4"))
    # still: the moment the first setup collides (or the end)
    hits = [r["poses"][-1]["t"] for r in runs.values() if r["out"]["collision"]]
    cv2.imwrite(os.path.join(OUT, name + ".png"), frame(min(hits) if hits else t_end, final=True))
    print("written", name, json.dumps(res))


# ---------- 2. camera views (Tier 1) ----------
def load_tier1(cell, seed):
    arms, met = R.load_episode(os.path.join(NIGHT, f"{cell}_s{seed}"))
    by = {a["meta"]["arm"]: a for a in arms}
    for a in by.values():                                          # gt time = pose time + offset (other clock)
        g0 = min((g for rows in a["gt"].values() for g in rows), key=lambda g: g["frame"])
        a["t_off"] = g0["t"] - a["poses"][g0["frame"]]["t"]
    for arm, a in by.items():
        key = arm + ("_det1280" if arm.startswith("REF") else "")
        tc = met["arms"][key]["target"]["first_confirm_t"] if key in met["arms"] else None
        a["confirm_tau"] = None if tc is None else tc - a["t_off"]
        a["range"] = met["arms"][key]["target"]["range_at_confirm_m"] if key in met["arms"] else None
        a["vis_tau"] = min((o[0] - a["t_off"] for o in a["obs"]["target"] if o[2]), default=None)
    return by, met


def cam_image(a, tau, w, h):
    """Best view of the target for this arm at scenario time tau (pose clock, the same for every arm; each arm's
    gt / metrics times run on its own simulation clock, offset t_off): image and GT box (green detected / red missed)."""
    cam, g = R.best_camera(a, tau + a["t_off"])
    im = cv2.imread(os.path.join(a["dir"], "img", cam, f"{g['frame']}.jpg"))
    canvas = np.full((h, w, 3), (20, 20, 20), np.uint8)
    if im is None:
        return canvas, cam, None, g["frame"]
    s = min(w / im.shape[1], h / im.shape[0])
    rim = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_NEAREST if s > 1.5 else cv2.INTER_AREA)
    ox, oy = (w - rim.shape[1]) // 2, (h - rim.shape[0]) // 2
    canvas[oy:oy + rim.shape[0], ox:ox + rim.shape[1]] = rim
    dets = a["det"].get((cam, g["frame"]), [])
    tid = str(a["meta"]["target_carla_ids"]["target"])
    gb = g["boxes"].get(tid)
    hit = None
    if gb:
        hit = any(R.M.iou(b[:4], gb[:4]) >= 0.3 for b in dets)
        cv2.rectangle(canvas, (int(ox + gb[0] * s) - 3, int(oy + gb[1] * s) - 3), (int(ox + gb[2] * s) + 3, int(oy + gb[3] * s) + 3),
                      (60, 220, 60) if hit else (60, 60, 240), 3)
    return canvas, cam, hit, g["frame"]


def cam_label(a, cam):
    c = next(c for c in a["meta"]["cameras"] if c["name"] == cam)
    return f"{c['fov']:.0f} deg camera" + ("" if a["meta"]["arm"].startswith("REF") else f", {c['net'][0]}x{c['net'][1]} px input")


def cameras(n, cell, seed, title):
    """All times on the scenario clock tau (pose time, identical for every arm)."""
    by, met = load_tier1(cell, seed)
    word = TARGET_WORD[cell.split("_")[0]]
    tvis = min(by[a]["vis_tau"] for a, _, _, _ in ARMS if by[a]["vis_tau"] is not None)   # first moment any setup sees it
    FACTS[f"cameras_{n}_s{seed}"] = dict(source=f"carla_checks/runs/night1/{cell}_s{seed}/<arm>/gt.jsonl, poses.jsonl, metrics.json",
                                         note="times on the scenario clock (pose time); metrics.json times are per-arm clocks",
                                         first_visible_tau=round(tvis, 2),
                                         confirm={s: (None if by[a]["confirm_tau"] is None else
                                                      dict(t_after_first_visible_s=round(by[a]["confirm_tau"] - tvis, 2),
                                                           range_m=round(by[a]["range"], 1))) for a, _, s, _ in ARMS})
    base = by["REF_nuscenes"]
    t0, t1 = tvis - 1.0, max(base["poses"][f]["t"] for f in base["poses"])
    PW, IH = 640, 520

    def frame(t):
        img = np.full((1080, 1920, 3), (16, 16, 18), np.uint8)
        items = [(16, 10, f"{title}   (run {seed + 1} of 2)", 26, (240, 240, 240), True),
                 (16, 48, f"What each setup sees, quarter speed. Per setup the camera with the best view of the {word}. "
                          f"Box: green = detected by YOLO11n in this frame, red = visible but missed.", 18, (190, 190, 190), False)]
        for i, (arm, label, short, col) in enumerate(ARMS):
            a = by[arm]
            im, cam, hit, f = cam_image(a, t, PW - 8, IH)
            img[96:96 + IH, i * PW + 4:i * PW + 4 + PW - 8] = im
            items.append((i * PW + 10, 96 + IH + 6, label, 22, col, True))
            items.append((i * PW + 10, 96 + IH + 36, cam_label(a, cam), 17, (200, 200, 200), False))
            if a["confirm_tau"] is not None and t >= a["confirm_tau"]:
                items.append((i * PW + 10, 96 + IH + 62, f"confirmed at {a['range']:.1f} m", 22, (120, 230, 120), True))
        fr = min(base["poses"], key=lambda k: abs(base["poses"][k]["t"] - t))
        p = base["poses"][fr]
        img[740:1040, 1340:1900] = top_view(560, 300, p["ego"], p["actors"], p["actors"]["target"]["tf"], 9.0, word, ego_frac=0.85)
        x0, x1 = 16, 1300
        X = lambda tt: int(x0 + 150 + (x1 - x0 - 150) * (tt - t0) / (t1 - t0))      # noqa: E731
        for i, (arm, label, short, col) in enumerate(ARMS):
            a = by[arm]
            y = 790 + i * 70
            items.append((x0, y + 8, short, 22, col, True))
            st = {}
            for tt, cam, vis, hit, *_ in a["obs"]["target"]:
                tt -= a["t_off"]
                if vis and t0 <= tt <= t1:
                    k = int(round(tt * 30))
                    st[k] = st.get(k, False) or hit
            for k, h in st.items():
                cv2.rectangle(img, (X(k / 30), y + 6), (max(X((k + 1) / 30) - 1, X(k / 30) + 1), y + 44), col if h else (90, 90, 90), -1)
            if a["confirm_tau"] is not None:
                cv2.line(img, (X(a["confirm_tau"]), y), (X(a["confirm_tau"]), y + 50), (255, 255, 255), 3)
        cv2.line(img, (X(t), 770), (X(t), 1010), (0, 200, 255), 2)
        items.append((x0 + 150, 750, f"grey = {word} visible to the setup but not detected, colour = detected, white line = confirmed "
                                     f"(3 in a row);  t = {t - tvis:+.2f} s from first visibility", 16, (190, 190, 190), False))
        items.append((1340, 712, "top view (our car white, " + word + " yellow)", 16, (190, 190, 190), False))
        return text(img, items)

    intro = card([(title, 44, (240, 240, 240), True),
                  ("Detection test in CARLA (cameras only), one run. The car drives on without braking.", 30, (220, 220, 220), False),
                  ("Left to right: the reference 6-camera setup, C (25 nodes) and C90 (35 nodes).", 30, (220, 220, 220), False),
                  ("Each panel shows that setup's camera with the best view of the " + word + ".", 30, (220, 220, 220), False),
                  ("A setup 'confirms' the " + word + " after detections in 3 frames in a row.", 30, (220, 220, 220), False),
                  ("Detector: YOLO11n, the same for all; nodes are emulated on a PC.", 26, (0, 200, 255), False)])
    endc = card([("Distance to the " + word + " at confirmation, this run", 44, (240, 240, 240), True)]
                + [(f"{label}:  " + ("not confirmed" if by[arm]["range"] is None else f"{by[arm]['range']:.1f} m"), 34, col, True)
                   for arm, label, short, col in ARMS])

    def frames():
        for _ in range(150):
            yield intro
        t = t0
        while t <= t1:
            f = frame(t)
            for _ in range(4):                                     # 30 Hz images at 30 fps, each 4 times = quarter speed
                yield f
            t += 1 / 30.0
        for _ in range(150):
            yield endc

    name = f"cameras_{n}_{cell}_s{seed}"
    encode(frames(), os.path.join(OUT, name + ".mp4"))
    tc = max((by[a]["confirm_tau"] for a, _, _, _ in ARMS if by[a]["confirm_tau"] is not None), default=t1)   # still: all confirmed
    cv2.imwrite(os.path.join(OUT, name + ".png"), frame(tc + 0.02))
    print("written", name, json.dumps(FACTS[f"cameras_{n}_s{seed}"]["confirm"]))


# ---------- 3. one still per mission ----------
def mission_still(n, cell, title):
    by, met = load_tier1(cell, 0)
    word = TARGET_WORD[cell.split("_")[0]]
    tvis = min(by[a]["vis_tau"] for a, _, _, _ in ARMS if by[a]["vis_tau"] is not None)
    tc = min(by[a]["confirm_tau"] for a, _, _, _ in ARMS if by[a]["confirm_tau"] is not None)
    t = tc + 0.02                                                   # first moment REF and C90 both detect the target
    for k in range(0, 90):
        tt = tc + k / 30.0
        if all(cam_image(by[a], tt, 64, 48)[2] for a in ("REF_nuscenes", "C90_mixed_native_sides")):
            t = tt
            break
    img = np.full((620, 1920, 3), (16, 16, 18), np.uint8)
    base = by["REF_nuscenes"]
    fr = min(base["poses"], key=lambda k: abs(base["poses"][k]["t"] - t))
    p = base["poses"][fr]
    rng = max(by[a]["range"] for a, _, _, _ in ARMS if by[a]["range"] is not None)
    sc = 520 * 0.8 / max(rng + 8, 20)                               # fit the target in the view
    img[70:600, 10:470] = top_view(460, 530, p["ego"], p["actors"], p["actors"]["target"]["tf"], sc, word, ego_frac=0.88)
    items = [(16, 10, title, 26, (240, 240, 240), True),
             (16, 44, f"Run 1, first moment both REF and C90 detect the {word} ({t - tvis:.1f} s after it first became visible). "
                      f"Box: green = detected in this frame, red = visible but missed.", 17, (190, 190, 190), False)]
    for j, (arm, w) in enumerate((("REF_nuscenes", 820), ("C90_mixed_native_sides", 580))):
        a = by[arm]
        im, cam, hit, f = cam_image(a, t, w, 480)
        x = 490 + j * 840
        img[80:560, x:x + w] = im
        lab = {"REF_nuscenes": "REF: 6 cameras", "C90_mixed_native_sides": "C90: 35 nodes"}[arm]
        col = next(c for ar, l, s, c in ARMS if ar == arm)
        items.append((x, 566, f"{lab}  ({cam_label(a, cam)})", 18, col, True))
    items.append((20, 600 - 4, "top view: our car white, " + word + " yellow", 14, (170, 170, 170), False))
    img = text(img, items)
    cv2.imwrite(os.path.join(OUT, f"scenario_{n}_{cell}.png"), img)
    FACTS[f"scenario_{n}"] = dict(source=f"carla_checks/runs/night1/{cell}_s0/", still_tau=round(t, 2),
                                  confirm_range_m={s: None if by[a]["range"] is None else round(by[a]["range"], 1)
                                                   for a, _, s, _ in ARMS})
    print("written scenario", n)


# ---------- 4. Autoware still ----------
def autoware_still(t_s):
    src = os.path.join(STUDY, "reports", "week8_logbook", "videos", "autoware_2_cameras_vs_lidar_only.mp4")
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_POS_MSEC, t_s * 1000)
    ok, f = cap.read()
    if ok:
        cv2.imwrite(os.path.join(OUT, "autoware_2_standing.png"), f)
        print("written autoware still at", t_s, "s")


if __name__ == "__main__":
    import sys
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1:] or ["braking", "cameras", "missions", "autoware"]
    if "braking" in what:
        braking("1a", "S1_v_kmh50", 1, "Scenario 1a: adult steps out from behind a parked van, car at 50 km/h")
        braking("1b", "S1_childTrue_v_kmh50", 0, "Scenario 1b: child steps out from behind a parked van, car at 50 km/h")
    if "cameras" in what:
        cameras("1a", "S1_v_kmh50", 1, "Scenario 1a: adult steps out from behind a parked van, car at 50 km/h")
    if "missions" in what:
        for n, cell, title in MISSIONS:
            mission_still(n, cell, title)
    if "autoware" in what:
        autoware_still(13.0)
    fp = os.path.join(OUT, "facts.json")
    old = json.load(open(fp)) if os.path.exists(fp) else {}
    old.update(FACTS)
    json.dump(old, open(fp, "w"), indent=1)
    print("written to", OUT)
