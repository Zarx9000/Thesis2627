#!/usr/bin/env python3
"""
render_scenario_video.py -- Side-by-side video of one Tier 1 episode across arms, linked to the exact setup.

Frame (1920 x 1080, real-time speed at 30 fps):
    header     scenario, parameters, seed, weather, CARLA quality, git commit; per arm its layout SHA-256 (short)
    top view   Town01 lanes, ego, all scripted actors (true size), the arms' FOV wedges (thin, per arm colour),
               the requirement distance ring around the target, ego-centred, heading up
    arm panels for each arm the camera that sees the target best at that moment (largest visible GT box), with the
               GT box (green = detected, red = missed), all detections (yellow), camera name and tier
    timelines  per arm: slots where the target is visible (grey) / detected (arm colour), first confirmation (|),
               first physical visibility (white dashed), the current time
Outputs in the episode folder: video_full.mp4 and video_highlight.mp4 (from 2 s before the first event to 2 s
after the last: first physical visibility, each arm's first confirmation).

    python carla_checks/render_scenario_video.py carla_checks/runs/<run>/<episode>
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np

import cc
import layout_io
import metrics as M

W, H = 1920, 1080
COLORS = [(80, 160, 255), (60, 200, 90), (230, 140, 40), (200, 90, 220), (90, 220, 220)]   # BGR per arm
LANES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "town01_lanes.json")))["lanes"]


def load_episode(ep):
    arms = []
    for m in sorted(glob.glob(os.path.join(ep, "*", "meta.json"))):
        d = os.path.dirname(m)
        meta = json.load(open(m))
        st = "det1280" if meta["arm"].startswith("REF") else "det"
        if not os.path.exists(os.path.join(d, f"detections_{st}.jsonl")):
            continue
        kinds = {t: ("person" if meta["scenario"] in ("S1", "S6", "S7", "SFP")        # same groups as metrics.py
                     else "rider" if meta["scenario"] == "S2" else "vehicle") for t in meta["targets"]}
        meta, obs, fp, n = M.score_arm(d, st, kinds)
        poses = {r["frame"]: r for r in map(json.loads, open(os.path.join(d, "poses.jsonl")))}
        gt = {}
        for g in map(json.loads, open(os.path.join(d, "gt.jsonl"))):
            gt.setdefault(g["camera"], []).append(g)
        for v in gt.values():
            v.sort(key=lambda g: g["t"])
        det = {(r["camera"], r["frame"]): r["boxes"] for r in map(json.loads, open(os.path.join(d, f"detections_{st}.jsonl")))}
        lay = layout_io.load(os.path.join(cc.LAYOUTS, f"{meta['arm']}.yaml"))
        arms.append(dict(dir=d, meta=meta, obs=obs, poses=poses, gt=gt, det=det, lay=lay, rate=max(c["rate"] for c in meta["cameras"])))
    met = json.load(open(os.path.join(ep, "metrics.json"))) if os.path.exists(os.path.join(ep, "metrics.json")) else None
    return arms, met


def world_to_view(px, py, ego, scale, cx, cy):
    ex, ey, yaw = ego[0], ego[1], math.radians(ego[5])
    dx, dy = px - ex, py - ey
    fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
    right = -dx * math.sin(yaw) + dy * math.cos(yaw)          # CARLA y is to the right
    return int(cx + right * scale), int(cy - fwd * scale)


def draw_top(full, x0, y0, w, h, arms, t, scale=7.0):
    img = np.full((h, w, 3), (32, 32, 36), np.uint8)          # own canvas: nothing is drawn outside the panel
    x0_full, y0_full = x0, y0
    x0, y0 = 0, 0
    base = arms[0]
    frames = sorted(base["poses"])
    f = min(frames, key=lambda k: abs(base["poses"][k]["t"] - t))
    pose = base["poses"][f]
    ego = pose["ego"]
    cx, cy = x0 + w // 2, y0 + int(h * 0.62)
    for pts in LANES.values():
        p = [world_to_view(a[0], a[1], ego, scale, cx, cy) for a in pts]
        cv2.polylines(img, [np.array(p, np.int32)], False, (70, 70, 78), max(1, int(pts[0][3] * scale * 0.95)))
    for pts in LANES.values():
        p = [world_to_view(a[0], a[1], ego, scale, cx, cy) for a in pts]
        cv2.polylines(img, [np.array(p, np.int32)], False, (110, 110, 120), 1)
    # FOV wedges per arm (ego frame layout poses)
    for i, arm in enumerate(arms):
        col = COLORS[i % len(COLORS)]
        for c in arm["lay"]["cameras"]:
            x, y, z, r, p, yaw = c["pose_xyz_rpy"]
            hf = c["hfov_deg"]
            o = (cx - int(y * scale) + 0, cy - int((x - 1.399) * scale))
            for s in (-1, 1):
                a = math.radians(yaw + s * hf / 2)
                L = 18.0 * scale
                cv2.line(img, o, (int(o[0] - math.sin(a) * L), int(o[1] - math.cos(a) * L)), col, 1, cv2.LINE_AA)
    # actors
    for name, a in pose["actors"].items():
        tx, ty = a["tf"][0], a["tf"][1]
        L, Wd = a["bbox"][0], a["bbox"][1]
        yaw = math.radians(a["tf"][5])
        corners = []
        for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            px = tx + (sx * L / 2) * math.cos(yaw) - (sy * Wd / 2) * math.sin(yaw)
            py = ty + (sx * L / 2) * math.sin(yaw) + (sy * Wd / 2) * math.cos(yaw)
            corners.append(world_to_view(px, py, ego, scale, cx, cy))
        col = (0, 200, 255) if name == "target" else (150, 150, 150)
        cv2.fillPoly(img, [np.array(corners, np.int32)], col)
        if name == "target" and base["meta"]["requirement_m"]:
            rr = int(base["meta"]["requirement_m"] * scale)
            tc = world_to_view(tx, ty, ego, scale, cx, cy)
            cv2.circle(img, tc, rr, (0, 120, 255), 1, cv2.LINE_AA)
    # ego (true size, origin = mesh pivot)
    hw, hl = 1.0 * scale, 2.257 * scale
    cv2.rectangle(img, (int(cx - hw), int(cy - hl)), (int(cx + hw), int(cy + 2.257 * scale)), (230, 230, 230), -1)
    cv2.putText(img, "top view (ego heading up; FOV wedges 18 m; orange ring = requirement distance around the target)", (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    for i, arm in enumerate(arms):
        cv2.putText(img, arm["meta"]["arm"], (x0 + 8, y0 + 44 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS[i % len(COLORS)], 1)
    full[y0_full:y0_full + h, x0_full:x0_full + w] = img


def best_camera(arm, t):
    tid = str(arm["meta"]["target_carla_ids"]["target"])
    best, bscore = None, -1
    for cam, rows in arm["gt"].items():
        k = np.searchsorted([g["t"] for g in rows], t + 1e-6) - 1
        if k < 0:
            continue
        g = rows[k]
        b = g["boxes"].get(tid)
        sc = (b[3] - b[1]) if b else -1
        if sc > bscore:
            best, bscore = (cam, g), sc
    if best is None or bscore <= 0:                            # no view of the target: show the forward-most camera
        cams = sorted(arm["meta"]["cameras"], key=lambda c: abs(c["pose_ego"][5]))
        rows = arm["gt"][cams[0]["name"]]
        k = max(0, np.searchsorted([g["t"] for g in rows], t + 1e-6) - 1)
        best = (cams[0]["name"], rows[k])
    return best


def draw_panel(img, x0, y0, w, h, arm, t, i):
    cam, g = best_camera(arm, t)
    im = cv2.imread(os.path.join(arm["dir"], "img", cam, f"{g['frame']}.jpg"))
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (20, 20, 20), -1)
    if im is None:
        return
    s = min(w / im.shape[1], (h - 24) / im.shape[0])
    rim = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_NEAREST if s > 1.5 else cv2.INTER_AREA)
    ox, oy = x0 + (w - rim.shape[1]) // 2, y0 + 24 + (h - 24 - rim.shape[0]) // 2
    img[oy:oy + rim.shape[0], ox:ox + rim.shape[1]] = rim
    tid = str(arm["meta"]["target_carla_ids"]["target"])
    dets = arm["det"].get((cam, g["frame"]), [])
    for b in dets:
        cv2.rectangle(img, (int(ox + b[0] * s), int(oy + b[1] * s)), (int(ox + b[2] * s), int(oy + b[3] * s)), (0, 230, 255), 1)
    gb = g["boxes"].get(tid)
    if gb:
        hit = any(M.iou(b[:4], gb[:4]) >= 0.3 for b in dets)
        cv2.rectangle(img, (int(ox + gb[0] * s), int(oy + gb[1] * s)), (int(ox + gb[2] * s), int(oy + gb[3] * s)),
                      (60, 220, 60) if hit else (40, 40, 230), 2)
    tier = next((c["tier"] for c in arm["meta"]["cameras"] if c["name"] == cam), "")
    cv2.putText(img, f"{arm['meta']['arm']}  |  {cam}  ({tier})", (x0 + 6, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[i % len(COLORS)], 1)


def draw_timelines(img, x0, y0, w, h, arms, met, t, T):
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (28, 28, 30), -1)
    lx, rx = x0 + 230, x0 + w - 20
    X = lambda tt: int(lx + (rx - lx) * tt / T)                # noqa: E731
    row_h = (h - 40) // max(len(arms), 1)
    tvis = met["first_physical_visibility_t"] if met else None
    for i, arm in enumerate(arms):
        yy = y0 + 30 + i * row_h
        col = COLORS[i % len(COLORS)]
        cv2.putText(img, arm["meta"]["arm"][:26], (x0 + 8, yy + row_h // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        slot = 1.0 / arm["rate"]
        st = {}
        for tt, cam, vis, hit, *_ in arm["obs"]["target"]:
            if vis:
                k = int(tt / slot)
                st[k] = st.get(k, False) or hit
        for k, hit in st.items():
            cv2.rectangle(img, (X(k * slot), yy + 4), (max(X((k + 1) * slot) - 1, X(k * slot) + 1), yy + row_h - 6),
                          col if hit else (90, 90, 90), -1)
        key = arm["meta"]["arm"] + ("_det1280" if arm["meta"]["arm"].startswith("REF") else "")
        if met and key in met["arms"] and met["arms"][key]["target"]["first_confirm_t"] is not None:
            tc = met["arms"][key]["target"]["first_confirm_t"]
            cv2.line(img, (X(tc), yy), (X(tc), yy + row_h - 2), (255, 255, 255), 2)
            mg = met["arms"][key]["target"]["margin_m"]
            cv2.putText(img, f"confirm {tc:.2f} s" + (f", margin {mg:+.1f} m" if mg is not None else ""), (X(tc) + 4, yy + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    if tvis is not None:
        for yy in range(y0 + 26, y0 + h - 8, 8):
            cv2.line(img, (X(tvis), yy), (X(tvis), yy + 4), (255, 255, 255), 1)
    cv2.line(img, (X(t), y0 + 20), (X(t), y0 + h - 4), (0, 200, 255), 2)
    cv2.putText(img, f"t = {t:5.2f} s", (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
    cv2.putText(img, "grey = target visible, colour = detected, | = first confirmation, dashed = first physical visibility",
                (lx, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)


def render(ep, out, t0, t1, arms, met, T):
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    m0 = arms[0]["meta"]
    head1 = f"{m0['scenario']}  {json.dumps(m0['params'])}  seed {m0['seed']}  weather {m0['weather']}  CARLA quality {m0['carla_quality']}  git {m0['git_commit']}"
    head2 = "   ".join(f"{a['meta']['arm']} sha256:{a['meta']['layout_sha256']}" for a in arms)
    n = len(arms)
    cols = 2 if n > 1 else 1
    rows = math.ceil(n / cols)
    pw, ph = 1280 // cols, 700 // rows
    for t in np.arange(t0, t1, 1 / 30.0):
        img = np.zeros((H, W, 3), np.uint8)
        cv2.putText(img, head1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)
        cv2.putText(img, head2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        draw_top(img, 0, 64, 640, 700, arms, t)
        for i, arm in enumerate(arms):
            draw_panel(img, 640 + (i % cols) * pw, 64 + (i // cols) * ph, pw, ph, arm, t, i)
        draw_timelines(img, 0, 770, W, 310, arms, met, t, T)
        vw.write(img)
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    a = ap.parse_args()
    arms, met = load_episode(a.episode)
    T = max(x["meta"]["duration_s"] for x in arms)
    render(a.episode, os.path.join(a.episode, "video_full.mp4"), 0.0, T, arms, met, T)
    ev = [met["first_physical_visibility_t"]] if met and met["first_physical_visibility_t"] is not None else []
    if met:
        ev += [v["target"]["first_confirm_t"] for v in met["arms"].values() if v.get("target", {}).get("first_confirm_t") is not None]
    if ev:
        render(a.episode, os.path.join(a.episode, "video_highlight.mp4"), max(0.0, min(ev) - 2.0), min(T, max(ev) + 2.0), arms, met, T)
    print("videos written in", a.episode)


if __name__ == "__main__":
    main()
