#!/usr/bin/env python3
"""
render_aeb_video.py -- Tier 2 (AEB) side-by-side video of one scenario cell: one top-view panel per arm, same
simulation time, from the logged poses.jsonl and tracks.jsonl (no camera images are stored in Tier 2).

Per panel (ego frame, heading up, 8 px/m, 40 m ahead): ego footprint, the corridor (ego half width + 0.5 m), the
scenario target (true pose), the arm's tracks (grey = tentative, orange = confirmed by >= 3 detections), the
stopping distance at the current speed, speed, brake state, and at the end the outcome (collision and impact speed,
or stopped). Header: cell, arm, layout SHA-256 (short), git commit, A8 prediction on/off.
Output: <cell dir>/video_aeb.mp4 (real-time speed, 30 fps).

    python carla_checks/render_aeb_video.py carla_checks/runs/night1/aeb/S1_v_kmh50_s0
"""
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

PW, PH, S = 640, 480, 8.0
CORR = 0.945 + 0.5
FRONT = 3.658


def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def to_ego(ego, x, y):
    yaw = math.radians(ego[5])
    dx, dy = x - ego[0], y - ego[1]
    fx = dx * math.cos(yaw) + dy * math.sin(yaw) + 1.3992
    fy = -(-dx * math.sin(yaw) + dy * math.cos(yaw))
    return fx, fy


def px(fx, fy):
    return int(PW / 2 - fy * S), int(PH - 60 - fx * S)


def panel(arm, out, poses, tracks, k, t):
    img = np.full((PH, PW, 3), 22, np.uint8)
    p = poses[min(k, len(poses) - 1)]
    ego, tg = p["ego"], p["target"]
    cv2.rectangle(img, px(60, CORR), px(FRONT, -CORR), (45, 45, 70), -1)            # corridor
    for r in range(10, 60, 10):
        cv2.line(img, px(r + FRONT, -6), px(r + FRONT, 6), (60, 60, 60), 1)
    cv2.rectangle(img, px(FRONT, 0.95), px(-1.0, -0.95), (255, 255, 255), 2)        # ego
    v = p["v"]
    stop = v * 0.5 + v * v / 12.0 + v * 3 / 30.0
    cv2.line(img, px(FRONT + stop, -2.5), px(FRONT + stop, 2.5), (0, 200, 255), 2)
    fx, fy = to_ego(ego, tg[0], tg[1])
    cv2.circle(img, px(fx, fy), 6, (0, 230, 255), -1)                               # target (truth)
    tr = None
    for r in tracks:
        if r.get("event") == "tracks" and r["t"] <= t:
            tr = r
    if tr:
        for x, y, n, last, rate, _ in tr["tracks"]:
            col = (0, 140, 255) if n >= 3 else (150, 150, 150)
            cv2.drawMarker(img, px(x, y), col, cv2.MARKER_SQUARE, 12, 2)
    brake = p.get("brake")
    cv2.putText(img, arm, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{v * 3.6:5.1f} km/h  {'BRAKING' if brake else ''}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (60, 60, 255) if brake else (200, 255, 200), 2, cv2.LINE_AA)
    if out and k >= len(poses) - 2:
        txt = f"COLLISION at {out['impact_speed_kmh']} km/h" if out["collision"] else f"stopped, min TTC {out['min_ttc_s']} s"
        cv2.putText(img, txt, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 255) if out["collision"] else (120, 255, 120), 2, cv2.LINE_AA)
    if out:
        cv2.putText(img, f"layout {out['layout_sha256']}  commit {out['git_commit']}  predict {out['constants'].get('predict', False)}",
                    (10, PH - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    return img


def main():
    cell = sys.argv[1].rstrip("/\\")
    arms = sorted(d for d in os.listdir(cell) if os.path.isdir(os.path.join(cell, d)))
    data = {a: (load(os.path.join(cell, a, "poses.jsonl")), load(os.path.join(cell, a, "tracks.jsonl")),
                json.load(open(os.path.join(cell, a, "outcome.json"))) if os.path.exists(os.path.join(cell, a, "outcome.json")) else None)
            for a in arms}
    data = {a: v for a, v in data.items() if v[0]}
    if not data:
        print("no poses")
        return
    cols = 2
    rows = math.ceil(len(data) / cols)
    W, H = PW * cols, PH * rows + 40
    n = max(len(v[0]) for v in data.values())
    vw = cv2.VideoWriter(os.path.join(cell, "raw_aeb.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for k in range(0, n, 2):                                    # 60 Hz ticks -> 30 fps real time
        frame = np.zeros((H, W, 3), np.uint8)
        t = None
        for i, (a, (poses, tracks, out)) in enumerate(sorted(data.items())):
            kk = min(k, len(poses) - 1)
            t = poses[kk]["t"]
            r, c = divmod(i, cols)
            frame[40 + r * PH:40 + (r + 1) * PH, c * PW:(c + 1) * PW] = panel(a, out, poses, tracks, kk, t)
        cv2.putText(frame, f"Tier 2 AEB  {os.path.basename(cell)}   t = {t:5.2f} s   yellow: target (truth)  orange: confirmed track  "
                           f"blue band: corridor  orange line: stopping distance", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(frame)
    vw.release()
    raw, dst = os.path.join(cell, "raw_aeb.mp4"), os.path.join(cell, "video_aeb.mp4")
    try:
        import imageio_ffmpeg
        os.system(f'"{imageio_ffmpeg.get_ffmpeg_exe()}" -loglevel error -y -i "{raw}" -c:v libx264 -pix_fmt yuv420p -crf 26 "{dst}"')
        os.remove(raw)
    except ImportError:
        os.replace(raw, dst)
    print(dst, n // 2, "frames")


if __name__ == "__main__":
    main()
