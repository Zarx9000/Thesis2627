#!/usr/bin/env python3
"""Render the demo video from a tools/demo.sh run.

Inputs: results/demo/<name>/frames/{passenger,chase}/<t>.jpg (bridge) and rec/ (demo_recorder).
One video frame per passenger frame (10 per simulated second), written at 10 fps, so the
video plays at real-world speed even though the simulation ran in slow motion.

Layout (1920x1080):
  [ passenger view 1280x720        ][ chase view   640x360 ]
  [                                ][ top view     640x360 ]
  [ CAM_FRONT_LEFT | CAM_FRONT | CAM_FRONT_RIGHT | CAM_BACK_LEFT | CAM_BACK | CAM_BACK_RIGHT ] 6 x 320x180
  [ dashboard: speed, steering, throttle/brake, light ahead, mode, stop reason       ] 1920x180

Usage: python3 render_demo.py <demo dir> [out.mp4] [--max-s N]
"""
import bisect
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

W, H = 1920, 1080
CAM_ORDER = [1, 0, 2, 4, 3, 5]  # camera index -> layout order: FL, F, FR, BL, B, BR
CAM_NAME = {0: "CAM_FRONT", 1: "CAM_FRONT_LEFT", 2: "CAM_FRONT_RIGHT", 3: "CAM_BACK",
            4: "CAM_BACK_LEFT", 5: "CAM_BACK_RIGHT"}
LIGHT = {1: ("RED", (40, 40, 230)), 2: ("AMBER", (0, 190, 255)), 3: ("GREEN", (60, 200, 60))}
COLORS = {"car": (255, 160, 60), "truck": (255, 120, 0), "bus": (255, 90, 0), "pedestrian": (60, 220, 255),
          "bicycle": (200, 120, 255), "motorcycle": (200, 120, 255), "unknown": (180, 180, 180)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Stream:
    """Time-indexed records; latest record at or before t."""

    def __init__(self, path, key="t"):
        self.recs = []
        if path.exists():
            for line in open(path):
                try:
                    self.recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        self.recs.sort(key=lambda r: r[key])
        self.ts = [r[key] for r in self.recs]

    def at(self, t, max_age=1.0):
        i = bisect.bisect_right(self.ts, t) - 1
        if i < 0 or t - self.ts[i] > max_age:
            return None
        return self.recs[i]


class Files:
    def __init__(self, d, ext):
        self.files = sorted(d.glob(f"*.{ext}")) if d.exists() else []
        self.ts = [float(f.stem) for f in self.files]

    def at(self, t, max_age=0.5):
        i = bisect.bisect_right(self.ts, t) - 1
        if i < 0 or t - self.ts[i] > max_age:
            return None
        return self.files[i]


def label(img, text, org, scale=0.55, color=(255, 255, 255), thick=1, bg=True):
    if bg:
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
        cv2.rectangle(img, (org[0] - 3, org[1] - th - 5), (org[0] + tw + 3, org[1] + 5), (0, 0, 0), -1)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def to_ego(x, y, ego):
    dx, dy = x - ego["x"], y - ego["y"]
    c, s = math.cos(-ego["yaw"]), math.sin(-ego["yaw"])
    return dx * c - dy * s, dx * s + dy * c


def top_view(t, ego, lidar_f, radar, objects, traj, w=640, h=360):
    """Ego at bottom-centre-ish, heading up. Scale 6 px/m: 50 m ahead, 10 m behind, +-53 m wide."""
    img = np.full((h, w, 3), 25, np.uint8)
    S, ox, oy = 6.0, w // 2, h - 60

    def px(x, y):  # base_link (x fwd, y left) -> pixel
        return int(ox - y * S), int(oy - x * S)

    for r in range(10, 60, 10):
        cv2.circle(img, (ox, oy), int(r * S), (55, 55, 55), 1)
    if lidar_f is not None:
        p = np.load(lidar_f).astype(np.float32)
        p = p[(p[:, 2] > 0.3) & (p[:, 2] < 3.0)]  # above ground (base_link z=0 at ground)
        u = (ox - p[:, 1] * S).astype(int)
        v = (oy - p[:, 0] * S).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        img[v[ok], u[ok]] = (150, 150, 150)
    if traj and ego:
        pts = [px(*to_ego(x, y, ego)) for x, y, _ in traj["points"]]
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, (80, 255, 80), 2)
    if objects and ego:
        for o in objects["objects"]:
            x, y = to_ego(o["x"], o["y"], ego)
            yaw = o["yaw"] - ego["yaw"]
            col = COLORS.get(o["label"], (180, 180, 180))
            c, s = math.cos(yaw), math.sin(yaw)
            corners = [(x + c * dx * o["l"] / 2 - s * dy * o["w"] / 2, y + s * dx * o["l"] / 2 + c * dy * o["w"] / 2)
                       for dx, dy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            cv2.polylines(img, [np.array([px(*q) for q in corners], np.int32)], True, col, 2)
            path = [px(*to_ego(qx, qy, ego)) for qx, qy in o.get("path", [])]
            for a, b in zip(path, path[1:]):
                cv2.line(img, a, b, col, 1)
    if radar:
        for x, y, yaw, v in radar["objects"]:
            p0 = px(x, y)
            cv2.drawMarker(img, p0, (255, 0, 255), cv2.MARKER_TRIANGLE_UP, 10, 2)
            p1 = px(x + math.cos(yaw) * v, y + math.sin(yaw) * v)
            cv2.arrowedLine(img, p0, p1, (255, 0, 255), 1)
    # ego (Prius ~4.6 x 1.8 m, base_link at rear axle)
    cv2.rectangle(img, px(3.6, 0.9), px(-1.0, -0.9), (255, 255, 255), 2)
    label(img, "TOP VIEW  grey: LiDAR  green: planned path  boxes: tracked objects", (8, 20), 0.45)
    label(img, "magenta: radar objects   lines: predicted paths   rings: 10 m", (8, 42), 0.45)
    return img


def bar(img, x, y, w, h, frac, col, text):
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 70, 70), 1)
    cv2.rectangle(img, (x + 1, y + 1), (x + 1 + int((w - 2) * max(0.0, min(1.0, frac))), y + h - 1), col, -1)
    label(img, text, (x, y - 8), 0.5, bg=False)


def dashboard(t, ego, ctrl, act, lights, factors, mode, w=1920, h=180):
    img = np.full((h, w, 3), 15, np.uint8)
    v = ego["v"] * 3.6 if ego else 0.0
    vt = ctrl["v_target"] * 3.6 if ctrl else 0.0
    cv2.putText(img, f"{v:4.1f}", (30, 95), FONT, 2.2, (255, 255, 255), 3, cv2.LINE_AA)
    label(img, "km/h  (localisation)", (32, 130), 0.55, bg=False)
    label(img, f"target {vt:4.1f} km/h  (control)", (32, 160), 0.55, (120, 255, 120), bg=False)
    # steering
    st = math.degrees(ctrl["steer"]) if ctrl else 0.0
    cx, cy, r = 470, 90, 60
    cv2.circle(img, (cx, cy), r, (200, 200, 200), 3)
    a = math.radians(-90 - st * 6)  # wheel ~ 6x tyre angle, for display only
    cv2.line(img, (cx, cy), (int(cx + r * math.cos(a)), int(cy + r * math.sin(a))), (200, 200, 200), 3)
    label(img, f"steering (tyre) {st:+5.1f} deg", (390, 172), 0.5, bg=False)
    # throttle / brake from actuation command (what the car receives)
    thr = act["throttle"] if act else 0.0
    brk = act["brake"] if act else 0.0
    bar(img, 620, 50, 300, 28, thr, (60, 200, 60), f"throttle {thr:.2f}")
    bar(img, 620, 120, 300, 28, brk, (40, 40, 230), f"brake {brk:.2f}")
    acc = ctrl["accel"] if ctrl else 0.0
    label(img, f"commanded accel {acc:+.2f} m/s2", (950, 70), 0.55, bg=False)
    # stop reason / velocity factors (planning)
    fac = factors["factors"] if factors else []
    fac = sorted(fac, key=lambda f: f[1])[:2]
    label(img, "planning: " + (", ".join(f"{b} in {d:.0f} m" for b, d, _ in fac) if fac else "no stop reason"),
          (950, 110), 0.55, (255, 220, 120), bg=False)
    # mode
    mtxt = {1: "STOP", 2: "AUTONOMOUS", 3: "LOCAL", 4: "REMOTE"}.get(mode["mode"] if mode else 0, "?")
    label(img, f"Autoware mode: {mtxt}", (950, 150), 0.6, (120, 255, 120) if mtxt == "AUTONOMOUS" else (0, 190, 255),
          bg=False)
    # lights ahead: show colour counts of all published lights is not useful; show nearest stop factor light
    label(img, f"sim time {t:7.1f} s", (1700, 40), 0.55, bg=False)
    return img


def main():
    d = Path(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else str(d / "demo.mp4")
    max_s = float(sys.argv[sys.argv.index("--max-s") + 1]) if "--max-s" in sys.argv else 1e9
    start_s = float(sys.argv[sys.argv.index("--start-s") + 1]) if "--start-s" in sys.argv else 0.0
    still = sys.argv[sys.argv.index("--still") + 1] if "--still" in sys.argv else None
    rec = d / "rec"
    passenger = Files(d / "frames" / "passenger", "jpg")
    chase = Files(d / "frames" / "chase", "jpg")
    cams = {i: Files(rec / "cams" / f"camera{i}", "jpg") for i in range(6)}
    lidar = Files(rec / "lidar", "npy")
    rois = {}
    for line in open(rec / "rois.jsonl") if (rec / "rois.jsonl").exists() else []:
        r = json.loads(line)
        rois.setdefault(r["cam"], []).append(r)
    roi_ts = {c: [r["t"] for r in v] for c, v in rois.items()}
    caminfo = Stream(rec / "caminfo.jsonl")
    S = {k: Stream(rec / f"{k}.jsonl") for k in
         ("radar", "objects", "trajectory", "ego", "control", "actuation", "lights", "mode", "factors")}
    if not passenger.ts:
        print("no passenger frames")
        return
    t0 = passenger.ts[0]
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    n = 0
    for t, f in zip(passenger.ts, passenger.files):
        if t - t0 < start_s:
            continue
        if t - t0 > start_s + max_s:
            break
        frame = np.zeros((H, W, 3), np.uint8)
        frame[0:720, 0:1280] = cv2.resize(cv2.imread(str(f)), (1280, 720))
        label(frame, "PASSENGER VIEW (driver's eye, CARLA)", (12, 30), 0.7)
        cf = chase.at(t)
        if cf is not None:
            frame[0:360, 1280:1920] = cv2.resize(cv2.imread(str(cf)), (640, 360))
        label(frame, "CHASE VIEW", (1290, 28), 0.6)
        ego = S["ego"].at(t, 0.5)
        frame[360:720, 1280:1920] = top_view(t, ego, lidar.at(t, 0.3), S["radar"].at(t, 0.3),
                                             S["objects"].at(t, 0.5), S["trajectory"].at(t, 0.5), 640, 360)
        info = caminfo.at(t, 5.0)
        sx = 320 / info["w"] if info else 0.4
        sy = 180 / info["h"] if info else 0.4
        for k, ci in enumerate(CAM_ORDER):
            x0 = k * 320
            cimg = cams[ci].at(t, 0.3)
            tile = cv2.imread(str(cimg)) if cimg is not None else np.zeros((180, 320, 3), np.uint8)
            if ci in rois:
                j = bisect.bisect_right(roi_ts[ci], t) - 1
                if j >= 0 and t - roi_ts[ci][j] < 0.3:
                    for bx, by, bw, bh, lab, p in rois[ci][j]["boxes"]:
                        col = COLORS.get(lab, (180, 180, 180))
                        cv2.rectangle(tile, (int(bx * sx), int(by * sy)), (int((bx + bw) * sx), int((by + bh) * sy)), col, 1)
            label(tile, CAM_NAME[ci], (6, 18), 0.42)
            frame[720:900, x0:x0 + 320] = tile
        label(frame, "6 nuScenes cameras + YOLOX 2D boxes (Autoware perception input)", (12, 892), 0.45)
        frame[900:1080, 0:1920] = dashboard(t, ego, S["control"].at(t, 0.5), S["actuation"].at(t, 0.5),
                                            S["lights"].at(t, 1.0), S["factors"].at(t, 1.0), S["mode"].at(t, 1e9))
        if still:
            cv2.imwrite(still, frame)
            print(f"still at sim {t:.1f} -> {still}")
            break
        vw.write(frame)
        n += 1
    vw.release()
    print(f"wrote {n} frames ({n / 10:.0f} s) to {out}")


if __name__ == "__main__":
    main()
