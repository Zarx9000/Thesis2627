#!/usr/bin/env python3
"""
render_fusion_video.py -- camera-LiDAR fusion video of one Tier 3 REF run (A15, 2026-11-20). Runs in the container.

Layout (1920 x 1080, 10 frames per simulated second = real time):
  top left    CAM_FRONT (960 x 540) with the LiDAR points projected into it (colour = distance) and the YOLOX
              boxes with class: camera and LiDAR must agree for the fusion to work
  top right   bird's-eye view, ego heading up, 0-60 m ahead: LiDAR points (grey), CARLA ground truth (thin white),
              CenterPoint = LiDAR only (dashed cyan), camera-LiDAR fusion clusters (thin, class colour) and Autoware's
              final tracked objects (thick, class colour, class name)
  bottom left chase view
  bottom right the 6 REF cameras with their YOLOX boxes, and per class: ground-truth road users within 50 m vs
              Autoware's final objects within 50 m
Inputs: <run_dir>/rec (demo_recorder.py with the A15 stage topics), frames/chase, perception_eval.jsonl.
Output: <run_dir>/video_fusion.mp4

    python3 /home/aw/carla_checks/render_fusion_video.py /home/aw/baseline/results/raw/<run_id>
"""
import bisect
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/aw/baseline/tools")
import render_demo as RD  # noqa: E402

COL = dict(RD.COLORS)
SHORT = {"pedestrian": "PED", "car": "CAR", "truck": "TRUCK", "bus": "BUS", "bicycle": "BIKE", "motorcycle": "MOTO", "unknown": "UNK"}
GT_CLASS = lambda kind, bp: ("pedestrian" if kind == "walker" else "bicycle" if any(k in bp for k in ("crossbike", "century", "omafiets"))
                             else "motorcycle" if any(k in bp for k in ("harley", "kawasaki", "yamaha", "vespa")) else
                             "truck" if any(k in bp for k in ("ambulance", "sprinter", "truck", "t2")) else "car")


def box_corners(x, y, yaw, l, w):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * dx * l / 2 - s * dy * w / 2, y + s * dx * l / 2 + c * dy * w / 2) for dx, dy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def bev(t, ego, lidar_f, gt, stages, final, w=960, h=540):
    img = np.full((h, w, 3), 22, np.uint8)
    S, ox, oy = 8.0, w // 2, h - 50

    def px(x, y):
        return int(ox - y * S), int(oy - x * S)
    for r in range(10, 70, 10):
        cv2.circle(img, (ox, oy), int(r * S), (50, 50, 50), 1)
        RD.label(img, f"{r} m", (ox + 4, oy - int(r * S) + 14), 0.4, (120, 120, 120), bg=False)
    if lidar_f is not None:
        p = np.load(lidar_f).astype(np.float32)
        p = p[(p[:, 2] > 0.3) & (p[:, 2] < 3.0)]
        u, v = (ox - p[:, 1] * S).astype(int), (oy - p[:, 0] * S).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        img[v[ok], u[ok]] = (120, 120, 120)
    for cls, x, y, yaw, l, wd in gt:
        cv2.polylines(img, [np.array([px(*q) for q in box_corners(x, y, yaw, l, wd)], np.int32)], True, (235, 235, 235), 1)
    for x, y, yaw, l, wd, lab in stages.get("lidar", []):                 # CenterPoint: dashed cyan
        q = [px(*c) for c in box_corners(x, y, yaw, l, wd)]
        for a, b in zip(q, q[1:] + q[:1]):
            for k in range(0, 10, 2):
                p0 = (a[0] + (b[0] - a[0]) * k // 10, a[1] + (b[1] - a[1]) * k // 10)
                p1 = (a[0] + (b[0] - a[0]) * (k + 1) // 10, a[1] + (b[1] - a[1]) * (k + 1) // 10)
                cv2.line(img, p0, p1, (255, 255, 0), 1)
    for x, y, yaw, l, wd, lab in stages.get("fusion", []):                # camera-labelled clusters: thin class colour
        if lab == "unknown":
            continue
        cv2.polylines(img, [np.array([px(*c) for c in box_corners(x, y, yaw, max(l, 0.5), max(wd, 0.5))], np.int32)], True, COL.get(lab, (180, 180, 180)), 1)
    for o in final:                                                         # final tracked objects: thick + name
        q = np.array([px(*c) for c in box_corners(o["x"], o["y"], o["yaw"], max(o["l"], 0.5), max(o["w"], 0.5))], np.int32)
        col = COL.get(o["label"], (180, 180, 180))
        cv2.polylines(img, [q], True, col, 2)
        RD.label(img, SHORT.get(o["label"], o["label"]), (int(q[:, 0].max()) + 3, int(q[:, 1].min()) + 10), 0.42, col, bg=False)
    cv2.rectangle(img, px(3.6, 0.9), px(-1.0, -0.9), (255, 255, 255), 2)
    RD.label(img, "BIRD'S-EYE VIEW  grey: LiDAR   white: ground truth   dashed cyan: CenterPoint (LiDAR only)", (8, 20), 0.45)
    RD.label(img, "thin colour: camera-labelled LiDAR clusters   thick colour + name: Autoware final objects", (8, 42), 0.45)
    y0 = 64
    for name in ("pedestrian", "bicycle", "motorcycle", "car", "truck", "unknown"):
        RD.label(img, SHORT[name], (8, y0), 0.42, COL.get(name, (180, 180, 180)))
        y0 += 20
    return img


def front(img, lidar_f, calib, boxes):
    h, w = img.shape[:2]
    if lidar_f is not None and calib:
        p = np.load(lidar_f).astype(np.float32)
        p = p[p[:, 2] > 0.25]                                                # above ground
        R, tr = np.array(calib["R_cam_from_base"]), np.array(calib["t_cam_from_base"])
        c = p @ R.T + tr
        c = c[c[:, 2] > 1.0]
        P = np.array(calib["P"]).reshape(3, 4)
        uv = (P[:, :3] @ c.T).T
        u, v = uv[:, 0] / uv[:, 2] * w / calib["w"], uv[:, 1] / uv[:, 2] * h / calib["h"]
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        d = np.clip(c[ok, 2] / 60.0, 0, 1)
        cols = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)
        for (uu, vv), cc in zip(np.stack([u[ok], v[ok]], 1).astype(int), cols):
            cv2.circle(img, (int(uu), int(vv)), 1, tuple(int(x) for x in cc), -1)
    if boxes:
        sx, sy = w / boxes["w"], h / boxes["h"]
        for bx, by, bw, bh, lab, p in boxes["boxes"]:
            col = COL.get(lab, (180, 180, 180))
            cv2.rectangle(img, (int(bx * sx), int(by * sy)), (int((bx + bw) * sx), int((by + bh) * sy)), col, 2)
            RD.label(img, f"{SHORT.get(lab, lab)} {p:.2f}", (int(bx * sx), max(12, int(by * sy) - 4)), 0.45, col)
    RD.label(img, "CAM_FRONT: LiDAR points projected (red near, blue far) + YOLOX boxes", (8, 22), 0.55)
    return img


def main():
    d = Path(sys.argv[1])
    rec = d / "rec"
    fr = RD.Files(rec / "front", "jpg")
    chase = RD.Files(d / "frames" / "chase", "jpg")
    cams = {i: RD.Files(rec / "cams" / f"camera{i}", "jpg") for i in range(6)}
    lidar = RD.Files(rec / "lidar", "npy")
    calib = json.load(open(rec / "calib_front.json")) if (rec / "calib_front.json").exists() else None
    rois = {}
    for line in open(rec / "rois.jsonl"):
        r = json.loads(line)
        rois.setdefault(r["cam"], []).append(r)
    roi_ts = {c: [r["t"] for r in v] for c, v in rois.items()}
    info = {}
    for line in open(rec / "caminfo.jsonl"):
        r = json.loads(line)
        info[r["cam"]] = (r["w"], r["h"])
    st = {k: RD.Stream(rec / f"stage_{k}.jsonl") for k in ("lidar", "fusion", "merged")}
    objects, ego_s = RD.Stream(rec / "objects.jsonl"), RD.Stream(rec / "ego.jsonl")
    pe = RD.Stream(d / "perception_eval.jsonl")
    out = str(d / "video_fusion.mp4")
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080))

    def roi_at(ci, t):
        i = bisect.bisect_right(roi_ts.get(ci, []), t) - 1
        if i < 0 or t - roi_ts[ci][i] > 0.15:
            return None
        r = rois[ci][i]
        w, h = info.get(ci, (1600, 900))
        return dict(boxes=r["boxes"], w=w, h=h)
    n = 0
    for t, f in zip(fr.ts, fr.files):
        ego = ego_s.at(t, 0.3)
        if ego is None:
            continue
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[0:540, 0:960] = front(cv2.imread(str(f)), lidar.at(t, 0.11), calib, roi_at(0, t))
        # ground truth (CARLA, map = (x, -y)) and stage objects in base_link
        gt, gt_cnt = [], {}
        rec_pe = pe.at(t, 0.6)
        if rec_pe:
            for g in rec_pe["gt"]:
                x, y = RD.to_ego(g[3], -g[4], ego)
                if -10 < x < 70 and abs(y) < 40:
                    cls = GT_CLASS(g[1], g[2])
                    gt.append((cls, x, y, math.radians(-g[6]) - ego["yaw"], 2 * g[7], 2 * g[8]))
                    if math.hypot(x, y) < 50:
                        gt_cnt[cls] = gt_cnt.get(cls, 0) + 1
        stages = {}
        for k in ("lidar", "fusion"):
            r = st[k].at(t, 0.3)
            if r:
                stages[k] = [o if r["frame"] != "map" else [*RD.to_ego(o[0], o[1], ego), o[2] - ego["yaw"], *o[3:]] for o in r["objects"]]
        fin = []
        ob = objects.at(t, 0.3)
        if ob:
            for o in ob["objects"]:
                x, y = RD.to_ego(o["x"], o["y"], ego)
                fin.append(dict(o, x=x, y=y, yaw=o["yaw"] - ego["yaw"]))
        frame[0:540, 960:1920] = bev(t, ego, lidar.at(t, 0.11), gt, stages, fin)
        c = chase.at(t, 0.3)
        if c is not None:
            frame[540:1080, 0:960] = cv2.resize(cv2.imread(str(c)), (960, 540))
        RD.label(frame, "CHASE VIEW", (8, 562), 0.55)
        for k, ci in enumerate(RD.CAM_ORDER):
            tile = np.zeros((180, 320, 3), np.uint8)
            cf = cams[ci].at(t, 0.3)
            if cf is not None:
                tile = cv2.imread(str(cf))
            r = roi_at(ci, t)
            if r:
                sx, sy = 320 / r["w"], 180 / r["h"]
                for bx, by, bw, bh, lab, p in r["boxes"]:
                    cv2.rectangle(tile, (int(bx * sx), int(by * sy)), (int((bx + bw) * sx), int((by + bh) * sy)), COL.get(lab, (180, 180, 180)), 1)
            RD.label(tile, RD.CAM_NAME[ci], (4, 14), 0.38)
            frame[540 + (k // 3) * 180:540 + (k // 3 + 1) * 180, 960 + (k % 3) * 320:960 + (k % 3 + 1) * 320] = tile
        fin_cnt = {}
        for o in fin:
            if math.hypot(o["x"], o["y"]) < 50:
                fin_cnt[o["label"]] = fin_cnt.get(o["label"], 0) + 1
        pan = frame[900:1080, 960:1920]
        pan[:] = 15
        RD.label(pan, f"sim t {t:6.1f} s   ego {ego['v'] * 3.6:4.1f} km/h      within 50 m:   ground truth  |  Autoware", (8, 22), 0.5)
        yy = 50
        for name in ("pedestrian", "bicycle", "motorcycle", "car", "truck", "unknown"):
            a, b = gt_cnt.get(name, 0), fin_cnt.get(name, 0)
            if a or b:
                RD.label(pan, f"{name:11s} {a:3d}  |  {b:3d}", (20 + 300 * ((yy - 50) // 120), 50 + (yy - 50) % 120), 0.5, COL.get(name, (200, 200, 200)), bg=False)
                yy += 24
        vw.write(frame)
        n += 1
    vw.release()
    print(f"{n} frames -> {out}")


if __name__ == "__main__":
    main()
