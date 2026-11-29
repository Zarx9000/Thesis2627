#!/usr/bin/env python3
"""
kitti_recall_vs_pixels.py -- Recall vs box height (pixels) and vs distance on KITTI drive 0005.

Extends the earlier sweep (smart_sensor_thesis/sweep.py) in two ways:
  1. Ground truth = the official KITTI tracklet labels (real 3D boxes with location) [12],
     projected into camera 2. The earlier sweep had only YOLO11x boxes as reference.
  2. One record per object and network size, so recall can be binned by distance and by
     pixels on target, not only by three size buckets.

The YOLO11x boxes of the earlier sweep are evaluated as well, labelled "pseudo-GT", to (a) check
that this script reproduces the earlier small/medium/large recalls and (b) show how much the
earlier numbers were biased by using a model as reference.

Output: results/calibration/kitti_records.csv, detect_model_kitti.json, figures/kitti_recall_*.png

    python M03_offline_analysis/emulation/kitti_recall_vs_pixels.py
"""

import glob
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

sys.path.insert(0, cm.SST)                                    # earlier work, imported not copied
sys.path.insert(0, cm.NUSC_SIM)
from metrics.accuracy import matched_gt                       # noqa: E402
from representations.objects import COCO_NAMES, Detector      # noqa: E402
from sensors.kitti_raw import KittiRawSource                  # noqa: E402
import geometry as geo                                        # noqa: E402

SIZES = [640, 512, 416, 320, 256, 192, 160]                   # same as the earlier sweep
CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "train", "truck", "traffic light", "stop sign"]
PRED_GROUP = {"person": "person", "car": "vehicle", "truck": "vehicle", "bus": "vehicle", "train": "vehicle"}
KITTI_GROUP = {"Car": "vehicle", "Van": "vehicle", "Truck": "vehicle", "Tram": "vehicle",
               "Pedestrian": "person", "Person (sitting)": "person", "Cyclist": "person"}
TRACKLETS = os.path.join(cm.ROOT, "data", "kitti_tracklets", "2011_09_26", "2011_09_26_drive_0005_sync",
                         "tracklet_labels.xml")
CACHE = os.path.join(cm.SST, "output", "sweep_cache", "kitti_2011_09_26_drive_0005")


def load_tracklets(path):
    """frame -> list of dict(type, lwh, T_velo_obj, dist, occlusion, truncation)."""
    out = {}
    for t in ET.parse(path).getroot().find("tracklets").findall("item"):
        h, w, l = (float(t.find(k).text) for k in ("h", "w", "l"))
        f0 = int(t.find("first_frame").text)
        for i, p in enumerate(t.find("poses").findall("item")):
            tx, ty, tz, rz = (float(p.find(k).text) for k in ("tx", "ty", "tz", "rz"))
            T = np.eye(4)
            T[:2, :2] = [[np.cos(rz), -np.sin(rz)], [np.sin(rz), np.cos(rz)]]
            T[:3, 3] = [tx, ty, tz + h / 2]                   # tracklet origin is the bottom centre
            out.setdefault(f0 + i, []).append(dict(
                type=t.find("objectType").text, lwh=(l, w, h), T=T, dist=float(np.hypot(tx, ty)),
                occlusion=int(p.find("occlusion").text), truncation=int(p.find("truncation").text)))
    return out


def lidar_depth(box, lidar_cam, K):
    """Median LiDAR depth inside the central half of a box (x, y, w, h); nan if no points."""
    pts = lidar_cam[lidar_cam[:, 2] > 1.0]
    uv = (K @ pts.T).T
    u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
    x, y, w, h = box
    m = (u > x + w / 4) & (u < x + 3 * w / 4) & (v > y + h / 4) & (v < y + 3 * h / 4)
    return float(np.median(pts[m, 2])) if m.sum() >= 3 else np.nan


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not os.path.exists(TRACKLETS):
        sys.exit(f"Missing {TRACKLETS}: download 2011_09_26_drive_0005_tracklets.zip from the KITTI raw page.")
    src = KittiRawSource()
    H, W = src.camera.shape
    tracklets = load_tracklets(TRACKLETS)
    det = Detector(os.path.join(cm.SST, "weights", "yolo11n.pt"), max(SIZES), 0.25, CLASSES)
    print(src.describe(), "| device", det.device, "| tracklet frames", len(tracklets))

    rows, legacy = [], {s: {b: [0, 0] for b in ("small", "medium", "large")} for s in SIZES}
    for i in range(len(src)):
        frame = src[i]
        # real ground truth: tracklet boxes projected with the KITTI calibration
        real = []
        for o in tracklets.get(i, []):
            b = geo.project_box_2d(src.K[:3, :3], src.velo_to_cam, o["T"], o["lwh"], (W, H))
            if b is None or o["type"] not in KITTI_GROUP:
                continue
            real.append(dict(o, **{"class": KITTI_GROUP[o["type"]], "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}))
        # pseudo ground truth: cached YOLO11x boxes of the earlier sweep
        with np.load(os.path.join(CACHE, f"{i:06d}.npz")) as f:
            ref = [{"class": COCO_NAMES[int(r[0])], "bbox": [float(v) for v in r[1:5]]} for r in f["boxes"]]
        pseudo = [dict(r, **{"class": PRED_GROUP[r["class"]], "type": r["class"], "occlusion": -1, "truncation": -1,
                             "dist": lidar_depth(r["bbox"], frame.gt["lidar"], src.K[:3, :3])})
                  for r in ref if r["class"] in PRED_GROUP]

        for s in SIZES:
            det.imgsz = s
            objs, _ = det(frame.rgb)
            # check against the earlier sweep: original classes, buckets by reference box height
            hit = matched_gt(objs, ref)
            for name, lo, hi in (("small", 0, 25), ("medium", 25, 40), ("large", 40, 1e9)):
                sel = np.array([lo <= r["bbox"][3] < hi for r in ref], bool)
                legacy[s][name][0] += int(hit[sel].sum()) if sel.any() else 0
                legacy[s][name][1] += int(sel.sum())
            preds = [dict(o, **{"class": PRED_GROUP[o["class"]]}) for o in objs if o["class"] in PRED_GROUP]
            scale = s / max(H, W)                             # letterbox scale image px -> network px
            for gt_source, gts in (("real", real), ("pseudo-GT", pseudo)):
                hit = matched_gt(preds, gts)
                for g, h_ in zip(gts, hit):
                    rows.append(dict(gt_source=gt_source, frame=i, group=g["class"], type=g["type"], dist_m=g["dist"],
                                     h_img_px=g["bbox"][3], occlusion=g["occlusion"], truncation=g["truncation"],
                                     imgsz=s, h_net_px=g["bbox"][3] * scale, hit=int(h_)))
        print(f"frame {i + 1}/{len(src)}", end="\r")
    print()

    out = cm.out_dir("calibration")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "kitti_records.csv"), index=False)

    # 1. consistency with the earlier sweep (pseudo-GT, original classes)
    old = pd.read_csv(os.path.join(cm.SST, "output", "sweep_kitti_0005", "sweep_summary.csv")).set_index("config")
    print("\nCheck against the earlier sweep (pseudo-GT recall small / medium / large):")
    worst = 0.0
    for s in SIZES:
        new = [legacy[s][b][0] / max(legacy[s][b][1], 1) for b in ("small", "medium", "large")]
        ref_ = [old.loc[f"det{s}", f"recall_{b}"] for b in ("small", "medium", "large")]
        worst = max(worst, max(abs(a - b) for a, b in zip(new, ref_)))
        print(f"  det{s}: now {new[0]:.3f} / {new[1]:.3f} / {new[2]:.3f}   earlier {ref_[0]:.3f} / {ref_[1]:.3f} / {ref_[2]:.3f}")
    print(f"  largest difference: {worst:.3f} (earlier run: CPU, ultralytics 8.4.175; this run: see device above)")

    # 2. logistic detection model per group and ground-truth source (fully occluded objects excluded)
    # Cyclists are left out of the fit: the KITTI box contains rider + bicycle, the COCO "person" box only
    # the rider, so IoU 0.5 fails for reasons unrelated to resolution.
    vis = df[((df.gt_source == "pseudo-GT") | (df.occlusion != 2)) & (df.type != "Cyclist")]
    model = {}
    print("\nLogistic fit P(detect | network box height):")
    for (gt_source, group), d in vis.groupby(["gt_source", "group"]):
        m = cm.fit_logistic(d.h_net_px, d.hit)
        m["n_objects"] = int(len(d) / len(SIZES))
        model.setdefault(gt_source, {})[group] = m
        print(f"  {gt_source:9s} {group:8s} n={m['n_objects']:5d} boxes  h50 = {m['h50']:5.1f} px  h90 = {m['h90']:6.1f} px")
    with open(os.path.join(out, "detect_model_kitti.json"), "w") as f:
        json.dump({**model.get("real", {}), "pseudo-GT": model.get("pseudo-GT", {}),
                   "note": "KITTI drive 2011_09_26_0005, YOLO11n conf 0.25, IoU 0.5, real = tracklet labels"}, f, indent=1)

    # 3. recall vs distance, real GT
    bins = [0, 10, 20, 30, 40, 60, 100]
    real_v = vis[vis.gt_source == "real"].copy()
    real_v["dist_bin"] = pd.cut(real_v.dist_m, bins)
    tab = real_v.groupby(["group", "imgsz", "dist_bin"], observed=True).hit.agg(["mean", "count"]).reset_index()
    tab.to_csv(os.path.join(out, "kitti_recall_vs_distance.csv"), index=False)
    print("\nRecall vs distance, real GT, vehicles (rows = network size, columns = distance bin):")
    print(tab[tab.group == "vehicle"].pivot(index="imgsz", columns="dist_bin", values="mean").round(2).to_string())
    print("objects per bin:", tab[(tab.group == "vehicle") & (tab.imgsz == 640)].set_index("dist_bin")["count"].to_dict())

    # figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    edges = np.array([2, 4, 6, 8, 11, 15, 20, 28, 40, 60, 100, 200])
    for gt_source, style in (("real", "o-"), ("pseudo-GT", "s--")):
        for group, col in (("vehicle", "tab:blue"), ("person", "tab:red")):
            d = vis[(vis.gt_source == gt_source) & (vis.group == group)]
            if d.empty:
                continue
            idx = np.digitize(d.h_net_px, edges)
            xs = [np.sqrt(edges[k - 1] * edges[k]) for k in range(1, len(edges)) if (idx == k).sum() >= 20]
            ys = [d.hit[idx == k].mean() for k in range(1, len(edges)) if (idx == k).sum() >= 20]
            ax[0].plot(xs, ys, style, color=col, label=f"{group}, {gt_source}")
            m = model[gt_source][group]
            hh = np.geomspace(2, 200, 100)
            ax[0].plot(hh, cm.p_detect(hh, m), ":", color=col, alpha=0.6)
    ax[0].set(xscale="log", xlabel="box height in network pixels", ylabel="recall (IoU 0.5, conf 0.25)",
              title="KITTI 0005, YOLO11n: recall vs pixels on target\n(dotted = logistic fit)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    for s in (640, 320, 256, 160):
        d = tab[(tab.group == "vehicle") & (tab.imgsz == s) & (tab["count"] >= 10)]
        ax[1].plot([iv.mid for iv in d.dist_bin], d["mean"], "o-", label=f"imgsz {s}")
    ax[1].set(xlabel="distance (m)", ylabel="recall", title="Vehicles, real ground truth (KITTI tracklets)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    print("\nSaved", cm.savefig(fig, "kitti_recall_vs_pixels.png"))


if __name__ == "__main__":
    main()
