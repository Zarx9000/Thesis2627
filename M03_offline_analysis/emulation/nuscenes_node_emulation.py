#!/usr/bin/env python3
"""
nuscenes_node_emulation.py -- Emulate low-resolution smart nodes on nuScenes mini and measure
recall vs distance and vs pixels on target against the real 3D annotations.

Each 1600x900 camera image (HFOV about 65 deg) is re-split into node views:

    full1280        conventional reference: YOLO11n on the whole image at 1280 px wide
    n1              1 node, whole image at 256x144 (4.0 px/deg)
    n2 / n3 / n6    2, 3 or 6 node FOVs across the image, each resized to 256x256
                    (7.9 / 11.9 / 23.8 px/deg). Neighbouring tiles overlap by half a tile, as the
                    ring configurations do (2x coverage), so 3, 5 and 11 tiles per image.
    n2h / n3h / n6h the same at 256x128 (half the vertical FOV)

Tiles are placed with 25 % of their height above the horizon row and 75 % below (a node pitched
slightly down), clipped to the image.

Limit, stated in the report: this only re-splits existing roof-camera viewpoints. It cannot
create new mounting positions (bumper height, wide baselines), and the tile images come from a
high-quality sensor downsampled with area averaging, not from a cheap VGA sensor.

GPU: YOLO11n, batches of at most 22 tiles of 256x256 (estimated < 1 GB VRAM), then 1280x736
single images (estimated < 1.5 GB). Peak memory is printed at the end.

    python M03_offline_analysis/emulation/nuscenes_node_emulation.py [--max-samples N]
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

sys.path.insert(0, cm.SST)                                    # earlier work, imported not copied
sys.path.insert(0, cm.NUSC_SIM)
from metrics.accuracy import matched_gt                       # noqa: E402
from representations.objects import COCO_NAMES                # noqa: E402
import geometry as geo                                        # noqa: E402
import labels as lab                                          # noqa: E402

CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_BACK"]
PRED_GROUP = {"person": "person", "car": "vehicle", "truck": "vehicle", "bus": "vehicle", "train": "vehicle"}
GT_GROUP = {lab.CAR: "vehicle", lab.TRUCK: "vehicle", lab.BUS: "vehicle", lab.TRAILER: "vehicle",
            lab.PEDESTRIAN: "person"}
# variant -> (tiles across the image, network W, network H)
VARIANTS = {"n1": (1, 256, 144), "n2": (2, 256, 256), "n3": (3, 256, 256), "n6": (6, 256, 256),
            "n2h": (2, 256, 128), "n3h": (3, 256, 128), "n6h": (6, 256, 128)}
CONF = 0.25


def load_tables(root, version="v1.0-mini"):
    def load(name):
        with open(os.path.join(root, version, name + ".json")) as f:
            return json.load(f)
    idx = lambda rows: {r["token"]: r for r in rows}          # noqa: E731
    t = {k: idx(load(k)) for k in ("sample", "calibrated_sensor", "sensor", "ego_pose", "instance", "category")}
    t["sample_data"] = load("sample_data")
    t["anns"] = defaultdict(list)
    for a in load("sample_annotation"):
        t["anns"][a["sample_token"]].append(a)
    return t


def tiles_for(n, net_w, net_h, W, H, cy):
    """Crop rectangles (x0, y0, w, h) in image pixels for n node FOVs across the image, half-tile overlap."""
    if n == 1:
        return [(0, 0, W, H)]
    w = W / n
    h = w * net_h / net_w
    y0 = float(np.clip(cy - 0.25 * h, 0, H - h))
    return [(k * w / 2, y0, w, h) for k in range(2 * n - 1)]


def to_objects(result, x0=0.0, y0=0.0, sx=1.0, sy=1.0):
    """Ultralytics result -> list of {class (group), bbox [x, y, w, h] in full-image pixels, confidence}."""
    out = []
    for (a, b, c, d), k, p in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int),
                                  result.boxes.conf.cpu().numpy()):
        name = COCO_NAMES[k]
        if name in PRED_GROUP:
            out.append({"class": PRED_GROUP[name], "bbox": [x0 + a * sx, y0 + b * sy, (c - a) * sx, (d - b) * sy],
                        "confidence": float(p)})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-samples", type=int)
    p.add_argument("--no-baseline", action="store_true", help="skip the 1280 px conventional reference run")
    a = p.parse_args()

    import torch
    from ultralytics import YOLO
    model = YOLO(os.path.join(cm.SST, "weights", "yolo11n.pt"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    class_ids = [COCO_NAMES.index(c) for c in PRED_GROUP]

    t = load_tables(cm.NUSC_ROOT)
    key = defaultdict(dict)                                   # sample -> channel -> sample_data
    for sd in t["sample_data"]:
        if sd["is_key_frame"]:
            ch = t["sensor"][t["calibrated_sensor"][sd["calibrated_sensor_token"]]["sensor_token"]]["channel"]
            if ch in CAMS:
                key[sd["sample_token"]][ch] = sd
    samples = sorted(key)[:a.max_samples]
    print(f"nuScenes mini: {len(samples)} keyframes x {len(CAMS)} cameras, device {device}")

    rows, t0 = [], time.perf_counter()
    for si, stok in enumerate(samples):
        for ch in CAMS:
            sd = key[stok][ch]
            cs = t["calibrated_sensor"][sd["calibrated_sensor_token"]]
            ep = t["ego_pose"][sd["ego_pose_token"]]
            K = np.array(cs["camera_intrinsic"])
            T_cam_global = geo.invert_T(geo.make_T(ep["translation"], ep["rotation"])
                                        @ geo.make_T(cs["translation"], cs["rotation"]))
            bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
            H, W = bgr.shape[:2]

            # ground truth: real 3D boxes projected into this camera
            gts = []
            for ann in t["anns"][stok]:
                cat = t["category"][t["instance"][ann["instance_token"]]["category_token"]]["name"]
                group = GT_GROUP.get(lab.nuscenes_to_autoware(cat))
                if group is None:
                    continue
                T_obj = geo.make_T(ann["translation"], ann["rotation"])
                wid, length, height = ann["size"]
                box = geo.project_box_2d(K, T_cam_global, T_obj, (length, wid, height), (W, H))
                if box is None:
                    continue
                pc = T_cam_global @ np.array([*ann["translation"], 1.0])
                gts.append({"class": group, "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                            "category": cat, "dist": float(np.hypot(pc[0], pc[2])), "vis": int(ann["visibility_token"]),
                            "lidar_pts": ann["num_lidar_pts"], "token": ann["token"]})
            if not gts:
                continue

            hits, hits30 = {}, {}             # IoU 0.5 and IoU 0.3 (projected cuboids are loose boxes)
            # node variants: all tiles of one network size in one batch
            for v, (n, nw, nh) in VARIANTS.items():
                rects = tiles_for(n, nw, nh, W, H, K[1, 2])
                batch = []
                for x0, y0, w, h in rects:
                    crop = bgr[int(round(y0)):int(round(y0 + h)), int(round(x0)):int(round(x0 + w))]
                    batch.append(cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA))
                res = model.predict(batch, imgsz=(nh, nw), conf=CONF, classes=class_ids, device=device, verbose=False)
                preds = []
                for (x0, y0, w, h), r in zip(rects, res):
                    preds += to_objects(r, x0, y0, w / nw, h / nh)
                hits[v] = matched_gt(preds, gts)
                hits30[v] = matched_gt(preds, gts, thr=0.3)
            if not a.no_baseline:
                r = model.predict(bgr, imgsz=1280, conf=CONF, classes=class_ids, device=device, verbose=False)[0]
                hits["full1280"] = matched_gt(to_objects(r), gts)
                hits30["full1280"] = matched_gt(to_objects(r), gts, thr=0.3)

            for j, g in enumerate(gts):
                rows.append(dict(sample=stok, cam=ch, ann=g["token"], group=g["class"], category=g["category"],
                                 dist_m=g["dist"], vis=g["vis"], lidar_pts=g["lidar_pts"], h_img_px=g["bbox"][3],
                                 w_img_px=g["bbox"][2], **{f"hit_{v}": int(h[j]) for v, h in hits.items()},
                                 **{f"hit30_{v}": int(h[j]) for v, h in hits30.items()}))
        done = si + 1
        print(f"sample {done}/{len(samples)}  ETA {(time.perf_counter() - t0) / done * (len(samples) - done) / 60:4.1f} min",
              end="\r")
    print()

    out = cm.out_dir("emulation")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "nuscenes_records.csv"), index=False)
    print(f"{len(df)} ground-truth boxes in view, saved {os.path.join(out, 'nuscenes_records.csv')}")
    if device == "cuda":
        print(f"peak GPU memory allocated by torch: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (MEASURED)")
    print("Next: python M03_offline_analysis/emulation/nuscenes_analyse.py")


if __name__ == "__main__":
    main()
