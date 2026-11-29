#!/usr/bin/env python3
"""
sweep_detections.py -- 2D detections on EVERY camera image of nuScenes mini (12 Hz), for tracking.

Same detectors and tilings as emulation/nuscenes_detectors.py (functions imported, not copied), but only
the three camera sources the fusion bundles use:
    n1        YOLO11n int8, whole image at 256x144 padded to 256x256      CPU (ONNX Runtime)
    t116      YOLO11n int8, 12 native 256 px tiles (11.6 deg nodes)       CPU
    full1280  YOLO11n float32 on the whole image at 1280 px                GPU (user-approved exception to the
                                                                           256 px input rule, 2026-11-16)

Rows: (image index, detector id, tiling id, tile index, x, y, w, h, conf, group), as in preds.npy.
Image index = position in data/fusion_cache/sweep_images.csv (sample_data token, channel, timestamp).

    python M03_offline_analysis/fusion/sweep_detections.py [--max-images N]
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "emulation"))
import common as cm                                           # noqa: E402
import data as D                                              # noqa: E402

sys.path.insert(0, cm.SST)
from representations.objects import COCO_NAMES                # noqa: E402
from nuscenes_detectors import (CONF, DETECTORS, NET, TILING_NAMES, build_int8, rows_from,   # noqa: E402
                                tile_rects)
from nuscenes_node_emulation import PRED_GROUP, load_tables   # noqa: E402

OUT_PREDS = os.path.join(D.CACHE, "sweep_preds.npy")
OUT_INDEX = os.path.join(D.CACHE, "sweep_images.csv")


def camera_images():
    t = load_tables(cm.NUSC_ROOT)
    rows = []
    for sd in t["sample_data"]:
        ch = t["sensor"][t["calibrated_sensor"][sd["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        if ch in D.CAMS:
            rows.append(dict(token=sd["token"], channel=ch, timestamp=sd["timestamp"], file=sd["filename"],
                             key=sd["is_key_frame"], sample=sd["sample_token"],
                             cy=t["calibrated_sensor"][sd["calibrated_sensor_token"]]["camera_intrinsic"][1][2]))
    return pd.DataFrame(rows).sort_values(["timestamp", "channel"]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-images", type=int)
    a = p.parse_args()
    import torch
    from ultralytics import YOLO
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    int8 = YOLO(build_int8(), task="detect")
    y11n = YOLO(os.path.join(cm.SST, "weights", "yolo11n.pt"))
    class_ids = [COCO_NAMES.index(c) for c in PRED_GROUP]
    imgs = camera_images()
    if a.max_images:
        imgs = imgs.iloc[:a.max_images]
    d_int8, d_y11n = DETECTORS.index("y11n_int8"), DETECTORS.index("y11n")
    rows, t0 = [], time.perf_counter()
    t_gpu = t_cpu = 0.0
    for i, r in enumerate(imgs.itertuples()):
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, r.file))
        H, W = bgr.shape[:2]
        small = cv2.resize(bgr, (NET, 144), interpolation=cv2.INTER_AREA)
        pad = np.full((NET, NET, 3), 114, np.uint8)
        pad[56:200] = small
        batch, meta = [pad], [(TILING_NAMES.index("n1"), 0, 0.0, -56 * W / NET, W / NET)]
        for k, (x0, y0, w) in enumerate(tile_rects("t116", W, H, r.cy)):
            crop = bgr[int(round(y0)):int(round(y0 + w)), int(round(x0)):int(round(x0 + w))]
            batch.append(cv2.resize(crop, (NET, NET), interpolation=cv2.INTER_AREA))
            meta.append((TILING_NAMES.index("t116"), k, x0, y0, w / NET))
        tc = time.perf_counter()
        res = int8.predict(batch, imgsz=NET, conf=CONF, classes=class_ids, device="cpu", verbose=False)
        t_cpu += time.perf_counter() - tc
        for (til, k, x0, y0, s), rr in zip(meta, res):
            rows += rows_from(rr, i, d_int8, til, k, x0, y0, s)
        tg = time.perf_counter()
        rr = y11n.predict(bgr, imgsz=1280, conf=CONF, classes=class_ids, device=dev, verbose=False)[0]
        t_gpu += time.perf_counter() - tg
        rows += rows_from(rr, i, d_y11n, TILING_NAMES.index("full1280"), 0, 0.0, 0.0, 1.0)
        if (i + 1) % 500 == 0 or i + 1 == len(imgs):
            el = time.perf_counter() - t0
            print(f"image {i + 1}/{len(imgs)}  {el / 60:5.1f} min, ETA {el / (i + 1) * (len(imgs) - i - 1) / 60:5.1f} min "
                  f"(int8 CPU {t_cpu / (i + 1) * 1e3:.0f} ms, 1280 px GPU {t_gpu / (i + 1) * 1e3:.0f} ms per image)", flush=True)
    os.makedirs(D.CACHE, exist_ok=True)
    tag = "" if not a.max_images else "_smoke"
    imgs.to_csv(OUT_INDEX.replace(".csv", f"{tag}.csv"), index=False)
    np.save(OUT_PREDS.replace(".npy", f"{tag}.npy"), np.array(rows, np.float32))
    print(f"{len(imgs)} images, {len(rows)} detections")
    if dev == "cuda":
        print(f"peak GPU memory allocated by torch: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (MEASURED)")


if __name__ == "__main__":
    main()
