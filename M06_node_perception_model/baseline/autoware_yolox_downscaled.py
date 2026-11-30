#!/usr/bin/env python3
"""
autoware_yolox_downscaled.py -- Autoware's YOLOX-s+ on nuScenes mini images downscaled to node-equivalent resolution.

Purpose: the measured "model vs layout" test for the pixel-height analysis (zoo/zoo_pixel_height.py). A node at
         tiling T and input size S sees a pedestrian of image height h at S / TILE_W[T] x h network pixels; Autoware's
         letterbox sees it at 0.6 x h. Downscaling the camera image by f = S / TILE_W[T] (cv2 INTER_AREA, as the M03
         node tiles) and then running Autoware's normal pipeline (letterbox, which now upsamples to 960 because
         f < 0.6, decode, NMS) gives Autoware's model the same pixel information about each pedestrian as the node
         (h x f pixels; upsampling adds none), over the full camera view (no tiles, no vertical cut-off).
         Factors: 0.48 (n3_o50), 0.32 (n2), 0.16 (n1), all for 256 px nodes. A factor above 0.6 would change nothing,
         because the letterbox would shrink the image to 960 px anyway.
         Boxes are scaled back to the 1600x900 image so the step 1 ground truth (gt.csv) applies unchanged.
         Everything else is the step 1 runner (imported, not copied): same model, channel order and input scale as
         the step 1 run log, same decode, score store 0.05, class-agnostic NMS 0.7. CPU FP32 onnxruntime, as step 1.
Inputs:  Autoware's ONNX and nuScenes mini (paths from autoware_yolox_nuscenes.py); data/baseline_cache/run_log.json
         (channel order, norm, sigmoid flag of step 1); data/baseline_cache/autoware_dets.csv (--check only).
Outputs: M06_node_perception_model/data/baseline_cache/autoware_dets_down_f{f}.csv (img, cls, score, x, y, w, h in
         1600x900 image px; one file per factor, written when that factor is done) and
         autoware_dets_down_run_log.json (settings, ms per forward pass, minutes per factor, MEASURED).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/autoware_yolox_downscaled.py --check 20
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/autoware_yolox_downscaled.py [--factors 0.48 0.32 0.16]
         --check runs f = 1.0 on N images and compares with the step 1 cache (must match: same code path).
         CPU only; about 32 min per factor for 2,424 images at step 1 speed (MEASURED), at most about 1.6 h for three
         factors (the 20-image check ran faster than that, so the actual time is logged per factor).
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd

from autoware_yolox_nuscenes import CACHE, MODEL, cm, decode, grids, images, letterbox, load_classes, load_tables

FACTORS = (256 / (1600 / 3), 256 / 800, 256 / 1600)   # n3_o50, n2, n1 at 256 px: 0.48, 0.32, 0.16 (DERIVED)


def run_factor(sess, t, todo, f, classes, grid, step1):
    """Detections of one downscale factor, in 1600x900 image px. Returns (rows, ms per forward pass)."""
    rows, ms = [], []
    t0 = time.perf_counter()
    for n, (idx, stok, ch, sd) in enumerate(todo, 1):
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
        H, W = bgr.shape[:2]
        w, h = int(round(W * f)), int(round(H * f))
        small = bgr if (w, h) == (W, H) else cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        x, s = letterbox(small, step1["channel_order"], step1["norm"])
        t1 = time.perf_counter()
        o = sess.run(["output"], {"images": x})[0]
        ms.append((time.perf_counter() - t1) * 1000)
        d = decode(o, grid, s, w, h, classes, step1["sigmoid_in_graph"])
        sx, sy = W / w, H / h                                              # back to the full image
        rows += [(idx, int(c), sc, bx * sx, by * sy, bw * sx, bh * sy) for c, sc, bx, by, bw, bh in d]
        print(f"f {f:.3f}: image {n}/{len(todo)}  ETA {(time.perf_counter() - t0) / n * (len(todo) - n) / 60:5.1f} min",
              end="\r")
    print()
    return rows, ms


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", type=int, metavar="N", help="f = 1.0 on N images against the step 1 cache, then stop")
    p.add_argument("--factors", type=float, nargs="+", default=list(FACTORS))
    a = p.parse_args()

    import onnxruntime as ort
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    classes, grid = load_classes(), grids()
    t = load_tables(cm.NUSC_ROOT)
    step1 = json.load(open(os.path.join(CACHE, "run_log.json")))
    todo = list(images(t))
    if len(todo) != step1["images"]:
        raise SystemExit(f"{len(todo)} images, step 1 had {step1['images']}")

    if a.check:
        rows, _ = run_factor(sess, t, todo[:a.check], 1.0, classes, grid, step1)
        new = pd.DataFrame(rows, columns=["img", "cls", "score", "x", "y", "w", "h"]).round(4)
        old = pd.read_csv(os.path.join(CACHE, "autoware_dets.csv"))
        old = old[old.img < a.check]
        same = len(new) == len(old) and np.allclose(new.sort_values(["img", "score", "x"])[["score", "x", "y", "w", "h"]],
                                                    old.sort_values(["img", "score", "x"])[["score", "x", "y", "w", "h"]],
                                                    atol=1e-3)
        print(f"check f = 1.0 on {a.check} images: {len(new)} detections vs {len(old)} in the step 1 cache, "
              f"identical: {same}")
        raise SystemExit(0 if same else 1)

    log_path = os.path.join(CACHE, "autoware_dets_down_run_log.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else dict(factors={})
    for f in a.factors:
        t0 = time.perf_counter()
        rows, ms = run_factor(sess, t, todo, f, classes, grid, step1)
        name = f"autoware_dets_down_f{f:.3f}.csv"
        pd.DataFrame(rows, columns=["img", "cls", "score", "x", "y", "w", "h"]).to_csv(
            os.path.join(CACHE, name), index=False, float_format="%.4f")
        log["factors"][f"{f:.3f}"] = dict(
            date=time.strftime("%Y-%m-%d %H:%M"), file=name, images=len(todo), detections_stored=len(rows),
            downscale="cv2 INTER_AREA to round(1600 f) x round(900 f), then Autoware letterbox to 960",
            ms_median=float(np.median(ms)), minutes_total=(time.perf_counter() - t0) / 60)
        log.update(model=os.path.basename(MODEL), runtime=f"onnxruntime {ort.__version__} CPU FP32",
                   channel_order=step1["channel_order"], norm=step1["norm"],
                   sigmoid_in_graph=step1["sigmoid_in_graph"])
        with open(log_path, "w") as fh:                                    # after every factor: partial runs usable
            json.dump(log, fh, indent=1)
        print(f"written {name}: {len(rows)} detections, {log['factors'][f'{f:.3f}']['minutes_total']:.1f} min")


if __name__ == "__main__":
    main()
