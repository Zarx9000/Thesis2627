#!/usr/bin/env python3
"""
probes_nuscenes.py -- two probes that split the node "model" gap: Autoware's YOLOX-s+ on the 256 px node tiles, and
YOLO11n FP32 on the same tiles (against the int8 cache of step 2).

Purpose: at the n3_o50 pixel scale Autoware loses no recall, so the +0.19 gap to the node (MEASURED, step 2 and
         results/zoo_pixel_height_gap.csv) is "model" in the wide sense
         (input size, capacity and training, quantisation). Two runs on exactly the node tiles of step 2 (M03 tilings
         n1, n3_o50, t116 at 256 px, built by zoo_nuscenes.tiles_bgr) separate these parts:
           --autoware-tiles  Autoware's own model (same ONNX, BGR, no scaling, as step 1) on each 256 px tile at its
                             native size, i.e. no upsampling: the tiles are placed in a 3 x 3 mosaic of 256 px cells
                             with 96 px gaps on the 960 px input, padding 114 (Autoware's letterbox value); 18 tiles
                             per camera image, two forward passes. A box belongs to the cell that holds its centre and
                             is clipped to that cell; boxes in the gaps are dropped. Pedestrian class only. Compared
                             with Autoware downscaled to 0.48 (960 px input, upsampled) this isolates network input
                             size; compared with the node models it isolates capacity and training at the same input.
                             The mosaic shares one forward pass between tiles (context across the gaps is possible,
                             and Autoware's class-agnostic NMS at 0.7 runs over the whole mosaic before boxes are
                             assigned to cells, so a large box spilling over a gap could suppress a box in the
                             neighbouring tile: a deviation from one tile per pass, likely small with 96 px gaps).
           --y11n-fp32       YOLO11n FP32 (M03's yolo11n.pt, Ultralytics predict, imgsz 256, person, scores down to
                             0.05) on the same tiles, on the GPU when available with TF32 disabled (strict FP32);
                             compared with the int8 cache of step 2 this isolates quantisation (and CPU vs GPU
                             numerics, which are small at FP32).
Inputs:  Autoware's ONNX (baseline/autoware_yolox_nuscenes.py paths), M03 data/weights/yolo11n.pt, nuScenes mini;
         data/baseline_cache/run_log.json (Autoware input convention of step 1).
Outputs: M06 data/zoo_cache/aw_tiles_dets.csv and y11n_fp32_dets.csv (img, size, til, tile, x, y, w, h, score; boxes in
         1600x900 image px, as the step 2 caches) and probes_run_log.json (settings, minutes, device; MEASURED).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/probes_nuscenes.py --y11n-fp32 [--max-samples N]
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/probes_nuscenes.py --autoware-tiles [--max-samples N]
         --autoware-tiles: CPU, 50 min for 2,424 images (MEASURED 2026-11-30, probes_run_log.json).
         --y11n-fp32: about 3 min on the GPU, 110 MiB VRAM (MEASURED 2026-11-30).
         Do not run both at once: each rewrites probes_run_log.json from the copy it read at start.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(STUDY, "baseline"))
from autoware_yolox_nuscenes import (CACHE as BASE_CACHE, MODEL, NET, cm, decode, grids, images,  # noqa: E402
                                     lab, load_classes, load_tables)
from zoo_nuscenes import CACHE, tiles_bgr                                                       # noqa: E402

TILINGS = ["n1", "n3_o50", "t116"]
SIZE, CELL, GAP = 256, 256, 96
CELLS = [(c * (CELL + GAP), r * (CELL + GAP)) for r in range(3) for c in range(3)]    # (x, y) of 9 cells on 960 px
SCORE_STORE = 0.05
COLS = ["img", "size", "til", "tile", "x", "y", "w", "h", "score"]


def autoware_tiles(sess, t, todo, step1):
    classes, grid = load_classes(), grids()
    rows, t0 = [], time.perf_counter()
    for n, (idx, stok, ch, sd) in enumerate(todo, 1):
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
        cy = t["calibrated_sensor"][sd["calibrated_sensor_token"]]["camera_intrinsic"][1][2]
        batch, meta = tiles_bgr(bgr, cy, SIZE, TILINGS)
        for j in range(0, len(batch), len(CELLS)):
            canvas = np.full((NET, NET, 3), 114, np.float32)
            group = list(zip(batch[j:j + len(CELLS)], meta[j:j + len(CELLS)], CELLS))
            for tile, _, (cx, cy0) in group:
                img = tile if step1["channel_order"] == "bgr" else tile[:, :, ::-1]
                canvas[cy0:cy0 + CELL, cx:cx + CELL] = img
            x = (canvas * step1["norm"]).transpose(2, 0, 1)[None]
            out = sess.run(["output"], {"images": x})[0]
            dets = decode(out, grid, 1.0, NET, NET, classes, step1["sigmoid_in_graph"], SCORE_STORE)
            for c, sc, bx, by, bw, bh in dets:
                if int(c) != lab.PEDESTRIAN:
                    continue
                mx, my = bx + bw / 2, by + bh / 2
                for _, (til, k, x0, y0, s), (cx, cy0) in group:
                    if cx <= mx < cx + CELL and cy0 <= my < cy0 + CELL:
                        a, b = max(bx, cx) - cx, max(by, cy0) - cy0                  # clip to the cell, tile px
                        a2, b2 = min(bx + bw, cx + CELL) - cx, min(by + bh, cy0 + CELL) - cy0
                        rows.append((idx, SIZE, til, k, x0 + a * s, y0 + b * s, (a2 - a) * s, (b2 - b) * s, float(sc)))
                        break
        print(f"image {n}/{len(todo)}  ETA {(time.perf_counter() - t0) / n * (len(todo) - n) / 60:5.1f} min", end="\r")
    print()
    return rows, (time.perf_counter() - t0) / 60


def y11n_fp32(t, todo):
    import torch
    from ultralytics import YOLO
    torch.backends.cudnn.allow_tf32 = False                               # strict FP32 on Ampere GPUs
    torch.backends.cuda.matmul.allow_tf32 = False
    model = YOLO(os.path.join(cm.ROOT, "data", "weights", "yolo11n.pt"))
    device = 0 if torch.cuda.is_available() else "cpu"
    rows, t0 = [], time.perf_counter()
    for n, (idx, stok, ch, sd) in enumerate(todo, 1):
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
        cy = t["calibrated_sensor"][sd["calibrated_sensor_token"]]["camera_intrinsic"][1][2]
        batch, meta = tiles_bgr(bgr, cy, SIZE, TILINGS)
        res = model.predict(batch, imgsz=SIZE, conf=SCORE_STORE, classes=[0], device=device, verbose=False)
        for (til, k, x0, y0, s), r in zip(meta, res):
            for (a_, b_, c_, d_), sc in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                rows.append((idx, SIZE, til, k, x0 + a_ * s, y0 + b_ * s, (c_ - a_) * s, (d_ - b_) * s, float(sc)))
        print(f"image {n}/{len(todo)}  ETA {(time.perf_counter() - t0) / n * (len(todo) - n) / 60:5.1f} min", end="\r")
    print()
    vram = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    return rows, (time.perf_counter() - t0) / 60, str(device), vram


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--autoware-tiles", action="store_true")
    g.add_argument("--y11n-fp32", action="store_true")
    p.add_argument("--max-samples", type=int, help="test run on the first N samples (6 images each); writes *_test.csv")
    a = p.parse_args()
    t = load_tables(cm.NUSC_ROOT)
    todo = list(images(t, a.max_samples))
    tag = "_test" if a.max_samples else ""
    log_path = os.path.join(CACHE, "probes_run_log.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else {}
    if a.autoware_tiles:
        import onnxruntime as ort
        step1 = json.load(open(os.path.join(BASE_CACHE, "run_log.json")))
        sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
        rows, minutes = autoware_tiles(sess, t, todo, step1)
        name = f"aw_tiles_dets{tag}.csv"
        entry = dict(model=os.path.basename(MODEL), runtime=f"onnxruntime {ort.__version__} CPU FP32",
                     mosaic=f"3x3 cells of {CELL} px, gaps {GAP} px, pad 114", tilings=TILINGS, class_kept="PEDESTRIAN")
    else:
        rows, minutes, device, vram = y11n_fp32(t, todo)
        name = f"y11n_fp32_dets{tag}.csv"
        entry = dict(model="M03 data/weights/yolo11n.pt", runtime="Ultralytics predict FP32, TF32 off", device=device,
                     max_vram_mib=vram, tilings=TILINGS, classes="person")
    os.makedirs(CACHE, exist_ok=True)
    pd.DataFrame(rows, columns=COLS).to_csv(os.path.join(CACHE, name), index=False, float_format="%.3f")
    log[name] = dict(date=time.strftime("%Y-%m-%d %H:%M"), images=len(todo), detections_stored=len(rows),
                     score_stored=SCORE_STORE, minutes_total=minutes, **entry)
    with open(log_path, "w") as fh:
        json.dump(log, fh, indent=1)
    print(json.dumps(log[name], indent=1))


if __name__ == "__main__":
    main()
