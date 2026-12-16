#!/usr/bin/env python3
"""
size_ladder_dets.py -- check B runner for interim report 4.2: COCO YOLO11s and YOLO11m FP32 on the node tiles, with
the same Ultralytics settings as the YOLO11n FP32 probe (zoo/probes_nuscenes.py --y11n-fp32).

Purpose: does a larger COCO model close the capacity part of the gap to Autoware on the 256 px node tiles? The run
         mirrors probes_nuscenes.y11n_fp32 line for line, with the weights as an argument (that function has the
         yolo11n path fixed and is not edited): tiles from zoo_nuscenes.tiles_bgr for n1, n3_o50 and t116 at 256 px
         (the same batch per image as the probe), Ultralytics predict imgsz 256, person class, scores down to 0.05,
         GPU with TF32 off. Boxes in 1600x900 image px, columns as the probe cache.
           --download      fetches the official yolo11s.pt and yolo11m.pt (Ultralytics assets release, about 19 and
                           39 MB) into data/models/yolo11/ and logs their sha256
           --model n       re-runs YOLO11n (M03 data/weights/yolo11n.pt) into y11n_fp32_rerun_dets.csv and compares
                           it with the probe cache y11n_fp32_dets.csv (same settings check; the probe log does not
                           record the Ultralytics version)
           --model s | m   writes data/zoo_cache/y11s_fp32_dets.csv or y11m_fp32_dets.csv
           --export-onnx   exports n, s, m to ONNX at a static 256 x 256 input (Ultralytics export, opset default) in
                           data/models/yolo11/, for the params and GMACs count of size_ladder_analyse.py
Inputs:  M03 data/weights/yolo11n.pt; M06 data/models/yolo11/yolo11{s,m}.pt; nuScenes mini;
         data/zoo_cache/y11n_fp32_dets.csv (check).
Outputs: M06 data/zoo_cache/y11{n_fp32_rerun,s_fp32,m_fp32}_dets.csv (img, size, til, tile, x, y, w, h, score) and
         data/zoo_cache/size_ladder_run_log.json (date, Ultralytics and torch versions, device, VRAM, minutes, weights
         sha256; the rerun check result); data/models/yolo11/*.pt, *.onnx.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_dets.py --download
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_dets.py --model n
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_dets.py --model s
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_dets.py --model m
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_dets.py --export-onnx
         GPU, a few minutes per model (MEASURED times in the run log). Run one at a time: each rewrites the run log.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(STUDY, "zoo"))
sys.path.insert(0, os.path.join(STUDY, "baseline"))
from probes_nuscenes import COLS, SCORE_STORE, SIZE, TILINGS                   # noqa: E402  (probe settings)
from autoware_yolox_nuscenes import cm, images, load_tables                    # noqa: E402
from zoo_nuscenes import CACHE, tiles_bgr                                      # noqa: E402

WDIR = os.path.join(STUDY, "data", "models", "yolo11")
WEIGHTS = {"n": os.path.join(cm.ROOT, "data", "weights", "yolo11n.pt"),
           "s": os.path.join(WDIR, "yolo11s.pt"), "m": os.path.join(WDIR, "yolo11m.pt")}
OUT = {"n": "y11n_fp32_rerun_dets.csv", "s": "y11s_fp32_dets.csv", "m": "y11m_fp32_dets.csv"}
LOG = os.path.join(CACHE, "size_ladder_run_log.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def yolo_fp32(weights, t, todo):
    """probes_nuscenes.y11n_fp32 with the weights as an argument (same tiles, batch, predict call, TF32 off)."""
    import torch
    from ultralytics import YOLO
    torch.backends.cudnn.allow_tf32 = False                               # strict FP32 on Ampere GPUs
    torch.backends.cuda.matmul.allow_tf32 = False
    model = YOLO(weights)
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


def compare_with_probe(new):
    """Rerun of YOLO11n against the probe cache: same detections per (image, tiling, tile), largest box and score
    difference after sorting by position (both stored to 3 decimals)."""
    old = pd.read_csv(os.path.join(CACHE, "y11n_fp32_dets.csv"))
    k = ["img", "til", "tile"]
    a, b = old.groupby(k).size(), new.groupby(k).size()
    same = a.sort_index().equals(b.sort_index())
    out = dict(probe_detections=int(len(old)), rerun_detections=int(len(new)), same_counts_per_tile=bool(same))
    if same:
        order = k + ["x", "y", "score"]
        oa = old.sort_values(order).reset_index(drop=True)
        nb = new.sort_values(order).reset_index(drop=True)
        out["max_abs_box_difference_px"] = float(np.abs(oa[["x", "y", "w", "h"]].to_numpy() - nb[["x", "y", "w", "h"]].to_numpy()).max())
        out["max_abs_score_difference"] = float(np.abs(oa.score.to_numpy() - nb.score.to_numpy()).max())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--download", action="store_true")
    g.add_argument("--model", choices=["n", "s", "m"])
    g.add_argument("--export-onnx", action="store_true")
    p.add_argument("--max-samples", type=int, help="test run on the first N samples (6 images each); writes *_test.csv")
    a = p.parse_args()
    import torch
    import ultralytics
    log = json.load(open(LOG)) if os.path.exists(LOG) else {}
    versions = dict(ultralytics=ultralytics.__version__, torch=torch.__version__)
    if a.download:
        from ultralytics.utils.downloads import attempt_download_asset
        os.makedirs(WDIR, exist_ok=True)
        for m in ("s", "m"):
            attempt_download_asset(WEIGHTS[m])
            log[f"weights_{m}"] = dict(path=os.path.relpath(WEIGHTS[m], STUDY).replace("\\", "/"),
                                       sha256=sha256(WEIGHTS[m]), bytes=os.path.getsize(WEIGHTS[m]),
                                       date=time.strftime("%Y-%m-%d %H:%M"), source="Ultralytics assets release "
                                       "(attempt_download_asset)", **versions)
        log["weights_n"] = dict(path="M03_offline_analysis/data/weights/yolo11n.pt", sha256=sha256(WEIGHTS["n"]))
    elif a.export_onnx:
        from ultralytics import YOLO
        for m in ("n", "s", "m"):
            src = WEIGHTS[m]
            if m == "n":                                              # do not write next to M03's weights
                import shutil
                src = os.path.join(WDIR, "yolo11n.pt")
                shutil.copyfile(WEIGHTS["n"], src)
            f = YOLO(src).export(format="onnx", imgsz=SIZE, dynamic=False, simplify=True, device="cpu")
            log[f"onnx_{m}"] = dict(path=os.path.relpath(f, STUDY).replace("\\", "/"), sha256=sha256(f),
                                    imgsz=SIZE, date=time.strftime("%Y-%m-%d %H:%M"), **versions)
    else:
        t = load_tables(cm.NUSC_ROOT)
        todo = list(images(t, a.max_samples))
        rows, minutes, device, vram = yolo_fp32(WEIGHTS[a.model], t, todo)
        name = OUT[a.model].replace(".csv", "_test.csv") if a.max_samples else OUT[a.model]
        df = pd.DataFrame(rows, columns=COLS)
        df.to_csv(os.path.join(CACHE, name), index=False, float_format="%.3f")
        entry = dict(date=time.strftime("%Y-%m-%d %H:%M"), images=len(todo), detections_stored=len(rows),
                     score_stored=SCORE_STORE, minutes_total=minutes, device=device, max_vram_mib=vram,
                     weights_sha256=sha256(WEIGHTS[a.model]), runtime="Ultralytics predict FP32, TF32 off",
                     imgsz=SIZE, tilings=TILINGS, classes="person", **versions)
        if a.model == "n" and not a.max_samples:
            entry["check_vs_probe_cache"] = compare_with_probe(pd.read_csv(os.path.join(CACHE, name)))
        log[name] = entry
    with open(LOG, "w") as fh:
        json.dump(log, fh, indent=1)
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
