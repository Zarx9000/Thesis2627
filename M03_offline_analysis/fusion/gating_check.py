#!/usr/bin/env python3
"""
gating_check.py -- Check A: can a cheap stage-1 gate pick the regions, and does a full model on crops keep quality?

Two-stage perception per camera image (nuScenes mini keyframes, 2,424 images, 2D labels from the emulation cache):
    stage 1 (gate)  YOLO11n int8 ROIs (cached), on the node:
                      n1    whole image at 256 px (this is ALSO what central gating would run on a downscaled stream)
                      t116  twelve native 256 px tiles (11.6 deg nodes), cross-tile NMS
                    gate confidence 0.25 or 0.35
    crop            per ROI a square crop of the FULL-resolution image: side = max(2.0 x box side, 192 px), shifted inside
                    the image. Chosen on the first 120 images among 1.2 / 128, 2.0 / 192 and 3.0 / 256 (MEASURED there:
                    tight crops cut objects and lose context; 2.0 / 192 lifted the t116 cascade from 0.69 / 0.88 to
                    0.96 / 1.06 of the central reference for pedestrians / vehicles; 3.0 / 256 gained little more)
    stage 2         YOLO11n float32 on each crop resized to 256x256 (the study's input-size rule), boxes mapped back,
                    NMS across crops (IoU 0.5 per group)

Measured, per distance bin and class, against the 2D ground truth (IoU 0.3, class-aware, as the emulation analysis):
    coverage   share of GT boxes with at least half their area inside some crop: the RECALL BOUND of gating
    recall     stage-2 recall on the crops
    reference  YOLO11n float32 on the whole image at 1280 px (central, cached): what full central processing finds
Central cost: stage-2 pixels (crops x 256^2) and GFLOPs (crops x YOLO11n at 256, MEASURED 1.04 GFLOPs) against the
1280 px whole-image detector (14.96 GFLOPs, MEASURED), per image: mean, p95, max.

GPU: about 20,000 crops of 256x256 through YOLO11n, estimated < 0.3 GB VRAM and a few minutes (stated before running).

    python M03_offline_analysis/fusion/gating_check.py [--max-images N]
    -> results/fusion/gating_check.csv, results/fusion/gating_cost.csv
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
import edge_camera as EC                                      # noqa: E402

sys.path.insert(0, cm.SST)
from representations.objects import COCO_NAMES                # noqa: E402
from nuscenes_detectors import CACHE as DET_CACHE, DETECTORS, TILING_NAMES   # noqa: E402
from nuscenes_detectors_analyse import greedy_hits, nms        # noqa: E402
from nuscenes_node_emulation import PRED_GROUP                 # noqa: E402

CROP_GROW, CROP_MIN, NET = 2.0, 192, 256       # chosen on 120 images from 1.2/128, 2.0/192, 3.0/256 (see docstring)
BINS = [0, 10, 20, 30, 40, 50, 200]
GROUP_ID = {"person": 0, "vehicle": 1}                         # 2D cache convention
GATES = [("n1", 0.25), ("n1", 0.35), ("t116", 0.25), ("t116", 0.35)]


def crops_for(rois, W, H):
    """Square full-resolution crops (x0, y0, side) for ROIs given as x0, y0, x1, y1."""
    out = []
    for x0, y0, x1, y1 in rois:
        s = min(max(CROP_GROW * max(x1 - x0, y1 - y0), CROP_MIN), min(W, H))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        out.append((float(np.clip(cx - s / 2, 0, W - s)), float(np.clip(cy - s / 2, 0, H - s)), float(s)))
    return out


def coverage(gt_xywh, crops):
    """bool per GT box: at least half of its area inside one crop."""
    cov = np.zeros(len(gt_xywh), bool)
    for x0, y0, s in crops:
        ix = np.clip(np.minimum(gt_xywh[:, 0] + gt_xywh[:, 2], x0 + s) - np.maximum(gt_xywh[:, 0], x0), 0, None)
        iy = np.clip(np.minimum(gt_xywh[:, 1] + gt_xywh[:, 3], y0 + s) - np.maximum(gt_xywh[:, 1], y0), 0, None)
        cov |= ix * iy >= 0.5 * gt_xywh[:, 2] * gt_xywh[:, 3]
    return cov


def main():
    global CROP_GROW, CROP_MIN
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-images", type=int)
    p.add_argument("--grow", type=float, default=CROP_GROW, help="crop side / ROI side")
    p.add_argument("--min-side", type=float, default=CROP_MIN, help="minimum crop side [px]")
    p.add_argument("--tag", default="", help="suffix for the output files")
    p.add_argument("--gates", help="comma-separated camera sources to use as gates at conf 0.25, e.g. n2,n3,n3o50")
    a = p.parse_args()
    CROP_GROW, CROP_MIN = a.grow, a.min_side
    import torch
    from ultralytics import YOLO
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(os.path.join(cm.SST, "weights", "yolo11n.pt"))
    class_ids = [COCO_NAMES.index(c) for c in PRED_GROUP]

    frames = D.frames()
    files = {c.img_idx: c.file for f in frames for c in f.cams.values()}
    gt = pd.read_csv(os.path.join(DET_CACHE, "gt.csv"))
    preds = np.load(os.path.join(DET_CACHE, "preds.npy"))
    ref = preds[(preds[:, 1] == DETECTORS.index("y11n")) & (preds[:, 2] == TILING_NAMES.index("full1280"))]
    global GATES
    if a.gates:
        GATES = [(g, 0.25) for g in a.gates.split(",")]
    gates = {s: EC.rois(s) for s in sorted({g for g, _ in GATES})}
    imgs = sorted(files)[:a.max_images]

    rec_rows, cost_rows = [], []
    t0 = time.perf_counter()
    for k, i in enumerate(imgs):
        g = gt[gt.img == i]
        gb, gg = g[["x", "y", "w", "h"]].to_numpy(), g.group.to_numpy()
        r = ref[ref[:, 0] == i]
        hit_ref = greedy_hits(r[:, 4:8], r[:, 9], r[:, 8], gb, gg, 0.3)
        base = [dict(img=i, dist=d, group=gr, vis=v, ref=h) for d, gr, v, h in zip(g.dist_m, gg, g.vis, hit_ref)]
        bgr = None
        for src, thr in GATES:
            b = gates[src].get(i, np.zeros((0, 6)))
            b = b[b[:, 4] >= thr]
            if bgr is None:
                bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, files[i]))
            H, W = bgr.shape[:2]
            cr = crops_for(b[:, :4], W, H)
            cov = coverage(gb, cr) if len(gb) else np.zeros(0, bool)
            det = []
            if cr:
                batch = [cv2.resize(bgr[int(y0):int(y0 + s), int(x0):int(x0 + s)], (NET, NET), interpolation=cv2.INTER_AREA)
                         for x0, y0, s in cr]
                for j in range(0, len(batch), 32):
                    res = model.predict(batch[j:j + 32], imgsz=NET, conf=0.25, classes=class_ids, device=dev, verbose=False)
                    for (x0, y0, s), rr in zip(cr[j:j + 32], res):
                        sc = s / NET
                        for (bx0, by0, bx1, by1), c, conf in zip(rr.boxes.xyxy.cpu().numpy(), rr.boxes.cls.cpu().numpy().astype(int),
                                                                 rr.boxes.conf.cpu().numpy()):
                            det.append((x0 + bx0 * sc, y0 + by0 * sc, (bx1 - bx0) * sc, (by1 - by0) * sc, conf,
                                        GROUP_ID[PRED_GROUP[COCO_NAMES[c]]]))
            det = np.array(det).reshape(-1, 6)
            if len(det):
                det = det[nms(det[:, :4], det[:, 4], det[:, 5])]
            hit = greedy_hits(det[:, :4], det[:, 5], det[:, 4], gb, gg, 0.3) if len(gb) else np.zeros(0, bool)
            for row, c, h in zip(base, cov, hit):
                rec_rows.append(dict(row, gate=f"{src}@{thr}", covered=bool(c), cascade=bool(h)))
            cost_rows.append(dict(img=i, gate=f"{src}@{thr}", crops=len(cr), rois=len(b), dets=len(det)))
        if (k + 1) % 250 == 0 or k + 1 == len(imgs):
            el = time.perf_counter() - t0
            print(f"image {k + 1}/{len(imgs)}  {el / 60:4.1f} min, ETA {el / (k + 1) * (len(imgs) - k - 1) / 60:4.1f} min", flush=True)

    rec, cost = pd.DataFrame(rec_rows), pd.DataFrame(cost_rows)
    rec["bin"] = pd.cut(rec.dist, BINS, right=False, labels=[f"{BINS[j]}-{BINS[j + 1]}" for j in range(len(BINS) - 1)])
    rec["cls"] = rec.group.map({0: "pedestrian", 1: "vehicle"})
    tab = rec.groupby(["gate", "cls", "bin"], observed=True).agg(n=("ref", "size"), reference=("ref", "mean"),
                                                                  coverage=("covered", "mean"), cascade=("cascade", "mean")).reset_index()
    tab["cascade_rel"] = tab.cascade / tab.reference
    allb = rec.groupby(["gate", "cls"]).agg(n=("ref", "size"), reference=("ref", "mean"), coverage=("covered", "mean"),
                                            cascade=("cascade", "mean")).reset_index()
    allb["bin"] = "all"
    allb["cascade_rel"] = allb.cascade / allb.reference
    tab = pd.concat([tab, allb])
    gf_crop, gf_full = cm.C("yolo11n_gflops_256"), cm.C("yolo11n_gflops_1280")
    cost["gflops"] = cost.crops * gf_crop
    cost["share_of_full"] = cost.gflops / gf_full
    cs = cost.groupby("gate").agg(crops_mean=("crops", "mean"), share_mean=("share_of_full", "mean"),
                                  share_p95=("share_of_full", lambda x: x.quantile(0.95)), share_max=("share_of_full", "max"),
                                  empty=("crops", lambda x: (x == 0).mean()), dets=("dets", "mean")).reset_index()
    out = cm.out_dir("fusion")
    if not a.max_images:
        tab.to_csv(os.path.join(out, f"gating_check{'_' + a.tag if a.tag else ''}.csv"), index=False, float_format="%.4f")
        cs.to_csv(os.path.join(out, f"gating_cost{'_' + a.tag if a.tag else ''}.csv"), index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(tab.round(3).to_string(index=False))
        print(cs.round(3).to_string(index=False))
    if dev == "cuda":
        print(f"peak GPU memory allocated by torch: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (MEASURED)")


if __name__ == "__main__":
    main()
