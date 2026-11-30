#!/usr/bin/env python3
"""
autoware_yolox_nuscenes.py -- Autoware's default camera detector (YOLOX-s+ opt seg16cls, 960 px) on nuScenes mini.

Purpose: the M06 baseline (plan step 1, M03 interim test P4). Runs Autoware's own ONNX model on the same 404
         keyframes x 6 cameras as the M03 node tile test and stores its 2D detections and the projected ground
         truth for every Autoware class, so autoware_yolox_analyse.py can score it on the same labels as the nodes.
         Pre- and post-processing follow autoware_tensorrt_yolox (GitHub main, read 2026-11-30): letterbox with
         scale min(960/W, 960/H), image top-left, padding 114; YOLOX decode at strides 8/16/32, score = objectness
         x class score; class-agnostic greedy NMS at IoU 0.7. Detections are stored down to score 0.05; filtering
         them at Autoware's 0.35 gives exactly the deployed output (NMS lets a box be removed only by a higher one).
         Deviations: FP32 onnxruntime on the CPU (Autoware deploys TensorRT int8), cv2 bilinear resize (Autoware's
         GPU kernel rounds differently). Channel order and input scaling are not in the Autoware files read; the
         --check stage measures which variant works and the full run uses the flags given.
Inputs:  M02_autoware_nuscenes_replay/data/ml_models/tensorrt_yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx
         and label.txt (M02, read only); nuScenes mini in M02_autoware_nuscenes_replay/data/nuscenes/.
Outputs: M06_node_perception_model/data/baseline_cache/gt.csv (img, sample, cam, cls, group, dist_m, vis, x, y, w, h),
         autoware_dets.csv (img, cls, score, x, y, w, h; cls = Autoware ObjectClassification enum),
         run_log.json (settings, image count, median / p90 ms per image, MEASURED).
         --check writes figures/baseline_check_overlay.png and results/baseline_input_check.csv; it writes no cache.
         The check images are taken from the evaluation set itself (no separate tuning split).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/autoware_yolox_nuscenes.py --check 20
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/autoware_yolox_nuscenes.py \
             --channel-order bgr --norm 1 [--max-samples N]
         CPU only. Full run 2026-11-30: median 870 ms per forward pass, 32 min for 2,424 images (MEASURED,
         run_log.json; laptop CPU, onnxruntime FP32).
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
REPO = os.path.dirname(STUDY)
sys.path.insert(0, os.path.join(REPO, "M03_offline_analysis"))
import common as cm                                                    # noqa: E402  (M03 paths, imported not copied)

sys.path.insert(0, os.path.join(REPO, "M03_offline_analysis", "emulation"))
sys.path.insert(0, cm.SST)
sys.path.insert(0, cm.NUSC_SIM)
import geometry as geo                                                 # noqa: E402  (M02, read only)
import labels as lab                                                   # noqa: E402  (M02, read only)
from nuscenes_node_emulation import CAMS, GT_GROUP, load_tables        # noqa: E402  (M03)
from nuscenes_detectors_analyse import greedy_hits                    # noqa: E402  (M03)

MODEL_DIR = os.path.join(REPO, "M02_autoware_nuscenes_replay", "data", "ml_models", "tensorrt_yolox")
MODEL = os.path.join(MODEL_DIR, "yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx")
CACHE = os.path.join(STUDY, "data", "baseline_cache")
FIG = os.path.join(STUDY, "figures")

NET = 960
STRIDES = (8, 16, 32)
SCORE_STORE = 0.05            # stored; the analysis applies Autoware's score_threshold
SCORE_AUTOWARE = 0.35         # yolox_s_plus_opt.param.yaml
NMS_AUTOWARE = 0.7            # yolox_s_plus_opt.param.yaml, class-agnostic
GROUP_ID = {"person": 0, "vehicle": 1}

# YOLOX output index -> Autoware ObjectClassification enum, by name (label.txt order is not the enum order)
YOLOX_NAME_TO_ENUM = {"UNKNOWN": lab.UNKNOWN, "CAR": lab.CAR, "TRUCK": lab.TRUCK, "BUS": lab.BUS,
                      "BICYCLE": lab.BICYCLE, "MOTORBIKE": lab.MOTORCYCLE, "PEDESTRIAN": lab.PEDESTRIAN,
                      "ANIMAL": lab.ANIMAL}
# detection enum -> M03 group (as M03's PRED_GROUP: car, truck, bus -> vehicle; person -> person)
DET_GROUP = {lab.CAR: "vehicle", lab.TRUCK: "vehicle", lab.BUS: "vehicle", lab.PEDESTRIAN: "person"}


def load_classes():
    with open(os.path.join(MODEL_DIR, "label.txt")) as f:
        names = [ln.strip() for ln in f if ln.strip()]
    return np.array([YOLOX_NAME_TO_ENUM[n] for n in names])


def grids():
    """(N, 3) array of grid x, grid y, stride in Autoware's order: stride, then row, then column."""
    out = []
    for s in STRIDES:
        n = NET // s
        gy, gx = np.mgrid[0:n, 0:n]
        out.append(np.stack([gx.ravel(), gy.ravel(), np.full(n * n, s)], 1))
    return np.concatenate(out).astype(np.float32)


def letterbox(bgr, channel_order, norm):
    """Autoware letterbox: scale min(960/W, 960/H), top-left, pad 114, then multiply by norm. Returns (1,3,960,960), scale."""
    h, w = bgr.shape[:2]
    scale = min(NET / w, NET / h)
    rw, rh = int(scale * w), int(scale * h)
    img = bgr if channel_order == "bgr" else bgr[:, :, ::-1]
    canvas = np.full((NET, NET, 3), 114, np.float32)
    canvas[:rh, :rw] = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return (canvas * norm).transpose(2, 0, 1)[None], scale


def nms_agnostic(boxes, scores, thr):
    """Greedy, class-agnostic, suppress when IoU > thr (Autoware nmsSortedBboxes). boxes x0, y0, x1, y1."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in order:
        ok = True
        for j in keep:
            iw = min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0])
            ih = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
            inter = max(iw, 0) * max(ih, 0)
            if inter / (area[i] + area[j] - inter) > thr:
                ok = False
                break
        if ok:
            keep.append(i)
    return np.array(keep, int)


def decode(out, grid, scale, img_w, img_h, classes, sigmoid_in_graph, thr=SCORE_STORE):
    """Autoware generateYoloxProposals + NMS + rescale. Returns rows (cls enum, score, x, y, w, h) in image px."""
    o = out[0]
    obj, cls = o[:, 4], o[:, 5:]
    if not sigmoid_in_graph:
        obj, cls = 1 / (1 + np.exp(-obj)), 1 / (1 + np.exp(-cls))
    prob = obj[:, None] * cls                                         # one candidate per class above threshold
    a, k = np.nonzero(prob > thr)
    if len(a) == 0:
        return np.zeros((0, 6), np.float32)
    xc = (o[a, 0] + grid[a, 0]) * grid[a, 2]
    yc = (o[a, 1] + grid[a, 1]) * grid[a, 2]
    bw = np.exp(o[a, 2]) * grid[a, 2]
    bh = np.exp(o[a, 3]) * grid[a, 2]
    boxes = np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)
    score = prob[a, k]
    keep = nms_agnostic(boxes, score, NMS_AUTOWARE)
    b = boxes[keep] / scale
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, img_w - 1)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, img_h - 1)
    return np.column_stack([classes[k[keep]], score[keep], b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])


def images(t, max_samples=None):
    """Yield (img index, sample token, channel, sample_data) in M03's order: sorted samples, then CAMS."""
    key = {}
    for sd in t["sample_data"]:
        if sd["is_key_frame"]:
            ch = t["sensor"][t["calibrated_sensor"][sd["calibrated_sensor_token"]]["sensor_token"]]["channel"]
            if ch in CAMS:
                key.setdefault(sd["sample_token"], {})[ch] = sd
    idx = -1
    for stok in sorted(key)[:max_samples]:
        for ch in CAMS:
            idx += 1
            yield idx, stok, ch, key[stok][ch]


def gt_rows(t, img_idx, stok, ch, sd, W, H):
    """Projected 2D ground truth, same projection and filters as M03 nuscenes_detectors.py, for every Autoware class."""
    cs = t["calibrated_sensor"][sd["calibrated_sensor_token"]]
    ep = t["ego_pose"][sd["ego_pose_token"]]
    K = np.array(cs["camera_intrinsic"])
    T_cam_global = geo.invert_T(geo.make_T(ep["translation"], ep["rotation"]) @ geo.make_T(cs["translation"], cs["rotation"]))
    rows = []
    for ann in t["anns"][stok]:
        cat = t["category"][t["instance"][ann["instance_token"]]["category_token"]]["name"]
        cls = lab.nuscenes_to_autoware(cat)
        if cls is None:
            continue
        wid, length, height = ann["size"]
        box = geo.project_box_2d(K, T_cam_global, geo.make_T(ann["translation"], ann["rotation"]), (length, wid, height), (W, H))
        if box is None:
            continue
        pc = T_cam_global @ np.array([*ann["translation"], 1.0])
        g = GT_GROUP.get(cls)
        rows.append((img_idx, stok, ch, cls, GROUP_ID[g] if g else -1, float(np.hypot(pc[0], pc[2])),
                     int(ann["visibility_token"]), box[0], box[1], box[2] - box[0], box[3] - box[1]))
    return rows


def group_recall(dets, gts, score=SCORE_AUTOWARE, iou=0.3):
    """Recall of person + vehicle ground truth (visibility >= 2) at Autoware's threshold, M03 matching."""
    hit = tot = 0
    for d, g in zip(dets, gts):
        g = [r for r in g if r[4] >= 0 and r[6] >= 2]
        if not g:
            continue
        gb = np.array([r[7:11] for r in g]); gg = np.array([r[4] for r in g])
        d = [r for r in d if r[1] > score and int(r[0]) in DET_GROUP]
        pb = np.array([r[2:6] for r in d]).reshape(-1, 4)
        pg = np.array([GROUP_ID[DET_GROUP[int(r[0])]] for r in d])
        pc = np.array([r[1] for r in d])
        hit += int(greedy_hits(pb, pg, pc, gb, gg, iou).sum()); tot += len(g)
    return hit / max(tot, 1), tot


def check(sess, t, n, classes, grid):
    """Try 4 input variants on n images spread over the set; report output ranges and recall."""
    allimgs = list(images(t))
    pick = [allimgs[i] for i in np.linspace(0, len(allimgs) - 1, n).astype(int)]
    loaded = []
    for idx, stok, ch, sd in pick:
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
        H, W = bgr.shape[:2]
        loaded.append((bgr, gt_rows(t, idx, stok, ch, sd, W, H)))
    res = []
    for order in ("bgr", "rgb"):
        for norm in (1.0, 1 / 255):
            outs = []
            lo, hi = np.inf, -np.inf
            for bgr, _ in loaded:
                x, s = letterbox(bgr, order, norm)
                o = sess.run(["output"], {"images": x})[0]
                lo, hi = min(lo, o[0, :, 4:].min()), max(hi, o[0, :, 4:].max())
                outs.append((o, s, bgr.shape[1], bgr.shape[0]))
            sig = lo >= 0 and hi <= 1
            dets = [decode(o, grid, s, w, h, classes, sig) for o, s, w, h in outs]
            r, tot = group_recall(dets, [g for _, g in loaded])
            res.append(dict(order=order, norm=norm, obj_cls_min=float(lo), obj_cls_max=float(hi), sigmoid_in_graph=sig,
                            dets_per_img=np.mean([(d[:, 1] > SCORE_AUTOWARE).sum() for d in dets]), recall_iou30=r,
                            n_gt=tot, _dets=dets))
    df = pd.DataFrame(res)
    print(df.drop(columns="_dets").round(4).to_string(index=False))
    res_dir = os.path.join(STUDY, "results")
    os.makedirs(res_dir, exist_ok=True)
    df.drop(columns="_dets").assign(n_images=n).round(4).to_csv(os.path.join(res_dir, "baseline_input_check.csv"), index=False)
    print(f"check table written: {os.path.join(res_dir, 'baseline_input_check.csv')} (images from the evaluation set)")
    best = df.recall_iou30.idxmax()
    print(f"best variant: channel order {df.order[best]}, norm {df.norm[best]:.6g}")
    # overlay of 4 images with the best variant, for a visual check
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    names = {v: k for k, v in YOLOX_NAME_TO_ENUM.items()}
    for ax, i in zip(axs.ravel(), np.linspace(0, n - 1, 4).astype(int)):
        bgr, g = loaded[i]
        ax.imshow(bgr[:, :, ::-1]); ax.set_axis_off()
        for r in g:
            if r[6] >= 2:
                ax.add_patch(plt.Rectangle((r[7], r[8]), r[9], r[10], fill=False, ec="#00b894", lw=1))
        for c, sc, x, y, w, h in df._dets[best][i]:
            if sc > SCORE_AUTOWARE:
                ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="#f47230", lw=1.2))
                ax.text(x, y - 4, f"{names[int(c)]} {sc:.2f}", color="#f47230", fontsize=6)
    fig.suptitle(f"Autoware YOLOX-s+ FP32 (ORT), {df.order[best]}, norm {df.norm[best]:.4g}: orange = detections "
                 f"> {SCORE_AUTOWARE}, green = nuScenes ground truth (vis >= 2)", fontsize=9)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "baseline_check_overlay.png"), dpi=130)
    print(f"overlay written: {os.path.join(FIG, 'baseline_check_overlay.png')}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", type=int, metavar="N", help="try 4 input variants on N images, then stop")
    p.add_argument("--channel-order", choices=["bgr", "rgb"])
    p.add_argument("--norm", type=float, help="input multiplier (1 or 1/255 = 0.00392156862745098)")
    p.add_argument("--max-samples", type=int)
    a = p.parse_args()

    import onnxruntime as ort
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    classes, grid = load_classes(), grids()
    assert sess.get_outputs()[0].shape[1] == len(grid), "anchor count does not match strides 8/16/32"
    t = load_tables(cm.NUSC_ROOT)
    if a.check:
        check(sess, t, a.check, classes, grid)
        return
    if a.channel_order is None or a.norm is None:
        p.error("the full run needs --channel-order and --norm (run --check first)")

    sig = None
    gts, dets, ms = [], [], []
    todo = list(images(t, a.max_samples))
    t0 = time.perf_counter()
    for n, (idx, stok, ch, sd) in enumerate(todo, 1):
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
        H, W = bgr.shape[:2]
        gts += gt_rows(t, idx, stok, ch, sd, W, H)
        x, s = letterbox(bgr, a.channel_order, a.norm)
        t1 = time.perf_counter()
        o = sess.run(["output"], {"images": x})[0]
        ms.append((time.perf_counter() - t1) * 1000)
        if sig is None:                                               # decided once, from the first image
            sig = bool(o[0, :, 4:].min() >= 0 and o[0, :, 4:].max() <= 1)
        dets += [(idx, *r) for r in decode(o, grid, s, W, H, classes, sig)]
        print(f"image {n}/{len(todo)}  ETA {(time.perf_counter() - t0) / n * (len(todo) - n) / 60:5.1f} min", end="\r")
    print()

    os.makedirs(CACHE, exist_ok=True)
    pd.DataFrame(gts, columns=["img", "sample", "cam", "cls", "group", "dist_m", "vis", "x", "y", "w", "h"]).to_csv(
        os.path.join(CACHE, "gt.csv"), index=False)
    pd.DataFrame(dets, columns=["img", "cls", "score", "x", "y", "w", "h"]).astype({"img": int, "cls": int}).to_csv(
        os.path.join(CACHE, "autoware_dets.csv"), index=False, float_format="%.4f")
    log = dict(date=time.strftime("%Y-%m-%d %H:%M"), model=os.path.basename(MODEL), runtime="onnxruntime CPU FP32",
               channel_order=a.channel_order, norm=a.norm, sigmoid_in_graph=sig, score_stored=SCORE_STORE,
               score_autoware=SCORE_AUTOWARE, nms_autoware=NMS_AUTOWARE, images=len(todo), gt_boxes=len(gts),
               detections_stored=len(dets), ms_scope="ONNX forward pass incl. segmentation head; no decode or NMS",
               ms_median=float(np.median(ms)), ms_p90=float(np.percentile(ms, 90)),
               minutes_total=(time.perf_counter() - t0) / 60)
    with open(os.path.join(CACHE, "run_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
