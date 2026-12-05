#!/usr/bin/env python3
"""
reference_detectors.py -- two more full-image detectors on the step 1 images, to put Autoware's YOLOX-s+ in context.

Purpose: separate "trained on automotive data" from "large model" in the gap between Autoware and the node models.
           --tiny     Autoware's YOLOX-tiny (automotive training like YOLOX-s+, but small: 5.21 M params, 10.73 GMACs,
                      MEASURED in M03 model_comparison), ONNX from M03 model_comparison/models/downloaded/ (sha256
                      checked there). The file ends in TensorRT's EfficientNMS_TRT plugin, which onnxruntime cannot
                      run, so the graph is cut before it (outputs "boxes", centre format in network px, and "scores",
                      8 classes, objectness x class) and the plugin's step is redone here: per-class NMS at the
                      plugin's IoU 0.3, at most 100 boxes per image, scores stored down to 0.05 (the plugin's own
                      score threshold is 0.3). Input 960 x 608, letterboxed like Autoware (scale min(960 / W, 608 / H),
                      top-left, pad 114); channel order and scaling chosen with --tiny-check. Classes assumed in
                      Autoware's label.txt order (checked: --tiny-check prints recall per group).
           --yolo     YOLO11x and YOLO11n (Ultralytics COCO weights from M01, read only) on the full image at 1280 px,
                      as M03's full1280 reference (person, car, truck, bus, train), but scores stored down to 0.05 so
                      they can be compared at equal false positives. GPU when available.
         Ground truth: the step 1 cache (data/baseline_cache/gt.csv), same images in the same order.
Inputs:  nuScenes mini (paths from autoware_yolox_nuscenes.py / M03 common.py); the YOLOX-tiny ONNX; M01 weights
         yolo11x.pt, yolo11n.pt.
Outputs: M06 data/baseline_cache/tiny_dets.csv (img, cls, score, x, y, w, h; Autoware class enums, image px),
         yolo_full_dets.csv (img, model, group, score, x, y, w, h; group 0 person, 1 vehicle),
         reference_run_log.json (settings, timings, device; MEASURED).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/reference_detectors.py --tiny-check 20
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/reference_detectors.py --tiny --channel-order bgr --norm 1
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/reference_detectors.py --yolo
         --tiny: CPU; --yolo: GPU (YOLO11x at 1280 px, under 2 GB VRAM ASSUMED; CARLA must not be running).
         Do not run --tiny and --yolo at the same time (both rewrite reference_run_log.json).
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
sys.path.insert(0, HERE)
from autoware_yolox_nuscenes import (CACHE, DET_GROUP, GROUP_ID, cm, images, load_classes,   # noqa: E402
                                     load_tables)
from nuscenes_detectors_analyse import greedy_hits                    # noqa: E402  (M03)

TINY = os.path.join(REPO, "M03_offline_analysis", "model_comparison", "models", "downloaded", "yolox-tiny.onnx")
WEIGHTS = os.path.join(REPO, "M01_cv_kitti_playground", "smart_sensor_thesis", "weights")
TINY_W, TINY_H = 960, 608
TINY_NMS, TINY_MAX, SCORE_STORE = 0.3, 100, 0.05
YOLO_SIZE = 1280
LOG = os.path.join(CACHE, "reference_run_log.json")


def tiny_session():
    """onnxruntime session on the YOLOX-tiny graph cut before EfficientNMS_TRT (outputs boxes, scores)."""
    import onnx
    import onnxruntime as ort
    m = onnx.load(TINY)
    g = m.graph
    nms = [n for n in g.node if n.op_type == "EfficientNMS_TRT"]
    assert len(nms) == 1 and list(nms[0].input) == ["boxes", "scores"], "unexpected YOLOX-tiny graph"
    g.node.remove(nms[0])
    shapes = {"boxes": [1, None, 4], "scores": [1, None, 8]}
    del g.output[:]
    for name, shp in shapes.items():
        g.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shp))
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])


def tiny_input(bgr, channel_order, norm):
    h, w = bgr.shape[:2]
    scale = min(TINY_W / w, TINY_H / h)
    rw, rh = int(scale * w), int(scale * h)
    img = bgr if channel_order == "bgr" else bgr[:, :, ::-1]
    canvas = np.full((TINY_H, TINY_W, 3), 114, np.float32)
    canvas[:rh, :rw] = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return (canvas * norm).transpose(2, 0, 1)[None], scale


def nms(boxes, scores, thr):
    """Greedy NMS, suppress when IoU > thr. boxes x0, y0, x1, y1. Returns kept indices, best first."""
    order = np.argsort(-scores, kind="stable")
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while len(order):
        i, order = order[0], order[1:]
        keep.append(i)
        iw = np.clip(np.minimum(boxes[i, 2], boxes[order, 2]) - np.maximum(boxes[i, 0], boxes[order, 0]), 0, None)
        ih = np.clip(np.minimum(boxes[i, 3], boxes[order, 3]) - np.maximum(boxes[i, 1], boxes[order, 1]), 0, None)
        inter = iw * ih
        order = order[inter / (area[i] + area[order] - inter) <= thr]
    return np.array(keep, int)


def tiny_detect(sess, bgr, classes, channel_order, norm):
    """Rows (cls enum, score, x, y, w, h) in image px: per-class NMS like EfficientNMS_TRT, at most 100 boxes."""
    H, W = bgr.shape[:2]
    x, s = tiny_input(bgr, channel_order, norm)
    b, sc = sess.run(["boxes", "scores"], {"images": x})
    b, sc = b[0], sc[0]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    rows = []
    for k in range(sc.shape[1]):
        a = np.nonzero(sc[:, k] > SCORE_STORE)[0]
        if len(a):
            keep = a[nms(xyxy[a], sc[a, k], TINY_NMS)]
            rows += [(k, sc[i, k], *xyxy[i]) for i in keep]
    rows = sorted(rows, key=lambda r: -r[1])[:TINY_MAX]
    out = []
    for k, score, x0, y0, x1, y1 in rows:
        x0, x1 = np.clip([x0 / s, x1 / s], 0, W - 1)
        y0, y1 = np.clip([y0 / s, y1 / s], 0, H - 1)
        out.append((int(classes[k]), float(score), x0, y0, x1 - x0, y1 - y0))
    return out


def tiny_check(n):
    """Recall per group (IoU 0.3, visibility >= 2, 0 to 50 m, score > 0.3) for 4 input variants on n images."""
    sess, classes = tiny_session(), load_classes()
    gt = pd.read_csv(os.path.join(CACHE, "gt.csv"))
    t = load_tables(cm.NUSC_ROOT)
    todo = list(images(t))
    pick = [todo[i] for i in np.unique(np.linspace(0, len(todo) - 1, n).astype(int))]
    for order in ("bgr", "rgb"):
        for norm in (1.0, 1 / 255):
            found, total = {0: 0, 1: 0}, {0: 0, 1: 0}
            for idx, _, _, sd in pick:
                bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
                d = [r for r in tiny_detect(sess, bgr, classes, order, norm) if r[1] > 0.3 and r[0] in DET_GROUP]
                g = gt[(gt.img == idx) & (gt.group >= 0) & (gt.vis >= 2) & (gt.dist_m <= 50)]
                if not len(g):
                    continue
                db = np.array([r[2:] for r in d]).reshape(-1, 4)
                dg = np.array([GROUP_ID[DET_GROUP[r[0]]] for r in d])
                h = greedy_hits(db, dg, np.array([r[1] for r in d]), g[["x", "y", "w", "h"]].to_numpy(),
                                g.group.to_numpy(), 0.3)
                for gid in (0, 1):
                    found[gid] += int(h[g.group.to_numpy() == gid].sum())
                    total[gid] += int((g.group == gid).sum())
            print(f"{order} norm {norm:.5f}: person {found[0]}/{total[0]}, vehicle {found[1]}/{total[1]}")


def run_tiny(channel_order, norm):
    sess, classes = tiny_session(), load_classes()
    t = load_tables(cm.NUSC_ROOT)
    todo = list(images(t))
    rows, t0 = [], time.perf_counter()
    for n, (idx, _, _, sd) in enumerate(todo, 1):
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
        rows += [(idx, *r) for r in tiny_detect(sess, bgr, classes, channel_order, norm)]
        print(f"image {n}/{len(todo)}  ETA {(time.perf_counter() - t0) / n * (len(todo) - n) / 60:5.1f} min", end="\r")
    print()
    pd.DataFrame(rows, columns=["img", "cls", "score", "x", "y", "w", "h"]).to_csv(
        os.path.join(CACHE, "tiny_dets.csv"), index=False, float_format="%.4f")
    write_log("tiny", dict(model=os.path.basename(TINY), runtime="onnxruntime CPU FP32, graph cut before "
                           "EfficientNMS_TRT, per-class NMS 0.3 and max 100 boxes redone in Python",
                           channel_order=channel_order, norm=norm, score_stored=SCORE_STORE, images=len(todo),
                           detections=len(rows), minutes=(time.perf_counter() - t0) / 60))


def run_yolo():
    import torch
    from ultralytics import YOLO
    sys.path.insert(0, os.path.join(REPO, "M01_cv_kitti_playground", "smart_sensor_thesis"))
    from representations.objects import COCO_NAMES                      # M01, read only
    from nuscenes_node_emulation import PRED_GROUP                      # M03
    class_ids = [COCO_NAMES.index(c) for c in PRED_GROUP]
    dev = 0 if torch.cuda.is_available() else "cpu"
    t = load_tables(cm.NUSC_ROOT)
    todo = list(images(t))
    rows, info = [], {}
    for name in ("yolo11x", "yolo11n"):
        model = YOLO(os.path.join(WEIGHTS, f"{name}.pt"))
        info[name] = dict(params=int(sum(p.numel() for p in model.model.parameters())))
        if dev == 0:
            torch.cuda.reset_peak_memory_stats()                        # peak VRAM per model, not over both
        t0 = time.perf_counter()
        for n, (idx, _, _, sd) in enumerate(todo, 1):
            bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
            r = model.predict(bgr, imgsz=YOLO_SIZE, conf=SCORE_STORE, classes=class_ids, device=dev, verbose=False)[0]
            for (x0, y0, x1, y1), c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                              r.boxes.cls.cpu().numpy().astype(int)):
                rows.append((idx, name, GROUP_ID[PRED_GROUP[COCO_NAMES[k]]], float(c), x0, y0, x1 - x0, y1 - y0))
            print(f"{name} image {n}/{len(todo)}  ETA {(time.perf_counter() - t0) / n * (len(todo) - n) / 60:5.1f} min",
                  end="\r")
        print()
        info[name]["minutes"] = (time.perf_counter() - t0) / 60
        if dev == 0:
            info[name]["max_vram_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
        del model
        if dev == 0:
            torch.cuda.empty_cache()
    pd.DataFrame(rows, columns=["img", "model", "group", "score", "x", "y", "w", "h"]).to_csv(
        os.path.join(CACHE, "yolo_full_dets.csv"), index=False, float_format="%.4f")
    write_log("yolo", dict(runtime=f"Ultralytics predict FP32, imgsz {YOLO_SIZE}, conf {SCORE_STORE}, classes "
                           f"{list(PRED_GROUP)}", device=str(dev), images=len(todo), models=info))


def write_log(key, entry):
    log = {}
    if os.path.exists(LOG):                                             # re-read just before writing
        with open(LOG) as f:
            log = json.load(f)
    log[key] = dict(date=time.strftime("%Y-%m-%d %H:%M"), **entry)
    with open(LOG, "w") as f:
        json.dump(log, f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiny-check", type=int, metavar="N")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--channel-order", choices=["bgr", "rgb"])
    p.add_argument("--norm", type=float)
    p.add_argument("--yolo", action="store_true")
    a = p.parse_args()
    if sum([a.tiny_check is not None, a.tiny, a.yolo]) != 1:
        p.error("choose one of --tiny-check N, --tiny, --yolo")
    if a.tiny_check is not None:
        tiny_check(a.tiny_check)
    elif a.tiny:
        if a.channel_order is None or a.norm is None:
            p.error("--tiny needs --channel-order and --norm (run --tiny-check first)")
        run_tiny(a.channel_order, a.norm)
    else:
        run_yolo()


if __name__ == "__main__":
    main()
