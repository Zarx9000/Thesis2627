#!/usr/bin/env python3
"""
zoo_nuscenes.py -- ST's YOLOX-nano (st_yoloxn d033_w025, COCO person, int8) on the M03 node tiles of nuScenes mini.

Purpose: M06 plan step 2: an unmodified model for an STM32N6-class node (assumed candidate device), run at the
         angular resolutions of node layouts and compared with Autoware (step 1) and M03's YOLO11n int8 on identical
         tile pixels.
         Tiles: the M03 tilings (nuscenes_detectors.py: n1 = whole image at S x 0.5625 padded with 114, the other
         tilings square crops with INTER_AREA). Sizes: 256 px on all tilings; 192 and 320 px on n1, n3_o50, t116.
         Preprocessing (ST zoo config at commit 1423c78): RGB, scale 1/255. Decode (stm32ai-modelzoo-services
         postprocess.py, defaults for st_yoloxn in parse_config.py: strides 8/16/32, one anchor 0.5): per cell
         cx = (sigmoid(t0) + col) / G, cy = (sigmoid(t1) + row) / G, w = 0.5 exp(t2), h = 0.5 exp(t3) (image
         fractions), score = sigmoid(t4). NMS 0.5 per tile, at most 100 boxes. Stored down to score 0.05.
Inputs:  ST zoo st_yoloxn_d033_w025_{192,256,320}_qdq_int8.onnx (zoo commit 1423c78, fetched with --download to
         M06_node_perception_model/data/models/st_zoo/); nuScenes mini (M02, read only); image order of step 1;
         --yolo11n: M03_offline_analysis/data/weights/yolo11n_256_int8.onnx; --check and --variant-test:
         data/baseline_cache/gt.csv (step 1), --check also M03's data/emulation_cache/preds.npy.
Outputs: M06_node_perception_model/data/zoo_cache/st_yoloxn_dets.csv (img, size, til, tile, x, y, w, h, score; image
         px; til = index in M03's TILING_NAMES), run_log.json; data/models/st_zoo/download_log.json (URL, bytes, sha256);
         --check writes figures/zoo_check_overlay.png and prints a recall comparison with M03's YOLO11n int8.
         --yolo11n runs M03's own YOLO11n int8 ONNX (data/weights/yolo11n_256_int8.onnx, Ultralytics predict as M03,
         persons only) on the same 256 px tiles down to score 0.05: data/zoo_cache/y11n_int8_dets.csv and
         y11n_run_log.json (M03 cached it only from 0.25, too high for an equal false-positive comparison).
         --variant-test N scores the ST model two ways (objectness, objectness x sigmoid(class)) on N images (n3_o50,
         t116 at 256 px) and writes results/zoo_score_variant.csv (AP over all distances, IoU 0.3).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py --download
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py --check 20
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py [--max-samples N]
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py --yolo11n
         M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_nuscenes.py --variant-test 300
         CPU only; full run 2026-11-30: 17.5 min for 2,424 images (MEASURED, run_log.json).
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
REPO = os.path.dirname(STUDY)
sys.path.insert(0, os.path.join(STUDY, "baseline"))
from autoware_yolox_nuscenes import CACHE as BASE_CACHE, images   # noqa: E402  (step 1; also sets M03 paths)
import common as cm                                                # noqa: E402  (M03)
from nuscenes_node_emulation import load_tables                    # noqa: E402  (M03)
from nuscenes_detectors import TILINGS, TILING_NAMES, tile_rects   # noqa: E402  (M03)
from nuscenes_detectors_analyse import greedy_hits                 # noqa: E402  (M03)
from metrics.accuracy import box_iou                               # noqa: E402  (M01)

ZOO_COMMIT = "1423c78953a830903485135febe1dd98ff31aed8"
ZOO_URL = ("https://raw.githubusercontent.com/STMicroelectronics/stm32ai-modelzoo/{c}/object_detection/st_yoloxn/"
           "ST_pretrainedmodel_public_dataset/coco_2017_person/st_yoloxn_d033_w025_{s}/st_yoloxn_d033_w025_{s}_qdq_int8.onnx")
MODELS = os.path.join(STUDY, "data", "models", "st_zoo")
CACHE = os.path.join(STUDY, "data", "zoo_cache")
FIG = os.path.join(STUDY, "figures")

SIZES = {256: TILING_NAMES[:-2], 192: ["n1", "n3_o50", "t116"], 320: ["n1", "n3_o50", "t116"]}
ANCHOR = 0.5
SCORE_STORE = 0.05
NMS = 0.5
MAX_BOXES = 100


def model_path(s):
    return os.path.join(MODELS, f"st_yoloxn_d033_w025_{s}_qdq_int8.onnx")


def download():
    """The zoo stores models in Git LFS: read the pointer (raw host) for the sha256, fetch the file from the LFS media
    host, and keep it only if its sha256 matches the pointer."""
    os.makedirs(MODELS, exist_ok=True)
    log = {}
    for s in SIZES:
        url = ZOO_URL.format(c=ZOO_COMMIT, s=s)
        old = {}
        if os.path.exists(os.path.join(MODELS, "download_log.json")):
            old = json.load(open(os.path.join(MODELS, "download_log.json"))).get(str(s), {})
        if os.path.exists(model_path(s)) and old.get("sha256") == hashlib.sha256(open(model_path(s), "rb").read()).hexdigest():
            log[s] = old
            print(f"{os.path.basename(model_path(s))}: present, sha256 matches the earlier download log")
            continue
        if os.path.exists(model_path(s)):
            os.remove(model_path(s))                                    # unverified or damaged copy: fetch again
        pointer = urllib.request.urlopen(urllib.parse.quote(url, safe=":/")).read().decode()
        oid = pointer.split("oid sha256:")[1].split()[0]
        media = url.replace("raw.githubusercontent.com/STMicroelectronics/stm32ai-modelzoo/",
                            "media.githubusercontent.com/media/STMicroelectronics/stm32ai-modelzoo/")
        if not os.path.exists(model_path(s)):
            data = urllib.request.urlopen(urllib.parse.quote(media, safe=":/")).read()
            if hashlib.sha256(data).hexdigest() != oid:
                raise SystemExit(f"sha256 mismatch for {media}; nothing written")
            with open(model_path(s), "wb") as f:
                f.write(data)
        data = open(model_path(s), "rb").read()
        sha = hashlib.sha256(data).hexdigest()
        assert sha == oid, f"{model_path(s)} does not match the LFS pointer"
        log[s] = dict(url=media, lfs_pointer=url, bytes=len(data), sha256=sha)
        print(f"{os.path.basename(model_path(s))}: {len(data)} bytes, sha256 matches the LFS pointer")
    with open(os.path.join(MODELS, "download_log.json"), "w") as f:
        json.dump(log, f, indent=1)


def tiles_bgr(bgr, cy, size, tilings):
    """Tile images (BGR uint8) and their placement (til id, tile idx, x0, y0, image px per network px), as M03."""
    H, W = bgr.shape[:2]
    batch, meta = [], []
    if "n1" in tilings:
        h = int(round(size * 144 / 256))
        off = (size - h) // 2
        pad = np.full((size, size, 3), 114, np.uint8)
        pad[off:off + h] = cv2.resize(bgr, (size, h), interpolation=cv2.INTER_AREA)
        batch.append(pad); meta.append((TILING_NAMES.index("n1"), 0, 0.0, -off * W / size, W / size))
    for name in tilings:
        if name == "n1":
            continue
        for k, (x0, y0, w) in enumerate(tile_rects(name, W, H, cy)):
            crop = bgr[int(round(y0)):int(round(y0 + w)), int(round(x0)):int(round(x0 + w))]
            batch.append(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA))
            meta.append((TILING_NAMES.index(name), k, x0, y0, w / size))
    return batch, meta


def tiles(bgr, cy, size, tilings):
    """ST network input: RGB, NCHW, 0..1, with the placement of each tile."""
    batch, meta = tiles_bgr(bgr, cy, size, tilings)
    return np.stack(batch)[..., ::-1].transpose(0, 3, 1, 2).astype(np.float32) / 255.0, meta


def sig(v):
    return 1 / (1 + np.exp(-v))


def decode(outs, size, variant="obj"):
    """ST st_yoloxn decode for a batch. Returns per tile an (n, 5) array x, y, w, h (network px), score after NMS.
    variant "obj": score = sigmoid(objectness) (ST's services code); "obj_x_cls": times sigmoid(class) (test only)."""
    outs = sorted(outs, key=lambda o: o.shape[2], reverse=True)          # finest grid first
    per = []
    for b in range(outs[0].shape[0]):
        cand = []
        for o in outs:
            f = o[b].transpose(1, 2, 0)                                 # (G, G, 6), NHWC as ST's yolo_head
            G = f.shape[0]
            row, col = np.mgrid[0:G, 0:G]
            score = sig(f[..., 4]) * (sig(f[..., 5]) if variant == "obj_x_cls" else 1.0)
            m = score > SCORE_STORE
            if not m.any():
                continue
            cx = (sig(f[..., 0][m]) + col[m]) / G
            cy = (sig(f[..., 1][m]) + row[m]) / G
            w = ANCHOR * np.exp(f[..., 2][m])
            h = ANCHOR * np.exp(f[..., 3][m])
            x0, y0 = np.clip(cx - w / 2, 0, 1), np.clip(cy - h / 2, 0, 1)
            x1, y1 = np.clip(cx + w / 2, 0, 1), np.clip(cy + h / 2, 0, 1)
            cand.append(np.column_stack([x0, y0, x1 - x0, y1 - y0, score[m]]))
        if not cand:
            per.append(np.zeros((0, 5))); continue
        c = np.concatenate(cand)
        c[:, :4] *= size
        c = c[np.argsort(-c[:, 4], kind="stable")]
        iou = box_iou(c[:, :4], c[:, :4])
        keep, dead = [], np.zeros(len(c), bool)
        for i in range(len(c)):
            if dead[i]:
                continue
            keep.append(i)
            if len(keep) == MAX_BOXES:
                break
            dead |= iou[i] > NMS
        per.append(c[keep])
    return per


def run_image(sessions, bgr, cy, img_idx, sizes=SIZES):
    rows, ms = [], {}
    for size, tilings in sizes.items():
        x, meta = tiles(bgr, cy, size, tilings)
        sess = sessions[size]
        t1 = time.perf_counter()
        outs = sess.run(None, {sess.get_inputs()[0].name: x})
        ms[size] = (time.perf_counter() - t1) * 1000 / len(x)
        for (til, k, x0, y0, s), d in zip(meta, decode(outs, size)):
            for bx, by, bw, bh, sc in d:
                rows.append((img_idx, size, til, k, x0 + bx * s, y0 + by * s, bw * s, bh * s, sc))
    return rows, ms


def run_yolo11n(t, todo):
    """M03's YOLO11n int8 (unchanged model, Ultralytics predict as in M03) on the 256 px tiles, persons, down to 0.05."""
    from ultralytics import YOLO
    q_path = os.path.join(cm.ROOT, "data", "weights", "yolo11n_256_int8.onnx")
    model = YOLO(q_path, task="detect")
    rows, t0 = [], time.perf_counter()
    for n, (idx, stok, ch, sd) in enumerate(todo, 1):
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
        cy = t["calibrated_sensor"][sd["calibrated_sensor_token"]]["camera_intrinsic"][1][2]
        batch, meta = tiles_bgr(bgr, cy, 256, SIZES[256])
        for j in range(0, len(batch), 12):
            res = model.predict(batch[j:j + 12], imgsz=256, conf=SCORE_STORE, classes=[0], device="cpu", verbose=False)
            for (til, k, x0, y0, s), r in zip(meta[j:j + 12], res):
                for (a_, b_, c_, d_), sc in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    rows.append((idx, 256, til, k, x0 + a_ * s, y0 + b_ * s, (c_ - a_) * s, (d_ - b_) * s, float(sc)))
        print(f"image {n}/{len(todo)}  ETA {(time.perf_counter() - t0) / n * (len(todo) - n) / 60:5.1f} min", end="\r")
    print()
    os.makedirs(CACHE, exist_ok=True)
    det = pd.DataFrame(rows, columns=["img", "size", "til", "tile", "x", "y", "w", "h", "score"])
    det.to_csv(os.path.join(CACHE, "y11n_int8_dets.csv"), index=False, float_format="%.3f")
    log = dict(date=time.strftime("%Y-%m-%d %H:%M"), model="M03_offline_analysis/data/weights/yolo11n_256_int8.onnx",
               runtime="Ultralytics predict on the M03 int8 ONNX, CPU (as M03)", classes="person", score_stored=SCORE_STORE,
               nms="Ultralytics predict default", tilings=SIZES[256], images=len(todo), detections_stored=len(det),
               minutes_total=(time.perf_counter() - t0) / 60)
    with open(os.path.join(CACHE, "y11n_run_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    print(json.dumps(log, indent=1))


def variant_test(sessions, t, todo):
    """AP of the two ST scorings on the given images (n3_o50 and t116, 256 px). Writes results/zoo_score_variant.csv."""
    from zoo_analyse import cross_tile_nms                         # lazy: zoo_analyse imports this module
    from autoware_yolox_analyse import average_precision
    import labels as lab
    gt = pd.read_csv(os.path.join(BASE_CACHE, "gt.csv"))
    persons = gt[(gt.group == 0) & gt.img.isin([x[0] for x in todo])].reset_index(drop=True)
    rows = {"obj": [], "obj_x_cls": []}
    sess = sessions[256]
    for idx, stok, ch, sd in todo:
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
        cy = t["calibrated_sensor"][sd["calibrated_sensor_token"]]["camera_intrinsic"][1][2]
        x, meta = tiles(bgr, cy, 256, ["n3_o50", "t116"])
        outs = sess.run(None, {sess.get_inputs()[0].name: x})
        for v in rows:
            for (til, k, x0, y0, s), d in zip(meta, decode(outs, 256, v)):
                rows[v] += [(idx, til, x0 + b[0] * s, y0 + b[1] * s, b[2] * s, b[3] * s, b[4]) for b in d]
    out = []
    for v, r in rows.items():
        d = pd.DataFrame(r, columns=["img", "til", "x", "y", "w", "h", "score"])
        for til, dt in d.groupby("til"):
            dn = cross_tile_nms(dt).assign(cls=lab.PEDESTRIAN)
            out.append(dict(variant=v, tiling=TILING_NAMES[int(til)], images=len(todo),
                            ap_all_dist_iou03=average_precision(persons.assign(group=0), dn, 0, 0.3),
                            boxes_per_image_score_ge_05=float((dn.score >= 0.5).sum() / len(todo))))
    res = pd.DataFrame(out)
    os.makedirs(os.path.join(STUDY, "results"), exist_ok=True)
    res.round(4).to_csv(os.path.join(STUDY, "results", "zoo_score_variant.csv"), index=False)
    print(res.round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", type=int, metavar="N")
    p.add_argument("--max-samples", type=int)
    p.add_argument("--yolo11n", action="store_true", help="run M03's YOLO11n int8 on the 256 px tiles down to 0.05")
    p.add_argument("--variant-test", type=int, metavar="N", help="compare the two ST scorings on N images")
    a = p.parse_args()
    modes = [m for m, on in (("--download", a.download), ("--check", a.check is not None), ("--yolo11n", a.yolo11n),
                             ("--variant-test", a.variant_test is not None)) if on]
    if len(modes) > 1:
        p.error(f"choose one mode, not {' and '.join(modes)}")
    if a.yolo11n and a.max_samples:
        p.error("--yolo11n writes the full cache that zoo_analyse.py checks; --max-samples is not allowed with it")
    if a.download:
        download()
        return

    import onnxruntime as ort
    t = load_tables(cm.NUSC_ROOT)
    todo = list(images(t, a.max_samples))
    if a.yolo11n:
        run_yolo11n(t, todo)
        return
    need = [256] if (a.variant_test is not None or a.check is not None) else list(SIZES)
    sessions = {s: ort.InferenceSession(model_path(s), providers=["CPUExecutionProvider"]) for s in need}
    if a.variant_test is not None:
        if a.variant_test < 1:
            p.error("--variant-test needs N >= 1")
        pick = np.unique(np.linspace(0, len(todo) - 1, a.variant_test).astype(int))
        variant_test(sessions, t, [todo[i] for i in pick])
        return
    if a.check is not None:
        if a.check < 1:
            p.error("--check needs N >= 1")
        todo = [todo[i] for i in np.unique(np.linspace(0, len(todo) - 1, a.check).astype(int))]

    rows, ms_all, t0 = [], {s: [] for s in SIZES}, time.perf_counter()
    for n, (idx, stok, ch, sd) in enumerate(todo, 1):
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
        cy = t["calibrated_sensor"][sd["calibrated_sensor_token"]]["camera_intrinsic"][1][2]
        r, ms = run_image(sessions, bgr, cy, idx, {256: SIZES[256]} if a.check is not None else SIZES)
        rows += r
        for s, v in ms.items():
            ms_all[s].append(v)
        print(f"image {n}/{len(todo)}  ETA {(time.perf_counter() - t0) / n * (len(todo) - n) / 60:5.1f} min", end="\r")
    print()
    det = pd.DataFrame(rows, columns=["img", "size", "til", "tile", "x", "y", "w", "h", "score"])

    if a.check is not None:
        check_report(det, [i[0] for i in todo], t, todo)
        return
    os.makedirs(CACHE, exist_ok=True)
    det.to_csv(os.path.join(CACHE, "st_yoloxn_dets.csv"), index=False, float_format="%.3f")
    log = dict(date=time.strftime("%Y-%m-%d %H:%M"), zoo_commit=ZOO_COMMIT, runtime="onnxruntime CPU, ST qdq_int8 ONNX",
               preprocessing="RGB, /255, M03 tiles (INTER_AREA, n1 padded with 114)", anchor=ANCHOR, nms=NMS,
               max_boxes=MAX_BOXES, score_stored=SCORE_STORE, sizes={s: v for s, v in SIZES.items()}, images=len(todo),
               detections_stored=len(det),
               ms_per_tile_median={s: float(np.median(v)) for s, v in ms_all.items() if v},
               ms_scope="onnxruntime forward per tile in a batch, laptop CPU; no decode or NMS",
               minutes_total=(time.perf_counter() - t0) / 60)
    with open(os.path.join(CACHE, "run_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    print(json.dumps(log, indent=1))


def check_report(det, imgs, t, todo):
    """Person recall at 0.25, IoU 0.3, on the check images: ST YOLOX-nano 256 vs M03's YOLO11n int8, same tiles."""
    gt = pd.read_csv(os.path.join(BASE_CACHE, "gt.csv"))
    gt = gt[gt.img.isin(imgs) & (gt.group == 0) & (gt.vis >= 2)]
    P = np.load(os.path.join(cm.ROOT, "data", "emulation_cache", "preds.npy"))
    m3 = pd.DataFrame(P, columns=["img", "det", "til", "tile", "x", "y", "w", "h", "conf", "group"])
    m3 = m3[(m3.det == 2) & (m3.group == 0) & m3.img.isin(imgs)]            # det 2 = y11n_int8
    out = []
    for name in ("n1", "n3_o50", "t116"):
        til = TILING_NAMES.index(name)
        for label, d, sc in (("ST YOLOX-nano 256", det[(det.til == til) & (det["size"] == 256) & (det.score >= 0.25)], "score"),
                             ("YOLO11n int8 (M03)", m3[m3.til == til], "conf")):
            hit = tot = 0
            for img, g in gt.groupby("img"):
                p = d[d.img == img]
                hit += greedy_hits(p[["x", "y", "w", "h"]].to_numpy(), np.zeros(len(p)), p[sc].to_numpy(),
                                   g[["x", "y", "w", "h"]].to_numpy(), np.zeros(len(g)), 0.3).sum()
                tot += len(g)
            out.append(dict(tiling=name, model=label, recall=hit / max(tot, 1), n=tot))
    print(pd.DataFrame(out).round(3).to_string(index=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    busiest = gt.groupby("img").size().sort_values(ascending=False).index[:4]     # images with the most pedestrians
    pick = [x for x in todo if x[0] in set(busiest)]
    for ax, (idx, stok, ch, sd) in zip(axs.ravel(), pick):
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
        ax.imshow(bgr[:, :, ::-1]); ax.set_axis_off()
        for r in gt[gt.img == idx].itertuples():
            ax.add_patch(plt.Rectangle((r.x, r.y), r.w, r.h, fill=False, ec="#00b894", lw=1))
        for r in det[(det.img == idx) & (det.til == TILING_NAMES.index("t116")) & (det.score >= 0.25)].itertuples():
            ax.add_patch(plt.Rectangle((r.x, r.y), r.w, r.h, fill=False, ec="#f47230", lw=1.2))
    fig.suptitle("ST YOLOX-nano 256 on t116 tiles (orange, score > 0.25); nuScenes pedestrians (green, vis >= 2)", fontsize=9)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "zoo_check_overlay.png"), dpi=130)
    print(f"overlay written: {os.path.join(FIG, 'zoo_check_overlay.png')}")


if __name__ == "__main__":
    main()
