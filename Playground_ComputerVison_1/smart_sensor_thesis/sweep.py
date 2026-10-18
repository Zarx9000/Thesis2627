#!/usr/bin/env python3
"""
sweep.py -- How small can the node network get? Quality vs node compute.

For a set of shrinking network inputs it runs, per frame:

    R4 / R3   SegFormer-B0 at each width in sweep.seg_widths
              R4 = class mask at the head's own resolution (1/4 of the input), central builds the grid
              R3 = node builds the grid itself and sends it
    R2        YOLO11n at each size in sweep.det_sizes
    baseline  node sends JPEG, the central unit runs the LARGEST setting of both networks

and measures what each setting costs (GFLOPs, laptop ms, estimated node ms, bytes) and what it
gives (quality). Quality is measured against:

    occupancy   KITTI LiDAR grid (real ground truth)
    mask        Mask2Former Swin-T prediction (reference model: agreement, not accuracy)
    objects     YOLO11x at 1280 px (reference model: agreement, not accuracy), with recall
                split by box height as in KITTI: small < 25 px, medium 25-40 px, large >= 40 px

The reference outputs are cached in output/sweep_cache/<source>/ after the first run.

    python sweep.py                         all frames of the default source
    python sweep.py --stride 3              every 3rd frame (faster)
    python sweep.py --frames 30
    python sweep.py --report output/sweep_<run>/sweep_summary.csv
"""

import argparse
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

from config import load_config                                                      # noqa: E402
from metrics.accuracy import (Evaluator, average_precision, match, matched_gt,      # noqa: E402
                              miou_from_confusion, occupancy_miou, seg_confusion)
from representations import wire                                                    # noqa: E402
from representations.objects import COCO_NAMES, Detector                            # noqa: E402
from representations.occupancy import GridSpec, grid_from_mask, occupancy_rep       # noqa: E402
from representations.segmentation import Segmenter, upsample_mask                   # noqa: E402
from sensors import make_source                                                     # noqa: E402

SIZE_BUCKETS = (("small", 0, 25), ("medium", 25, 40), ("large", 40, 1e9))   # box height (px)


def _ms(t0):
    return (time.perf_counter() - t0) * 1000


class Reference:
    """Large models as stand-in ground truth, cached per frame."""

    def __init__(self, cfg, cache_dir):
        self.cfg, self.cache_dir = cfg, cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self._det = self._seg = None

    def _models(self):
        if self._det is None:
            import torch
            from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
            r = self.cfg["sweep"]["reference"]
            print("  loading reference models (YOLO11x, Mask2Former) ...")
            self._det = Detector(r["detector"], r["det_imgsz"], r["det_conf"], self.cfg["node"]["objects"]["classes"])
            self._proc = AutoImageProcessor.from_pretrained(r["segmenter"])
            self._seg = Mask2FormerForUniversalSegmentation.from_pretrained(r["segmenter"]).eval()
            self._torch = torch

    def get(self, frame):
        path = os.path.join(self.cache_dir, f"{frame.idx:06d}.npz")
        if os.path.exists(path):
            with np.load(path) as f:
                mask, b = f["mask"], f["boxes"]
            boxes = [{"class": COCO_NAMES[int(r[0])], "bbox": [float(v) for v in r[1:5]], "confidence": float(r[5])}
                     for r in b]
            return boxes, mask
        self._models()
        from PIL import Image
        boxes, _ = self._det(frame.rgb)
        inputs = self._proc(images=Image.fromarray(frame.rgb), return_tensors="pt")
        with self._torch.no_grad():
            out = self._seg(**inputs)
        mask = self._proc.post_process_semantic_segmentation(out, target_sizes=[frame.rgb.shape[:2]])[0]
        mask = mask.cpu().numpy().astype(np.uint8)
        b = np.array([[COCO_NAMES.index(o["class"]), *o["bbox"], o["confidence"]] for o in boxes],
                     np.float32).reshape(-1, 6)
        np.savez_compressed(path, mask=mask, boxes=b)
        return boxes, mask


class DetStats:
    """Run-level detection agreement for one setting."""

    def __init__(self):
        self.records = defaultdict(list)
        self.n_gt = defaultdict(int)
        self.found = defaultdict(lambda: [0, 0])     # bucket -> [found, total]

    def add(self, preds, refs):
        recs, n_gt = match(preds, refs)
        for cls, conf, tp in recs:
            self.records[cls].append((conf, tp))
        for cls, n in n_gt.items():
            self.n_gt[cls] += n
        hit = matched_gt(preds, refs)
        for name, lo, hi in SIZE_BUCKETS:
            sel = [lo <= g["bbox"][3] < hi for g in refs]
            self.found[name][0] += int(hit[sel].sum()) if any(sel) else 0
            self.found[name][1] += int(sum(sel))

    def scores(self):
        aps = [average_precision(self.records[c], self.n_gt[c]) for c in self.n_gt]
        out = {"map50_vs_ref": float(np.mean(aps)) if aps else np.nan}
        for name, _, _ in SIZE_BUCKETS:
            f, n = self.found[name]
            out[f"recall_{name}"] = f / n if n else np.nan
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config")
    p.add_argument("--source")
    p.add_argument("--frames", type=int)
    p.add_argument("--stride", type=int, default=1, help="use every N-th frame")
    p.add_argument("--run-name")
    p.add_argument("--report", metavar="SWEEP_SUMMARY_CSV", help="only redraw the figure of an earlier sweep")
    a = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    from visualizations.sweep_report import make_sweep_report

    cfg = load_config(a.config)
    if a.report:
        print("Saved", make_sweep_report(a.report, cfg))
        return
    if a.source:
        cfg["source"]["type"] = a.source
    if a.frames:
        cfg["source"]["max_frames"] = a.frames
    sw, occ = cfg["sweep"], cfg["node"]["occupancy"]

    src = make_source(cfg)
    idx = list(range(0, len(src), a.stride))
    print(src.describe(), f"-> sweeping {len(idx)} frames")
    run = a.run_name or f"sweep_{src.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = os.path.join(HERE, cfg["metrics"]["out_dir"], run)
    os.makedirs(out_dir, exist_ok=True)

    print("Loading node models ...")
    o = cfg["node"]["objects"]
    det = Detector(o["weights"], max(sw["det_sizes"]), o["conf"], o.get("classes"))
    seg = Segmenter(cfg["node"]["segmentation"]["model"], max(sw["seg_widths"]))
    ref = Reference(cfg, os.path.join(HERE, cfg["metrics"]["out_dir"], "sweep_cache", src.name))
    spec = GridSpec.from_cfg(occ)
    evaluator = Evaluator(cfg)
    shape = src[0].rgb.shape[:2]

    # Hardware-independent cost of every setting, and a warm-up so the first frame is not slower
    cost = {}
    for w in sw["seg_widths"]:
        seg.input_width = w
        cost[("seg", w)] = seg.gflops(shape)
        seg.head(seg.encode(src[0].rgb)[0])
    for s in sw["det_sizes"]:
        det.imgsz = s
        cost[("det", s)] = det.gflops(shape)
        det(src[0].rgb)
    params = {"seg": seg.n_params / 1e6, "det": det.n_params / 1e6}
    print("GFLOPs per frame:", ", ".join(f"{k[0]}@{k[1]} {v:.2f}" for k, v in cost.items()))

    def grid(mask_full, camera):
        return grid_from_mask(mask_full, camera, spec, occ["col_bin"], occ["min_obstacle_rows"], occ["obstacle_thickness"])

    rows = []
    det_stats = defaultdict(DetStats)
    seg_cm = defaultdict(lambda: np.zeros((19, 19), np.int64))
    t_start = time.perf_counter()
    for k, i in enumerate(idx):
        frame = src[i]
        cam, H, W = frame.camera, *frame.rgb.shape[:2]
        ref_boxes, ref_mask = ref.get(frame)
        gt_grid = evaluator.gt_occupancy(frame)

        def occ_score(g):
            return occupancy_miou(g, gt_grid)[0] if gt_grid is not None else np.nan

        # ── baseline: JPEG over the link, central runs the largest settings ──
        t0 = time.perf_counter()
        payload = wire.encode({"type": "rgb", "image": frame.rgb}, frame.idx, frame.t, rgb_codec="jpeg",
                              jpeg_quality=sw["baseline_jpeg_quality"])
        node_ms = _ms(t0)
        t0 = time.perf_counter()
        img = wire.decode(payload)["image"]
        dec_ms = _ms(t0)
        det.imgsz, seg.input_width = max(sw["det_sizes"]), max(sw["seg_widths"])
        objs, s_det = det(img)
        feats, s1 = seg.encode(img)
        mask, s2 = seg.head(feats, (H, W))
        t0 = time.perf_counter()
        g = grid(mask, cam)
        central_ms = dec_ms + sum(ms for _, ms in s_det + s1 + s2) + _ms(t0)
        det_stats["baseline"].add(objs, ref_boxes)
        seg_cm["baseline"] += seg_confusion(mask, ref_mask)
        rows.append(dict(config="baseline", rep="JPEG", family="both", setting=0, frame_id=i, node_ms=node_ms,
                         central_ms=central_ms, bytes=len(payload), occ_miou=occ_score(g)))

        # ── segmentation chain: R4 (mask) and R3 (grid) ──
        for w in sw["seg_widths"]:
            seg.input_width = w
            feats, s1 = seg.encode(frame.rgb)
            mask_lo, s2 = seg.head(feats)                 # mask at the head's own resolution
            seg_ms = sum(ms for _, ms in s1 + s2)
            t0 = time.perf_counter()
            mask_full = upsample_mask(mask_lo, (H, W))
            g = grid(mask_full, cam)
            grid_ms = _ms(t0)
            b_mask = len(wire.encode({"type": "mask", "mask": mask_lo, "src_shape": (H, W)}, i, frame.t, mask_codec="zlib"))
            b_grid = len(wire.encode(occupancy_rep(g, spec), i, frame.t, occ_codec=occ["codec"]))
            score = occ_score(g)
            seg_cm[w] += seg_confusion(mask_full, ref_mask)
            rows.append(dict(config=f"seg{w}", rep="R4 mask", family="seg", setting=w, frame_id=i, node_ms=seg_ms,
                             central_ms=grid_ms, bytes=b_mask, occ_miou=score))
            rows.append(dict(config=f"seg{w}", rep="R3 grid", family="seg", setting=w, frame_id=i,
                             node_ms=seg_ms + grid_ms, central_ms=0.0, bytes=b_grid, occ_miou=score))

        # ── detection chain: R2 ──
        for s in sw["det_sizes"]:
            det.imgsz = s
            objs, st = det(frame.rgb)
            det_stats[s].add(objs, ref_boxes)
            rows.append(dict(config=f"det{s}", rep="R2 objects", family="det", setting=s, frame_id=i,
                             node_ms=sum(ms for _, ms in st), central_ms=0.0,
                             bytes=len(wire.encode({"type": "objects", "objects": objs}, i, frame.t)), occ_miou=np.nan))

        done = k + 1
        eta = (time.perf_counter() - t_start) / done * (len(idx) - done)
        print(f"frame {done:>4}/{len(idx)}   ETA {eta / 60:4.1f} min", end="\r")
    print()

    # ── aggregate ──
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "sweep_frames.csv"), index=False)
    eff = float(sw["node_effective_gops"])
    summ = []
    for (config, rep), d in df.groupby(["config", "rep"], sort=False):
        fam, setting = d["family"].iloc[0], int(d["setting"].iloc[0])
        r = dict(config=config, rep=rep, family=fam, setting=setting, frames=len(d),
                 bytes=d["bytes"].mean(), node_ms=d["node_ms"].mean(), central_ms=d["central_ms"].mean(),
                 occ_miou=d["occ_miou"].mean())
        if fam in ("seg", "det"):
            gf = cost[(fam, setting)]
            r.update(gflops=gf, params_M=params[fam], est_node_ms=gf / eff * 1000)
        if fam == "seg":
            r["mask_agree_miou"] = miou_from_confusion(seg_cm[setting])
        if fam == "det":
            r.update(det_stats[setting].scores())
        if fam == "both":
            r.update(gflops=0.0, mask_agree_miou=miou_from_confusion(seg_cm["baseline"]), **det_stats["baseline"].scores())
        summ.append(r)
    s = pd.DataFrame(summ)

    # Bundles R2+R3 at matching steps of both lists (largest with largest, and so on)
    for ws, ds in zip(sorted(sw["seg_widths"], reverse=True), sorted(sw["det_sizes"], reverse=True)):
        g, o_ = s[(s["config"] == f"seg{ws}") & (s["rep"] == "R3 grid")].iloc[0], s[s["config"] == f"det{ds}"].iloc[0]
        summ.append(dict(config=f"seg{ws}+det{ds}", rep="R2+R3", family="bundle", setting=ws, frames=g["frames"],
                         bytes=g["bytes"] + o_["bytes"], node_ms=g["node_ms"] + o_["node_ms"], central_ms=0.0,
                         occ_miou=g["occ_miou"], gflops=g["gflops"] + o_["gflops"],
                         params_M=params["seg"] + params["det"], est_node_ms=(g["gflops"] + o_["gflops"]) / eff * 1000,
                         map50_vs_ref=o_["map50_vs_ref"], recall_small=o_["recall_small"],
                         recall_medium=o_["recall_medium"], recall_large=o_["recall_large"]))
    s = pd.DataFrame(summ)
    s["fits_budget"] = s["est_node_ms"] <= sw["frame_budget_ms"]
    path = os.path.join(out_dir, "sweep_summary.csv")
    s.to_csv(path, index=False)
    print_table(s, sw)
    print(f"\nSaved {path}\n      {make_sweep_report(path, cfg)}")


def print_table(s, sw):
    def f(v, fmt):
        return "-" if v != v else format(v, fmt)
    print(f"\nnode time estimate: GFLOPs / {sw['node_effective_gops']} GOPS (assumed), budget {sw['frame_budget_ms']} ms\n")
    print(f"{'config':<16}{'rep':<11}{'bytes':>9}{'GFLOPs':>8}{'laptop ms':>10}{'est node':>9}"
          f"{'occ mIoU':>9}{'mask agr':>9}{'mAP50 ref':>10}{'rec S':>7}{'rec M':>7}{'rec L':>7}")
    for _, r in s.iterrows():
        print(f"{r['config']:<16}{r['rep']:<11}{r['bytes']:>9,.0f}{f(r.get('gflops', np.nan), '.2f'):>8}"
              f"{r['node_ms']:>10.1f}{f(r.get('est_node_ms', np.nan), '.0f'):>9}"
              f"{f(r['occ_miou'], '.3f'):>9}{f(r.get('mask_agree_miou', np.nan), '.3f'):>9}"
              f"{f(r.get('map50_vs_ref', np.nan), '.3f'):>10}{f(r.get('recall_small', np.nan), '.2f'):>7}"
              f"{f(r.get('recall_medium', np.nan), '.2f'):>7}{f(r.get('recall_large', np.nan), '.2f'):>7}")


if __name__ == "__main__":
    main()
