#!/usr/bin/env python3
"""
t116_near_vehicle_check.py -- why t116 misses near vehicles: do its nodes still put a box on part of the car?

Purpose: t116 (12 narrow 256 px nodes per camera, YOLO11n int8 at score >= 0.25, as M03) finds only about 0.20 of the
         vehicles at 0 to 10 m (visibility >= 2) while n1 finds 0.96. Hypothesis: these vehicles are larger than one
         tile, so each node only sees a part and boxes that part; such a fragment box overlaps the full label by
         IoU < 0.3 and the vehicle counts as missed. Test, per vehicle at 0 to 10 m that t116 misses at IoU 0.3:
           - fragment: some t116 vehicle box lies mostly inside the label (intersection / box area >= 0.8) and covers
             at least 10 % of the label; reported with its best IoU to the label;
           - nothing: no t116 vehicle box touches the label;
           - other: boxes touch the label but are not fragments.
         Also: share of these vehicles wider or taller than one t116 tile (256 image px, M03 tile_rects).
         The 0.8 and 0.1 cut-offs are ASSUMED.
Inputs:  M03 data/emulation_cache/{gt.csv, preds.npy} via autoware_yolox_analyse.load() (read only).
Outputs: M06 results/t116_near_vehicle_check.csv (one row per missed vehicle); printed summary.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/t116_near_vehicle_check.py
         CPU, a few seconds.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from autoware_yolox_analyse import load, m03_hits                       # noqa: E402  (step 1)
from nuscenes_detectors import DETECTORS, TILING_NAMES                  # noqa: E402  (M03)

TILE = 256.0
IOA_MIN, COVER_MIN = 0.8, 0.1


def main():
    _, _, _, m3gt, m3 = load()
    hit = m03_hits(m3gt, m3, "y11n_int8", "t116", 0.3)
    sel = (m3gt.group == 1) & (m3gt.vis >= 2) & (m3gt.dist_m <= 10)
    near = m3gt[sel].assign(hit=hit[sel.to_numpy()])
    print(f"vehicles 0 to 10 m: {len(near)}, t116 recall {near.hit.mean():.3f}")
    d = m3[(m3.det == DETECTORS.index("y11n_int8")) & (m3.til == TILING_NAMES.index("t116")) & (m3.group == 1)
           & (m3.conf >= 0.25)]
    dg = dict(tuple(d.groupby("img")))
    rows = []
    for _, g in near[~near.hit].iterrows():
        gx0, gy0, gx1, gy1 = g.x, g.y, g.x + g.w, g.y + g.h
        p = dg.get(g.img)
        kind, best_iou, best_cover = "nothing", 0.0, 0.0
        if p is not None:
            x0, y0 = p.x.to_numpy(), p.y.to_numpy()
            x1, y1 = x0 + p.w.to_numpy(), y0 + p.h.to_numpy()
            iw = np.clip(np.minimum(x1, gx1) - np.maximum(x0, gx0), 0, None)
            ih = np.clip(np.minimum(y1, gy1) - np.maximum(y0, gy0), 0, None)
            inter = iw * ih
            area_d, area_g = (x1 - x0) * (y1 - y0), g.w * g.h
            iou = inter / (area_d + area_g - inter)
            ioa, cover = inter / area_d, inter / area_g
            if (inter > 0).any():
                kind = "other"
                frag = (ioa >= IOA_MIN) & (cover >= COVER_MIN)
                if frag.any():
                    kind = "fragment"
                j = int(np.argmax(np.where(frag, iou, -1))) if frag.any() else int(np.argmax(iou))
                best_iou, best_cover = float(iou[j]), float(cover[j])        # one and the same box
        rows.append(dict(img=int(g.img), dist_m=g.dist_m, w=g.w, h=g.h, larger_than_tile=bool(g.w > TILE or g.h > TILE),
                         kind=kind, best_iou=best_iou, best_cover=best_cover))
    R = pd.DataFrame(rows, columns=["img", "dist_m", "w", "h", "larger_than_tile", "kind", "best_iou", "best_cover"])
    if R.empty:
        print("missed by t116: 0")
        return
    R.to_csv(os.path.join(STUDY, "results", "t116_near_vehicle_check.csv"), index=False, float_format="%.3f")
    n = len(R)
    print(f"missed by t116: {n}; larger than one tile: {R.larger_than_tile.mean():.2f}")
    for k in ("fragment", "other", "nothing"):
        s = R[R.kind == k]
        print(f"  {k}: {len(s)} ({len(s) / n:.2f})" + (f", best IoU of the fragment median {s.best_iou.median():.2f}, "
                                                      f"covers median {s.best_cover.median():.2f} of the label"
                                                      if k == "fragment" else ""))


if __name__ == "__main__":
    main()
