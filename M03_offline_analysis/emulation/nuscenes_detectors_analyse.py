#!/usr/bin/env python3
"""
nuscenes_detectors_analyse.py -- Offline analysis of the cached detections of nuscenes_detectors.py.

  A. Recall of every detector and tiling RELATIVE to the 1280 px reference (YOLO11n float32 on the
     whole image), per distance bin. IoU 0.3 is the primary matching criterion, IoU 0.5 a sensitivity row.
  B. Recall vs pixels on target per detector: YOLO11x ("resolution upper bound"), YOLO11n float32 and
     YOLO11n int8 (node-realistic). Writes results/calibration/detect_model_nuscenes.json:
     nodes use the int8 curve, conventional cameras the curve of the 1280 px reference.
  C. Fusion penalty: recall of objects that cross a tile boundary, for 0 / 10 / 20 / 33 / 50 % tile
     overlap, and how often one object is reported by two nodes (duplicates before and after
     cross-node NMS).

CPU only.   python M03_offline_analysis/emulation/nuscenes_detectors_analyse.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

sys.path.insert(0, cm.SST)
from metrics.accuracy import box_iou                          # noqa: E402  (earlier work, imported)
from nuscenes_detectors import CACHE, DETECTORS, TILING_NAMES, TILINGS   # noqa: E402

W_IMG = 1600
TILE_W = {"n1": 1600.0, **{k: v[0] for k, v in TILINGS.items()}, "full1280": 1280 / 0.8 * 1.0, "full1600": 1600.0}
SCALE = {"n1": 0.16, **{k: 256 / v[0] for k, v in TILINGS.items()}, "full1280": 0.8, "full1600": 1.0}
BINS = [0, 10, 20, 30, 40, 50, 70, 100]
MAIN = ["n1", "n2", "n3_o50", "t116"]
LABEL = {"n1": "1 node per camera (4.0 px/deg)", "n2": "2 FOVs (7.9 px/deg)", "n3_o50": "3 FOVs (11.9 px/deg)",
         "t116": "11.6 deg nodes (24.8 px/deg)"}
DET_LABEL = {"y11x": "YOLO11x float32 (resolution upper bound)", "y11n": "YOLO11n float32",
             "y11n_int8": "YOLO11n int8 (node-realistic)"}


def greedy_hits(pb, pg, pc, gb, gg, thr):
    """bool per ground-truth box: matched by a same-group detection with IoU >= thr (greedy by confidence)."""
    found = np.zeros(len(gb), bool)
    if len(pb) == 0 or len(gb) == 0:
        return found
    iou = box_iou(pb, gb)
    iou[pg[:, None] != gg[None, :]] = 0
    for i in np.argsort(-pc):
        row = np.where(found, -1, iou[i])
        j = int(row.argmax())
        if row[j] >= thr:
            found[j] = True
    return found


def nms(boxes, conf, group, thr=0.5):
    """Greedy cross-tile NMS per group. Returns indices kept."""
    keep = []
    order = np.argsort(-conf)
    iou = box_iou(boxes, boxes)
    dead = np.zeros(len(boxes), bool)
    for i in order:
        if dead[i]:
            continue
        keep.append(i)
        dead |= (iou[i] >= thr) & (group == group[i])
    return np.array(keep, int)


def tile_edges(name):
    """List of (x0, x1) of the tiles of a tiling."""
    w, n = TILINGS[name]
    return [((W_IMG - w) * k / (n - 1), (W_IMG - w) * k / (n - 1) + w) for k in range(n)]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt = pd.read_csv(os.path.join(CACHE, "gt.csv"))
    P = np.load(os.path.join(CACHE, "preds.npy"))
    pred = pd.DataFrame(P, columns=["img", "det", "til", "tile", "x", "y", "w", "h", "conf", "group"])
    groups = {k: v for k, v in pred.groupby(["img", "det", "til"])}
    print(f"{len(gt)} projected ground-truth boxes in {gt.img.nunique()} images, {len(pred)} detections")

    combos = [(d, t) for d in range(len(DETECTORS)) for t in range(len(TILING_NAMES))
              if (d == DETECTORS.index("y11n") or TILING_NAMES[t] not in ("full1280", "full1600"))]
    cols = {(d, t, thr): np.zeros(len(gt), bool) for d, t in combos for thr in (0.3, 0.5)}
    ntiles = {(d, t): np.zeros(len(gt), int) for d, t in combos}          # tiles that report each object (IoU 0.3)
    dup_after_nms = {(d, t): [0, 0, 0] for d, t in combos}                 # [objects detected, extra matching boxes, boxes]
    for img, g in gt.groupby("img"):
        gb, gg, gi = g[["x", "y", "w", "h"]].to_numpy(), g.group.to_numpy(), g.index.to_numpy()
        for d, t in combos:
            p = groups.get((img, d, t))
            if p is None:
                continue
            pb, pg, pc = p[["x", "y", "w", "h"]].to_numpy(), p.group.to_numpy(), p.conf.to_numpy()
            for thr in (0.3, 0.5):
                cols[(d, t, thr)][gi] = greedy_hits(pb, pg, pc, gb, gg, thr)
            if TILING_NAMES[t].startswith("n3") or TILING_NAMES[t] == "t116":
                iou = box_iou(pb, gb)
                iou[pg[:, None] != gg[None, :]] = 0
                m = iou >= 0.3
                tl = p.tile.to_numpy()
                ntiles[(d, t)][gi] = [len(set(tl[m[:, j]])) for j in range(len(gb))]
                k = nms(pb, pc, pg)
                mk = m[k]
                per_obj = mk.sum(axis=0)
                s = dup_after_nms[(d, t)]
                s[0] += int((per_obj > 0).sum())
                s[1] += int(np.clip(per_obj - 1, 0, None).sum())
                s[2] += len(k)
    for (d, t, thr), v in cols.items():
        gt[f"{DETECTORS[d]}|{TILING_NAMES[t]}|{thr}"] = v
    out = cm.out_dir("emulation")
    vis = gt[gt.vis >= 2].copy()
    vis["dist_bin"] = pd.cut(vis.dist_m, BINS)
    gname = {0: "person", 1: "vehicle"}
    pd.set_option("display.width", 250)

    # ---------- A. recall relative to the 1280 px reference ----------
    rows = []
    for thr in (0.3, 0.5):
        ref_col = f"y11n|full1280|{thr}"
        for gid, d_ in vis.groupby("group"):
            for b, db in d_.groupby("dist_bin", observed=True):
                ref = db[ref_col].mean()
                r = dict(iou=thr, group=gname[gid], dist_bin=str(b), n=len(db), ref_1280_abs=ref,
                         full1600=db[f"y11n|full1600|{thr}"].mean() / ref if ref > 0 else np.nan)
                for det in DETECTORS:
                    for til in MAIN:
                        r[f"{det}|{til}"] = db[f"{det}|{til}|{thr}"].mean() / ref if ref > 0 else np.nan
                    both = db[f"{det}|n1|{thr}"] | db[f"{det}|t116|{thr}"]
                    r[f"{det}|n1+t116"] = both.mean() / ref if ref > 0 else np.nan
                rows.append(r)
    A = pd.DataFrame(rows)
    A.round(3).to_csv(os.path.join(out, "relative_recall_vs_distance.csv"), index=False)
    for det in ("y11n_int8", "y11x"):
        print(f"\nA. Recall RELATIVE to the 1280 px reference, {DET_LABEL[det]}, IoU 0.3 "
              "(1.00 = same as the conventional camera; ref_1280_abs is the reference's own recall):")
        show = A[A.iou == 0.3][["group", "dist_bin", "n", "ref_1280_abs"] + [f"{det}|{t}" for t in MAIN] + [f"{det}|n1+t116"]]
        print(show.round(2).rename(columns=lambda c: c.replace(det + "|", "")).to_string(index=False))
    # one-line sensitivity: 10-40 m band, both criteria
    print("\nSensitivity to the matching criterion (relative recall, 10-40 m, YOLO11n int8):")
    band = vis[(vis.dist_m > 10) & (vis.dist_m <= 40)]
    sens = []
    for thr in (0.3, 0.5):
        for gid in (0, 1):
            b = band[band.group == gid]
            ref = b[f"y11n|full1280|{thr}"].mean()
            sens.append(dict(iou=thr, group=gname[gid], ref_1280_abs=ref,
                             **{t: b[f"y11n_int8|{t}|{thr}"].mean() / ref for t in MAIN}))
    sens = pd.DataFrame(sens)
    sens.round(3).to_csv(os.path.join(out, "relative_recall_iou_sensitivity.csv"), index=False)
    print(sens.round(2).to_string(index=False))

    # ---------- B. recall vs pixels on target per detector ----------
    full = gt[gt.vis == 4]
    model, per = {}, []
    for det in DETECTORS:
        for thr in (0.3, 0.5):
            m = {}
            for gid in (0, 1):
                g = full[full.group == gid]
                hs, hits = [], []
                for til in MAIN:
                    fits = (g.h * SCALE[til] <= 0.6 * (144 if til == "n1" else 256)) & (g.w * SCALE[til] <= 0.5 * 256)
                    hs.append(g.h[fits] * SCALE[til])
                    hits.append(g[f"{det}|{til}|{thr}"][fits])
                m[gname[gid]] = cm.fit_logistic(np.concatenate(hs), np.concatenate(hits))
                per.append(dict(detector=det, iou=thr, group=gname[gid], **m[gname[gid]]))
            model[(det, thr)] = m
    conv = {}
    for gid in (0, 1):
        g = full[full.group == gid]
        fits = (g.h * 0.8 <= 0.6 * 720) & (g.w * 0.8 <= 0.5 * 1280)
        conv[gname[gid]] = cm.fit_logistic(g.h[fits] * 0.8, g["y11n|full1280|0.3"][fits])
        per.append(dict(detector="y11n full1280 (conventional reference)", iou=0.3, group=gname[gid], **conv[gname[gid]]))
    B = pd.DataFrame(per)
    B.round(3).to_csv(os.path.join(out, "recall_vs_pixels_per_detector.csv"), index=False)
    print("\nB. Box height in network pixels at 50 % and 90 % of the plateau, and the plateau pmax:")
    print(B[["detector", "iou", "group", "h50", "h90", "pmax", "n"]].round(2).to_string(index=False))
    js = {**model[("y11n_int8", 0.3)], "conv": conv, "y11n_fp32": model[("y11n", 0.3)],
          "y11x_resolution_upper_bound": model[("y11x", 0.3)], "iou50": model[("y11n_int8", 0.5)],
          "note": "nuScenes v1.0-mini, real 3D labels, visibility 80-100 %, conf 0.25, IoU 0.3. Top-level person / vehicle = "
                  "YOLO11n int8 on 256x256 node tiles (node-realistic). conv = YOLO11n float32 at 1280 px (conventional "
                  "reference). P = pmax * sigmoid(a + b ln h), h = box height in network pixels."}
    with open(os.path.join(cm.out_dir("calibration"), "detect_model_nuscenes.json"), "w") as f:
        json.dump(js, f, indent=1)

    # ---------- C. fusion penalty ----------
    print("\nC. Fusion penalty, 3 node FOVs per camera (YOLO11n int8, IoU 0.3, visibility >= 40 %)")
    seams = [W_IMG / 3, 2 * W_IMG / 3]
    x0, x1 = vis.x.to_numpy(), (vis.x + vis.w).to_numpy()
    cross = np.zeros(len(vis), bool)
    for s in seams:
        cross |= (x0 < s - 4) & (x1 > s + 4)                               # cut by a seam of the no-overlap tiling
    small = vis.w.to_numpy() <= 0.2 * W_IMG / 3                            # narrower than a 20 % overlap strip
    rowsC = []
    for det in ("y11n_int8", "y11n", "y11x"):
        d = DETECTORS.index(det)
        for til, note in (("n3_o0", "0 %, 3 nodes"), ("n3_o10", "10 %, 3 nodes, wider FOV"), ("n3_o20", "20 %, 3 nodes, wider FOV"),
                          ("n3_o33", "33 %, 4 nodes"), ("n3_o50", "50 %, 5 nodes")):
            t = TILING_NAMES.index(til)
            h = vis[f"{det}|{til}|0.3"].to_numpy()
            ref = vis["y11n|full1280|0.3"].to_numpy()
            inside = np.zeros(len(vis), bool)
            for a, b in tile_edges(til):
                inside |= (x0 >= a) & (x1 <= b)
            nt = ntiles[(d, t)][vis.index.to_numpy()]
            s = dup_after_nms[(d, t)]
            rowsC.append(dict(detector=det, overlap=note, px_per_deg=256 / TILINGS[til][0] * 1600 / 64.6,
                              rel_recall_all=h.mean() / ref.mean(),
                              rel_recall_interior=h[~cross].mean() / ref[~cross].mean(),
                              rel_recall_crossing=h[cross].mean() / ref[cross].mean(),
                              rel_recall_crossing_small=h[cross & small].mean() / ref[cross & small].mean(),
                              frac_objects_not_whole_in_any_tile=float((~inside).mean()),
                              frac_detected_seen_by_2plus_nodes=float((nt[h] >= 2).mean()) if h.any() else 0.0,
                              duplicates_per_object_after_nms=s[1] / max(s[0], 1)))
    Cdf = pd.DataFrame(rowsC)
    Cdf.round(3).to_csv(os.path.join(out, "fusion_penalty.csv"), index=False)
    print(f"   objects cut by a seam of the no-overlap tiling: {cross.mean() * 100:.1f} % of all ({cross.sum()} of {len(vis)}), "
          f"of which {int((cross & small).sum())} are narrower than a 20 % overlap strip")
    print(Cdf[Cdf.detector == "y11n_int8"].drop(columns="detector").round(2).to_string(index=False))
    print("   (float32 and YOLO11x rows are in results/emulation/fusion_penalty.csv)")

    # ---------- figures ----------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    colr = {"n1": "tab:red", "n2": "tab:orange", "n3_o50": "tab:green", "t116": "tab:blue"}
    a3 = A[A.iou == 0.3]
    for a_, group in zip(ax, ("person", "vehicle")):
        t = a3[(a3.group == group) & (a3.n >= 30) & (a3.ref_1280_abs >= 0.05)]
        xs = [(float(s.split(",")[0][1:]) + float(s.split(",")[1][:-1])) / 2 for s in t.dist_bin]
        for til in MAIN:
            a_.plot(xs, t[f"y11n_int8|{til}"], "s-", color=colr[til], label=f"int8: {LABEL[til]}")
            a_.plot(xs, t[f"y11x|{til}"], ":", color=colr[til], lw=1.2)
        a_.plot(xs, t["y11n_int8|n1+t116"], "d--", color="tab:purple", label="int8: wide + 11.6 deg nodes")
        a_.axhline(1.0, color="k", lw=1)
        a_.set(title=f"{group}: recall relative to the 1280 px reference", xlabel="distance (m)", ylim=(0, 2.2))
        a_.grid(alpha=0.3)
    ax[0].set_ylabel("recall / recall of YOLO11n on the full image at 1280 px")
    ax[1].legend(fontsize=7, title="solid: YOLO11n int8 (node-realistic)\ndotted: YOLO11x (resolution upper bound)", title_fontsize=7)
    print("\nSaved", cm.savefig(fig, "nuscenes_relative_recall.png"))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    edges = np.array([3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 120])
    for a_, gid in zip(ax, (0, 1)):
        g = full[full.group == gid]
        for det, col in (("y11x", "tab:gray"), ("y11n", "tab:blue"), ("y11n_int8", "tab:red")):
            hs = np.concatenate([g.h * SCALE[t] for t in MAIN])
            ht = np.concatenate([g[f"{det}|{t}|0.3"] for t in MAIN])
            ok = np.concatenate([(g.h * SCALE[t] <= 0.6 * (144 if t == "n1" else 256)) & (g.w * SCALE[t] <= 0.5 * 256) for t in MAIN])
            hs, ht = hs[ok], ht[ok]
            idx = np.digitize(hs, edges)
            ks = [k for k in range(1, len(edges)) if (idx == k).sum() >= 40]
            a_.plot([np.sqrt(edges[k - 1] * edges[k]) for k in ks], [ht[idx == k].mean() for k in ks], "o-", color=col, ms=4,
                    label=DET_LABEL[det])
            hh = np.geomspace(3, 120, 100)
            a_.plot(hh, cm.p_detect(hh, model[(det, 0.3)][gname[gid]], ceiling=True), ":", color=col, lw=1)
        a_.set(xscale="log", xlabel="box height in network pixels (256 px node tiles)",
               title=f"{gname[gid]}: recall vs pixels on target, nuScenes labels")
        a_.grid(alpha=0.3)
    ax[0].set_ylabel("recall (IoU 0.3, visibility 80-100 %)")
    ax[1].legend(fontsize=8)
    print("Saved", cm.savefig(fig, "nuscenes_recall_vs_pixels.png"))


if __name__ == "__main__":
    main()
