#!/usr/bin/env python3
"""
zoo_analyse.py -- ST YOLOX-nano (as it is) at node px/deg vs Autoware and M03's YOLO11n int8: pedestrians.

Purpose: M06 plan step 2. Person group only (the ST model detects only persons). For every model, input size and
         tiling it reports, on the same 2,424 nuScenes mini images and labels (visibility >= 2):
           - recall per distance bin, IoU 0.3 and 0.5, at score 0.25 (M03's setting) and 0.5 (ST's deployment
             example); detections of all tiles of an image are pooled, as in M03;
           - recall 0 to 50 m relative to Autoware (step 1, score > 0.35);
           - the price of that recall: after cross-tile NMS (M03's nms, IoU 0.5), precision (a detection is correct if
             it overlaps a labelled person of any visibility at IoU >= 0.3; a lower bound, unlabelled people count as
             false) and false positives per image;
           - AP over all distances (IoU 0.3 and 0.5) after cross-tile NMS, for the models with scores stored down to 0.05 (ST, Autoware);
             YOLO11n int8 is cached only from 0.25, so no AP for it.
         px/deg = network width / node FOV, from M03's tilings (nuScenes front camera HFOV 64.6 deg).
Inputs:  M06 data/zoo_cache/st_yoloxn_dets.csv and run_log.json; data/baseline_cache/{gt.csv, autoware_dets.csv};
         M03 data/emulation_cache/preds.npy (read only).
Outputs: M06 results/zoo_recall_vs_distance.csv, zoo_summary.csv; figures/zoo_recall_vs_pxdeg.png,
         figures/zoo_recall_vs_distance.png. Printed tables.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_analyse.py   (CPU, a few minutes)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(STUDY, "baseline"))
from autoware_yolox_nuscenes import CACHE as BASE_CACHE, SCORE_AUTOWARE   # noqa: E402  (step 1; sets M03 paths)
from autoware_yolox_analyse import average_precision                       # noqa: E402  (step 1)
import common as cm                                                        # noqa: E402  (M03)
import labels as lab                                                       # noqa: E402  (M02)
from metrics.accuracy import box_iou                                       # noqa: E402  (M01)
from nuscenes_detectors import TILING_NAMES, TILINGS                       # noqa: E402  (M03)
from nuscenes_detectors_analyse import BINS, greedy_hits, nms              # noqa: E402  (M03)
from zoo_nuscenes import CACHE                                             # noqa: E402

RES, FIG = os.path.join(STUDY, "results"), os.path.join(STUDY, "figures")
FOV = 64.6                                                                  # deg, nuScenes front camera (M03)
TILE_W = {"n1": 1600.0, **{k: v[0] for k, v in TILINGS.items()}}            # image px covered by one node
THRS = (0.25, 0.5)
IOUS = (0.3, 0.5)


def pxdeg(tiling, size):
    return size / (TILE_W[tiling] / 1600 * FOV)


def load():
    gt = pd.read_csv(os.path.join(BASE_CACHE, "gt.csv"))
    persons = gt[gt.group == 0].reset_index(drop=True)                     # all visibilities (for precision)
    aw = pd.read_csv(os.path.join(BASE_CACHE, "autoware_dets.csv"))
    aw = aw[aw.cls == lab.PEDESTRIAN]
    zoo = pd.read_csv(os.path.join(CACHE, "st_yoloxn_dets.csv"))
    P = np.load(os.path.join(cm.ROOT, "data", "emulation_cache", "preds.npy"))
    m3 = pd.DataFrame(P, columns=["img", "det", "til", "tile", "x", "y", "w", "h", "score", "group"])
    m3 = m3[(m3.det == 2) & (m3.group == 0)]                               # det 2 = YOLO11n int8 (M03)
    with open(os.path.join(CACHE, "run_log.json")) as f:
        log = json.load(f)
    n_img = int(json.load(open(os.path.join(BASE_CACHE, "run_log.json")))["images"])
    return persons, aw, zoo, m3, log, n_img


def configs(aw, zoo, m3):
    """(model, size, tiling, detections with img, x, y, w, h, score)."""
    out = [("Autoware YOLOX-s+ (central)", 960, "full", aw[["img", "x", "y", "w", "h", "score"]])]
    for (size, til), d in zoo.groupby(["size", "til"]):
        out.append(("ST YOLOX-nano int8", int(size), TILING_NAMES[int(til)], d[["img", "x", "y", "w", "h", "score"]]))
    for til, d in m3.groupby("til"):
        name = TILING_NAMES[int(til)]
        if name in TILE_W:
            out.append(("YOLO11n int8 (M03)", 256, name, d[["img", "x", "y", "w", "h", "score"]]))
    return out


def hits(persons, d, thr_iou):
    """bool per person row: hit by a pooled detection (greedy, M03)."""
    h = np.zeros(len(persons), bool)
    dg = dict(tuple(d.groupby("img")))
    for img, g in persons.groupby("img"):
        p = dg.get(img)
        if p is not None:
            h[g.index] = greedy_hits(p[["x", "y", "w", "h"]].to_numpy(), np.zeros(len(p)), p.score.to_numpy(),
                                     g[["x", "y", "w", "h"]].to_numpy(), np.zeros(len(g)), thr_iou)
    return h


def cross_tile_nms(d):
    keep = []
    for img, p in d.groupby("img"):
        k = nms(p[["x", "y", "w", "h"]].to_numpy(), p.score.to_numpy(), np.zeros(len(p)))
        keep.append(p.iloc[k])
    return pd.concat(keep) if keep else d


def precision_fp(persons, d, n_img):
    gg = dict(tuple(persons.groupby("img")))
    ok = 0
    for img, p in d.groupby("img"):
        g = gg.get(img)
        if g is not None:
            ok += int((box_iou(p[["x", "y", "w", "h"]].to_numpy(), g[["x", "y", "w", "h"]].to_numpy()).max(axis=1) >= 0.3).sum())
    return (ok / len(d) if len(d) else None), (len(d) - ok) / n_img


def recall_at_fp(persons, dn, n_img, fp_target, thrs):
    """Pedestrian recall (0 to 50 m, IoU 0.3, visibility >= 2) at the lowest score threshold in thrs whose false
    positives per image (after cross-tile NMS) do not exceed fp_target. Returns (recall, threshold, fp) or Nones."""
    vis = (persons.vis >= 2) & (persons.dist_m <= 50)
    for thr in sorted(thrs):
        d = dn[dn.score >= thr]
        _, fp = precision_fp(persons, d, n_img)
        if fp <= fp_target:
            return float(hits(persons, d, 0.3)[vis.to_numpy()].mean()), thr, fp
    return None, None, None


def main():
    persons, aw, zoo, m3, log, n_img = load()
    if log["images"] != n_img:
        raise SystemExit(f"ST cache covers {log['images']} images, the baseline {n_img}: rerun zoo_nuscenes.py in full")
    vis = (persons.vis >= 2).to_numpy()
    print(f"{int(vis.sum())} labelled pedestrians (visibility >= 2) in {n_img} images")
    rows, summ = [], []
    aw_rec = {}
    for model, size, til, d in configs(aw, zoo, m3):
        thrs = (SCORE_AUTOWARE,) if model.startswith("Autoware") else THRS
        for thr in thrs:
            dt = d[d.score > thr] if model.startswith("Autoware") else d[d.score >= thr]
            r = dict(model=model, size=size, tiling=til, score=thr,
                     pxdeg=round(960 / FOV if til == "full" else pxdeg(til, size), 1))   # DERIVED
            for iou in IOUS:
                h = hits(persons, dt, iou)[vis]
                v = persons[vis].assign(hit=h, bin=pd.cut(persons[vis].dist_m, BINS))
                r[f"recall_0_50_iou{iou}"] = v[v.dist_m <= 50].hit.mean()
                for b, vb in v.groupby("bin", observed=False):
                    rows.append(dict(model=model, size=size, tiling=til, score=thr, iou=iou, dist_bin=str(b),
                                     n=len(vb), recall=vb.hit.mean()))
            dn = cross_tile_nms(dt) if til not in ("full", "n1") else dt
            r["precision_lb"], r["fp_per_image"] = precision_fp(persons, dn, n_img)
            if model.startswith("Autoware"):
                aw_rec = {iou: r[f"recall_0_50_iou{iou}"] for iou in IOUS}
            summ.append(r)
    S = pd.DataFrame(summ)
    for iou in IOUS:
        S[f"rel_autoware_iou{iou}"] = S[f"recall_0_50_iou{iou}"] / aw_rec[iou]
    # AP for the models with low-score boxes (after cross-tile NMS); score column = 0.05 marks it
    ap_rows = []
    for model, size, til, d in configs(aw, zoo, m3):
        if model.startswith("YOLO11n"):
            continue
        dn = cross_tile_nms(d) if til not in ("full", "n1") else d
        det = dn.assign(cls=lab.PEDESTRIAN)
        gt = persons.assign(group=0)
        ap_rows.append(dict(model=model, size=size, tiling=til,
                            **{f"ap_all_dist_iou{iou}": average_precision(gt, det, 0, iou) for iou in IOUS}))
    S = S.merge(pd.DataFrame(ap_rows), on=["model", "size", "tiling"], how="left")
    # recall at Autoware's false-positive rate: the fair operating point for models that fire often
    fp_aw = float(S[S.model.str.startswith("Autoware")].fp_per_image.iloc[0])
    grid = [0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98]
    m_rows = []
    for model, size, til, d in configs(aw, zoo, m3):
        if model.startswith("Autoware"):
            continue
        dn = cross_tile_nms(d) if til != "n1" else d
        rec, thr, fp = recall_at_fp(persons, dn, n_img, fp_aw, grid)
        m_rows.append(dict(model=model, size=size, tiling=til, recall_at_autoware_fp=rec, threshold_at_autoware_fp=thr,
                           fp_at_that_threshold=fp))
    S = S.merge(pd.DataFrame(m_rows), on=["model", "size", "tiling"], how="left")
    S["rel_autoware_at_equal_fp"] = S.recall_at_autoware_fp / aw_rec[0.3]
    os.makedirs(RES, exist_ok=True)
    S.round(4).to_csv(os.path.join(RES, "zoo_summary.csv"), index=False)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(RES, "zoo_recall_vs_distance.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["model", "size", "tiling", "pxdeg", "score", "recall_0_50_iou0.3", "rel_autoware_iou0.3", "precision_lb",
            "fp_per_image", "ap_all_dist_iou0.3"]
    print("\nPedestrians, 0 to 50 m, IoU 0.3 (MEASURED). Precision is a lower bound; FP per image after cross-tile NMS:")
    print(S[cols].sort_values(["model", "score", "size", "pxdeg"]).round(3).to_string(index=False))
    print(f"\nRecall at Autoware's false-positive rate ({fp_aw:.2f} per image), 0 to 50 m, IoU 0.3 (MEASURED; the fair "
          "comparison; NMS applied before recall here):")
    e = S[S.score == 0.25][["model", "size", "tiling", "pxdeg", "recall_at_autoware_fp", "rel_autoware_at_equal_fp",
                             "threshold_at_autoware_fp", "fp_at_that_threshold", "ap_all_dist_iou0.3"]]
    print(e.sort_values(["model", "size", "pxdeg"]).round(3).to_string(index=False))
    print(f"\nST run: ms per tile (onnxruntime CPU, laptop) {log['ms_per_tile_median']}")

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    main_t = ["n1", "n2", "n3_o50", "t116"]
    E = S[S.score == 0.25]
    for model, size, c, ls, mk in (("ST YOLOX-nano int8", 256, "#257de0", "-", "o"),
                                   ("YOLO11n int8 (M03)", 256, "#f47230", "-", "s")):
        d = E[(E.model == model) & (E["size"] == size) & E.tiling.isin(main_t)].sort_values("pxdeg")
        ax.plot(d.pxdeg, d.recall_at_autoware_fp, color=c, ls=ls, marker=mk, ms=4, label=f"{model}, {size} px")
    for size, mk in ((192, "v"), (320, "^")):
        d = E[(E.model.str.startswith("ST")) & (E["size"] == size)].sort_values("pxdeg")
        ax.plot(d.pxdeg, d.recall_at_autoware_fp, color="#257de0", ls="none", marker=mk, ms=6,
                label=f"ST YOLOX-nano int8, {size} px")
    ax.axhline(aw_rec[0.3], color="#191919", lw=1.2, label=f"Autoware YOLOX-s+ 960 px ({aw_rec[0.3]:.2f})")
    ax.set_xlabel("node angular resolution (px/deg)")
    ax.set_ylabel(f"pedestrian recall, 0 to 50 m (IoU 0.3)\nat Autoware's {fp_aw:.2f} false positives per image")
    ax.set_ylim(0, 1); ax.grid(True, color="#d9d9d9", lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    ax.set_title("Pedestrian recall vs node px/deg at equal false positives: models as they are (MEASURED)",
                 fontsize=8.5, loc="left")
    fig.text(0.01, 0.01, "Score threshold per node model set so its false positives per image (after cross-tile NMS)\n"
             "do not exceed Autoware's. YOLO11n is cached only from score 0.25, so its points may be capped.\n"
             "nuScenes mini, visibility >= 2. Source: M06 zoo/zoo_analyse.py", fontsize=5.8, color="#666666")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "zoo_recall_vs_pxdeg.png"), dpi=200)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    mids = [(lo + hi) / 2 for lo, hi in zip(BINS[:-1], BINS[1:])]
    for ax, til in zip(axs, ("n1", "t116")):
        for model, thr, c, ls in (("Autoware YOLOX-s+ (central)", SCORE_AUTOWARE, "#191919", "-"),
                                  ("ST YOLOX-nano int8", 0.25, "#257de0", "-"), ("ST YOLOX-nano int8", 0.5, "#257de0", ":"),
                                  ("YOLO11n int8 (M03)", 0.25, "#f47230", "-")):
            t_ = "full" if model.startswith("Autoware") else til
            d = R[(R.model == model) & (R.tiling == t_) & (R.score == thr) & (R.iou == 0.3) & (R["size"].isin([256, 960]))]
            ax.plot(mids, d.recall.to_numpy(), color=c, ls=ls, marker="o", ms=3.5, label=f"{model}, score {thr}")
        ax.set_title(f"{til} ({pxdeg(til, 256):.1f} px/deg at 256 px)", fontsize=8.5, loc="left")
        ax.set_xlabel("distance to camera (m)"); ax.grid(True, color="#d9d9d9", lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("pedestrian recall (IoU 0.3, visibility >= 2)"); axs[0].set_ylim(0, 1)
    axs[1].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.suptitle("Pedestrian recall vs distance: node models as they are vs Autoware (MEASURED, nuScenes mini)",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(FIG, "zoo_recall_vs_distance.png"), dpi=200)
    print(f"written: {RES}/zoo_summary.csv, zoo_recall_vs_distance.csv; {FIG}/zoo_recall_vs_pxdeg.png, zoo_recall_vs_distance.png")


if __name__ == "__main__":
    main()
