#!/usr/bin/env python3
"""
nuscenes_analyse.py -- Turn the per-object records of nuscenes_node_emulation.py into:

  1. recall vs distance per node tiling and for the 1280 px conventional reference (real labels),
  2. the detection model P(detect | box height in network pixels) used by the analytic models
     and the simulator (results/calibration/detect_model_nuscenes.json),
  3. a test of the key modelling assumption: is recall a function of network pixels only,
     whatever the tiling? (h50 per variant should then be about equal.)

CPU only.   python M03_offline_analysis/emulation/nuscenes_analyse.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

# variant -> (network px per image px, network W, network H, label)
V = {"full1280": (0.80, 1280, 720, "conventional, 1280 px (19.8 px/deg)"),
     "n1": (0.16, 256, 144, "1 node / camera, 256x144 (4.0 px/deg)"),
     "n2": (0.32, 256, 256, "2 node FOVs, 256x256 (7.9 px/deg)"),
     "n3": (0.48, 256, 256, "3 node FOVs, 256x256 (11.9 px/deg)"),
     "n6": (0.96, 256, 256, "6 node FOVs, 256x256 (23.8 px/deg)"),
     "n2h": (0.32, 256, 128, "2 node FOVs, 256x128"),
     "n3h": (0.48, 256, 128, "3 node FOVs, 256x128"),
     "n6h": (0.96, 256, 128, "6 node FOVs, 256x128")}
UNIONS = {"n1+n3": ["n1", "n3"], "n1+n6": ["n1", "n6"], "n1+n3+n6": ["n1", "n3", "n6"]}
BINS = [0, 10, 20, 30, 40, 50, 70, 100]


def main():
    import matplotlib
    matplotlib.use("Agg")
    out = cm.out_dir("emulation")
    raw = pd.read_csv(os.path.join(out, "nuscenes_records.csv"))
    # Two matching criteria. IoU 0.3 is the primary one: the ground-truth box is the projection of a 3D
    # cuboid, which is looser than the visible silhouette (most for pedestrians), so IoU 0.5 against a tight
    # detector box under-counts correct detections. IoU 0.5 is reported next to it.
    models = {}
    for crit, prefix in (("iou30", "hit30_"), ("iou50", "hit_")):
        df = raw[[c for c in raw if not c.startswith("hit")]].copy()
        for c in raw:
            if c.startswith(prefix):
                df["hit_" + c[len(prefix):]] = raw[c]
        models[crit] = analyse(df, crit, primary=(crit == "iou30"))
    models["iou30"]["iou50"] = {g: models["iou50"][g] for g in ("person", "vehicle")}
    with open(os.path.join(cm.out_dir("calibration"), "detect_model_nuscenes.json"), "w") as f:
        json.dump(models["iou30"], f, indent=1)


def analyse(df, crit, primary):
    import matplotlib.pyplot as plt
    out = cm.out_dir("emulation")
    print(f"================ matching criterion: {crit} ================")
    for name, parts in UNIONS.items():
        df[f"hit_{name}"] = df[[f"hit_{p}" for p in parts]].max(axis=1)
    n_all = len(df)
    df = df[df.vis >= 2].copy()                               # at least 40 % visible in the annotator's judgement
    print(f"{n_all} projected boxes, {len(df)} with visibility >= 40 % "
          f"({(df.group == 'person').sum()} person, {(df.group == 'vehicle').sum()} vehicle)")
    df["dist_bin"] = pd.cut(df.dist_m, BINS)

    # 1. recall vs distance
    cols = [c for c in df if c.startswith("hit_")]
    tab = df.groupby(["group", "dist_bin"], observed=True)[cols].mean()
    tab["n"] = df.groupby(["group", "dist_bin"], observed=True).size()
    tab.round(3).to_csv(os.path.join(out, f"nuscenes_recall_vs_distance_{crit}.csv"))
    show = ["hit_full1280", "hit_n1", "hit_n2", "hit_n3", "hit_n6", "hit_n1+n6", "hit_n3h", "hit_n6h", "n"]
    pd.set_option("display.width", 200)
    print("\nRecall vs distance (real nuScenes labels, visibility >= 40 %):")
    print(tab[show].round(2).rename(columns=lambda c: c.replace("hit_", "")).to_string())

    # 2 + 3. logistic fits on fully visible objects that fit inside a tile
    full = df[df.vis == 4]
    model, per_variant = {}, []
    for group in ("person", "vehicle"):
        g = full[full.group == group]
        hs, hits = [], []
        for v, (scale, nw, nh, _) in V.items():
            fits = (g.h_img_px * scale <= 0.6 * nh) & (g.w_img_px * scale <= 0.5 * nw)
            m = cm.fit_logistic(g.h_img_px[fits] * scale, g[f"hit_{v}"][fits])
            per_variant.append(dict(group=group, variant=v, h50=m["h50"], h90=m["h90"], pmax=m["pmax"], n=m["n"],
                                    px_per_deg=scale * 1600 / 64.6))
            if v in ("n1", "n2", "n3", "n6"):
                hs.append(g.h_img_px[fits] * scale)
                hits.append(g[f"hit_{v}"][fits])
        model[group] = cm.fit_logistic(np.concatenate(hs), np.concatenate(hits))
    pv = pd.DataFrame(per_variant)
    pv.round(2).to_csv(os.path.join(out, f"nuscenes_h50_per_variant_{crit}.csv"), index=False)
    print("\nBox height (network px) at 50 % and 90 % of the plateau pmax, per variant (fully visible objects):")
    print(pv.round(1).to_string(index=False))
    model["note"] = (f"nuScenes v1.0-mini, real 3D annotations, visibility 80-100 %, YOLO11n conf 0.25, {crit}, "
                     "pooled over node variants n1, n2, n3, n6; P = pmax * sigmoid(a + b ln h)")
    for g in ("person", "vehicle"):
        print(f"pooled node model {g}: h50 = {model[g]['h50']:.1f} px, h90 = {model[g]['h90']:.1f} px, "
              f"plateau pmax = {model[g]['pmax']:.2f}, n = {model[g]['n']}")
    if not primary:
        return model

    # figures
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    style = {"full1280": ("k", "o-"), "n1": ("tab:red", "s-"), "n2": ("tab:orange", "s-"), "n3": ("tab:green", "s-"),
             "n6": ("tab:blue", "s-"), "n1+n6": ("tab:purple", "d--")}
    for a_, group in zip(ax, ("person", "vehicle")):
        t = tab.loc[group]
        t = t[t.n >= 30]
        for v, (col, st) in style.items():
            a_.plot([iv.mid for iv in t.index], t[f"hit_{v}"], st, color=col,
                    label=V[v][3] if v in V else "wide + narrow nodes (n1 + n6)")
        a_.set(title=f"{group}: recall vs distance, nuScenes mini, real labels", xlabel="distance (m)")
        a_.grid(alpha=0.3)
    ax[0].set_ylabel("recall (IoU 0.3, conf 0.25, visibility >= 40 %)")
    ax[1].legend(fontsize=7.5)
    print("\nSaved", cm.savefig(fig, "nuscenes_recall_vs_distance.png"))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    edges = np.array([3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 120])
    for a_, group in zip(ax, ("person", "vehicle")):
        g = full[full.group == group]
        for v, col in (("full1280", "k"), ("n1", "tab:red"), ("n2", "tab:orange"), ("n3", "tab:green"), ("n6", "tab:blue")):
            scale, nw, nh, _ = V[v]
            ok = (g.h_img_px * scale <= 0.6 * nh) & (g.w_img_px * scale <= 0.5 * nw)
            h, hit = g.h_img_px[ok] * scale, g[f"hit_{v}"][ok]
            idx = np.digitize(h, edges)
            ks = [k for k in range(1, len(edges)) if (idx == k).sum() >= 25]
            a_.plot([np.sqrt(edges[k - 1] * edges[k]) for k in ks], [hit[idx == k].mean() for k in ks], "o-",
                    color=col, ms=4, label=v)
        hh = np.geomspace(3, 120, 100)
        a_.plot(hh, cm.p_detect(hh, model[group], ceiling=True), "k:", lw=2, label="pooled fit with plateau (nodes)")
        a_.set(xscale="log", xlabel="box height in network pixels",
               title=f"{group}: recall vs pixels on target (visibility 80-100 %)")
        a_.grid(alpha=0.3)
    ax[0].set_ylabel("recall")
    ax[1].legend(fontsize=8)
    print("Saved", cm.savefig(fig, "nuscenes_recall_vs_pixels.png"))
    return model


if __name__ == "__main__":
    main()
