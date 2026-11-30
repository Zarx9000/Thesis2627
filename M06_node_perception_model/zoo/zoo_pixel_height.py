#!/usr/bin/env python3
"""
zoo_pixel_height.py -- pedestrian recall against the pedestrian's height in node pixels; model vs layout split.

Purpose: extends M06 step 2 (zoo_analyse.py) towards a node specification (RQ2) and answers "is the gap to Autoware
         the model or the layout?". Same detections, labels, matching (greedy, IoU 0.3) and equal-FP thresholds as
         step 2; persons with visibility >= 2.
           A. Pixel height. Each person's height in pixels of information the detector gets:
              node: h x min(S / TILE_W, 1) (square tiles of TILE_W image px resized to S; an upsampled tile adds no
              information); Autoware full: h x 0.6 (letterbox 1600 -> 960); Autoware on an image downscaled by f
              (baseline/autoware_yolox_downscaled.py): h x f. h = labelled 2D box height in the 1600x900 image.
           B. Vertical coverage. A person counts as covered by a tiling when its box lies fully inside at least one
              tile (tile_rects of M03, horizon row from the camera intrinsic). n1 and Autoware cover everything.
              Curves use covered persons; the uncovered share and its recall are reported apart.
           C. Recall per pixel-height bin for every configuration, with scene-level bootstrap 95 % intervals
              (2,000 draws, as step 2). Model curves pool all non-upsampled configurations of one model.
           D. Collapse check: per bin, the spread of recall across configurations of one model, at the equal-FP
              thresholds and at one fixed score per model (YOLO11n 0.25, ST 0.5, step 2's fixed scores). Equal FP
              per camera image forces a stricter threshold on tilings with more tiles, so a spread there can come
              from the operating point; a small spread at the fixed score means pixel height governs detection.
           E. Gap split, pedestrians 0 to 50 m, at equal false positives (MEASURED): for YOLO11n int8 256 px on
              n3_o50, n2 and n1, with Autoware run on images downscaled to the same pixel scale (0.48, 0.32, 0.16):
              resolution part = Autoware full minus Autoware downscaled; model plus coverage part = Autoware
              downscaled minus node; the model part alone on covered persons. Cross-check: Autoware's pooled curve
              applied to the node's pixel heights (extrapolated where Autoware has few small pedestrians).
           F. Node specification (DERIVED; pooled curves weight each configuration by its number of persons, so
              they are a mixture of operating points, not a requirement yet), per distance band (0-20, 20-35, 35-50 m), because at equal pixel height
              far pedestrians are detected less often: the pixel height h_min at which each model's pooled curve in
              that band reaches recall 0.5, Autoware's 0 to 50 m recall and 0.8, and the px/deg that gives a 1.7 m
              pedestrian (ASSUMED) that height at the band's far edge. The 1.7 m is checked against the labels.
         Thresholds are step 2's equal-FP thresholds, chosen on the evaluation frames (M03 test P5 caveat); nuScenes
         mini (9 scenes with labelled pedestrians), so intervals are wide.
Inputs:  M06 results/zoo_summary.csv (thresholds), data/zoo_cache/*, data/baseline_cache/{gt.csv, autoware_dets.csv,
         autoware_dets_down_f*.csv (optional: part E needs them)}; nuScenes mini tables (camera intrinsics, scenes).
Outputs: M06 results/zoo_pixel_height.csv (config, bin, n, recall, interval), zoo_pixel_height_collapse.csv,
         zoo_pixel_height_gap.csv, zoo_pixel_height_spec.csv, zoo_pixel_height_by_distance.csv,
         zoo_pixel_height_fixed_score.csv (per configuration and bin at the fixed score: n, recall, median distance),
         zoo_pixel_height_checks.json;
         figures/zoo_recall_vs_pixel_height.png. Printed tables.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_pixel_height.py   (CPU, about 35 s, MEASURED)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zoo_analyse import (AW, FIG, RES, ST, TILE_W, XYWH, YN, at_fp, configs, cross_tile_nms, curve, hits,  # noqa: E402
                         lab, load)
from autoware_yolox_nuscenes import CACHE as BASE_CACHE, cm, images, load_tables  # noqa: E402  (step 1)
from nuscenes_detectors import tile_rects                                      # noqa: E402  (M03)

EDGES = [0, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 128, np.inf]   # node px
MIN_N = 30                                                        # bins with fewer persons are flagged
AW_SCALE = 0.6                                                    # Autoware letterbox 1600 -> 960
PED_H = 1.7                                                       # m, ASSUMED pedestrian height
BANDS = ((0, 20), (20, 35), (35, 50))                             # m, distance bands for the specification
N_BOOT, SEED = 2000, 0
FIXED = {YN: 0.25, ST: 0.5}                                       # step 2's fixed scores (ST fires often at 0.25)
PAIRS = {"n3_o50": 256 / TILE_W["n3_o50"], "n2": 256 / TILE_W["n2"], "n1": 256 / TILE_W["n1"]}   # tiling -> f


def scene_index(persons):
    t = load_tables(cm.NUSC_ROOT)
    scene = persons["sample"].map(lambda s: t["sample"][s]["scene_token"]).to_numpy()
    _, idx = np.unique(scene, return_inverse=True)
    cy = {i: t["calibrated_sensor"][sd["calibrated_sensor_token"]]["camera_intrinsic"][1][2]
          for i, _, _, sd in images(t)}
    return idx, cy


def covered(persons, til, cy):
    """bool per person: box fully inside at least one tile of the tiling (0.5 px tolerance)."""
    if til in ("full", "n1"):
        return np.ones(len(persons), bool)
    out = np.zeros(len(persons), bool)
    x0, y0 = persons.x.to_numpy(), persons.y.to_numpy()
    x1, y1 = x0 + persons.w.to_numpy(), y0 + persons.h.to_numpy()
    for img, rows in persons.groupby("img").indices.items():
        for tx, ty, s in tile_rects(til, 1600, 900, cy[img]):
            out[rows] |= ((x0[rows] >= tx - 0.5) & (x1[rows] <= tx + s + 0.5) &
                          (y0[rows] >= ty - 0.5) & (y1[rows] <= ty + s + 0.5))
    return out


def boot(scene, values, mask, rng_draws):
    """Scene-level bootstrap of the mean of `values` over `mask`: (low, high) 95 %. values may be a difference of two
    0/1 arrays (paired)."""
    n_s = scene.max() + 1
    num = np.bincount(scene[mask], weights=values[mask].astype(float), minlength=n_s)
    den = np.bincount(scene[mask], minlength=n_s)
    tot = rng_draws @ den
    est = np.where(tot > 0, (rng_draws @ num) / np.maximum(tot, 1), np.nan)   # a draw without such persons: no estimate
    lo, hi = np.nanpercentile(est, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def mono_crossing(mid, rec, target):
    """Smallest pixel height where the monotone (running max) curve reaches target, linear between bin centres."""
    r = np.maximum.accumulate(rec)
    k = np.where(r >= target)[0]
    if not len(k):
        return None
    j = int(k[0])
    if j == 0:
        return float(mid[0])
    return float(mid[j - 1] + (target - r[j - 1]) * (mid[j] - mid[j - 1]) / max(r[j] - r[j - 1], 1e-9))


def main():
    persons, aw, zoo, yn, _, n_img = load()
    S = pd.read_csv(os.path.join(RES, "zoo_summary.csv"))
    S = S[(S.score == 0.25) | (S.model == AW)].set_index(["model", "size", "tiling"])
    aw_fp = float(S.loc[(AW, 960, "full"), "fp_reached"])
    aw_rec = float(S.loc[(AW, 960, "full"), "recall_at_autoware_fp"])
    scene, cy = scene_index(persons)
    tgt = (persons.vis >= 2).to_numpy()
    near = tgt & (persons.dist_m <= 50).to_numpy()
    h_img = persons.h.to_numpy()
    rng = np.random.default_rng(SEED)
    n_s = scene.max() + 1
    W = rng.multinomial(n_s, np.full(n_s, 1 / n_s), size=N_BOOT)          # shared draws: paired comparisons

    # ---- hits per configuration at its equal-FP threshold ----
    runs, checks, fixed = {}, [], {}
    for model, size, til, d in configs(aw, zoo, yn):
        if model != AW:                                                    # D: the same at one fixed score per model
            df = d[d.score >= FIXED[model]]
            df = cross_tile_nms(df) if til != "n1" else df
            fixed[(model, size, til)] = hits(persons, df, 0.3)
        row = S.loc[(model, size, til)]
        thr = float(row.threshold_at_autoware_fp)
        dsel = d[d.score > thr] if model == AW else d[d.score >= thr]
        if til not in ("full", "n1"):
            dsel = cross_tile_nms(dsel)                                    # threshold first: same boxes (greedy NMS)
        h = hits(persons, dsel, 0.3)
        r = float(h[near].mean())
        checks.append(dict(model=model, size=size, tiling=til, recall_here=r,
                           recall_step2=float(row.recall_at_autoware_fp)))
        assert abs(r - row.recall_at_autoware_fp) < 0.005, f"{model} {size} {til}: {r:.4f} vs step 2"
        scale = AW_SCALE if model == AW else min(size / TILE_W[til], 1.0)
        runs[(model, size, til)] = dict(hit=h, px=h_img * scale, cov=covered(persons, til, cy), thr=thr,
                                        upsampled=bool(row.upsampled_tile), recall_eq=r)
    for f_path in sorted(glob.glob(os.path.join(BASE_CACHE, "autoware_dets_down_f*.csv"))):
        f = float(os.path.basename(f_path)[len("autoware_dets_down_f"):-4])
        d = pd.read_csv(f_path)
        d = d[d.cls == lab.PEDESTRIAN]
        sc, rec, fp, _ = curve(persons, d, n_img)
        r_eq, thr, fp_eq = at_fp(sc, rec, fp, aw_fp)
        h = hits(persons, d[d.score >= thr], 0.3)
        r035 = float(hits(persons, d[d.score > 0.35], 0.3)[near].mean())
        checks.append(dict(model=f"{AW} on image x{f:.2f}", size=960, tiling="full", recall_here=float(h[near].mean()),
                           recall_curve=r_eq, threshold=thr, fp_reached=fp_eq, recall_at_0_35=r035))
        runs[(f"{AW} on image x{f:.2f}", 960, "full")] = dict(hit=h, px=h_img * f, cov=np.ones(len(persons), bool),
                                                               thr=thr, upsampled=False, recall_eq=float(h[near].mean()))

    # ---- C. recall per pixel-height bin ----
    rows = []
    for (model, size, til), r in runs.items():
        m = tgt & r["cov"]
        b = np.digitize(r["px"], EDGES) - 1
        for k in range(len(EDGES) - 1):
            mk = m & (b == k)
            n = int(mk.sum())
            lo, hi = boot(scene, r["hit"], mk, W) if n else (np.nan, np.nan)
            rows.append(dict(model=model, size=size, tiling=til, upsampled=r["upsampled"], bin_lo=EDGES[k],
                             bin_hi=EDGES[k + 1], n=n, few=n < MIN_N,
                             px_median=float(np.median(r["px"][mk])) if n else np.nan,
                             recall=float(r["hit"][mk].mean()) if n else np.nan, ci95_low=lo, ci95_high=hi))
        rows.append(dict(model=model, size=size, tiling=til, upsampled=r["upsampled"], bin_lo="uncovered",
                         bin_hi="", n=int((tgt & ~r["cov"]).sum()), few=False, px_median=np.nan,
                         recall=float(r["hit"][tgt & ~r["cov"]].mean()) if (tgt & ~r["cov"]).any() else np.nan,
                         ci95_low=np.nan, ci95_high=np.nan))
    R = pd.DataFrame(rows)

    # pooled model curves: all non-upsampled configurations of one model (Autoware: full plus downscaled)
    family = lambda m: AW if m.startswith(AW) else m                       # noqa: E731
    pooled = []
    for fam in (AW, YN, ST):
        keys = [k for k, r in runs.items() if family(k[0]) == fam and not r["upsampled"]]
        hit = np.concatenate([runs[k]["hit"][tgt & runs[k]["cov"]] for k in keys])
        px = np.concatenate([runs[k]["px"][tgt & runs[k]["cov"]] for k in keys])
        sc_ = np.concatenate([scene[tgt & runs[k]["cov"]] for k in keys])
        b = np.digitize(px, EDGES) - 1
        for k in range(len(EDGES) - 1):
            mk = b == k
            n = int(mk.sum())
            lo, hi = boot(sc_, hit, mk, W) if n else (np.nan, np.nan)
            pooled.append(dict(model=f"{fam} (pooled, {len(keys)} configurations)", size="", tiling="pooled",
                               upsampled=False, bin_lo=EDGES[k], bin_hi=EDGES[k + 1], n=n, few=n < MIN_N,
                               px_median=float(np.median(px[mk])) if n else np.nan,
                               recall=float(hit[mk].mean()) if n else np.nan, ci95_low=lo, ci95_high=hi))
    P = pd.DataFrame(pooled)
    R = pd.concat([R, P], ignore_index=True)

    # ---- D. collapse check ----
    num = R[(R.tiling != "pooled") & (R.bin_lo != "uncovered") & ~R.few & ~R.upsampled].copy()
    num["family"] = num.model.map(family)
    num["bin"] = num.bin_lo.astype(str) + "-" + num.bin_hi.astype(str)
    C = (num.groupby(["family", "bin_lo", "bin"]).recall.agg(configs="count", recall_min="min", recall_max="max")
         .reset_index().sort_values(["family", "bin_lo"]))
    C["spread"] = C.recall_max - C.recall_min
    C.insert(0, "rule", "equal FP (threshold per configuration)")
    frows = []                                                             # the same at one fixed score per model
    for (model, size, til), h in fixed.items():
        r = runs[(model, size, til)]
        if r["upsampled"]:
            continue
        b = np.digitize(r["px"], EDGES) - 1
        for k in range(len(EDGES) - 1):
            mk = tgt & r["cov"] & (b == k)
            if mk.sum() >= MIN_N:
                frows.append(dict(family=model, size=size, tiling=til, score=FIXED[model], bin_lo=EDGES[k],
                                  bin=f"{EDGES[k]}-{EDGES[k + 1]}", n=int(mk.sum()), recall=float(h[mk].mean()),
                                  dist_median_m=float(np.median(persons.dist_m.to_numpy()[mk]))))
    pd.DataFrame(frows).round(4).to_csv(os.path.join(RES, "zoo_pixel_height_fixed_score.csv"), index=False)
    Cf = (pd.DataFrame(frows).groupby(["family", "bin_lo", "bin"]).recall
          .agg(configs="count", recall_min="min", recall_max="max").reset_index())
    Cf["spread"] = Cf.recall_max - Cf.recall_min
    Cf.insert(0, "rule", "fixed score " + Cf.family.map(lambda m: str(FIXED[m])))
    C = pd.concat([C, Cf], ignore_index=True)

    # ---- E. gap split (0 to 50 m, equal FP) ----
    gap = []
    aw_full = runs[(AW, 960, "full")]
    aw_curve = P[P.model.str.startswith(AW)].reset_index(drop=True)
    for til, f in PAIRS.items():
        node = runs.get((YN, 256, til))
        down = runs.get((f"{AW} on image x{f:.2f}", 960, "full"))
        cov_near = near & node["cov"]
        b = np.digitize(node["px"], EDGES) - 1
        aw_bin = aw_curve.recall.to_numpy()
        ok = ~aw_curve.few.to_numpy()
        pred = np.where(ok[np.clip(b, 0, len(aw_bin) - 1)], aw_bin[np.clip(b, 0, len(aw_bin) - 1)], np.nan)
        row = dict(tiling=til, image_factor=round(f, 3), node_px_scale=round(min(256 / TILE_W[til], 1), 3),
                   autoware_full=float(aw_full["hit"][near].mean()), node=float(node["hit"][near].mean()),
                   node_covered_share=float(node["cov"][near].mean()),
                   extrapolated_autoware_at_node_px=float(np.nanmean(pred[near])),
                   extrapolated_share_of_persons=float(np.isnan(pred[near]).mean()))
        row["total_gap"] = row["autoware_full"] - row["node"]
        row["total_gap_ci"] = boot(scene, aw_full["hit"].astype(float) - node["hit"], near, W)
        if down is not None:
            row["autoware_downscaled"] = float(down["hit"][near].mean())
            row["resolution_part"] = row["autoware_full"] - row["autoware_downscaled"]
            row["resolution_part_ci"] = boot(scene, aw_full["hit"].astype(float) - down["hit"], near, W)
            row["model_plus_coverage_part"] = row["autoware_downscaled"] - row["node"]
            row["model_plus_coverage_part_ci"] = boot(scene, down["hit"].astype(float) - node["hit"], near, W)
            row["model_part_covered_only"] = float(down["hit"][cov_near].mean() - node["hit"][cov_near].mean())
            row["model_part_covered_only_ci"] = boot(scene, down["hit"].astype(float) - node["hit"], cov_near, W)
        gap.append(row)
    G = pd.DataFrame(gap)

    # ---- F. node specification, per distance band (at equal pixel height, far pedestrians are harder) ----
    spec, band_rows = [], []
    dist = persons.dist_m.to_numpy()
    for fam in (AW, YN, ST):
        keys = [k for k, r in runs.items() if family(k[0]) == fam and not r["upsampled"]]
        for lo, hi in BANDS:
            sel = [tgt & runs[k]["cov"] & (dist > lo) & (dist <= hi) for k in keys]
            hit = np.concatenate([runs[k]["hit"][m] for k, m in zip(keys, sel)])
            px = np.concatenate([runs[k]["px"][m] for k, m in zip(keys, sel)])
            b = np.digitize(px, EDGES) - 1
            mids, recs = [], []
            for k in range(len(EDGES) - 1):
                mk = b == k
                n = int(mk.sum())
                band_rows.append(dict(model=fam, band_m=f"{lo}-{hi}", bin_lo=EDGES[k], bin_hi=EDGES[k + 1], n=n,
                                      px_median=float(np.median(px[mk])) if n else np.nan,
                                      recall=float(hit[mk].mean()) if n else np.nan))
                if n >= MIN_N:
                    mids.append(float(np.median(px[mk]))); recs.append(float(hit[mk].mean()))
            ang = np.degrees(2 * np.arctan(PED_H / (2 * hi)))           # at the far edge of the band
            for target, label in ((0.5, "0.5"), (aw_rec, f"Autoware 0-50 m ({aw_rec:.2f})"), (0.8, "0.8")):
                hmin = mono_crossing(np.array(mids), np.array(recs), target) if mids else None
                spec.append(dict(model=fam, band_m=f"{lo}-{hi}", recall_target=target, recall_target_label=label,
                                 h_min_px=hmin, max_recall_in_band=max(recs) if recs else None,
                                 pxdeg_needed_at_band_end=hmin / ang if hmin else None))
    F = pd.DataFrame(spec)
    Fb = pd.DataFrame(band_rows)
    full_pxdeg = 1600 / 64.6                                              # nuScenes camera, M03 FOV
    ok = tgt & (persons.dist_m > 5).to_numpy() & (persons.y > 1).to_numpy() & ((persons.y + persons.h) < 899).to_numpy()
    h_est = 2 * persons.dist_m.to_numpy() * np.tan(np.radians(h_img / full_pxdeg) / 2)
    height_check = dict(persons=int(ok.sum()), implied_height_median_m=float(np.median(h_est[ok])),
                        implied_height_p25_m=float(np.percentile(h_est[ok], 25)),
                        implied_height_p75_m=float(np.percentile(h_est[ok], 75)),
                        note="2 x distance x tan(box height angle / 2), boxes not touching the top or bottom edge, "
                             "> 5 m; projected 3D boxes include depth extent, so slightly above the person height")

    os.makedirs(RES, exist_ok=True)
    R.round(4).to_csv(os.path.join(RES, "zoo_pixel_height.csv"), index=False)
    C.round(4).to_csv(os.path.join(RES, "zoo_pixel_height_collapse.csv"), index=False)
    G.to_csv(os.path.join(RES, "zoo_pixel_height_gap.csv"), index=False, float_format="%.4f")
    F.round(3).to_csv(os.path.join(RES, "zoo_pixel_height_spec.csv"), index=False)
    Fb.round(4).to_csv(os.path.join(RES, "zoo_pixel_height_by_distance.csv"), index=False)
    with open(os.path.join(RES, "zoo_pixel_height_checks.json"), "w") as fh:
        json.dump(dict(recall_vs_step2=checks, pedestrian_height_check=height_check,
                       persons_visibility_ge2=int(tgt.sum()), persons_0_50m=int(near.sum()), scenes=int(n_s)),
                  fh, indent=1, default=float)

    pd.set_option("display.width", 250)
    print(f"{int(tgt.sum())} pedestrians (visibility >= 2), {int(near.sum())} within 50 m, {n_s} scenes")
    print("\nPooled model curves, recall per node pixel height (covered persons, MEASURED):")
    print(P[["model", "bin_lo", "bin_hi", "n", "px_median", "recall", "ci95_low", "ci95_high", "few"]]
          .round(3).to_string(index=False))
    print("\nCollapse check (bins with n >= 30, non-upsampled):")
    print(C.round(3).to_string(index=False))
    print("\nGap split, 0 to 50 m, equal FP (MEASURED; intervals: scene bootstrap):")
    print(G.T.to_string())
    print("\nNode specification (DERIVED; 1.7 m pedestrian ASSUMED):")
    print(F.round(2).to_string(index=False))
    print(f"\nPedestrian height check from the labels: {height_check}")

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    colours = {AW: "#191919", YN: "#f47230", ST: "#257de0"}
    for (model, size, til), r in runs.items():                            # thin per-configuration lines
        if r["upsampled"]:
            continue
        d = R[(R.model == model) & (R["size"] == size) & (R.tiling == til) & (R.bin_lo != "uncovered") & ~R.few]
        ax.plot(d.px_median, d.recall, color=colours[family(model)], lw=0.6, alpha=0.35)
    for fam in (AW, YN, ST):
        d = P[P.model.str.startswith(fam) & ~P.few]
        ax.errorbar(d.px_median, d.recall, yerr=[d.recall - d.ci95_low, d.ci95_high - d.recall], color=colours[fam],
                    marker="o", ms=3.5, lw=1.6, capsize=2, label=d.model.iloc[0] if len(d) else fam)
    ax.set_xscale("log")
    ax.set_xlabel("pedestrian height on the detector input (pixels of information)")
    ax.set_ylabel("pedestrian recall at equal FP\n(IoU 0.3, visibility >= 2)")
    ax.set_ylim(0, 1); ax.grid(True, color="#d9d9d9", lw=0.5)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax.set_title("Recall vs pixel height: thin lines = single configurations, thick = pooled per model (MEASURED)",
                 fontsize=8, loc="left")
    if "resolution_part" in G:
        x = np.arange(len(G))
        ax2.bar(x, G.resolution_part, color="#9a9a9a", label="resolution (Autoware full minus downscaled)")
        ax2.bar(x, G.model_plus_coverage_part, bottom=G.resolution_part, color="#f47230",
                label="model + vertical coverage (Autoware downscaled minus node)")
        ax2.set_xticks(x, [f"{t}\n(x{f:.2f})" for t, f in zip(G.tiling, G.image_factor)])
        ax2.set_ylabel("recall gap to Autoware, 0 to 50 m")
        ax2.legend(fontsize=6.5, frameon=False, loc="upper left")
        ax2.set_title("Gap split, YOLO11n int8 256 px nodes (MEASURED)", fontsize=8, loc="left")
        ax2.grid(True, axis="y", color="#d9d9d9", lw=0.5)
    for a in (ax, ax2):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.text(0.01, 0.01, "nuScenes mini, equal false positives per image as Autoware at 0.35; thresholds chosen on the "
             "evaluation frames (P5). Bins with fewer than 30 persons omitted. Source: M06 zoo/zoo_pixel_height.py",
             fontsize=5.8, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "zoo_recall_vs_pixel_height.png"), dpi=200)
    print(f"written: {RES}/zoo_pixel_height*.csv/json; {FIG}/zoo_recall_vs_pixel_height.png")


if __name__ == "__main__":
    main()
