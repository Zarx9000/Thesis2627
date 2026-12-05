#!/usr/bin/env python3
"""
example_frames.py -- example nuScenes frames with detections that show the problems found in M06 steps 1 and 2.

Purpose: pictures for the weekly update and slides, drawn from the existing detection caches (no model is run).
         Pedestrian figures use the operating points of the results: Autoware at its deployed score > 0.35, every
         other detector at its equal-false-positive threshold (results/zoo_summary.csv, results/probes_summary.csv).
         Before drawing, the script recomputes each detector's recall (0 to 50 m, visibility >= 2, IoU 0.3) and
         asserts it matches those files, so the pictures and the numbers come from the same boxes.
         Colours: green = labelled pedestrian found, red = labelled pedestrian missed (both only for target persons:
         visibility >= 2 and 0 to 50 m), orange = detection that overlaps no labelled person at IoU >= 0.3 (false
         positive), cyan squares = node tiles. Each frame is chosen by a fixed rule (below), not by hand:
           1 examples_far_pedestrians.png: YOLO11n int8 at 3 nodes per camera (n3_o50, 256 px) vs Autoware. Frame:
             most target persons at >= 20 m that Autoware finds and the node misses.
           2 examples_one_node_per_camera.png: Autoware on the full image vs Autoware on the image shrunk to the pixel
             scale of 1 node per camera (x0.16). The right panel shows that shrunk image (enlarged with nearest
             neighbour), i.e. the information the network gets. Frame: most target persons found on the full image
             and missed on the shrunk one.
           3 examples_threshold_tradeoff.png: ST YOLOX-nano int8 (256 px, n3_o50) at score 0.25 vs at its
             equal-false-positive threshold (0.893), both after cross-tile NMS. Frame: among frames with >= 5 target
             persons, the largest drop in persons found between the two thresholds (ties: most false positives at 0.25).
           5 examples_tilings.png: the four node layouts (n1, n2, n3_o50, t116) drawn on the frame of figure 2.
           4 examples_trailer.png: Autoware vehicle boxes (score > 0.35) on the trailer label with the largest box
             among trailer labels with visibility >= 2. Truck labels blue, trailer labels purple, Autoware boxes orange.
         Panels 1 to 3 are cropped to the region around the target persons of the frame (same crop in both panels).
Inputs:  M06 data/baseline_cache/{gt.csv, autoware_dets.csv, autoware_dets_down_f0.160.csv, run_log.json};
         data/zoo_cache/{y11n_int8_dets.csv, st_yoloxn_dets.csv}; results/{zoo_summary.csv, probes_summary.csv};
         nuScenes mini images and tables (path from M03 common.py).
Outputs: M06 figures/examples_*.png (5 files); results/examples_frames.csv (chosen frame per figure: image index,
         sample token, camera, counts that the selection rule used).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/example_frames.py   (CPU, about 1 min)
"""
import os
import sys
import textwrap

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(STUDY, "baseline"))
from autoware_yolox_nuscenes import CACHE as BASE_CACHE, images, load_tables   # noqa: E402  (step 1; sets M03 paths)
import common as cm                                                              # noqa: E402  (M03)
import labels as lab                                                             # noqa: E402  (M02)
from metrics.accuracy import box_iou                                             # noqa: E402  (M01)
from nuscenes_detectors import TILING_NAMES, tile_rects                          # noqa: E402  (M03)
from zoo_analyse import AW, ST, YN, XYWH, cross_tile_nms, hits                   # noqa: E402  (step 2)
from zoo_nuscenes import CACHE                                                   # noqa: E402

RES, FIG = os.path.join(STUDY, "results"), os.path.join(STUDY, "figures")
GREEN, RED, ORANGE, TILE = (60, 190, 60), (40, 40, 230), (0, 140, 255), (230, 200, 0)   # BGR; TILE cyan
BLUE, PURPLE = (230, 140, 40), (200, 60, 170)
DOWN = 0.16                                     # image factor of 1 node per camera at 256 px (256 / 1600)


def threshold(summary, model, til):
    r = summary[(summary.model == model) & (summary["size"] == 256) & (summary.tiling == til)].iloc[0]
    return float(r.threshold_at_autoware_fp), float(r.recall_at_autoware_fp)


def check(name, h, target, expected):
    r = float(h[target].mean())
    assert abs(r - expected) < 0.002, f"{name}: recall {r:.4f}, results file {expected:.4f}"
    print(f"{name}: recall {r:.4f} (results file {expected:.4f})")


def node_dets(df, til, thr):
    d = df[(df["size"] == 256) & (df.til == TILING_NAMES.index(til)) & (df.score >= thr)]
    return cross_tile_nms(d)


def false_pos(d, persons_img):
    """Rows of d (one image) whose best IoU with any labelled person is below 0.3."""
    if persons_img is None or not len(persons_img):
        return d
    return d[box_iou(d[XYWH].to_numpy(), persons_img[XYWH].to_numpy()).max(axis=1) < 0.3]


def box(img, r, colour, th=3):
    x, y, w, h = (int(round(v)) for v in (r.x, r.y, r.w, r.h))
    cv2.rectangle(img, (x, y), (x + w, y + h), colour, th)


def draw(bgr, persons_img, hit, target, dets, tiles=()):
    img = bgr.copy()
    for x0, y0, w in tiles:
        cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + w), int(y0 + w)), TILE, 2)
    if len(dets):
        for _, r in false_pos(dets, persons_img).iterrows():
            box(img, r, ORANGE, 2)
    for i, r in persons_img.iterrows():
        if target[i]:
            box(img, r, GREEN if hit[i] else RED, 3)
    return img


def crop_box(persons_img, target, W=1600, H=900, margin=120):
    """16:9 crop around the target persons of one image, at least 800 px wide, at most the whole image."""
    p = persons_img[target[persons_img.index]]
    x0, y0 = p.x.min() - margin, p.y.min() - margin
    x1, y1 = (p.x + p.w).max() + margin, (p.y + p.h).max() + margin
    w = min(max(x1 - x0, (y1 - y0) * 16 / 9, 800), W, H * 16 / 9)
    h = w * 9 / 16
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, y0 = int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - h / 2, 0, H - h))
    return x0, y0, int(w), int(h)


def figure(panels, title, legend, foot, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 5.0))
    for ax, (img, sub) in zip(np.atleast_1d(axes), panels):
        ax.imshow(img[..., ::-1])
        ax.set_title(sub, fontsize=12)
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.legend(handles=[Patch(facecolor="none", edgecolor=np.array(c[::-1]) / 255, linewidth=2, label=l)
                        for c, l in legend], loc="lower center", ncol=len(legend), fontsize=11, frameon=False,
               bbox_to_anchor=(0.5, 0.06))
    fig.text(0.01, 0.01, "\n".join(textwrap.wrap(foot, 60 * len(panels) + 40)), fontsize=8, color="0.4")
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("wrote", path)


def main():
    gt = pd.read_csv(os.path.join(BASE_CACHE, "gt.csv"))
    persons = gt[gt.group == 0].reset_index(drop=True)
    target = ((persons.vis >= 2) & (persons.dist_m <= 50)).to_numpy()
    pg = dict(tuple(persons.groupby("img")))
    summary = pd.read_csv(os.path.join(RES, "zoo_summary.csv"))
    probes = pd.read_csv(os.path.join(RES, "probes_summary.csv"))

    aw_all = pd.read_csv(os.path.join(BASE_CACHE, "autoware_dets.csv"))
    aw = aw_all[(aw_all.cls == lab.PEDESTRIAN) & (aw_all.score > 0.35)]
    down = pd.read_csv(os.path.join(BASE_CACHE, f"autoware_dets_down_f{DOWN:.3f}.csv"))
    pr = probes[(probes.detector == "Autoware downscaled") & (probes.tiling == "n1")].iloc[0]
    down = down[(down.cls == lab.PEDESTRIAN) & (down.score >= pr.threshold)]
    yn_thr, yn_rec = threshold(summary, YN, "n3_o50")
    st_thr, st_rec = threshold(summary, ST, "n3_o50")
    yn = node_dets(pd.read_csv(os.path.join(CACHE, "y11n_int8_dets.csv")), "n3_o50", yn_thr)
    st_all = pd.read_csv(os.path.join(CACHE, "st_yoloxn_dets.csv"))
    st_lo, st_eq = node_dets(st_all, "n3_o50", 0.25), node_dets(st_all, "n3_o50", st_thr)

    h_aw, h_dn, h_yn = hits(persons, aw, 0.3), hits(persons, down, 0.3), hits(persons, yn, 0.3)
    h_st_lo, h_st_eq = hits(persons, st_lo, 0.3), hits(persons, st_eq, 0.3)
    aw_rec = float(summary[summary.model == AW].iloc[0].recall_at_autoware_fp)
    check("Autoware full, score > 0.35", h_aw, target, aw_rec)
    check(f"Autoware on image x{DOWN}, score >= {pr.threshold}", h_dn, target, float(pr.recall_0_50))
    check(f"YOLO11n int8 n3_o50, score >= {yn_thr}", h_yn, target, yn_rec)
    check(f"ST YOLOX-nano n3_o50, score >= {st_thr}", h_st_eq, target, st_rec)

    t = load_tables(cm.NUSC_ROOT)
    meta = {i: (s, ch, sd) for i, s, ch, sd in images(t)}

    def frame(i):
        s, ch, sd = meta[i]
        cy = t["calibrated_sensor"][sd["calibrated_sensor_token"]]["camera_intrinsic"][1][2]
        return cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"])), cy

    def per_image(mask):
        return pd.Series(mask, index=persons.index).groupby(persons.img).sum()

    rows = []
    os.makedirs(FIG, exist_ok=True)
    foot = ("nuScenes mini, pedestrians; boxes: target persons (visibility >= 2, 0 to 50 m) green found / red missed "
            "at IoU 0.3. Source: M06 zoo/example_frames.py")

    # 1: far pedestrians, Autoware vs 3 nodes per camera
    far = target & (persons.dist_m >= 20).to_numpy()
    n = per_image(far & h_aw & ~h_yn)
    i = int(n.idxmax())
    bgr, cy = frame(i)
    p = pg[i]
    x0, y0, w, hh = crop_box(p, target)
    tl = tile_rects("n3_o50", 1600, 900, cy)
    a = draw(bgr, p, h_aw, target, aw[aw.img == i])[y0:y0 + hh, x0:x0 + w]
    b = draw(bgr, p, h_yn, target, yn[yn.img == i], tl)[y0:y0 + hh, x0:x0 + w]
    dist = p[target[p.index] & h_aw[p.index] & ~h_yn[p.index]].dist_m
    figure([(a, f"Autoware YOLOX-s+, 960 px: {int(h_aw[p.index][target[p.index]].sum())} of "
                f"{int(target[p.index].sum())} found"),
            (b, f"YOLO11n int8, 3 nodes per camera (256 px): {int(h_yn[p.index][target[p.index]].sum())} of "
                f"{int(target[p.index].sum())} found")],
           f"Far pedestrians: found by Autoware, missed by the node model (missed by the node at "
           f"{dist.min():.0f} to {dist.max():.0f} m)",
           [(GREEN, "pedestrian found"), (RED, "pedestrian missed"), (ORANGE, "false positive"), (TILE, "node tile")],
           foot + f"; equal false positives (Autoware > 0.35, node >= {yn_thr}); image {i}, {meta[i][1]}",
           os.path.join(FIG, "examples_far_pedestrians.png"))
    rows.append(dict(figure="examples_far_pedestrians.png", img=i, sample=meta[i][0], cam=meta[i][1],
                     rule="max target persons >= 20 m found by Autoware, missed by YOLO11n n3_o50", count=int(n[i])))

    # 2: 1 node per camera, what the network sees
    n = per_image(target & h_aw & ~h_dn)
    i = int(n.idxmax())
    bgr, _ = frame(i)
    p = pg[i]
    x0, y0, w, hh = crop_box(p, target)
    small = cv2.resize(bgr, (int(1600 * DOWN), int(900 * DOWN)), interpolation=cv2.INTER_AREA)
    seen = cv2.resize(small, (1600, 900), interpolation=cv2.INTER_NEAREST)
    a = draw(bgr, p, h_aw, target, aw[aw.img == i])[y0:y0 + hh, x0:x0 + w]
    b = draw(seen, p, h_dn, target, down[down.img == i])[y0:y0 + hh, x0:x0 + w]
    figure([(a, f"full image (0.6 scale in the network): {int(h_aw[p.index][target[p.index]].sum())} of "
                f"{int(target[p.index].sum())} found"),
            (b, f"same model, image shrunk to 1 node per camera (x{DOWN}): "
                f"{int(h_dn[p.index][target[p.index]].sum())} of {int(target[p.index].sum())} found")],
           "1 node per camera: too few pixels per pedestrian (Autoware's own detector on both sides)",
           [(GREEN, "pedestrian found"), (RED, "pedestrian missed"), (ORANGE, "false positive")],
           foot + f"; equal false positives (> 0.35 / >= {pr.threshold}); right panel: the {int(1600 * DOWN)} x "
                  f"{int(900 * DOWN)} px image the network gets, enlarged; image {i}, {meta[i][1]}",
           os.path.join(FIG, "examples_one_node_per_camera.png"))
    rows.append(dict(figure="examples_one_node_per_camera.png", img=i, sample=meta[i][0], cam=meta[i][1],
                     rule=f"max target persons found by Autoware full, missed at x{DOWN}", count=int(n[i])))

    # 3: ST YOLOX-nano, low threshold vs equal-FP threshold
    cnt = per_image(target)
    drop = per_image(target & h_st_lo & ~h_st_eq)
    fp_lo = pd.Series({k: len(false_pos(g, pg.get(k))) for k, g in st_lo.groupby("img")})
    cand = pd.DataFrame(dict(drop=drop, fp=fp_lo.reindex(drop.index).fillna(0)))[cnt >= 5]
    i = int(cand.sort_values(["drop", "fp"], ascending=False).index[0])
    bgr, cy = frame(i)
    p = pg[i]
    x0, y0, w, hh = crop_box(p, target)
    tl = tile_rects("n3_o50", 1600, 900, cy)
    lo, eq = st_lo[st_lo.img == i], st_eq[st_eq.img == i]
    a = draw(bgr, p, h_st_lo, target, lo, tl)[y0:y0 + hh, x0:x0 + w]
    b = draw(bgr, p, h_st_eq, target, eq, tl)[y0:y0 + hh, x0:x0 + w]
    figure([(a, f"score >= 0.25: {int(h_st_lo[p.index][target[p.index]].sum())} of {int(target[p.index].sum())} "
                f"found, {len(false_pos(lo, p))} false positives"),
            (b, f"score >= {st_thr} (Autoware's false-positive rate): {int(h_st_eq[p.index][target[p.index]].sum())} "
                f"of {int(target[p.index].sum())} found, {len(false_pos(eq, p))} false positives")],
           "ST YOLOX-nano int8 (COCO person, 3 nodes per camera, 256 px): many false positives, or few pedestrians",
           [(GREEN, "pedestrian found"), (RED, "pedestrian missed"), (ORANGE, "false positive"), (TILE, "node tile")],
           foot + f"; after cross-tile NMS; image {i}, {meta[i][1]}",
           os.path.join(FIG, "examples_threshold_tradeoff.png"))
    rows.append(dict(figure="examples_threshold_tradeoff.png", img=i, sample=meta[i][0], cam=meta[i][1],
                     rule="frames with >= 5 target persons: max persons lost from 0.25 to the equal-FP threshold, "
                          "then max FP at 0.25", count=int(cand.loc[i, "drop"])))

    # 4: trailer, Autoware vehicle boxes
    tr = gt[(gt.cls == lab.TRAILER) & (gt.vis >= 2)]
    r = tr.loc[(tr.w * tr.h).idxmax()]
    i = int(r.img)
    bgr, _ = frame(i)
    img = bgr.copy()
    g = gt[gt.img == i]
    for _, q in g[g.cls == lab.TRUCK].iterrows():
        box(img, q, BLUE, 3)
    for _, q in g[g.cls == lab.TRAILER].iterrows():
        box(img, q, PURPLE, 3)
    names = {lab.CAR: "car", lab.TRUCK: "truck", lab.BUS: "bus"}
    for _, q in aw_all[(aw_all.img == i) & (aw_all.score > 0.35) & aw_all.cls.isin(list(names))].iterrows():
        box(img, q, ORANGE, 3)
        cv2.putText(img, f"{names[q.cls]} {q.score:.2f}", (int(q.x), int(q.y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    ORANGE, 2)
    figure([(img, f"trailer label {r.dist_m:.0f} m away, visibility {int(r.vis)}")],
           "Autoware: one truck box covers tractor and trailer (trailer recall 0.00)",
           [(BLUE, "truck label"), (PURPLE, "trailer label"), (ORANGE, "Autoware box (score > 0.35)")],
           f"nuScenes mini; largest trailer label with visibility >= 2; image {i}, {meta[i][1]}. "
           f"Source: M06 zoo/example_frames.py",
           os.path.join(FIG, "examples_trailer.png"))
    rows.append(dict(figure="examples_trailer.png", img=i, sample=meta[i][0], cam=meta[i][1],
                     rule="largest trailer label box with visibility >= 2", count=1))

    # 5: the node layouts (tilings) on the frame of figure 2
    i = rows[1]["img"]
    bgr, cy = frame(i)
    cols = [(230, 200, 0), (0, 140, 255), (60, 190, 60), (200, 60, 170)]
    panels = []
    for til, sub in (("n1", "n1: 1 node per camera, whole view (4.0 px/deg)"),
                     ("n2", "n2: 3 nodes per camera, half the view each, 50 % overlap (7.9 px/deg)"),
                     ("n3_o50", "n3_o50: 5 nodes per camera, a third of the view each, 50 % overlap (11.9 px/deg)"),
                     ("t116", "t116: 12 narrow nodes per camera, 256 px native, 52 % overlap (24.8 px/deg)")):
        img = bgr.copy()
        rects = [(0.0, 0.0, 1600.0)] if til == "n1" else tile_rects(til, 1600, 900, cy)
        for k, (x0, y0, w) in enumerate(rects):
            hgt = 900 if til == "n1" else w
            d = 6 * (k % 2)                                     # small inset so overlapping edges stay visible
            cv2.rectangle(img, (int(x0) + d + 3, int(y0) + d + 3), (int(x0 + w) - d - 3, int(y0 + hgt) - d - 3),
                          cols[k % len(cols)], 6)
        panels.append((img, sub))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    for ax, (img, sub) in zip(axes.ravel(), panels):
        ax.imshow(img[..., ::-1])
        ax.set_title(sub, fontsize=11)
        ax.axis("off")
    fig.suptitle("Node layouts emulated on one nuScenes camera image (each square becomes a 256 x 256 px node input)",
                 fontsize=13)
    fig.text(0.01, 0.005, textwrap.fill("Tiles are square crops of the 1600 x 900 image, spread evenly across it, 25 % of the tile "
             "above the horizon row (M03 tile_rects); n1 is the whole image resized to 256 x 144 and padded. "
             f"Overlap and px/deg DERIVED. Image {i}, {meta[i][1]}. Source: M06 zoo/example_frames.py", 180),
             fontsize=8, color="0.4")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.05, wspace=0.03, hspace=0.12)
    path = os.path.join(FIG, "examples_tilings.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("wrote", path)
    rows.append(dict(figure="examples_tilings.png", img=i, sample=meta[i][0], cam=meta[i][1],
                     rule="same frame as examples_one_node_per_camera.png", count=0))

    pd.DataFrame(rows).to_csv(os.path.join(RES, "examples_frames.csv"), index=False)
    print("wrote", os.path.join(RES, "examples_frames.csv"))


if __name__ == "__main__":
    main()
