#!/usr/bin/env python3
"""
visualize_scenarios.py -- One nuScenes keyframe through every setup: what goes in, what each node produces,
what the central computer ends up with.

    scenario_input.png       the six camera images and the LiDAR + radar in a top view (the raw input)
    scenario_node_outputs.png  the front camera image with what each setup's nodes produce: central detections
                             (baseline), node ROIs (1 node and 12 nodes per camera), the crops sent in N3, the node
                             segmentation masks with their free-space boundary (N4 / N5), and the ground truth
    scenario_central_bev.png top view per setup after central fusion: ground truth, output objects, declared free
                             space, LiDAR points

Everything comes from the same caches and code paths as the evaluation (run_fusion.edge_outputs, bundles,
freespace, central.paint, gating_check.crops_for), so the pictures show exactly what was scored.

    python M03_offline_analysis/fusion/visualize_scenarios.py [--index 372]
"""

import argparse
import math
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                               # noqa: E402
import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402
from matplotlib.patches import Polygon, Rectangle             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "emulation"))
import common as cm                                           # noqa: E402
import bundles as BU                                          # noqa: E402
import central as CE                                          # noqa: E402
import data as D                                              # noqa: E402
import edge_camera as EC                                      # noqa: E402
import edge_seg as ES                                         # noqa: E402
import freespace as FS                                        # noqa: E402
import gating_check as GC                                     # noqa: E402
import run_fusion as RF                                       # noqa: E402
from nuscenes_detectors import CACHE as DET_CACHE, tile_rects   # noqa: E402

sys.path.insert(0, cm.SST)
from representations.segmentation import CLASSES             # noqa: E402

COL = {"vehicle": "#2a78d6", "pedestrian": "#eb6834", "unknown": "#8a8984", "gt": "#111111", "free": "#1baf7a",
       "node": "#2a78d6", "crop": "#c98500"}
SEG_COL = np.zeros((256, 3), np.uint8)                         # node mask colours by class group
for name, rgb in (("road", (27, 175, 122)), ("sidewalk", (120, 200, 160)), ("terrain", (120, 200, 160)),
                  ("car", (42, 120, 214)), ("truck", (42, 120, 214)), ("bus", (42, 120, 214)), ("train", (42, 120, 214)),
                  ("person", (235, 104, 52)), ("rider", (235, 104, 52)), ("bicycle", (201, 133, 0)), ("motorcycle", (201, 133, 0)),
                  ("wall", (110, 110, 110)), ("fence", (110, 110, 110)), ("pole", (110, 110, 110)), ("traffic sign", (110, 110, 110)),
                  ("traffic light", (110, 110, 110)), ("building", (60, 60, 60)), ("vegetation", (60, 60, 60)), ("sky", (0, 0, 0))):
    SEG_COL[CLASSES.index(name)] = rgb


def rgb(cam):
    return cv2.imread(os.path.join(cm.NUSC_ROOT, cam.file))[:, :, ::-1]


def boxes(ax, b, color, lw=1.6, ls="-"):
    for x0, y0, x1, y1, *_ in b:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=lw, ls=ls))


def clean(ax, title):
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])


def fig_input(fr, e, out):
    fig = plt.figure(figsize=(16, 6.2))
    order = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
    for k, ch in enumerate(order):
        ax = fig.add_axes([0.005 + (k % 3) * 0.215, 0.50 - (k // 3) * 0.43, 0.21, 0.37])
        ax.imshow(rgb(fr.cams[ch]))
        clean(ax, f"{ch}  (1600 x 900, 12 Hz)")
    ax = fig.add_axes([0.66, 0.06, 0.33, 0.88])
    p = e["lidar_raw"]
    m = (np.abs(p[:, 0]) < 45) & (np.abs(p[:, 1]) < 45)
    ax.scatter(p[m, 1], p[m, 0], s=0.3, c=p[m, 2], cmap="viridis", vmin=-1.5, vmax=3)
    r = e["radar_pts"]
    ax.scatter(r[:, 1], r[:, 0], s=22, marker="x", c="#c0392b", lw=1.4, label="radar points")
    for x, y, _, vx, vy, *_ in r:
        if abs(x) < 45 and abs(y) < 45:
            ax.arrow(y, x, vy * 0.5, vx * 0.5, color="#c0392b", width=0.05, head_width=0.6)
    gt_bev(ax, fr)
    ax.add_patch(Rectangle((-1, -1), 2, 4.6, color="black"))
    ax.set_xlim(45, -45)
    ax.set_ylim(-45, 45)
    ax.set_aspect("equal")
    ax.set_title("LiDAR (one 32-beam sweep, coloured by height) and radar (x, radial velocity)\nground truth boxes in black",
                 fontsize=10, loc="left")
    ax.legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Input: nuScenes {fr.scene}, keyframe {fr.sample[:8]}", fontsize=12, x=0.01, ha="left")
    fig.savefig(out, dpi=110)
    plt.close(fig)


def gt_bev(ax, fr, lw=1.2):
    for g in fr.gt:
        if g["group"] == "ignore" and g["n_lidar"] == 0:
            continue
        c, s = math.cos(g["yaw"]), math.sin(g["yaw"])
        pts = [(g["x"] + c * a - s * b, g["y"] + s * a + c * b) for a, b in
               ((g["l"] / 2, g["w"] / 2), (-g["l"] / 2, g["w"] / 2), (-g["l"] / 2, -g["w"] / 2), (g["l"] / 2, -g["w"] / 2))]
        ax.add_patch(Polygon([(y, x) for x, y in pts], closed=True, fill=False, ec=COL["gt"], lw=lw,
                             ls="-" if g["group"] != "ignore" else ":"))


def mask_image(fr, seg, ch, src):
    """Node masks pasted back into full image coordinates (uint8 class ids, 255 = not covered)."""
    cam = fr.cams[ch]
    out = np.full((cam.H, cam.W), 255, np.uint8)
    if src == "n1":
        out[:] = cv2.resize(seg[f"{ch}|n1"], (cam.W, cam.H), interpolation=cv2.INTER_NEAREST)
    else:
        for k, (x0, y0, w) in enumerate(tile_rects("t116", cam.W, cam.H, cam.K[1, 2])):
            m = cv2.resize(seg[f"{ch}|t116|{k}"], (int(round(w)), int(round(w))), interpolation=cv2.INTER_NEAREST)
            ys, xs = int(round(y0)), int(round(x0))
            out[ys:ys + m.shape[0], xs:xs + m.shape[1]] = m[:cam.H - ys, :cam.W - xs]
    return out


def boundary_line(fr, seg, ch, src):
    """Free-space boundary (bottom edge of the first non-free cell per column) in image pixels, per node view."""
    cam = fr.cams[ch]
    lines = []
    views = [(seg[f"{ch}|n1"], 0, 0, cam.W, cam.H)] if src == "n1" else \
        [(seg[f"{ch}|t116|{k}"], x0, y0, w, w) for k, (x0, y0, w) in enumerate(tile_rects("t116", cam.W, cam.H, cam.K[1, 2]))]
    for m, x0, y0, w, h in views:
        b = FS.boundary_rows(m)
        xs = x0 + (np.arange(m.shape[1]) + 0.5) / m.shape[1] * w
        ys = y0 + (np.where(b < 0, -1, b) + 1.0) / m.shape[0] * h
        lines.append((xs, ys))
    return lines


def fig_nodes(fr, e, i, out, ch="CAM_FRONT"):
    cam = fr.cams[ch]
    img = rgb(cam)
    seg = ES.load_raw(i)
    gt2d = pd.read_csv(os.path.join(DET_CACHE, "gt.csv"))
    g = gt2d[gt2d.img == cam.img_idx]
    gtb = np.column_stack([g.x, g.y, g.x + g.w, g.y + g.h])
    full = EC.rois("full1280").get(cam.img_idx, np.zeros((0, 6)))
    full = full[full[:, 4] >= 0.35]
    n1, t116 = e["rois_n1"][ch], e["rois_t116"][ch]
    t116_25 = EC.rois("t116").get(cam.img_idx, np.zeros((0, 6)))
    crops = GC.crops_for(t116_25[:, :4], cam.W, cam.H)
    panels = [
        ("Ground truth (2D projection of the 3D labels)", "gt"),
        ("Baseline: central YOLO11n on the whole image at 1280 px", "full"),
        ("N2, 1 node per camera: ROIs from one 256 px view", "n1"),
        ("N2, 12 nodes per camera: ROIs from the 11.6 deg strip", "t116"),
        ("N3: full-resolution crops sent to the central computer", "crops"),
        ("N4 / N5: 12-node masks and free-space boundary", "mask"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(15, 13.5))
    for ax, (title, kind) in zip(axes.ravel(), panels):
        base = img.copy()
        if kind == "mask":
            m = mask_image(fr, seg, ch, "t116")
            cov = m != 255
            base[cov] = (0.45 * base[cov] + 0.55 * SEG_COL[m[cov]]).astype(np.uint8)
        ax.imshow(base)
        if kind == "gt":
            boxes(ax, gtb, "white", 1.4)
        elif kind == "full":
            for b in full:
                boxes(ax, [b], COL["pedestrian"] if int(b[5]) == 2 else COL["vehicle"], 2)
        elif kind in ("n1", "t116"):
            r = n1 if kind == "n1" else t116
            if kind == "t116":
                for x0, y0, w in tile_rects("t116", cam.W, cam.H, cam.K[1, 2]):
                    ax.add_patch(Rectangle((x0, y0), w, w, fill=False, ec="white", lw=0.6, alpha=0.6))
            else:
                ax.add_patch(Rectangle((2, 2), cam.W - 4, cam.H - 4, fill=False, ec="white", lw=1.2))
            for b in r:
                boxes(ax, [b], COL["pedestrian"] if int(b[5]) == 2 else COL["vehicle"], 2)
        elif kind == "crops":
            dim = (img * 0.35).astype(np.uint8)
            for x0, y0, s in crops:
                ys, xs = int(y0), int(x0)
                dim[ys:ys + int(s), xs:xs + int(s)] = img[ys:ys + int(s), xs:xs + int(s)]
            ax.imshow(dim)
            for x0, y0, s in crops:
                ax.add_patch(Rectangle((x0, y0), s, s, fill=False, ec=COL["crop"], lw=1.8))
            share = np.zeros((cam.H, cam.W), bool)
            for x0, y0, s in crops:
                share[int(y0):int(y0 + s), int(x0):int(x0 + s)] = True
            title += f"  ({len(crops)} crops, {share.mean():.0%} of the image)"
        elif kind == "mask":
            for xs, ys in boundary_line(fr, seg, ch, "t116"):
                ax.plot(xs, ys, color="#ffffff", lw=1.6)
        clean(ax, title)
        ax.set_xlim(0, cam.W)
        ax.set_ylim(cam.H, 0)
    fig.suptitle(f"What the nodes produce: {ch}, nuScenes {fr.scene}\n"
                 "Boxes: blue = vehicle, orange = pedestrian. Mask: green free, "
                 "blue vehicle, orange person, grey obstacle; white line = first obstacle per column", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out, dpi=95)
    plt.close(fig)


def fig_bev(fr, e, i, out):
    raw = e["lidar_raw"]
    seg = ES.load_raw(i)
    unk = {s: FS.camera_unknown(fr, seg, s) for s in ("n1", "t116")}
    setups = [("Baseline (B0): central camera + LiDAR + radar", "B0", "full1280"),
              ("N2 (B1): node ROIs + LiDAR points, 12 nodes", "B1", "t116"),
              ("N2 (B1): node ROIs + LiDAR points, 1 node", "B1", "n1"),
              ("N5: node masks painted on LiDAR, 12 nodes", "paint", "t116"),
              ("N6 (B2): object lists everywhere, 12 nodes", "B2", "t116"),
              ("Camera nodes + radar, no LiDAR (B3), 12 nodes", "B3", "t116")]
    fig, axes = plt.subplots(2, 3, figsize=(17, 11.6))
    tgt, _ = D.eval_gt(fr)
    for ax, (title, b, s) in zip(axes.ravel(), setups):
        if b == "paint":
            objs = CE.paint(e, s)
            free = FS.lidar_polar(e["lidar_obst"]) & ~FS.object_cells(objs)
        else:
            objs = BU.objects_fn(b, s)(e)
            if b in ("B2", "B3"):
                objs = CE.late_merge(objs, unk[s])
            free = BU.free_space(b, s, e, raw, seg, objs)
        ax.scatter(FS.CY[free], FS.CX[free], s=1.2, c=COL["free"], alpha=0.25, marker="s", lw=0)
        if b != "B3":
            m = (np.abs(raw[:, 0]) < 40) & (np.abs(raw[:, 1]) < 40)
            ax.scatter(raw[m, 1], raw[m, 0], s=0.15, c="#9aa5a8")
        gt_bev(ax, fr)
        for o in objs:
            if math.hypot(o["x"], o["y"]) > 40:
                continue
            ax.add_patch(Rectangle((o["y"] - o["w"] / 2, o["x"] - o["l"] / 2), o["w"], o["l"], fill=True, alpha=0.55,
                                   fc=COL[o["group"]], ec=COL[o["group"]], lw=0.8))
            if np.isfinite(o.get("vx", np.nan)):
                ax.arrow(o["y"], o["x"], o["vy"] * 0.6, o["vx"] * 0.6, color="#111", width=0.04, head_width=0.5)
        s1, _, _ = __import__("evaluate").evaluate([fr], [objs])
        ax.add_patch(Rectangle((-1, -1), 2, 4.6, color="black"))
        ax.set_xlim(40, -40)
        ax.set_ylim(-40, 40)
        ax.set_aspect("equal")
        ax.set_xticks([-40, -20, 0, 20, 40])
        ax.set_yticks([-40, -20, 0, 20, 40])
        ax.tick_params(labelsize=7)
        ax.set_title(f"{title}\nthis frame: recall {s1['recall']:.2f} ({len(tgt)} objects), {len(objs)} reported, "
                     f"free space {free.sum() * FS.CELL ** 2:.0f} m²", fontsize=9.5, loc="left")
    fig.suptitle(f"What the central computer ends up with: top view in metres, forward is up, nuScenes {fr.scene}\n"
                 "Black outline = ground truth (dotted: other obstacles). Filled = output (blue vehicle, orange pedestrian, grey unknown). "
                 "Green = declared free. Arrows = velocity.", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=95)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", type=int, default=372, help="keyframe index (372: scene-0916, many pedestrians ahead)")
    a = p.parse_args()
    frames = D.frames()
    fr = frames[a.index]
    tables = {s: EC.rois(s) for s in RF.CAM_SOURCES}
    e = RF.edge_outputs(fr, tables, RF.Timer(), index=a.index)
    figdir = os.path.join(cm.ROOT, "figures")
    for name, fn in (("scenario_input.png", lambda o: fig_input(fr, e, o)),
                     ("scenario_node_outputs.png", lambda o: fig_nodes(fr, e, a.index, o)),
                     ("scenario_central_bev.png", lambda o: fig_bev(fr, e, a.index, o))):
        fn(os.path.join(figdir, name))
        print(os.path.join(figdir, name))


if __name__ == "__main__":
    main()
