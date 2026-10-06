#!/usr/bin/env python3
"""
seg_live.py -- Live GUI for semantic segmentation on KITTI frames.

HOW TO RUN:
    python segmentation/seg_live.py
    python segmentation/seg_live.py --frames 30 --delay 0.5
"""

import argparse
import glob
import os
import time

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import torch
from PIL import Image

ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder
DEFAULT_DATA = os.path.join(ROOT, "data", "depth_selection", "val_selection_cropped")


# ─────────────────────────────────────────────────────────────────────────────
# Class definitions (same as learn_seg_kitti.py)
# ─────────────────────────────────────────────────────────────────────────────

CLASSES = [
    ("road",          (128,  64, 128)),
    ("sidewalk",      (244,  35, 232)),
    ("building",      ( 70,  70,  70)),
    ("wall",          (102, 102, 156)),
    ("fence",         (190, 153, 153)),
    ("pole",          (153, 153, 153)),
    ("traffic light", (250, 170,  30)),
    ("traffic sign",  (220, 220,   0)),
    ("vegetation",    (107, 142,  35)),
    ("terrain",       (152, 251, 152)),
    ("sky",           ( 70, 130, 180)),
    ("person",        (220,  20,  60)),
    ("rider",         (255,   0,   0)),
    ("car",           (  0,   0, 142)),
    ("truck",         (  0,   0,  70)),
    ("bus",           (  0,  60, 100)),
    ("train",         (  0,  80, 100)),
    ("motorcycle",    (  0,   0, 230)),
    ("bicycle",       (119,  11,  32)),
]

CLASS_NAMES  = [c[0] for c in CLASSES]
CLASS_COLORS = np.array([c[1] for c in CLASSES], dtype=np.uint8)
N_CLASSES    = len(CLASSES)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def colorize(class_map):
    return CLASS_COLORS[class_map]


def blend(rgb_array, color_map, alpha=0.6):
    return (alpha * color_map.astype(np.float32) +
            (1 - alpha) * rgb_array.astype(np.float32)).astype(np.uint8)


def find_frames(root, n):
    images = sorted(glob.glob(os.path.join(root, "image", "*.png")))[:n]
    if not images:
        raise FileNotFoundError(f"No frames in {root}/image/")
    return images


def load_model():
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    name      = "facebook/mask2former-swin-tiny-cityscapes-semantic"
    processor = AutoImageProcessor.from_pretrained(name)
    model     = Mask2FormerForUniversalSegmentation.from_pretrained(name)
    model.eval()
    return processor, model


def run_seg(processor, model, rgb_pil):
    h, w   = np.array(rgb_pil).shape[:2]
    inputs = processor(images=rgb_pil, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    class_map = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[(h, w)]
    )[0]
    return class_map.numpy().astype(np.int32)


def class_dist(class_map):
    total = class_map.size
    return {CLASS_NAMES[i]: 100.0 * np.sum(class_map == i) / total
            for i in range(N_CLASSES) if np.any(class_map == i)}


# ─────────────────────────────────────────────────────────────────────────────
# GUI
# ─────────────────────────────────────────────────────────────────────────────

BG    = "#12121f"
BG_AX = "#0a0a18"
FG    = "white"
GREY  = "#777788"


def style_img_ax(ax, label):
    ax.set_facecolor(BG_AX)
    ax.set_aspect("auto")
    ax.axis("off")
    ax.set_title(label, color=GREY, fontsize=8, pad=3, loc="left")


def style_chart_ax(ax, title):
    ax.set_facecolor(BG_AX)
    ax.set_title(title, color=FG, fontsize=8, pad=4)
    ax.tick_params(colors=GREY, labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a4a")


def build_gui(n_frames):
    plt.ion()
    fig = plt.figure(figsize=(19, 11), facecolor=BG)
    fig.canvas.manager.set_window_title("Semantic Segmentation -- Live")

    # Outer split: left 72% for images, right 28% for charts
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[3.2, 1],
        left=0.01, right=0.99, top=0.93, bottom=0.03,
        wspace=0.03,
    )

    # Left: 3 image rows stacked tightly
    left_gs = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=outer[0, 0],
        hspace=0.06,
    )

    # Right: legend + bar chart + trend lines + stats
    right_gs = gridspec.GridSpecFromSubplotSpec(
        4, 1, subplot_spec=outer[0, 1],
        hspace=0.55,
        height_ratios=[1.1, 2.2, 1.5, 1.2],
    )

    # ── image axes ────────────────────────────────────────────────────────────
    ax_rgb   = fig.add_subplot(left_gs[0])
    ax_seg   = fig.add_subplot(left_gs[1])
    ax_blend = fig.add_subplot(left_gs[2])

    style_img_ax(ax_rgb,   "RGB input")
    style_img_ax(ax_seg,   "Segmentation mask")
    style_img_ax(ax_blend, "Overlay  (60% mask + 40% RGB)")

    dummy    = np.zeros((375, 1242, 3), dtype=np.uint8)
    im_rgb   = ax_rgb.imshow(dummy,   aspect="auto")
    im_seg   = ax_seg.imshow(dummy,   aspect="auto")
    im_blend = ax_blend.imshow(dummy, aspect="auto")

    # ── legend ────────────────────────────────────────────────────────────────
    ax_legend = fig.add_subplot(right_gs[0])
    ax_legend.set_facecolor(BG_AX)
    ax_legend.set_title("Classes", color=FG, fontsize=8, pad=3)
    ax_legend.axis("off")
    legend_patches = [
        mpatches.Patch(color=np.array(CLASSES[i][1]) / 255.0, label=CLASSES[i][0])
        for i in range(N_CLASSES)
    ]
    ax_legend.legend(
        handles=legend_patches, loc="center", ncol=2,
        fontsize=6.5, framealpha=0, labelcolor=FG, handlelength=1.2,
        columnspacing=0.8, handletextpad=0.5,
    )

    # ── bar chart ─────────────────────────────────────────────────────────────
    ax_bar = fig.add_subplot(right_gs[1])
    style_chart_ax(ax_bar, "Pixels per class  (%)")
    bar_container = ax_bar.barh(
        CLASS_NAMES, np.zeros(N_CLASSES),
        color=[np.array(c[1]) / 255.0 for c in CLASSES],
        edgecolor="none", height=0.72,
    )
    ax_bar.set_xlim(0, 60)
    ax_bar.set_xlabel("% of pixels", color=GREY, fontsize=7)
    ax_bar.invert_yaxis()
    for lbl in ax_bar.get_yticklabels():
        lbl.set_color(FG)
        lbl.set_fontsize(6.5)

    # ── trend lines ───────────────────────────────────────────────────────────
    ax_hist = fig.add_subplot(right_gs[2])
    style_chart_ax(ax_hist, "road / sky / car  over time (%)")
    ax_hist.set_xlim(0, n_frames)
    ax_hist.set_ylim(0, 80)
    ax_hist.set_xlabel("frame", color=GREY, fontsize=7)
    ax_hist.grid(True, alpha=0.15, color="#2a2a4a")
    line_road, = ax_hist.plot([], [], color=np.array(CLASSES[0][1])  / 255.0, lw=1.8, label="road")
    line_sky,  = ax_hist.plot([], [], color=np.array(CLASSES[10][1]) / 255.0, lw=1.8, label="sky")
    line_car,  = ax_hist.plot([], [], color=np.array(CLASSES[13][1]) / 255.0, lw=1.8, label="car")
    ax_hist.legend(fontsize=7, framealpha=0, labelcolor=FG, loc="upper right")

    # ── stats ─────────────────────────────────────────────────────────────────
    ax_stats = fig.add_subplot(right_gs[3])
    ax_stats.set_facecolor(BG_AX)
    ax_stats.set_title("Frame stats", color=FG, fontsize=8, pad=3)
    ax_stats.axis("off")
    stats_text = ax_stats.text(
        0.05, 0.95, "Waiting for first frame...",
        transform=ax_stats.transAxes,
        color=FG, fontsize=7.5, verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="#16163a", alpha=0.7),
    )

    # ── main title ────────────────────────────────────────────────────────────
    title_text = fig.text(
        0.5, 0.967, "Loading model...",
        ha="center", color=FG, fontsize=11, fontweight="bold",
    )

    plt.pause(0.01)

    return dict(
        fig=fig,
        im_rgb=im_rgb, im_seg=im_seg, im_blend=im_blend,
        bar_container=bar_container, ax_bar=ax_bar,
        line_road=line_road, line_sky=line_sky, line_car=line_car,
        ax_hist=ax_hist,
        stats_text=stats_text,
        title_text=title_text,
    )


def update_gui(h, frame_idx, n_frames, rgb_pil, class_map, dist,
               history, inference_ms, pause_s):

    rgb_array = np.array(rgb_pil)
    color_map = colorize(class_map)
    blended   = blend(rgb_array, color_map)

    # ── images ────────────────────────────────────────────────────────────────
    h["im_rgb"].set_data(rgb_array)
    h["im_seg"].set_data(color_map)
    h["im_blend"].set_data(blended)

    # ── bar chart ─────────────────────────────────────────────────────────────
    values  = [dist.get(name, 0.0) for name in CLASS_NAMES]
    max_val = max(values) if values else 1
    for bar, val in zip(h["bar_container"], values):
        bar.set_width(val)
    h["ax_bar"].set_xlim(0, max(max_val * 1.25, 5))

    # ── trend lines ───────────────────────────────────────────────────────────
    xs = list(range(1, len(history["road"]) + 1))
    h["line_road"].set_data(xs, history["road"])
    h["line_sky"].set_data( xs, history["sky"])
    h["line_car"].set_data( xs, history["car"])

    # ── stats ─────────────────────────────────────────────────────────────────
    top5  = sorted(dist.items(), key=lambda x: -x[1])[:5]
    stats = f"Frame {frame_idx + 1}/{n_frames}  |  {inference_ms:.0f} ms\n\n"
    for name, pct in top5:
        bar = "█" * int(pct / 3)
        stats += f"{name:<14} {pct:4.1f}%  {bar}\n"
    stats += f"\n{len(dist)}/19 classes present"
    h["stats_text"].set_text(stats)

    # ── title ─────────────────────────────────────────────────────────────────
    h["title_text"].set_text(
        f"Semantic Segmentation on KITTI  --  Frame {frame_idx + 1}/{n_frames}"
        f"   |   road {dist.get('road', 0):.1f}%"
        f"   car {dist.get('car', 0):.1f}%"
        f"   sky {dist.get('sky', 0):.1f}%"
        f"   |   {inference_ms:.0f} ms/frame"
    )

    h["fig"].canvas.draw_idle()
    h["fig"].canvas.flush_events()
    plt.pause(pause_s)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default=DEFAULT_DATA)
    parser.add_argument("--frames", type=int,   default=30)
    parser.add_argument("--delay",  type=float, default=0.4,
                        help="seconds to pause after each frame so you can look")
    args = parser.parse_args()

    print("Loading model (~180 MB on first run, cached afterwards)...")
    processor, model = load_model()
    print("Model ready.")

    frames = find_frames(args.data, args.frames)
    print(f"Found {len(frames)} frames.\n")

    gui = build_gui(len(frames))
    gui["title_text"].set_text("Model loaded -- starting...")
    gui["fig"].canvas.draw_idle()
    gui["fig"].canvas.flush_events()
    plt.pause(0.3)

    history = {"road": [], "sky": [], "car": []}

    for i, img_path in enumerate(frames):
        rgb = Image.open(img_path).convert("RGB")

        t0        = time.perf_counter()
        class_map = run_seg(processor, model, rgb)
        ms        = (time.perf_counter() - t0) * 1000

        dist = class_dist(class_map)
        history["road"].append(dist.get("road", 0.0))
        history["sky"].append( dist.get("sky",  0.0))
        history["car"].append( dist.get("car",  0.0))

        update_gui(gui, i, len(frames), rgb, class_map, dist, history, ms, args.delay)

        top = sorted(dist.items(), key=lambda x: -x[1])[:3]
        top_str = "  ".join(f"{n} {p:.0f}%" for n, p in top)
        print(f"Frame {i+1:>3}/{len(frames)}  {top_str}  |  {ms:.0f} ms")

    gui["title_text"].set_text(
        f"Done -- {len(frames)} frames processed.  Close the window to exit."
    )
    gui["fig"].canvas.draw_idle()
    gui["fig"].canvas.flush_events()
    print("\nDone. Close the window to exit.")
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
