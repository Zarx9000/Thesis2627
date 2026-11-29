#!/usr/bin/env python3
"""
depth_live.py -- Live GUI: watch depth estimation run frame by frame.

Shows a window that updates in real time as each KITTI frame is processed:
  - RGB input
  - Predicted depth map
  - Error map (where is the model wrong?)
  - Running charts for AbsRel and delta1

HOW TO RUN:
    python depth/depth_live.py
    python depth/depth_live.py --frames 50 --delay 0.3
"""

import argparse
import glob
import os
import time

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder
DEFAULT_DATA = os.path.join(ROOT, "data", "depth_selection", "val_selection_cropped")

MAX_DEPTH  = 80.0
MIN_DEPTH  = 1e-3


# ─────────────────────────────────────────────────────────────────────────────
# Data + model helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_frames(root, n):
    images = sorted(glob.glob(os.path.join(root, "image", "*.png")))[:n]
    pairs  = []
    for p in images:
        gt_filename = os.path.basename(p).replace("_sync_image_", "_sync_groundtruth_depth_")
        gt = os.path.join(root, "groundtruth_depth", gt_filename)
        if os.path.exists(gt):
            pairs.append((p, gt))
    if not pairs:
        raise FileNotFoundError(f"No frames found in {root}/image/")
    return pairs


def load_gt(path):
    return np.array(Image.open(path), dtype=np.float32) / 256.0


def load_model(device):
    from transformers import pipeline as hf_pipeline
    print("Loading model (first run downloads ~99 MB)...")
    pipe = hf_pipeline(
        "depth-estimation",
        model="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        device=device,
    )
    print("Model ready.\n")
    return pipe


def predict(pipe, rgb_pil, target_shape):
    out = pipe(rgb_pil)
    t   = out["predicted_depth"].squeeze().float().unsqueeze(0).unsqueeze(0)
    t   = F.interpolate(t, size=target_shape, mode="bilinear", align_corners=False)
    return t.squeeze().numpy()


def metrics(pred, gt):
    mask  = (gt > MIN_DEPTH) & (gt < MAX_DEPTH)
    p     = np.clip(pred[mask], MIN_DEPTH, MAX_DEPTH)
    g     = gt[mask]
    ratio = np.maximum(p / g, g / p)
    return (
        float(np.mean(np.abs(p - g) / g)),             # absrel
        float(np.sqrt(np.mean((p - g) ** 2))),          # rmse
        float(np.mean(ratio < 1.25)),                   # delta1
        np.abs(p - g),                                  # per-pixel abs errors
        mask,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GUI setup
# ─────────────────────────────────────────────────────────────────────────────

def build_gui(n_frames):
    """
    Create the figure and all axes. Return handles to every plot object we
    need to update so we can call .set_data() instead of re-drawing from scratch.
    """
    plt.ion()
    fig = plt.figure(figsize=(16, 9), facecolor="#1a1a2e")
    fig.canvas.manager.set_window_title("Depth Estimation -- Live")

    gs = gridspec.GridSpec(
        2, 4, figure=fig,
        hspace=0.38, wspace=0.28,
        left=0.04, right=0.97, top=0.91, bottom=0.07,
    )

    def make_ax(pos, title):
        ax = fig.add_subplot(pos)
        ax.set_facecolor("#0f0f1a")
        ax.set_title(title, color="white", fontsize=9, pad=4)
        ax.axis("off")
        return ax

    # ── top row: images ───────────────────────────────────────────────────────
    ax_rgb   = make_ax(gs[0, 0], "INPUT: RGB image")
    ax_pred  = make_ax(gs[0, 1], "PREDICTED depth  (model output)")
    ax_gt    = make_ax(gs[0, 2], "GROUND TRUTH  (sparse LiDAR)")
    ax_err   = make_ax(gs[0, 3], "ERROR MAP  |pred - gt|  metres")

    # Placeholder images -- we will update these with .set_data()
    dummy_img   = np.zeros((375, 1242, 3), dtype=np.uint8)
    dummy_depth = np.zeros((375, 1242))

    im_rgb  = ax_rgb.imshow(dummy_img)
    im_pred = ax_pred.imshow(dummy_depth, cmap="magma_r", vmin=0, vmax=50)
    im_gt   = ax_gt.imshow(dummy_depth,   cmap="magma_r", vmin=0, vmax=50)
    im_err  = ax_err.imshow(dummy_depth,  cmap="hot_r",   vmin=0, vmax=8)

    cb_pred = fig.colorbar(im_pred, ax=ax_pred, fraction=0.03, pad=0.02)
    cb_pred.ax.yaxis.set_tick_params(color="white", labelcolor="white")
    cb_pred.set_label("metres", color="white", fontsize=8)

    cb_err = fig.colorbar(im_err, ax=ax_err, fraction=0.03, pad=0.02)
    cb_err.ax.yaxis.set_tick_params(color="white", labelcolor="white")
    cb_err.set_label("metres", color="white", fontsize=8)

    # ── bottom row: live charts ───────────────────────────────────────────────
    def make_chart_ax(pos, ylabel, title, color):
        ax = fig.add_subplot(pos)
        ax.set_facecolor("#0f0f1a")
        ax.set_title(title, color="white", fontsize=9, pad=4)
        ax.set_xlabel("frame", color="#aaaaaa", fontsize=8)
        ax.set_ylabel(ylabel, color=color, fontsize=8)
        ax.tick_params(colors="#aaaaaa", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444444")
        ax.set_xlim(0, n_frames)
        ax.grid(True, alpha=0.2, color="#444444")
        return ax

    ax_absrel = make_chart_ax(gs[1, 0], "AbsRel",  "AbsRel  (lower = better)",  "#4fc3f7")
    ax_rmse   = make_chart_ax(gs[1, 1], "RMSE (m)", "RMSE  (lower = better)",   "#ff8a65")
    ax_delta1 = make_chart_ax(gs[1, 2], "delta1",  "delta1  (higher = better)", "#81c784")

    line_absrel, = ax_absrel.plot([], [], color="#4fc3f7", lw=1.5)
    line_rmse,   = ax_rmse.plot(  [], [], color="#ff8a65", lw=1.5)
    line_delta1, = ax_delta1.plot([], [], color="#81c784", lw=1.5)

    mean_absrel_line = ax_absrel.axhline(0, color="#4fc3f7", lw=1, linestyle="--", alpha=0.5)
    mean_rmse_line   = ax_rmse.axhline(  0, color="#ff8a65", lw=1, linestyle="--", alpha=0.5)
    mean_delta1_line = ax_delta1.axhline(0, color="#81c784", lw=1, linestyle="--", alpha=0.5)

    # ── stats text box ────────────────────────────────────────────────────────
    ax_stats = fig.add_subplot(gs[1, 3])
    ax_stats.set_facecolor("#0f0f1a")
    ax_stats.axis("off")
    ax_stats.set_title("Current frame stats", color="white", fontsize=9, pad=4)
    stats_text = ax_stats.text(
        0.05, 0.95, "Waiting for first frame...",
        transform=ax_stats.transAxes,
        color="white", fontsize=9, verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="#16213e", alpha=0.8),
    )

    # ── main title ────────────────────────────────────────────────────────────
    title_text = fig.text(
        0.5, 0.965, "Loading model...",
        ha="center", color="white", fontsize=12, fontweight="bold",
    )

    plt.pause(0.01)

    handles = dict(
        fig=fig,
        im_rgb=im_rgb, im_pred=im_pred, im_gt=im_gt, im_err=im_err,
        line_absrel=line_absrel, line_rmse=line_rmse, line_delta1=line_delta1,
        mean_absrel_line=mean_absrel_line,
        mean_rmse_line=mean_rmse_line,
        mean_delta1_line=mean_delta1_line,
        ax_absrel=ax_absrel, ax_rmse=ax_rmse, ax_delta1=ax_delta1,
        stats_text=stats_text, title_text=title_text,
    )
    return handles


# ─────────────────────────────────────────────────────────────────────────────
# Per-frame update
# ─────────────────────────────────────────────────────────────────────────────

def update_gui(h, frame_idx, n_frames, rgb_pil, pred, gt, absrel, rmse, delta1,
               abs_errors, valid_mask, inference_ms, history, pause_s):
    """Update every panel with the latest frame's data."""

    # ── images ────────────────────────────────────────────────────────────────
    h["im_rgb"].set_data(np.array(rgb_pil))

    h["im_pred"].set_data(pred)
    h["im_pred"].set_extent([0, pred.shape[1], pred.shape[0], 0])

    gt_display = np.where(gt > MIN_DEPTH, gt, np.nan)
    h["im_gt"].set_data(gt_display)
    h["im_gt"].set_extent([0, gt.shape[1], gt.shape[0], 0])

    error_map = np.full(gt.shape, np.nan)
    error_map[valid_mask] = abs_errors
    h["im_err"].set_data(error_map)
    h["im_err"].set_extent([0, error_map.shape[1], error_map.shape[0], 0])

    # ── live charts ───────────────────────────────────────────────────────────
    xs = list(range(1, len(history["absrel"]) + 1))

    h["line_absrel"].set_data(xs, history["absrel"])
    h["line_rmse"].set_data(  xs, history["rmse"])
    h["line_delta1"].set_data(xs, history["delta1"])

    mean_ar = np.mean(history["absrel"])
    mean_rm = np.mean(history["rmse"])
    mean_d1 = np.mean(history["delta1"])
    h["mean_absrel_line"].set_ydata([mean_ar, mean_ar])
    h["mean_rmse_line"].set_ydata(  [mean_rm, mean_rm])
    h["mean_delta1_line"].set_ydata([mean_d1, mean_d1])

    for ax, vals, pad in [
        (h["ax_absrel"], history["absrel"], 0.01),
        (h["ax_rmse"],   history["rmse"],   0.2),
        (h["ax_delta1"], history["delta1"], 0.01),
    ]:
        lo, hi = min(vals), max(vals)
        margin = max((hi - lo) * 0.3, pad)
        ax.set_ylim(max(0, lo - margin), hi + margin)
        ax.set_xlim(0, n_frames)

    # ── stats box ─────────────────────────────────────────────────────────────
    valid_coverage = 100.0 * valid_mask.sum() / valid_mask.size
    stats = (
        f"Frame {frame_idx + 1} / {n_frames}\n"
        f"\n"
        f"AbsRel  {absrel:.4f}\n"
        f"  avg error: {absrel * 100:.1f}% of true depth\n"
        f"\n"
        f"RMSE    {rmse:.3f} m\n"
        f"\n"
        f"delta1  {delta1:.4f}\n"
        f"  {delta1 * 100:.1f}% pixels within 25%\n"
        f"\n"
        f"GT coverage: {valid_coverage:.1f}%\n"
        f"Inference:   {inference_ms:.0f} ms"
    )
    if len(history["absrel"]) > 1:
        stats += (
            f"\n\n"
            f"Running averages:\n"
            f"  AbsRel  {mean_ar:.4f}\n"
            f"  RMSE    {mean_rm:.3f} m\n"
            f"  delta1  {mean_d1:.4f}"
        )
    h["stats_text"].set_text(stats)

    # ── main title ────────────────────────────────────────────────────────────
    h["title_text"].set_text(
        f"Depth Estimation on KITTI  --  Frame {frame_idx + 1}/{n_frames}  "
        f"  |  AbsRel {absrel:.3f}   RMSE {rmse:.2f} m   delta1 {delta1:.3f}  "
        f"  |  {inference_ms:.0f} ms/frame"
    )

    h["fig"].canvas.draw_idle()
    h["fig"].canvas.flush_events()
    plt.pause(pause_s)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default=DEFAULT_DATA, help="path to val_selection_cropped")
    parser.add_argument("--frames", type=int,   default=30,  help="number of frames to process")
    parser.add_argument("--delay",  type=float, default=0.5, help="seconds to pause after each frame so you can look at it")
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else -1
    print(f"Device: {'GPU' if device == 0 else 'CPU'}")

    frame_pairs = find_frames(args.data, args.frames)
    print(f"Found {len(frame_pairs)} frames.")

    pipe = load_model(device)

    gui = build_gui(len(frame_pairs))
    gui["title_text"].set_text("Model loaded -- starting inference...")
    gui["fig"].canvas.draw_idle()
    gui["fig"].canvas.flush_events()
    plt.pause(0.5)

    history = {"absrel": [], "rmse": [], "delta1": []}

    for i, (img_path, gt_path) in enumerate(frame_pairs):
        rgb = Image.open(img_path).convert("RGB")
        gt  = load_gt(gt_path)

        t0   = time.perf_counter()
        pred = predict(pipe, rgb, gt.shape)
        ms   = (time.perf_counter() - t0) * 1000

        absrel, rmse, delta1, abs_errors, valid_mask = metrics(pred, gt)

        history["absrel"].append(absrel)
        history["rmse"].append(rmse)
        history["delta1"].append(delta1)

        update_gui(
            gui, i, len(frame_pairs),
            rgb, pred, gt,
            absrel, rmse, delta1, abs_errors, valid_mask,
            ms, history, args.delay,
        )

        print(
            f"Frame {i + 1:>3}/{len(frame_pairs)}  "
            f"AbsRel={absrel:.3f}  RMSE={rmse:.2f} m  delta1={delta1:.3f}  {ms:.0f} ms"
        )

    # ── done: keep window open ────────────────────────────────────────────────
    n = len(history["absrel"])
    gui["title_text"].set_text(
        f"Done -- {n} frames  |  "
        f"Mean AbsRel {np.mean(history['absrel']):.3f}   "
        f"RMSE {np.mean(history['rmse']):.2f} m   "
        f"delta1 {np.mean(history['delta1']):.3f}   "
        f"|  Close the window to exit."
    )
    gui["fig"].canvas.draw_idle()
    gui["fig"].canvas.flush_events()

    print("\nAll frames done. Close the window to exit.")
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
