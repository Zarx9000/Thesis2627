#!/usr/bin/env python3
"""
depth_education.py -- A visual, step-by-step walkthrough of monocular depth
estimation on one KITTI frame.

Run this BEFORE learn_depth_kitti.py. It processes a single frame in depth
(pun intended) and saves several annotated figures to output/depth_education/.

HOW TO RUN:
    python depth/depth_education.py

OUTPUT (saved to output/depth_education/):
    fig_01_what_is_kitti.png        -- the raw inputs and what they mean
    fig_02_sparse_vs_dense.png      -- why ground truth is sparse
    fig_03_model_prediction.png     -- what the model outputs
    fig_04_where_is_model_wrong.png -- error map and scatter plot
    fig_05_metrics_explained.png    -- AbsRel, RMSE, delta1 visualised
    fig_06_multi_frame_results.png  -- metrics across 20 frames
"""

import argparse
import glob
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


MAX_EVALUATION_DEPTH_METRES = 80.0
MIN_VALID_DEPTH_METRES = 1e-3
ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder
DEFAULT_DATA = os.path.join(ROOT, "data", "depth_selection", "val_selection_cropped")
OUTPUT_FOLDER = os.path.join(ROOT, "output", "depth_education")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS (same as learn_depth_kitti.py, kept here so the file is self-contained)
# ─────────────────────────────────────────────────────────────────────────────

def load_ground_truth_depth(png_path):
    raw_uint16 = np.array(Image.open(png_path), dtype=np.float32)
    return raw_uint16 / 256.0


def compute_depth_metrics(predicted, ground_truth):
    valid = (ground_truth > MIN_VALID_DEPTH_METRES) & (ground_truth < MAX_EVALUATION_DEPTH_METRES)
    pred_vals = np.clip(predicted[valid], MIN_VALID_DEPTH_METRES, MAX_EVALUATION_DEPTH_METRES)
    gt_vals   = ground_truth[valid]
    absrel    = float(np.mean(np.abs(pred_vals - gt_vals) / gt_vals))
    rmse      = float(np.sqrt(np.mean((pred_vals - gt_vals) ** 2)))
    ratio     = np.maximum(pred_vals / gt_vals, gt_vals / pred_vals)
    delta1    = float(np.mean(ratio < 1.25))
    return {"absrel": absrel, "rmse": rmse, "delta1": delta1,
            "pred_vals": pred_vals, "gt_vals": gt_vals, "ratio": ratio}


def find_one_frame(dataset_root):
    images = sorted(glob.glob(os.path.join(dataset_root, "image", "*.png")))
    if not images:
        raise FileNotFoundError(f"No images in {dataset_root}/image/")
    image_path = images[0]
    gt_filename = os.path.basename(image_path).replace("_sync_image_", "_sync_groundtruth_depth_")
    gt_path    = os.path.join(dataset_root, "groundtruth_depth", gt_filename)
    return image_path, gt_path


def find_all_frames(dataset_root, n):
    images = sorted(glob.glob(os.path.join(dataset_root, "image", "*.png")))[:n]
    pairs  = []
    for p in images:
        gt_filename = os.path.basename(p).replace("_sync_image_", "_sync_groundtruth_depth_")
        gt = os.path.join(dataset_root, "groundtruth_depth", gt_filename)
        if os.path.exists(gt):
            pairs.append((p, gt))
    return pairs


def load_model(device):
    from transformers import pipeline as hf_pipeline
    return hf_pipeline(
        "depth-estimation",
        model="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        device=device,
    )


def run_model(pipe, rgb_pil, target_shape):
    out = pipe(rgb_pil)
    t   = out["predicted_depth"].squeeze().float().unsqueeze(0).unsqueeze(0)
    t   = F.interpolate(t, size=target_shape, mode="bilinear", align_corners=False)
    return t.squeeze().numpy()


def save(fig, name):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    path = os.path.join(OUTPUT_FOLDER, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 -- What is KITTI? The raw inputs explained
# ─────────────────────────────────────────────────────────────────────────────

def fig_01_what_is_kitti(rgb_pil, ground_truth_depth):
    """
    Show the two things we have for every KITTI frame:
      - The RGB photograph from the car's front camera
      - The sparse LiDAR depth map
    Also show where on the car the sensors sit.
    """
    print("\n[Figure 1] Showing the raw KITTI inputs...")

    valid_depths = ground_truth_depth[ground_truth_depth > MIN_VALID_DEPTH_METRES]
    total_pixels = ground_truth_depth.size
    valid_pixels = valid_depths.size
    coverage_pct = 100.0 * valid_pixels / total_pixels

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        "Figure 1: What does KITTI give us?\n"
        "A front-facing camera image + sparse LiDAR depth measurements",
        fontsize=13, fontweight="bold", y=0.98,
    )

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.3)

    # ── RGB image ──
    ax_rgb = fig.add_subplot(gs[0, :])
    ax_rgb.imshow(rgb_pil)
    ax_rgb.set_title(
        "INPUT: RGB image  (1242 × 375 pixels, 3 colour channels)\n"
        "Captured by a Point Grey Flea 2 camera mounted on the car roof",
        fontsize=10,
    )
    ax_rgb.axis("off")

    # ── sparse ground truth ──
    ax_gt = fig.add_subplot(gs[1, 0])
    gt_display = np.where(ground_truth_depth > MIN_VALID_DEPTH_METRES, ground_truth_depth, np.nan)
    im = ax_gt.imshow(gt_display, cmap="plasma", vmin=0, vmax=60)
    plt.colorbar(im, ax=ax_gt, label="metres", fraction=0.03, pad=0.02)
    ax_gt.set_title(
        f"GROUND TRUTH: projected LiDAR points\n"
        f"Only {coverage_pct:.1f}% of pixels have a measurement  "
        f"({valid_pixels:,} of {total_pixels:,})\n"
        f"White = no measurement",
        fontsize=9,
    )
    ax_gt.axis("off")

    # ── depth histogram ──
    ax_hist = fig.add_subplot(gs[1, 1])
    ax_hist.hist(valid_depths, bins=60, color="steelblue", edgecolor="none", alpha=0.85)
    ax_hist.axvline(np.median(valid_depths), color="orange", lw=2,
                    label=f"median = {np.median(valid_depths):.1f} m")
    ax_hist.axvline(np.mean(valid_depths), color="red", lw=2, linestyle="--",
                    label=f"mean   = {np.mean(valid_depths):.1f} m")
    ax_hist.set_xlabel("depth (metres)")
    ax_hist.set_ylabel("number of LiDAR points")
    ax_hist.set_title(
        "Distribution of ground-truth depths in this frame\n"
        "Most points are 5–40 m away (typical highway scene)",
        fontsize=9,
    )
    ax_hist.legend(fontsize=8)
    ax_hist.set_xlim(0, MAX_EVALUATION_DEPTH_METRES)

    save(fig, "fig_01_what_is_kitti.png")

    print(f"  Ground truth coverage: {coverage_pct:.1f}% of pixels")
    print(f"  Depth range in this frame: {valid_depths.min():.1f} m -- {valid_depths.max():.1f} m")
    print(f"  Median depth: {np.median(valid_depths):.1f} m")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 -- Sparse vs dense: what the model needs to do
# ─────────────────────────────────────────────────────────────────────────────

def fig_02_sparse_vs_dense(rgb_pil, ground_truth_depth):
    """
    Make the sparsity of ground truth concrete.
    Show a zoomed-in crop so you can see individual LiDAR dots.
    """
    print("\n[Figure 2] Showing sparse vs dense depth...")

    rgb_array = np.array(rgb_pil)
    H, W      = ground_truth_depth.shape

    # Pick a 150x300 crop in the middle of the image where there is road
    row_start, row_end = H // 2, H // 2 + 150
    col_start, col_end = W // 4, W // 4 + 300
    rgb_crop = rgb_array[row_start:row_end, col_start:col_end]
    gt_crop  = ground_truth_depth[row_start:row_end, col_start:col_end]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        "Figure 2: Sparse ground truth vs dense prediction\n"
        "The model's job is to fill in depth for EVERY pixel, not just the 5% the LiDAR hits",
        fontsize=12, fontweight="bold",
    )

    # Full RGB
    axes[0].imshow(rgb_pil)
    rect = plt.Rectangle(
        (col_start, row_start), col_end - col_start, row_end - row_start,
        linewidth=2, edgecolor="yellow", facecolor="none",
    )
    axes[0].add_patch(rect)
    axes[0].set_title("Full RGB image\n(yellow box = zoomed region below)", fontsize=10)
    axes[0].axis("off")

    # Zoomed RGB
    axes[1].imshow(rgb_crop)
    axes[1].set_title("Zoomed RGB crop", fontsize=10)
    axes[1].axis("off")

    # Zoomed ground truth -- individual dots visible
    gt_crop_display = np.where(gt_crop > MIN_VALID_DEPTH_METRES, gt_crop, np.nan)
    im = axes[2].imshow(gt_crop_display, cmap="plasma", vmin=0, vmax=60)
    plt.colorbar(im, ax=axes[2], label="metres", fraction=0.04, pad=0.02)
    valid_in_crop = np.sum(gt_crop > MIN_VALID_DEPTH_METRES)
    total_in_crop = gt_crop.size
    axes[2].set_title(
        f"Zoomed ground truth depth\n"
        f"You can see individual LiDAR scan lines\n"
        f"Only {valid_in_crop} of {total_in_crop} pixels have a label ({100*valid_in_crop/total_in_crop:.1f}%)",
        fontsize=9,
    )
    axes[2].axis("off")

    fig.tight_layout()
    save(fig, "fig_02_sparse_vs_dense.png")

    print("  You can see individual LiDAR scan lines in the zoomed view.")
    print("  The horizontal stripes are the 64 laser beams of the Velodyne HDL-64E.")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 -- The model prediction
# ─────────────────────────────────────────────────────────────────────────────

def fig_03_model_prediction(rgb_pil, predicted_depth, ground_truth_depth, inference_ms):
    """
    Show what the model actually outputs and compare to ground truth.
    """
    print("\n[Figure 3] Visualising model prediction...")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Figure 3: Model output -- Depth Anything V2 Small\n"
        f"Processed in {inference_ms:.0f} ms on {'GPU' if inference_ms < 200 else 'CPU'}",
        fontsize=12, fontweight="bold",
    )

    axes[0].imshow(rgb_pil)
    axes[0].set_title("Input: RGB image", fontsize=10)
    axes[0].axis("off")

    im1 = axes[1].imshow(predicted_depth, cmap="magma_r", vmin=0, vmax=50)
    plt.colorbar(im1, ax=axes[1], label="metres", fraction=0.03, pad=0.02)
    axes[1].set_title(
        "Predicted depth (DENSE)\n"
        "Every pixel has a predicted distance\n"
        "Dark = close, bright = far",
        fontsize=9,
    )
    axes[1].axis("off")

    gt_display = np.where(ground_truth_depth > MIN_VALID_DEPTH_METRES, ground_truth_depth, np.nan)
    im2 = axes[2].imshow(gt_display, cmap="magma_r", vmin=0, vmax=50)
    plt.colorbar(im2, ax=axes[2], label="metres", fraction=0.03, pad=0.02)
    axes[2].set_title(
        "Ground truth depth (SPARSE)\n"
        "Only ~5% of pixels have a label\n"
        "White = no LiDAR measurement",
        fontsize=9,
    )
    axes[2].axis("off")

    fig.tight_layout()
    save(fig, "fig_03_model_prediction.png")

    valid_mask = ground_truth_depth > MIN_VALID_DEPTH_METRES
    print(f"  Predicted depth range: {predicted_depth.min():.1f} -- {predicted_depth.max():.1f} m")
    print(f"  Ground truth depth range: {ground_truth_depth[valid_mask].min():.1f} -- {ground_truth_depth[valid_mask].max():.1f} m")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 -- Where is the model wrong?
# ─────────────────────────────────────────────────────────────────────────────

def fig_04_error_analysis(rgb_pil, predicted_depth, ground_truth_depth, metrics):
    """
    Show an error map and a scatter plot of predicted vs actual depth.
    This makes it concrete WHERE and HOW the model fails.
    """
    print("\n[Figure 4] Analysing errors...")

    pred_vals = metrics["pred_vals"]
    gt_vals   = metrics["gt_vals"]

    # Build a full-resolution absolute error map (only at valid pixels)
    valid_mask  = (ground_truth_depth > MIN_VALID_DEPTH_METRES) & (ground_truth_depth < MAX_EVALUATION_DEPTH_METRES)
    error_map   = np.full(ground_truth_depth.shape, np.nan)
    abs_errors  = np.abs(predicted_depth[valid_mask] - ground_truth_depth[valid_mask])
    error_map[valid_mask] = abs_errors

    rel_error_map = np.full(ground_truth_depth.shape, np.nan)
    rel_errors    = abs_errors / ground_truth_depth[valid_mask]
    rel_error_map[valid_mask] = rel_errors

    fig = plt.figure(figsize=(16, 11))
    fig.suptitle(
        "Figure 4: Where does the model make mistakes?\n"
        f"AbsRel = {metrics['absrel']:.3f}   RMSE = {metrics['rmse']:.2f} m   delta1 = {metrics['delta1']:.3f}",
        fontsize=12, fontweight="bold",
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── absolute error map ──
    ax_abs = fig.add_subplot(gs[0, :2])
    im_abs = ax_abs.imshow(error_map, cmap="hot_r", vmin=0, vmax=10)
    plt.colorbar(im_abs, ax=ax_abs, label="|pred - gt| in metres", fraction=0.02, pad=0.01)
    ax_abs.set_title(
        "Absolute error map  |predicted - ground_truth| (metres)\n"
        "Dark = small error, bright = large error. White = no ground truth.",
        fontsize=9,
    )
    ax_abs.axis("off")

    # ── error histogram ──
    ax_hist = fig.add_subplot(gs[0, 2])
    ax_hist.hist(abs_errors, bins=80, color="salmon", edgecolor="none")
    ax_hist.axvline(np.median(abs_errors), color="darkred", lw=2,
                    label=f"median error = {np.median(abs_errors):.2f} m")
    ax_hist.set_xlabel("absolute error (metres)")
    ax_hist.set_ylabel("number of pixels")
    ax_hist.set_title("Distribution of absolute errors\nLong tail = a few very wrong pixels", fontsize=9)
    ax_hist.legend(fontsize=8)
    ax_hist.set_xlim(0, 20)

    # ── scatter plot: predicted vs ground truth ──
    ax_scatter = fig.add_subplot(gs[1, :2])
    # Subsample to keep the plot fast (every 20th valid pixel)
    step = max(1, len(gt_vals) // 3000)
    sc   = ax_scatter.scatter(
        gt_vals[::step], pred_vals[::step],
        c=abs_errors[::step], cmap="hot_r", vmin=0, vmax=10,
        s=2, alpha=0.6,
    )
    plt.colorbar(sc, ax=ax_scatter, label="abs error (m)", fraction=0.02, pad=0.01)
    # Perfect prediction line
    max_val = min(np.percentile(gt_vals, 98), MAX_EVALUATION_DEPTH_METRES)
    ax_scatter.plot([0, max_val], [0, max_val], "b-", lw=2, label="perfect prediction (pred = gt)")
    # 25% error bounds (delta1 threshold)
    ax_scatter.plot([0, max_val], [0, max_val * 1.25], "g--", lw=1, alpha=0.7, label="+25% boundary")
    ax_scatter.plot([0, max_val], [0, max_val * 0.80], "g--", lw=1, alpha=0.7, label="-20% boundary")
    ax_scatter.set_xlabel("ground truth depth (metres)")
    ax_scatter.set_ylabel("predicted depth (metres)")
    ax_scatter.set_title(
        "Scatter plot: each dot = one LiDAR-labelled pixel\n"
        "Blue line = perfect prediction. Green dashes = delta1 boundary (within 25%).\n"
        "Dots outside green lines count as WRONG for delta1.",
        fontsize=9,
    )
    ax_scatter.legend(fontsize=8)
    ax_scatter.set_xlim(0, max_val)
    ax_scatter.set_ylim(0, max_val * 1.4)

    # ── cumulative accuracy curve ──
    ax_cum = fig.add_subplot(gs[1, 2])
    thresholds = np.linspace(1.0, 2.0, 200)
    accuracy_at_threshold = [np.mean(metrics["ratio"] < t) for t in thresholds]
    ax_cum.plot(thresholds, accuracy_at_threshold, color="steelblue", lw=2)
    ax_cum.axvline(1.25, color="green", lw=2, linestyle="--",
                   label=f"delta1 threshold (1.25)\ndelta1 = {metrics['delta1']:.3f}")
    ax_cum.axhline(metrics["delta1"], color="green", lw=1, linestyle=":")
    ax_cum.set_xlabel("accuracy threshold  max(pred/gt, gt/pred) < threshold")
    ax_cum.set_ylabel("fraction of pixels within threshold")
    ax_cum.set_title("Cumulative accuracy curve\nShows what % of pixels are within each threshold", fontsize=9)
    ax_cum.legend(fontsize=8)
    ax_cum.set_xlim(1.0, 2.0)
    ax_cum.set_ylim(0, 1.0)
    ax_cum.grid(True, alpha=0.3)

    save(fig, "fig_04_where_is_model_wrong.png")

    print(f"  Median absolute error: {np.median(abs_errors):.2f} m")
    print(f"  90th percentile error: {np.percentile(abs_errors, 90):.2f} m")
    print(f"  % pixels within 1 m: {100 * np.mean(abs_errors < 1.0):.1f}%")
    print(f"  % pixels within 3 m: {100 * np.mean(abs_errors < 3.0):.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5 -- The three metrics explained visually
# ─────────────────────────────────────────────────────────────────────────────

def fig_05_metrics_explained(metrics):
    """
    Build a visual explanation of what AbsRel, RMSE, and delta1 actually measure.
    Uses a handful of made-up example predictions to make the formulas concrete.
    """
    print("\n[Figure 5] Building visual metric explainer...")

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(
        "Figure 5: The three depth metrics -- what do they actually measure?",
        fontsize=13, fontweight="bold",
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.4)

    example_gt   = np.array([ 2.0,  5.0, 10.0, 20.0, 40.0])
    example_pred = np.array([ 2.4,  4.5, 11.0, 18.5, 45.0])
    example_abs_err = np.abs(example_pred - example_gt)
    example_rel_err = example_abs_err / example_gt
    colors = plt.cm.RdYlGn_r(example_rel_err / example_rel_err.max())

    x = np.arange(len(example_gt))
    labels = [f"gt={g:.0f}m\npred={p:.1f}m" for g, p in zip(example_gt, example_pred)]

    # ── AbsRel ──
    ax_ar = fig.add_subplot(gs[0, 0])
    bars = ax_ar.bar(x, example_rel_err * 100, color=colors, edgecolor="grey", lw=0.5)
    ax_ar.axhline(np.mean(example_rel_err) * 100, color="navy", lw=2, linestyle="--",
                  label=f"AbsRel = {np.mean(example_rel_err):.3f}\n= {np.mean(example_rel_err)*100:.1f}%")
    ax_ar.set_xticks(x)
    ax_ar.set_xticklabels(labels, fontsize=7)
    ax_ar.set_ylabel("relative error (%)")
    ax_ar.set_title(
        "AbsRel = mean( |pred-gt| / gt )\n"
        "Same weight for near and far objects.\n"
        "0.40 m error at 2 m = 20%. Same as 4 m error at 20 m.",
        fontsize=9,
    )
    ax_ar.legend(fontsize=9)
    for bar, val in zip(bars, example_rel_err):
        ax_ar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                   f"{val*100:.1f}%", ha="center", fontsize=8)

    # ── RMSE ──
    ax_rmse = fig.add_subplot(gs[0, 1])
    bars2 = ax_rmse.bar(x, example_abs_err, color=colors, edgecolor="grey", lw=0.5)
    rmse_val = np.sqrt(np.mean(example_abs_err ** 2))
    ax_rmse.axhline(rmse_val, color="navy", lw=2, linestyle="--",
                    label=f"RMSE = {rmse_val:.2f} m")
    ax_rmse.axhline(np.mean(example_abs_err), color="orange", lw=2, linestyle=":",
                    label=f"mean abs err = {np.mean(example_abs_err):.2f} m")
    ax_rmse.set_xticks(x)
    ax_rmse.set_xticklabels(labels, fontsize=7)
    ax_rmse.set_ylabel("absolute error (metres)")
    ax_rmse.set_title(
        "RMSE = sqrt( mean( (pred-gt)^2 ) )\n"
        "Penalises large errors heavily (squared).\n"
        "One 5 m mistake dominates over five 1 m mistakes.",
        fontsize=9,
    )
    ax_rmse.legend(fontsize=9)
    for bar, val in zip(bars2, example_abs_err):
        ax_rmse.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                     f"{val:.2f} m", ha="center", fontsize=8)

    # ── delta1 ──
    ax_d1 = fig.add_subplot(gs[0, 2])
    ratios = np.maximum(example_pred / example_gt, example_gt / example_pred)
    within = ratios < 1.25
    bar_colors = ["green" if w else "red" for w in within]
    bars3 = ax_d1.bar(x, ratios, color=bar_colors, edgecolor="grey", lw=0.5, alpha=0.8)
    ax_d1.axhline(1.25, color="navy", lw=2, linestyle="--", label="threshold = 1.25")
    ax_d1.set_xticks(x)
    ax_d1.set_xticklabels(labels, fontsize=7)
    ax_d1.set_ylabel("max(pred/gt, gt/pred)")
    ax_d1.set_title(
        "delta1 = fraction of pixels where\nmax(pred/gt, gt/pred) < 1.25\n"
        "Green = within 25% = CORRECT. Red = too wrong.",
        fontsize=9,
    )
    ax_d1.legend(fontsize=9)
    d1_example = np.mean(within)
    ax_d1.text(0.5, 0.92, f"delta1 = {d1_example:.2f}  ({int(d1_example*len(x))}/{len(x)} within threshold)",
               transform=ax_d1.transAxes, ha="center", fontsize=9,
               bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))
    for bar, val in zip(bars3, ratios):
        ax_d1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f"{val:.2f}", ha="center", fontsize=8)

    # ── real results from this frame ──
    ax_real = fig.add_subplot(gs[1, :])
    ax_real.axis("off")

    summary_text = (
        f"YOUR REAL RESULTS ON THIS KITTI FRAME\n\n"
        f"  AbsRel = {metrics['absrel']:.4f}  "
        f"  →  on average the model is {metrics['absrel']*100:.1f}% off from the true depth\n\n"
        f"  RMSE   = {metrics['rmse']:.3f} m  "
        f"  →  typical absolute error is about {metrics['rmse']:.1f} metres\n\n"
        f"  delta1 = {metrics['delta1']:.4f}  "
        f"  →  {metrics['delta1']*100:.1f}% of pixels are within 25% of the true depth\n\n"
        f"  Reference: published papers report ~0.08 AbsRel / ~3.0 m RMSE / ~0.90 delta1\n"
        f"  on the full KITTI benchmark using similar models."
    )
    ax_real.text(
        0.05, 0.5, summary_text,
        transform=ax_real.transAxes,
        fontsize=11, verticalalignment="center",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9),
    )

    save(fig, "fig_05_metrics_explained.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 6 -- Results across multiple frames
# ─────────────────────────────────────────────────────────────────────────────

def fig_06_multi_frame(pipe, frame_pairs):
    """
    Run the model on 20 frames and show how metrics vary frame to frame.
    This shows that a single frame is not representative.
    """
    print(f"\n[Figure 6] Running model on {len(frame_pairs)} frames for statistics...")

    all_absrel, all_rmse, all_delta1 = [], [], []

    for i, (img_path, gt_path) in enumerate(frame_pairs):
        rgb      = Image.open(img_path).convert("RGB")
        gt_depth = load_ground_truth_depth(gt_path)
        pred     = run_model(pipe, rgb, gt_depth.shape)
        m        = compute_depth_metrics(pred, gt_depth)
        all_absrel.append(m["absrel"])
        all_rmse.append(m["rmse"])
        all_delta1.append(m["delta1"])
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(frame_pairs)} frames done")

    frames = np.arange(1, len(frame_pairs) + 1)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(
        f"Figure 6: Metrics across {len(frame_pairs)} KITTI frames\n"
        f"Averages -- AbsRel={np.mean(all_absrel):.3f}   "
        f"RMSE={np.mean(all_rmse):.2f} m   delta1={np.mean(all_delta1):.3f}",
        fontsize=12, fontweight="bold",
    )

    def plot_metric(ax, values, label, unit, color, lower_better):
        ax.plot(frames, values, color=color, lw=1.2, alpha=0.7)
        ax.axhline(np.mean(values), color=color, lw=2, linestyle="--",
                   label=f"mean = {np.mean(values):.4f}")
        ax.fill_between(frames, values, np.mean(values), alpha=0.15, color=color)
        ax.set_ylabel(f"{label} ({unit})", fontsize=10)
        arrow = "lower is better" if lower_better else "higher is better"
        ax.set_title(f"{label}  ({arrow})", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plot_metric(axes[0], all_absrel, "AbsRel", "unitless", "steelblue",  lower_better=True)
    plot_metric(axes[1], all_rmse,   "RMSE",   "metres",   "darkorange", lower_better=True)
    plot_metric(axes[2], all_delta1, "delta1", "fraction", "seagreen",   lower_better=False)
    axes[2].set_xlabel("frame number")

    fig.tight_layout()
    save(fig, "fig_06_multi_frame_results.png")

    print(f"\n  Final averages over {len(frame_pairs)} frames:")
    print(f"  AbsRel = {np.mean(all_absrel):.4f}")
    print(f"  RMSE   = {np.mean(all_rmse):.3f} m")
    print(f"  delta1 = {np.mean(all_delta1):.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA, help="path to val_selection_cropped")
    parser.add_argument("--multi-frame", type=int, default=20,
                        help="how many frames to use for Figure 6 (default 20)")
    args = parser.parse_args()

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print("=" * 65)
    print("  Depth Estimation Education Script")
    print("  Output folder:", OUTPUT_FOLDER)
    print("=" * 65)

    # ── device ────────────────────────────────────────────────────────────────
    device = 0 if torch.cuda.is_available() else -1
    if device == 0:
        print("GPU detected.")
    else:
        print("CPU only. Each frame will take ~3 s.")
        print(f"Figure 6 with {args.multi_frame} frames = ~{args.multi_frame * 3} s.")

    # ── load model once ───────────────────────────────────────────────────────
    print("\nLoading model (downloads ~99 MB on first run)...")
    pipe = load_model(device)
    print("Model loaded.")

    # ── find one frame for detailed analysis ──────────────────────────────────
    image_path, gt_path = find_one_frame(args.data)
    print(f"\nDetailed analysis on: {os.path.basename(image_path)}")

    rgb_pil      = Image.open(image_path).convert("RGB")
    ground_truth = load_ground_truth_depth(gt_path)

    # ── figures 1 and 2: raw data ─────────────────────────────────────────────
    fig_01_what_is_kitti(rgb_pil, ground_truth)
    fig_02_sparse_vs_dense(rgb_pil, ground_truth)

    # ── run model on the one frame ────────────────────────────────────────────
    print("\nRunning depth model on one frame...")
    t0      = time.perf_counter()
    pred    = run_model(pipe, rgb_pil, ground_truth.shape)
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"  Inference took {elapsed:.0f} ms")

    # ── figures 3-5: analysis of this frame ───────────────────────────────────
    metrics = compute_depth_metrics(pred, ground_truth)
    fig_03_model_prediction(rgb_pil, pred, ground_truth, elapsed)
    fig_04_error_analysis(rgb_pil, pred, ground_truth, metrics)
    fig_05_metrics_explained(metrics)

    # ── figure 6: multi-frame statistics ─────────────────────────────────────
    all_pairs = find_all_frames(args.data, args.multi_frame)
    fig_06_multi_frame(pipe, all_pairs)

    print("\n" + "=" * 65)
    print("  All figures saved to:", OUTPUT_FOLDER)
    print("  Open them in order (fig_01 through fig_06) for the full walkthrough.")
    print("=" * 65)


if __name__ == "__main__":
    main()
