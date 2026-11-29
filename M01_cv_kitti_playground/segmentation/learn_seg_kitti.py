#!/usr/bin/env python3
"""
learn_seg_kitti.py -- Step-by-step introduction to semantic segmentation.

HOW SEGMENTATION DIFFERS FROM DEPTH ESTIMATION:
    Depth estimation is REGRESSION: predict one continuous number per pixel
    (how far away is this point, in metres?).

    Semantic segmentation is CLASSIFICATION: predict one discrete category
    per pixel (what type of thing is this pixel part of?).

    The model architecture looks similar -- both use an encoder-decoder CNN --
    but the output layer and the loss function are completely different.

    Depth output:  (H, W) float32 array -- one number per pixel
    Seg output:    (H, W) int array    -- one class index per pixel (0-18)

WHAT MODEL ARE WE USING?
    Mask2Former (Swin-Tiny backbone) finetuned on Cityscapes.
    Cityscapes is a dataset of street scenes from 50 German cities, with
    pixel-level labels for 19 driving-relevant classes: road, car, person, etc.

    Mask2Former is a transformer-based architecture; the Swin-Tiny version
    has roughly 47M parameters, far larger than your GAP9 target but a strong
    central baseline. (bev_sim/ uses the much smaller SegFormer-B0, ~3.7M
    parameters, because it is about 4x faster on a CPU.)

    The model is applied here to KITTI images even though it was trained on
    Cityscapes. This is called DOMAIN TRANSFER -- the scenes look similar
    (European roads) so it works reasonably well, but you may see artefacts
    where the domains differ (e.g. KITTI has a different camera crop).

IMPORTANT: We have NO segmentation ground truth for KITTI depth-selection.
    We can only visualise predictions -- we cannot compute mIoU here.
    The mIoU metric is explained anyway because you will need it later.

HOW TO RUN:
    pip install torch transformers pillow numpy matplotlib
    python segmentation/learn_seg_kitti.py
    python segmentation/learn_seg_kitti.py --frames 8
"""

import argparse
import glob
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder
DEFAULT_DATA = os.path.join(ROOT, "data", "depth_selection", "val_selection_cropped")
OUTPUT_FOLDER = os.path.join(ROOT, "output", "learn_seg_kitti")

# ─────────────────────────────────────────────────────────────────────────────
# CITYSCAPES CLASS DEFINITIONS
# 19 classes used in autonomous driving segmentation benchmarks.
# Each class has a name, a standard RGB colour for visualisation, and a note
# on what it means for a driving vehicle.
# ─────────────────────────────────────────────────────────────────────────────

CLASSES = [
    # name              RGB colour        driving relevance
    ("road",            (128,  64, 128)), # drivable surface -- critical
    ("sidewalk",        (244,  35, 232)), # not drivable but adjacent
    ("building",        ( 70,  70,  70)), # static obstacle
    ("wall",            (102, 102, 156)), # static obstacle
    ("fence",           (190, 153, 153)), # static obstacle
    ("pole",            (153, 153, 153)), # thin static obstacle
    ("traffic light",   (250, 170,  30)), # semantically important
    ("traffic sign",    (220, 220,   0)), # semantically important
    ("vegetation",      (107, 142,  35)), # static, usually not on road
    ("terrain",         (152, 251, 152)), # grass/gravel beside road
    ("sky",             ( 70, 130, 180)), # background
    ("person",          (220,  20,  60)), # dynamic obstacle -- critical
    ("rider",           (255,   0,   0)), # dynamic obstacle
    ("car",             (  0,   0, 142)), # dynamic obstacle -- most common
    ("truck",           (  0,   0,  70)), # dynamic obstacle
    ("bus",             (  0,  60, 100)), # dynamic obstacle
    ("train",           (  0,  80, 100)), # dynamic obstacle
    ("motorcycle",      (  0,   0, 230)), # dynamic obstacle
    ("bicycle",         (119,  11,  32)), # dynamic obstacle
]

CLASS_NAMES  = [c[0] for c in CLASSES]
CLASS_COLORS = np.array([c[1] for c in CLASSES], dtype=np.uint8)  # shape (19, 3)
N_CLASSES    = len(CLASSES)


def class_index_map_to_color_image(class_map):
    """
    Convert a (H, W) array of class indices (0-18) into an (H, W, 3) RGB image
    using the Cityscapes colour palette.

    This is purely for visualisation -- the actual model output is integers.
    """
    color_image = CLASS_COLORS[class_map]   # numpy advanced indexing: (H,W) -> (H,W,3)
    return color_image


def blend_overlay(rgb_array, color_map, alpha=0.55):
    """
    Blend the segmentation colour map onto the RGB image.
    alpha=0.55 means 55% segmentation, 45% original image.
    This lets you see both the scene and the labels at once.
    """
    rgb_float   = rgb_array.astype(np.float32)
    color_float = color_map.astype(np.float32)
    blended     = alpha * color_float + (1 - alpha) * rgb_float
    return blended.astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def find_frames(root, n):
    images = sorted(glob.glob(os.path.join(root, "image", "*.png")))[:n]
    if not images:
        raise FileNotFoundError(f"No PNG files found in {root}/image/")
    print(f"Found {len(images)} frames.")
    return images


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────

def load_model():
    """
    Load Mask2Former-Swin-Tiny finetuned on Cityscapes from HuggingFace (~110 MB).

    We use the lower-level API (processor + model) instead of pipeline()
    because it gives us direct access to the outputs, which is more educational.

    The processor handles resizing and normalising the input image.
    The model outputs raw predictions which the processor then post-processes
    into a clean (H, W) class map at whatever target size we ask for.
    """
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    model_name = "facebook/mask2former-swin-tiny-cityscapes-semantic"
    print(f"Loading: {model_name}  (~110 MB, cached after first run)")

    processor = AutoImageProcessor.from_pretrained(model_name)
    model     = Mask2FormerForUniversalSegmentation.from_pretrained(model_name)
    model.eval()   # inference mode: disables dropout, uses running batch norm stats

    return processor, model


def run_segmentation(processor, model, rgb_pil):
    """
    Run segmentation on one image. Returns a (H, W) int32 array of class indices.

    Step by step:
    1. Processor resizes + normalises the image into a tensor.
    2. Model runs a forward pass and produces raw predictions.
    3. post_process_semantic_segmentation converts predictions to a
       class label map at the requested target size -- no manual upsampling needed.
    """
    original_height, original_width = np.array(rgb_pil).shape[:2]

    # Step 1: preprocess
    inputs = processor(images=rgb_pil, return_tensors="pt")

    # Step 2: forward pass (no gradient needed at inference time)
    with torch.no_grad():
        outputs = model(**inputs)

    # Step 3: post-process into a (H, W) class index map
    class_map = processor.post_process_semantic_segmentation(
        outputs,
        target_sizes=[(original_height, original_width)],
    )[0]
    # shape: (H, W) -- values 0 to 18 (Cityscapes class indices)

    return class_map.numpy().astype(np.int32)


def class_distribution(class_map):
    """
    Return percentage of pixels belonging to each class.
    Only returns classes that are actually present.
    """
    total = class_map.size
    dist  = {}
    for i, (name, _) in enumerate(CLASSES):
        count = np.sum(class_map == i)
        if count > 0:
            dist[name] = 100.0 * count / total
    return dict(sorted(dist.items(), key=lambda x: -x[1]))  # sorted by prevalence


# ─────────────────────────────────────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────────────────────────────────────

def fig_01_what_is_segmentation():
    """
    A conceptual figure comparing regression (depth) vs classification (segmentation).
    No actual image data needed -- pure explanation.
    """
    print("\n[Figure 1] Drawing concept: regression vs classification...")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Figure 1: Depth estimation vs Semantic segmentation -- two different output types",
        fontsize=12, fontweight="bold",
    )

    # ── left: regression (depth) ──
    ax = axes[0]
    example_depths = np.array([[3.2, 5.1, 8.4], [4.0, 6.7, 12.1], [2.8, 4.5, 9.9]])
    im = ax.imshow(example_depths, cmap="magma_r", vmin=0, vmax=15)
    plt.colorbar(im, ax=ax, label="metres")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{example_depths[i,j]:.1f} m",
                    ha="center", va="center", fontsize=13, color="white", fontweight="bold")
    ax.set_title(
        "REGRESSION task: Depth estimation\n"
        "Output = one FLOAT per pixel (distance in metres)\n"
        "Infinite possible values, ordered (5 m > 3 m)",
        fontsize=10,
    )
    ax.set_xticks([]); ax.set_yticks([])

    # ── right: classification (segmentation) ──
    ax2 = axes[1]
    example_classes = np.array([[0, 0, 10], [0, 0, 13], [13, 13, 13]])
    colors_small = CLASS_COLORS[example_classes]
    ax2.imshow(colors_small)
    labels_small = [[CLASS_NAMES[v] for v in row] for row in example_classes]
    for i in range(3):
        for j in range(3):
            ax2.text(j, i, labels_small[i][j],
                     ha="center", va="center", fontsize=11, color="white", fontweight="bold",
                     bbox=dict(facecolor="black", alpha=0.4, boxstyle="round,pad=0.2"))
    ax2.set_title(
        "CLASSIFICATION task: Semantic segmentation\n"
        "Output = one INT per pixel (class index 0-18)\n"
        "Finite possible values, unordered (road ≠ car, neither > the other)",
        fontsize=10,
    )
    ax2.set_xticks([]); ax2.set_yticks([])

    fig.tight_layout()
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    path = os.path.join(OUTPUT_FOLDER, "fig_01_regression_vs_classification.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def fig_02_segmentation_output(rgb_pil, class_map, frame_idx):
    """
    Three-panel figure: RGB, segmentation mask, blended overlay.
    """
    print(f"\n[Figure 2] Visualising segmentation output for frame {frame_idx}...")

    rgb_array  = np.array(rgb_pil)
    color_map  = class_index_map_to_color_image(class_map)
    overlay    = blend_overlay(rgb_array, color_map)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        f"Figure 2: Segmentation output  (frame {frame_idx})\n"
        "SegFormer-B0 trained on Cityscapes, applied to KITTI",
        fontsize=12, fontweight="bold",
    )

    axes[0].imshow(rgb_pil)
    axes[0].set_title("Input: RGB image", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(color_map)
    axes[1].set_title(
        "Segmentation mask\n"
        "Each colour = one class (see legend below)",
        fontsize=10,
    )
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(
        "Blended overlay (55% mask + 45% RGB)\n"
        "Easier to see which object got which label",
        fontsize=10,
    )
    axes[2].axis("off")

    # Legend: only show classes present in this frame
    present_classes = np.unique(class_map)
    patches = [
        mpatches.Patch(
            color=np.array(CLASSES[i][1]) / 255.0,
            label=CLASSES[i][0],
        )
        for i in present_classes
    ]
    fig.legend(
        handles=patches, loc="lower center", ncol=min(len(patches), 8),
        fontsize=8, framealpha=0.8,
        title="Classes present in this frame",
    )

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    path = os.path.join(OUTPUT_FOLDER, f"fig_02_output_frame{frame_idx:02d}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def fig_03_class_distribution(class_map, frame_idx):
    """
    Horizontal bar chart showing what percentage of the image each class covers.
    """
    print(f"[Figure 3] Plotting class distribution for frame {frame_idx}...")

    dist = class_distribution(class_map)

    labels  = list(dist.keys())
    values  = list(dist.values())
    colors  = [np.array(CLASSES[CLASS_NAMES.index(l)][1]) / 255.0 for l in labels]

    fig, ax = plt.subplots(figsize=(10, max(4, len(labels) * 0.45)))
    bars = ax.barh(labels, values, color=colors, edgecolor="grey", linewidth=0.5)
    ax.set_xlabel("percentage of pixels (%)")
    ax.set_title(
        f"Figure 3: Class distribution in frame {frame_idx}\n"
        "How much of the image belongs to each class",
        fontsize=11, fontweight="bold",
    )
    for bar, val in zip(bars, values):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(values) * 1.15)
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(OUTPUT_FOLDER, f"fig_03_distribution_frame{frame_idx:02d}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def fig_04_miou_explained():
    """
    Explain the mIoU metric visually with a toy example.
    mIoU = mean Intersection over Union across all classes.
    IoU for one class = (pixels correctly labelled as that class) /
                        (pixels labelled OR predicted as that class)
    """
    print("\n[Figure 4] Drawing mIoU explanation...")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(
        "Figure 4: The mIoU metric -- how segmentation accuracy is measured\n"
        "(We cannot compute it here because KITTI depth-selection has no seg ground truth)",
        fontsize=11, fontweight="bold",
    )

    # A tiny 6x6 grid showing ground truth vs prediction for one class ("car")
    gt   = np.array([
        [0,0,0,0,0,0],
        [0,1,1,1,0,0],
        [0,1,1,1,0,0],
        [0,1,1,1,0,0],
        [0,0,0,0,0,0],
        [0,0,0,0,0,0],
    ])
    pred = np.array([
        [0,0,0,0,0,0],
        [0,0,1,1,1,0],
        [0,1,1,1,1,0],
        [0,1,1,1,0,0],
        [0,0,1,0,0,0],
        [0,0,0,0,0,0],
    ])
    intersection = gt & pred      # pixels both gt=car AND pred=car  (TRUE POSITIVE)
    union        = gt | pred      # pixels gt=car OR pred=car

    iou = intersection.sum() / union.sum()

    cmap_gt    = plt.cm.Blues
    cmap_pred  = plt.cm.Oranges
    cmap_inter = plt.cm.Greens

    for ax, data, cmap, title in [
        (axes[0], gt,           cmap_gt,    f"GROUND TRUTH\n(the correct answer)\ncar pixels = {gt.sum()}"),
        (axes[1], pred,         cmap_pred,  f"PREDICTION\n(what the model said)\ncar pixels = {pred.sum()}"),
        (axes[2], union.astype(float)*0.4 + intersection.astype(float)*0.6,
                  plt.cm.RdYlGn,
                  f"IoU = Intersection / Union\n= {intersection.sum()} / {union.sum()} = {iou:.2f}\n"
                  f"Green = intersection (overlap)\nYellow = union only"),
    ]:
        ax.imshow(data, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        for i in range(6):
            for j in range(6):
                if ax == axes[2]:
                    if intersection[i,j]:
                        ax.text(j, i, "TP", ha="center", va="center", fontsize=7, color="darkgreen", fontweight="bold")
                    elif gt[i,j]:
                        ax.text(j, i, "FN", ha="center", va="center", fontsize=7, color="navy")
                    elif pred[i,j]:
                        ax.text(j, i, "FP", ha="center", va="center", fontsize=7, color="darkred")

    fig.text(
        0.5, 0.01,
        "mIoU = average IoU across all 19 classes.  "
        "SegFormer-B0 achieves mIoU ~76% on the Cityscapes validation set.  "
        "TP=true positive  FP=false positive  FN=false negative",
        ha="center", fontsize=9, style="italic",
    )

    fig.tight_layout(rect=[0, 0.07, 1, 1])
    path = os.path.join(OUTPUT_FOLDER, "fig_04_miou_explained.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def fig_05_multi_frame(processor, model, image_paths):
    """
    Run all frames and show how class distribution changes across the sequence.
    """
    print(f"\n[Figure 5] Running {len(image_paths)} frames for class distribution overview...")

    all_distributions = []
    for i, p in enumerate(image_paths):
        rgb  = Image.open(p).convert("RGB")
        cmap = run_segmentation(processor, model, rgb)
        dist = class_distribution(cmap)
        all_distributions.append(dist)
        if (i + 1) % 3 == 0:
            print(f"  {i+1}/{len(image_paths)} frames")

    # Build a matrix: rows=frames, cols=classes (only present ones)
    present = set()
    for d in all_distributions:
        present.update(d.keys())
    present = sorted(present, key=lambda n: CLASS_NAMES.index(n))

    matrix = np.zeros((len(image_paths), len(present)))
    for i, d in enumerate(all_distributions):
        for j, name in enumerate(present):
            matrix[i, j] = d.get(name, 0.0)

    colors = [np.array(CLASSES[CLASS_NAMES.index(n)][1]) / 255.0 for n in present]

    fig, ax = plt.subplots(figsize=(14, 6))
    bottoms = np.zeros(len(image_paths))
    for j, (name, color) in enumerate(zip(present, colors)):
        ax.bar(range(len(image_paths)), matrix[:, j], bottom=bottoms,
               color=color, label=name, edgecolor="none", width=0.85)
        bottoms += matrix[:, j]

    ax.set_xlabel("frame index")
    ax.set_ylabel("percentage of pixels (%)")
    ax.set_title(
        f"Figure 5: Class distribution across {len(image_paths)} frames\n"
        "Each bar = one frame, stacked by class. Shows how scene composition varies.",
        fontsize=11, fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8, ncol=2, framealpha=0.8)
    ax.set_xlim(-0.5, len(image_paths) - 0.5)
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(OUTPUT_FOLDER, "fig_05_multi_frame_distribution.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default=DEFAULT_DATA)
    parser.add_argument("--frames", type=int, default=8,
                        help="frames to process (default 8, CPU takes ~2-3 s each)")
    args = parser.parse_args()

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print("=" * 60)
    print("  Semantic Segmentation -- Educational Script")
    print("  Output folder:", OUTPUT_FOLDER)
    print("=" * 60)

    # Concept figure first -- no model needed
    fig_01_what_is_segmentation()
    fig_04_miou_explained()

    # Load model
    processor, model = load_model()
    print("Model ready.\n")

    # Load frames
    image_paths = find_frames(args.data, args.frames)

    # Detailed analysis of first frame
    print(f"\nDetailed analysis on frame 0: {os.path.basename(image_paths[0])}")
    rgb_pil   = Image.open(image_paths[0]).convert("RGB")
    t0        = time.perf_counter()
    class_map = run_segmentation(processor, model, rgb_pil)
    ms        = (time.perf_counter() - t0) * 1000
    print(f"  Inference: {ms:.0f} ms")

    fig_02_segmentation_output(rgb_pil, class_map, frame_idx=0)
    fig_03_class_distribution(class_map, frame_idx=0)

    dist = class_distribution(class_map)
    print("\n  Class distribution (frame 0):")
    for name, pct in dist.items():
        bar = "#" * int(pct / 2)
        print(f"    {name:<16} {pct:5.1f}%  {bar}")

    # Multi-frame overview
    fig_05_multi_frame(processor, model, image_paths)

    print("\n" + "=" * 60)
    print("  All figures saved to:", OUTPUT_FOLDER)
    print("  Read them in order: fig_01 (concept) -> fig_04 (mIoU) -> fig_02/03 (output).")
    print("=" * 60)


if __name__ == "__main__":
    main()
