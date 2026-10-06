#!/usr/bin/env python3
"""
Introduction to monocular depth estimation on the KITTI dataset.

WHAT IS DEPTH ESTIMATION?
    Given a single RGB photograph, predict the distance (in metres) from the
    camera to every pixel in the scene. This is called "monocular" depth
    because it uses only one camera -- no stereo rig, no LiDAR at inference time.

    The hard part: a flat photograph throws away all distance information.
    A ball 1 m away and the same ball 10 m away can produce identical pixel
    values if the far ball is 10x bigger. The model must learn depth cues from
    texture gradients, relative object sizes, perspective lines, and so on.

WHAT IS KITTI?
    A dataset of driving scenes recorded in Karlsruhe, Germany. A camera
    mounted on a car captures RGB images at 1242x375 pixels. A spinning LiDAR
    (Velodyne HDL-64E) on the same car measures exact distances to a sparse
    set of 3D points in the scene. The LiDAR points are projected onto the
    image plane so each one becomes a (row, col, depth_in_metres) triplet.
    We call these projected points the "ground truth depth" -- they are what
    the model should ideally predict.

    Important: the ground truth is SPARSE. Only about 5% of pixels have a
    LiDAR measurement. The rest of the image has no label. We only evaluate
    accuracy on the pixels that DO have a label.

WHAT MODEL ARE WE USING?
    Depth Anything V2 Small (metric outdoor variant). It was trained on a
    large mix of datasets and outputs metric depth in metres directly.
    "Small" means it has about 25 million parameters -- large by embedded
    standards but compact for a deep learning model.

    We download it automatically from HuggingFace on first run (~99 MB).

HOW TO RUN:
    pip install torch transformers pillow numpy matplotlib
    python depth/learn_depth_kitti.py
    python depth/learn_depth_kitti.py --frames 50
"""

import argparse
import glob
import os
import time

import matplotlib
matplotlib.use("Agg")   # write PNG files instead of opening a window
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder
DEFAULT_DATA = os.path.join(ROOT, "data", "depth_selection", "val_selection_cropped")
OUTPUT_FOLDER = os.path.join(ROOT, "output", "learn_depth_kitti")


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

# KITTI depth evaluation uses a maximum distance of 80 m.
# Points beyond this are ignored when computing metrics -- LiDAR is unreliable
# at very long range and there are almost no such points in the dataset anyway.
MAX_EVALUATION_DEPTH_METRES = 80.0

# A depth value of exactly 0 in the ground-truth PNG means "no measurement".
# We use a tiny positive threshold instead of exactly 0 to avoid divide-by-zero.
MIN_VALID_DEPTH_METRES = 1e-3


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: LOADING THE KITTI DATA
# ─────────────────────────────────────────────────────────────────────────────

def find_kitti_frames(dataset_root_folder):
    """
    Return a list of (image_path, ground_truth_depth_path) pairs.

    The KITTI depth-selection folder has this structure:
        val_selection_cropped/
            image/                    <-- RGB photographs (PNG)
            groundtruth_depth/        <-- sparse LiDAR projected onto image plane (PNG)
            velodyne_raw/             <-- raw LiDAR scan before accumulation (PNG)
            intrinsics/               <-- camera calibration (3x3 matrix in a .txt file)

    We only need image/ and groundtruth_depth/ for basic depth estimation.
    The filenames share a common timestamp ID so we can match them reliably.
    """
    image_paths = sorted(glob.glob(os.path.join(dataset_root_folder, "image", "*.png")))

    if len(image_paths) == 0:
        raise FileNotFoundError(
            f"No PNG files found in {dataset_root_folder}/image/\n"
            f"Check that --data points to the val_selection_cropped folder."
        )

    frame_pairs = []
    for image_path in image_paths:
        filename = os.path.basename(image_path)
        gt_filename = filename.replace("_sync_image_", "_sync_groundtruth_depth_")
        ground_truth_path = os.path.join(dataset_root_folder, "groundtruth_depth", gt_filename)

        if not os.path.exists(ground_truth_path):
            raise FileNotFoundError(
                f"Found image {filename} but no matching ground truth depth file.\n"
                f"Expected: {ground_truth_path}"
            )

        frame_pairs.append((image_path, ground_truth_path))

    print(f"Found {len(frame_pairs)} frames in {dataset_root_folder}")
    return frame_pairs


def load_ground_truth_depth(png_path):
    """
    Load a KITTI ground-truth depth PNG and convert it to a float32 array in metres.

    KITTI stores depth as a 16-bit unsigned integer PNG. The actual depth in
    metres is stored as (integer value / 256). This encoding gives 1/256 m
    (~4 mm) precision and a maximum range of 65535/256 = 255.99 m.

    Pixels with value 0 have no LiDAR measurement and should be ignored.

    Returns:
        depth_map: float32 numpy array, shape (H, W), values in metres.
                   0.0 means no measurement at that pixel.
    """
    raw_uint16 = np.array(Image.open(png_path), dtype=np.float32)
    depth_in_metres = raw_uint16 / 256.0
    return depth_in_metres


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: RUNNING THE DEPTH MODEL
# ─────────────────────────────────────────────────────────────────────────────

def load_depth_model(device):
    """
    Download (on first run) and load the Depth Anything V2 Small model.

    We use the HuggingFace `pipeline` API which handles:
      - Resizing the input image to whatever resolution the model was trained on
      - Normalising pixel values (mean subtraction, std division)
      - Running the forward pass through all 25M model parameters
      - Returning the output depth map

    `device=0` means use GPU 0. `device=-1` means use CPU.
    CPU inference is much slower (~3 s/frame vs ~50 ms/frame on a modern GPU).
    """
    from transformers import pipeline as hf_pipeline

    model_name = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
    print(f"Loading model: {model_name}")
    print("(Downloading ~99 MB on first run, cached afterwards)")

    depth_pipeline = hf_pipeline(
        task="depth-estimation",
        model=model_name,
        device=device,
    )
    return depth_pipeline


def predict_depth(depth_pipeline, rgb_image_pil, ground_truth_shape):
    """
    Run the model on one RGB image and return a depth map the same size as the
    ground truth.

    The model internally resizes the image (e.g. to 518x518), runs inference,
    then outputs a depth map at that internal resolution. We then resize it
    back to match the ground truth using bilinear interpolation.

    Args:
        rgb_image_pil:     PIL Image, the input photograph.
        ground_truth_shape: (H, W) tuple -- the target output resolution.

    Returns:
        predicted_depth_map: float32 numpy array, shape (H, W), metres.
    """
    model_output = depth_pipeline(rgb_image_pil)

    # model_output["predicted_depth"] is a torch tensor at the model's
    # internal resolution. We add batch and channel dimensions so PyTorch's
    # interpolate function can process it, then resize.
    depth_tensor = model_output["predicted_depth"].squeeze().float()
    depth_tensor = depth_tensor.unsqueeze(0).unsqueeze(0)   # shape: (1, 1, H_model, W_model)

    resized_tensor = F.interpolate(
        depth_tensor,
        size=ground_truth_shape,    # resize to (H_gt, W_gt)
        mode="bilinear",
        align_corners=False,
    )

    predicted_depth_map = resized_tensor.squeeze().numpy()   # shape: (H, W)
    return predicted_depth_map


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: MEASURING ACCURACY -- THE THREE STANDARD KITTI DEPTH METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_depth_metrics(predicted_depth_map, ground_truth_depth):
    """
    Compute the three standard metrics used in KITTI depth papers.

    We only evaluate on pixels that have a valid LiDAR measurement.

    THE THREE METRICS:

    1. AbsRel (Absolute Relative Error)
       Formula: mean( |pred - gt| / gt )
       What it measures: average percentage error, independent of distance.
         A 1 m error at 10 m = 10%. A 1 m error at 5 m = 20%.
       Lower is better. Good models: < 0.10 (10%).

    2. RMSE (Root Mean Square Error)
       Formula: sqrt( mean( (pred - gt)^2 ) )
       What it measures: average absolute error in metres. Because of the
         square, large errors are penalised heavily. A few very wrong pixels
         can dominate this number.
       Lower is better. Unit: metres.

    3. delta1 (Threshold Accuracy, also written d1 or delta < 1.25)
       Formula: fraction of pixels where max(pred/gt, gt/pred) < 1.25
       What it measures: what percentage of pixels are within 25% of the
         ground truth, regardless of direction. 1.25 = 25% threshold.
         max(pred/gt, gt/pred) is always >= 1.0, so it does not matter
         whether we over-estimate or under-estimate.
       Higher is better. Good models: > 0.85 (85% of pixels within 25%).

    Returns a dict with keys "absrel", "rmse", "delta1".
    """
    # Build a mask of pixels that have a valid ground-truth measurement
    valid_pixel_mask = (
        (ground_truth_depth > MIN_VALID_DEPTH_METRES) &
        (ground_truth_depth < MAX_EVALUATION_DEPTH_METRES)
    )

    # Extract only the valid pixels from both maps into 1D arrays
    predicted_values   = np.clip(predicted_depth_map[valid_pixel_mask], MIN_VALID_DEPTH_METRES, MAX_EVALUATION_DEPTH_METRES)
    ground_truth_values = ground_truth_depth[valid_pixel_mask]

    # AbsRel: |pred - gt| / gt, then average
    absrel = float(np.mean(np.abs(predicted_values - ground_truth_values) / ground_truth_values))

    # RMSE: sqrt of mean squared error
    rmse = float(np.sqrt(np.mean((predicted_values - ground_truth_values) ** 2)))

    # delta1: ratio test -- always >= 1.0, ask if it is < 1.25
    accuracy_ratio = np.maximum(
        predicted_values / ground_truth_values,
        ground_truth_values / predicted_values,
    )
    delta1 = float(np.mean(accuracy_ratio < 1.25))

    return {"absrel": absrel, "rmse": rmse, "delta1": delta1}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def save_visualisation(
    frame_index,
    rgb_image_pil,
    predicted_depth_map,
    ground_truth_depth,
    metrics,
    output_folder,
):
    """
    Save a 3-panel figure: RGB image, predicted depth, ground-truth depth.

    Depth maps are displayed with the "magma" colormap: dark = close, bright = far.
    The ground-truth is sparse (only ~5% of pixels have values), so it looks
    like a dotted overlay rather than a solid image.
    """
    os.makedirs(output_folder, exist_ok=True)

    figure, axes = plt.subplots(3, 1, figsize=(12, 10))

    # Panel 1: the input RGB image
    axes[0].imshow(rgb_image_pil)
    axes[0].set_title("Input: RGB image from KITTI driving sequence", fontsize=10)

    # Panel 2: the model's predicted depth (dense -- every pixel has a value)
    depth_display = axes[1].imshow(
        predicted_depth_map,
        cmap="magma_r",   # dark = near, bright = far
        vmin=0,
        vmax=50,          # clip at 50 m for better colour contrast
    )
    plt.colorbar(depth_display, ax=axes[1], label="depth (metres)", fraction=0.02)
    axes[1].set_title(
        f"Predicted depth  |  AbsRel={metrics['absrel']:.3f}  "
        f"RMSE={metrics['rmse']:.2f} m  delta1={metrics['delta1']:.3f}",
        fontsize=10,
    )

    # Panel 3: the sparse LiDAR ground truth
    # Pixels with no measurement are NaN so matplotlib shows them as white
    ground_truth_for_display = np.where(ground_truth_depth > MIN_VALID_DEPTH_METRES, ground_truth_depth, np.nan)
    gt_display = axes[2].imshow(
        ground_truth_for_display,
        cmap="magma_r",
        vmin=0,
        vmax=50,
    )
    plt.colorbar(gt_display, ax=axes[2], label="depth (metres)", fraction=0.02)
    axes[2].set_title(
        "Ground truth: sparse LiDAR points projected onto image plane (~5% of pixels)",
        fontsize=10,
    )

    for axis in axes:
        axis.axis("off")

    figure.tight_layout()
    output_path = os.path.join(output_folder, f"depth_example_{frame_index:03d}.png")
    figure.savefig(output_path, dpi=110, bbox_inches="tight")
    plt.close(figure)
    print(f"  Saved visualisation: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN: WIRE EVERYTHING TOGETHER
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Introductory depth estimation on KITTI."
    )
    parser.add_argument(
        "--data",
        default=DEFAULT_DATA,
        help="Path to val_selection_cropped (the folder with image/, groundtruth_depth/, ...)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=20,
        help="How many frames to process (max 1000). Start with 10-20 to check it works.",
    )
    parser.add_argument(
        "--visualise",
        type=int,
        default=5,
        help="Save this many example figures to output/learn_depth_kitti/.",
    )
    args = parser.parse_args()

    # ── device selection ──────────────────────────────────────────────────────
    # PyTorch can run on CPU or GPU. On GPU, inference is ~60x faster.
    # torch.cuda.is_available() returns True only if you have an NVIDIA GPU
    # with CUDA drivers installed.
    if torch.cuda.is_available():
        device = 0
        print("GPU detected -- using CUDA for inference.")
    else:
        device = -1
        print("No GPU detected -- using CPU. Expect ~3 s per frame.")

    # ── load data ─────────────────────────────────────────────────────────────
    all_frame_pairs = find_kitti_frames(args.data)
    selected_frames = all_frame_pairs[: args.frames]
    print(f"Processing {len(selected_frames)} of {len(all_frame_pairs)} available frames.\n")

    # ── load model ────────────────────────────────────────────────────────────
    depth_pipeline = load_depth_model(device)
    print("Model ready.\n")

    # ── process frames ────────────────────────────────────────────────────────
    all_metrics = []
    inference_times_seconds = []

    for frame_index, (image_path, ground_truth_path) in enumerate(selected_frames):

        # Load the RGB image as a PIL Image (the format the model expects)
        rgb_image = Image.open(image_path).convert("RGB")

        # Load the ground-truth depth map
        ground_truth_depth = load_ground_truth_depth(ground_truth_path)

        # Run the model and time it
        start_time = time.perf_counter()
        predicted_depth = predict_depth(depth_pipeline, rgb_image, ground_truth_depth.shape)
        elapsed_seconds = time.perf_counter() - start_time
        inference_times_seconds.append(elapsed_seconds)

        # Compute accuracy
        frame_metrics = compute_depth_metrics(predicted_depth, ground_truth_depth)
        all_metrics.append(frame_metrics)

        # Save a visualisation for the first few frames
        if frame_index < args.visualise:
            save_visualisation(
                frame_index,
                rgb_image,
                predicted_depth,
                ground_truth_depth,
                frame_metrics,
                output_folder=OUTPUT_FOLDER,
            )

        # Progress update every 5 frames
        if (frame_index + 1) % 5 == 0 or frame_index == 0:
            print(
                f"Frame {frame_index + 1:>4}/{len(selected_frames)}  |  "
                f"AbsRel={frame_metrics['absrel']:.3f}  "
                f"RMSE={frame_metrics['rmse']:.2f} m  "
                f"delta1={frame_metrics['delta1']:.3f}  |  "
                f"{elapsed_seconds * 1000:.0f} ms"
            )

    # ── final results ─────────────────────────────────────────────────────────
    mean_absrel = np.mean([m["absrel"]  for m in all_metrics])
    mean_rmse   = np.mean([m["rmse"]   for m in all_metrics])
    mean_delta1 = np.mean([m["delta1"] for m in all_metrics])
    median_inference_ms = np.median(inference_times_seconds) * 1000

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Frames evaluated : {len(all_metrics)}")
    print(f"")
    print(f"AbsRel           : {mean_absrel:.4f}  (lower is better)")
    print(f"  -> on average the model is {mean_absrel * 100:.1f}% off from the true depth")
    print(f"")
    print(f"RMSE             : {mean_rmse:.3f} m  (lower is better)")
    print(f"  -> average absolute error is {mean_rmse:.2f} metres")
    print(f"")
    print(f"delta1           : {mean_delta1:.4f}  (higher is better)")
    print(f"  -> {mean_delta1 * 100:.1f}% of pixels are within 25% of the true depth")
    print(f"")
    print(f"Inference time   : {median_inference_ms:.0f} ms/frame median  "
          f"({'GPU' if device == 0 else 'CPU'})")
    print(f"  -> at 10 Hz you need <= 100 ms; current: {median_inference_ms:.0f} ms")
    print("=" * 60)

    if args.visualise > 0:
        print(f"\nExample figures saved to: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
