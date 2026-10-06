#!/usr/bin/env python3
"""
Weekend starter for the smart-sensor-node thesis (node track).

Runs a pretrained monocular depth model on the KITTI depth-selection
validation set and answers four early questions:
  1. How accurate is a good depth model on KITTI (AbsRel, RMSE, delta1)?
  2. What does limiting the OUTPUT resolution to MCU-like grids
     (48x48, 64x64, ...) and 8-bit quantisation cost?            -> RQ1 / H3
  3. How many zones of an emulated 8x8 ToF sensor (VL53L5CX-like, 45 deg FoV)
     actually see something within 4 m, and does using them for scale help? -> H1
  4. How close is a 16-sector "obstacle list" to the ground truth, and how
     many bytes does each representation cost on the link?        -> RQ2 / H2

Data: KITTI "depth selection" set (data_depth_selection.zip from the KITTI
depth benchmark page), folder depth_selection/val_selection_cropped with
subfolders image/, groundtruth_depth/, velodyne_raw/, intrinsics/.

Usage:
  pip install torch transformers pillow numpy matplotlib
  python depth/kitti_depth_weekend.py --n 200

Note: this script was written without access to the dataset or the model
weights, so expect to fix small things on the first run.
"""
import argparse
import glob
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder
DEFAULT_DATA = os.path.join(ROOT, "data", "depth_selection", "val_selection_cropped")
OUTPUT_FOLDER = os.path.join(ROOT, "output", "kitti_depth_weekend")

MAX_DEPTH = 80.0  # standard KITTI evaluation cap (m)


# ---------------------------------------------------------------- data
def list_frames(root):
    folders = ["image", "groundtruth_depth", "velodyne_raw", "intrinsics"]
    exts = ["png", "png", "png", "txt"]
    lists = [sorted(glob.glob(os.path.join(root, f, f"*.{e}"))) for f, e in zip(folders, exts)]
    n = len(lists[0])
    assert n > 0 and all(len(l) == n for l in lists), "check --data: expected 4 subfolders with equal file counts"
    pat = re.compile(r"(\d{4}_\d\d_\d\d_drive_\d{4})_sync_.*?(\d{10})_image_0[23]")
    for paths in zip(*lists):
        keys = {pat.search(os.path.basename(p)).groups() for p in paths}
        assert len(keys) == 1, f"frame mismatch: {paths}"
    return list(zip(*lists))


def load_depth_png(path):
    # KITTI depth PNGs: uint16, depth in metres = value / 256, 0 = no measurement
    return np.asarray(Image.open(path), dtype=np.float32) / 256.0


def load_K(path):
    return np.loadtxt(path).reshape(3, 3)


# ---------------------------------------------------------------- metrics
def depth_metrics(pred, gt):
    m = (gt > 1e-3) & (gt < MAX_DEPTH)
    p = np.clip(pred[m], 1e-3, MAX_DEPTH)
    g = gt[m]
    thr = np.maximum(p / g, g / p)
    return {
        "absrel": float(np.mean(np.abs(p - g) / g)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "d1": float(np.mean(thr < 1.25)),
    }


# ---------------------------------------------------------------- node-side transforms
def at_resolution(depth, h, w):
    """Area-downsample to an MCU-sized output grid, then nearest-upsample back for evaluation."""
    t = torch.from_numpy(depth)[None, None]
    small = F.interpolate(t, size=(h, w), mode="area")
    back = F.interpolate(small, size=depth.shape, mode="nearest")
    return back[0, 0].numpy()


def quantise_uint8(depth, max_depth=MAX_DEPTH):
    """Linear 8-bit depth (0..80 m, about 0.31 m per step), as a node could send it."""
    q = np.round(np.clip(depth, 0, max_depth) / max_depth * 255)
    return (q / 255 * max_depth).astype(np.float32)


def emulate_tof(lidar, K, fov_deg=45.0, zones=8, max_range=4.0):
    """8x8 zone ToF from projected LiDAR: median depth per zone, 0 if the zone is beyond max_range."""
    H, W = lidar.shape
    half = K[0, 0] * np.tan(np.radians(fov_deg / 2))
    x0, x1 = int(max(0, K[0, 2] - half)), int(min(W, K[0, 2] + half))
    y0, y1 = int(max(0, K[1, 2] - half)), int(min(H, K[1, 2] + half))  # KITTI crop clips vertical FoV
    xs = np.linspace(x0, x1, zones + 1).astype(int)
    ys = np.linspace(y0, y1, zones + 1).astype(int)
    tof = np.zeros((zones, zones), np.float32)
    for i in range(zones):
        for j in range(zones):
            z = lidar[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            z = z[z > 0]
            # a real zone reports one distance; it is invalid when the target is out of range
            if z.size >= 3 and np.median(z) <= max_range:
                tof[i, j] = np.median(z)
    return tof, xs, ys


def tof_scale(pred, tof, xs, ys):
    """Global scale from valid ToF zones. Returns (scale, n_valid_zones)."""
    ratios = []
    for i in range(tof.shape[0]):
        for j in range(tof.shape[1]):
            if tof[i, j] > 0:
                p = np.median(pred[ys[i]:ys[i + 1], xs[j]:xs[j + 1]])
                if p > 1e-3:
                    ratios.append(tof[i, j] / p)
    return (float(np.median(ratios)), len(ratios)) if ratios else (1.0, 0)


def obstacle_list(depth, K, half_width=1.5, cam_height=1.65, min_h=0.3, max_h=2.5, max_z=40.0, sectors=16):
    """Nearest obstacle per lateral sector in a 3 m wide driving corridor (robust 5th percentile)."""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]  # camera y points down
    height = cam_height - y
    m = (z > 0) & (np.abs(x) < half_width) & (height > min_h) & (height < max_h) & (z < max_z)
    edges = np.linspace(-half_width, half_width, sectors + 1)
    idx = np.clip(np.digitize(x[m], edges) - 1, 0, sectors - 1)
    zz = z[m]
    out = np.full(sectors, max_z, np.float32)
    for s in range(sectors):
        sel = zz[idx == s]
        if sel.size >= 5:
            out[s] = np.percentile(sel, 5)
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA, help="path to val_selection_cropped")
    ap.add_argument("--n", type=int, default=200, help="number of frames (1000 available)")
    ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
                    help="Hugging Face depth model; must output METRIC depth")
    ap.add_argument("--tof-range", type=float, default=4.0, help="emulated ToF max range (m)")
    ap.add_argument("--viz", type=int, default=5, help="save this many example figures")
    args = ap.parse_args()

    from transformers import pipeline
    device = 0 if torch.cuda.is_available() else -1
    pipe = pipeline("depth-estimation", model=args.model, device=device)

    frames = list_frames(args.data)[: args.n]
    grids = [(48, 48), (64, 64), (48, 160), (96, 320)]
    res = {k: [] for k in ["full", "median_oracle", "tof_4m", "tof_20m"] +
           [f"{h}x{w}" for h, w in grids] + ["64x64_uint8"]}
    zones_4m, zones_20m, obst_err, times = [], [], [], []

    for k, (ip, gp, vp, kp) in enumerate(frames):
        img = Image.open(ip).convert("RGB")
        gt, lidar, K = load_depth_png(gp), load_depth_png(vp), load_K(kp)

        t0 = time.perf_counter()
        out = pipe(img)
        times.append(time.perf_counter() - t0)
        pred = out["predicted_depth"].squeeze().float()
        pred = F.interpolate(pred[None, None], size=gt.shape, mode="bilinear", align_corners=False)[0, 0].numpy()

        res["full"].append(depth_metrics(pred, gt))
        m = (gt > 1e-3) & (gt < MAX_DEPTH)
        res["median_oracle"].append(depth_metrics(pred * np.median(gt[m]) / np.median(pred[m]), gt))

        for rng, key, store in [(args.tof_range, "tof_4m", zones_4m), (20.0, "tof_20m", zones_20m)]:
            tof, xs, ys = emulate_tof(lidar, K, max_range=rng)
            s, nz = tof_scale(pred, tof, xs, ys)
            store.append(nz)
            res[key].append(depth_metrics(pred * s, gt))

        for h, w in grids:
            res[f"{h}x{w}"].append(depth_metrics(at_resolution(pred, h, w), gt))
        res["64x64_uint8"].append(depth_metrics(quantise_uint8(at_resolution(pred, 64, 64)), gt))

        ob_pred, ob_gt = obstacle_list(pred, K), obstacle_list(gt, K)
        valid = ob_gt < 40.0
        if valid.any():
            obst_err.append(float(np.mean(np.abs(ob_pred[valid] - ob_gt[valid]))))

        if k < args.viz:
            save_figure(k, img, pred, gt, lidar, K, args.tof_range)
        if (k + 1) % 25 == 0:
            print(f"{k + 1}/{len(frames)} frames")

    print("\n=== Depth accuracy (mean over frames) ===")
    print(f"{'variant':<16}{'AbsRel':>8}{'RMSE m':>9}{'d1':>8}")
    for name, rows in res.items():
        a = {m: np.mean([r[m] for r in rows]) for m in ["absrel", "rmse", "d1"]}
        print(f"{name:<16}{a['absrel']:>8.3f}{a['rmse']:>9.2f}{a['d1']:>8.3f}")

    H, W = gt.shape
    print("\n=== ToF emulation (8x8 zones, 45 deg) ===")
    print(f"valid zones within {args.tof_range:.0f} m: mean {np.mean(zones_4m):.1f} of 64, "
          f"frames with none: {np.mean(np.array(zones_4m) == 0):.0%}")
    print(f"valid zones within 20 m: mean {np.mean(zones_20m):.1f} of 64")

    print("\n=== Obstacle list (16 sectors, 3 m corridor) ===")
    print(f"mean nearest-obstacle error: {np.mean(obst_err):.2f} m over {len(obst_err)} frames")

    print("\n=== Bytes per frame on the link ===")
    for name, b in [("raw RGB full crop", H * W * 3), ("depth 64x64 uint16", 64 * 64 * 2),
                    ("depth 64x64 uint8", 64 * 64), ("depth 48x48 uint8", 48 * 48),
                    ("obstacle list 16 x uint16", 16 * 2)]:
        print(f"{name:<28}{b:>10,d} B   ({b * 8 * 10 / 1e6:8.3f} Mbit/s at 10 Hz)")

    print(f"\nmodel time per frame: {np.median(times) * 1000:.0f} ms median "
          f"({'GPU' if device == 0 else 'CPU'}, includes pre/post-processing)")


def save_figure(k, img, pred, gt, lidar, K, tof_range):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tof, xs, ys = emulate_tof(lidar, K, max_range=tof_range)
    fig, ax = plt.subplots(4, 1, figsize=(12, 9))
    ax[0].imshow(img); ax[0].set_title("RGB")
    ax[1].imshow(pred, cmap="magma_r", vmin=0, vmax=40); ax[1].set_title("predicted depth (0-40 m)")
    g = np.where(gt > 0, gt, np.nan)
    ax[2].imshow(g, cmap="magma_r", vmin=0, vmax=40); ax[2].set_title("ground truth (semi-dense)")
    ax[3].imshow(at_resolution(pred, 64, 64), cmap="magma_r", vmin=0, vmax=40)
    for x in xs:
        ax[3].axvline(x, color="cyan", lw=0.5)
    for y in ys:
        ax[3].axhline(y, color="cyan", lw=0.5)
    ax[3].set_title(f"64x64 output + 8x8 ToF grid ({int((tof > 0).sum())} zones valid within {tof_range:.0f} m)")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    fig.savefig(os.path.join(OUTPUT_FOLDER, f"example_{k:03d}.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
