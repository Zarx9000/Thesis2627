#!/usr/bin/env python3
"""
perception.py -- The models the camera node would run, with a disk cache.

    depth : Depth Anything V2 Small, metric outdoor (same model as depth/depth_live.py)
    seg   : SegFormer-B0 Cityscapes (default, fast on CPU) or Mask2Former Swin-T
            (same model as segmentation/seg_live.py)

On a CPU these take seconds per frame, so run_sim.py computes each frame once,
stores it in bev_sim/cache/, and replays the cached outputs in real time.
"""

import os
import time

import numpy as np

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
SEG_MODELS = {
    "segformer":   "nvidia/segformer-b0-finetuned-cityscapes-1024-1024",
    "mask2former": "facebook/mask2former-swin-tiny-cityscapes-semantic",
}


class Perception:
    def __init__(self, seg="segformer"):
        import torch
        from transformers import AutoImageProcessor, pipeline

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading models on {self.device.upper()} (first run downloads them)...")

        self.depth_pipe = pipeline("depth-estimation", model=DEPTH_MODEL, device=self.device)

        name = SEG_MODELS[seg]
        if seg == "mask2former":
            from transformers import Mask2FormerForUniversalSegmentation as SegModel
        else:
            from transformers import AutoModelForSemanticSegmentation as SegModel
        self.seg_proc = AutoImageProcessor.from_pretrained(name)
        self.seg_model = SegModel.from_pretrained(name).to(self.device).eval()
        print("Models ready.\n")

    def depth(self, rgb_pil):
        """Metric depth (m) at the input resolution."""
        import torch.nn.functional as F
        out = self.depth_pipe(rgb_pil)
        t = out["predicted_depth"].squeeze().float()[None, None]
        t = F.interpolate(t, size=(rgb_pil.height, rgb_pil.width), mode="bilinear", align_corners=False)
        return t[0, 0].cpu().numpy()

    def segment(self, rgb_pil):
        """Cityscapes trainId (0..18) per pixel."""
        inputs = self.seg_proc(images=rgb_pil, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.seg_model(**inputs)
        cm = self.seg_proc.post_process_semantic_segmentation(
            outputs, target_sizes=[(rgb_pil.height, rgb_pil.width)]
        )[0]
        return cm.cpu().numpy().astype(np.uint8)


def cache_path(cache_dir, idx):
    return os.path.join(cache_dir, f"{idx:010d}.npz")


def precompute(stream, cache_dir, n, seg="segformer"):
    """Run the models on frames 0..n-1 that are not cached yet."""
    from PIL import Image

    os.makedirs(cache_dir, exist_ok=True)
    todo = [i for i in range(n) if not os.path.exists(cache_path(cache_dir, i))]
    if not todo:
        print(f"All {n} frames cached in {cache_dir}\n")
        return
    print(f"Pass 1: running the models on {len(todo)} frames (cached in {cache_dir})")

    model = Perception(seg)
    t_start = time.perf_counter()
    for k, i in enumerate(todo):
        rgb = Image.fromarray(stream[i].rgb)
        t0 = time.perf_counter()
        depth = model.depth(rgb)
        t1 = time.perf_counter()
        classes = model.segment(rgb)
        t2 = time.perf_counter()
        np.savez_compressed(
            cache_path(cache_dir, i),
            depth=depth.astype(np.float16), classes=classes,
            depth_ms=(t1 - t0) * 1000, seg_ms=(t2 - t1) * 1000,
        )
        done = k + 1
        eta = (time.perf_counter() - t_start) / done * (len(todo) - done)
        print(f"  frame {i + 1:>4}/{n}   depth {(t1 - t0) * 1000:5.0f} ms   "
              f"seg {(t2 - t1) * 1000:5.0f} ms   ETA {eta / 60:4.1f} min")
    print()


def load_cached(cache_dir, idx):
    with np.load(cache_path(cache_dir, idx)) as f:
        return {
            "depth": f["depth"].astype(np.float32),
            "classes": f["classes"],
            "depth_ms": float(f["depth_ms"]),
            "seg_ms": float(f["seg_ms"]),
        }
