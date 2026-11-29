"""
cityscapes.py -- Cityscapes frames with fine segmentation ground truth (for mIoU and occupancy).

Expected layout (leftImg8bit_trainvaltest.zip, gtFine_trainvaltest.zip, camera_trainvaltest.zip):
    <root>/leftImg8bit/val/frankfurt/frankfurt_000000_000294_leftImg8bit.png
    <root>/gtFine/val/frankfurt/frankfurt_000000_000294_gtFine_labelIds.png
    <root>/camera/val/frankfurt/frankfurt_000000_000294_camera.json      (optional)
    <root>/leftImg8bit_sequence/val/...                                   (optional)

The frames are single snapshots from different drives, not a video. If the optional
leftImg8bit_sequence package is present, the frame just before each annotated one is
used as the previous image, so emulated events (R1) work too.
"""

import glob
import json
import os

import numpy as np
from PIL import Image

from sensors.base import Camera, Frame, FrameSource

FPS = 17.0

# Cityscapes labelId -> trainId (19 evaluation classes, 255 = ignored)
LABEL_TO_TRAIN = np.full(256, 255, np.uint8)
for label_id, train_id in {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9,
                           23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17,
                           33: 18}.items():
    LABEL_TO_TRAIN[label_id] = train_id


class CityscapesSource(FrameSource):
    fps = FPS
    is_video = False
    gt_kinds = ("seg",)

    def __init__(self, root, split="val", city=None, hood_rows=200, max_frames=None):
        super().__init__(max_frames)
        self.root = root
        self.split = split
        pattern = os.path.join(root, "leftImg8bit", split, city or "*", "*_leftImg8bit.png")
        self.images = sorted(glob.glob(pattern))
        if not self.images:
            raise FileNotFoundError(f"No Cityscapes images match {pattern}. See datasets/README.md.")
        self.name = f"cityscapes_{split}" + (f"_{city}" if city else "")
        self.hood_rows = hood_rows
        self._n = len(self.images)

    def _paths(self, img):
        city = os.path.basename(os.path.dirname(img))
        stem = os.path.basename(img).replace("_leftImg8bit.png", "")
        gt = os.path.join(self.root, "gtFine", self.split, city, stem + "_gtFine_labelIds.png")
        cam = os.path.join(self.root, "camera", self.split, city, stem + "_camera.json")
        c, seq, fr = stem.rsplit("_", 2)
        prev = os.path.join(self.root, "leftImg8bit_sequence", self.split, city,
                            f"{c}_{seq}_{int(fr) - 1:06d}_leftImg8bit.png")
        return gt, cam, prev

    def _camera(self, cam_json, shape):
        H, W = shape
        hood = int(round(self.hood_rows * H / 1024))
        if os.path.exists(cam_json):
            with open(cam_json) as f:
                c = json.load(f)
            i, e = c["intrinsic"], c["extrinsic"]
            K = np.array([[i["fx"], 0, i["u0"]], [0, i["fy"], i["v0"]], [0, 0, 1]], np.float64)
            return Camera(K, (H, W), float(e["z"]), float(e.get("pitch", 0.0)), hood)
        # typical Cityscapes values when the camera package is missing
        K = np.array([[2262.5, 0, 1096.98], [0, 2265.3, 513.14], [0, 0, 1]], np.float64)
        K[:2] *= W / 2048
        return Camera(K, (H, W), 1.22, 0.038, hood)

    def _load(self, i):
        img = self.images[i]
        gt_path, cam_path, prev_path = self._paths(img)
        rgb = np.asarray(Image.open(img).convert("RGB"))
        gt = {}
        if os.path.exists(gt_path):
            gt["seg"] = LABEL_TO_TRAIN[np.asarray(Image.open(gt_path))]
        prev = np.asarray(Image.open(prev_path).convert("RGB")) if os.path.exists(prev_path) else None
        t = i / self.fps
        return Frame(i, t, rgb, self._camera(cam_path, rgb.shape[:2]), gt,
                     prev_rgb=prev, prev_t=t - 1 / FPS if prev is not None else None,
                     name=os.path.basename(img))
