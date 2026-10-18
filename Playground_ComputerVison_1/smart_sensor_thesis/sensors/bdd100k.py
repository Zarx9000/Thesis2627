"""
bdd100k.py -- BDD100K images with 2D box ground truth (for detection mAP).

Expected layout (100K images + detection labels):
    <root>/images/100k/val/b1c66a42-6f7d68ca.jpg
    <root>/labels/det_20/det_val.json                 (2020 labels)
or  <root>/labels/bdd100k_labels_images_val.json      (older labels)

BDD100K has no camera calibration, so the occupancy grid uses an assumed camera
(source.bdd100k.hfov_deg / cam_height): fine to look at, not for metric claims.
"""

import glob
import json
import os

import numpy as np
from PIL import Image

from sensors.base import Camera, Frame, FrameSource

# older label names -> 2020 names
CATEGORY_ALIASES = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}


def _find_labels(root, split):
    for rel in (f"labels/det_20/det_{split}.json", f"labels/bdd100k_labels_images_{split}.json",
                f"bdd100k_labels_images_{split}.json"):
        p = os.path.join(root, rel)
        if os.path.exists(p):
            return p
    return None


class Bdd100kSource(FrameSource):
    fps = 5.0
    is_video = False
    gt_kinds = ("boxes",)

    def __init__(self, root, split="val", labels=None, hfov_deg=70.0, cam_height=1.4, max_frames=None):
        super().__init__(max_frames)
        img_dir = os.path.join(root, "images", "100k", split)
        self.images = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        if not self.images:
            raise FileNotFoundError(f"No BDD100K images in {img_dir}. See datasets/README.md.")
        self.name = f"bdd100k_{split}"
        self.hfov_deg, self.cam_height = hfov_deg, cam_height
        self.boxes = {}
        labels = labels or _find_labels(root, split)
        if labels:
            with open(labels) as f:
                for item in json.load(f):
                    objs = []
                    for lab in item.get("labels") or []:
                        b = lab.get("box2d")
                        if not b:
                            continue
                        cat = CATEGORY_ALIASES.get(lab["category"], lab["category"])
                        objs.append({"class": cat, "bbox": [b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]]})
                    self.boxes[item["name"]] = objs
            # only keep images that have labels, otherwise mAP is meaningless
            self.images = [p for p in self.images if os.path.basename(p) in self.boxes]
            self.gt_kinds = ("boxes",)
        else:
            print(f"  BDD100K: no label file found under {root}/labels, running without ground truth")
            self.gt_kinds = ()
        self._n = len(self.images)

    def _load(self, i):
        img = self.images[i]
        rgb = np.asarray(Image.open(img).convert("RGB"))
        gt = {}
        if os.path.basename(img) in self.boxes:
            gt["boxes"] = self.boxes[os.path.basename(img)]
        cam = Camera.from_fov(rgb.shape[:2], self.hfov_deg, self.cam_height)
        return Frame(i, i / self.fps, rgb, cam, gt, name=os.path.basename(img))
