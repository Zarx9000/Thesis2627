"""
image_folder.py -- Any folder of images (sorted by name) as a camera stream, no ground truth.

Handy for your own recordings (bench rig, phone video split into frames with ffmpeg).
"""

import glob
import os

import numpy as np
from PIL import Image

from sensors.base import Camera, Frame, FrameSource

EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.bmp")


class ImageFolderSource(FrameSource):
    gt_kinds = ()

    def __init__(self, path, fps=10.0, is_video=True, hfov_deg=60.0, cam_height=1.4, max_frames=None):
        super().__init__(max_frames)
        self.images = sorted(p for ext in EXTENSIONS for p in glob.glob(os.path.join(path, ext)))
        if not self.images:
            raise FileNotFoundError(f"No images (png/jpg/bmp) in {path}")
        self.name = "folder_" + os.path.basename(os.path.normpath(path))
        self.fps, self.is_video = float(fps), bool(is_video)
        self.hfov_deg, self.cam_height = hfov_deg, cam_height
        self._n = len(self.images)

    def _load(self, i):
        rgb = np.asarray(Image.open(self.images[i]).convert("RGB"))
        cam = Camera.from_fov(rgb.shape[:2], self.hfov_deg, self.cam_height)
        return Frame(i, i / self.fps, rgb, cam, name=os.path.basename(self.images[i]))
