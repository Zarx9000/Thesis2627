"""
base.py -- What every sensor source delivers: Frames with a Camera model.

A source is anything that produces camera frames: a dataset today, the CARLA
camera in phase 2, a real camera later. Everything downstream (smart sensor
node, central unit, metrics) only sees this interface, so swapping the source
changes nothing else.

Camera frame convention (same as KITTI and bev_sim):
    x right, y down, z forward (m). The road is the plane y = +height.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Camera:
    K: np.ndarray              # 3x3 intrinsics
    shape: tuple               # (H, W) of the image
    height: float = 1.5        # camera height above the road (m)
    pitch: float = 0.0         # rad, + = looking down (moves the horizon up)
    hood_rows: int = 0         # bottom image rows that show the ego vehicle

    @property
    def fx(self):
        return float(self.K[0, 0])

    @property
    def fy(self):
        return float(self.K[1, 1])

    @property
    def cx(self):
        return float(self.K[0, 2])

    @property
    def cy(self):
        return float(self.K[1, 2])

    @property
    def horizon_v(self):
        """Image row of the horizon (small-angle flat-road model)."""
        return self.cy - self.fy * np.tan(self.pitch)

    def ground_z(self, v):
        """Forward distance (m) of the road point seen at image row v; inf at or above the horizon."""
        v = np.asarray(v, dtype=np.float64)
        dv = v - self.horizon_v
        with np.errstate(divide="ignore"):
            z = np.where(dv > 0, self.height * self.fy / np.maximum(dv, 1e-9), np.inf)
        return z

    @classmethod
    def from_fov(cls, shape, hfov_deg=60.0, height=1.5, hood_rows=0):
        """Camera without calibration: square pixels, centred principal point."""
        H, W = shape
        f = W / 2 / np.tan(np.radians(hfov_deg) / 2)
        K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]], np.float64)
        return cls(K, (H, W), height, 0.0, hood_rows)


@dataclass
class Frame:
    idx: int
    t: float                              # seconds since the start of the source
    rgb: np.ndarray                       # (H, W, 3) uint8
    camera: Camera
    gt: dict = field(default_factory=dict)
    # Optional ground truth keys:
    #   "seg"   (H, W) uint8 Cityscapes trainId, 255 = void
    #   "boxes" list of {"class": str, "bbox": [x, y, w, h]}
    #   "lidar" (N, 3) float32 points in the camera frame
    events: Optional[np.ndarray] = None   # real events since the previous frame (DSEC)
    prev_rgb: Optional[np.ndarray] = None # previous image for non-video datasets (event emulation)
    prev_t: Optional[float] = None
    name: str = ""


class FrameSource:
    """Indexable stream of Frames. Subclasses set name, fps, is_video and implement _load(i)."""

    name = "source"
    fps = 10.0
    is_video = True            # consecutive indices are consecutive moments in time
    gt_kinds = ()              # which Frame.gt keys this source fills

    def __init__(self, max_frames=None):
        self.max_frames = max_frames
        self._n = 0

    def __len__(self):
        return self._n if self.max_frames is None else min(self._n, int(self.max_frames))

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        return self._load(i)

    def _load(self, i):
        raise NotImplementedError

    @property
    def camera(self):
        """Calibration the central unit knows (shared calibration agreement)."""
        return self[0].camera

    def describe(self):
        gt = ", ".join(self.gt_kinds) or "none"
        return f"{self.name}: {len(self)} frames at {self.fps:g} Hz, ground truth: {gt}"
