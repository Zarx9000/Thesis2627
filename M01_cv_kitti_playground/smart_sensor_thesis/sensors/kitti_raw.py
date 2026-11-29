"""
kitti_raw.py -- A KITTI raw drive as a 10 Hz camera stream, with LiDAR as occupancy ground truth.

Expected layout ([synced+rectified data] + calib zip of the same date):
    <root>/2011_09_26/calib_cam_to_cam.txt
    <root>/2011_09_26/calib_velo_to_cam.txt
    <root>/2011_09_26/2011_09_26_drive_0005_sync/image_02/data/0000000000.png
    <root>/2011_09_26/2011_09_26_drive_0005_sync/velodyne_points/data/0000000000.bin

This is the drive the bev_sim/ and depth/ scripts already use (../data/kitti_raw/).
"""

import glob
import os

import numpy as np
from PIL import Image

from sensors.base import Camera, Frame, FrameSource

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEARCH_ROOTS = [os.path.join(HERE, "datasets", "kitti_raw"),
                os.path.join(HERE, "..", "data", "kitti_raw")]
CAM_HEIGHT = 1.65


def _read_calib_file(path):
    out = {}
    with open(path) as f:
        for line in f:
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            try:
                out[key.strip()] = np.array([float(v) for v in val.split()])
            except ValueError:
                pass
    return out


def load_calib(date_dir):
    """(K of rectified camera 2, 4x4 Velodyne -> rectified camera 2 transform)."""
    cam = _read_calib_file(os.path.join(date_dir, "calib_cam_to_cam.txt"))
    velo = _read_calib_file(os.path.join(date_dir, "calib_velo_to_cam.txt"))
    P2 = cam["P_rect_02"].reshape(3, 4)
    R0 = np.eye(4)
    R0[:3, :3] = cam["R_rect_00"].reshape(3, 3)
    Tr = np.eye(4)
    Tr[:3, :3] = velo["R"].reshape(3, 3)
    Tr[:3, 3] = velo["T"]
    K = P2[:, :3]
    T2 = np.eye(4)
    T2[:3, 3] = np.linalg.solve(K, P2[:, 3])
    return K, T2 @ R0 @ Tr


def find_drive():
    for root in SEARCH_ROOTS:
        hits = sorted(glob.glob(os.path.join(root, "*", "*_sync", "image_02", "data")))
        if hits:
            return os.path.dirname(os.path.dirname(hits[0]))
    return None


def _seconds(line):
    h, m, s = line.split()[1].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


class KittiRawSource(FrameSource):
    fps = 10.0
    is_video = True
    gt_kinds = ("lidar",)

    def __init__(self, seq_dir=None, max_frames=None):
        super().__init__(max_frames)
        seq_dir = seq_dir or find_drive()
        if seq_dir is None or not os.path.isdir(os.path.join(seq_dir, "image_02", "data")):
            raise FileNotFoundError(
                "No KITTI raw drive found. Put one in datasets/kitti_raw/<date>/<drive>_sync/ "
                "(or ../data/kitti_raw/), see datasets/README.md.")
        self.seq_dir = os.path.normpath(seq_dir)
        self.name = "kitti_" + os.path.basename(self.seq_dir).replace("_sync", "")
        self.K, self.velo_to_cam = load_calib(os.path.dirname(self.seq_dir))
        self.images = sorted(glob.glob(os.path.join(self.seq_dir, "image_02", "data", "*.png")))
        self.velos = [os.path.join(self.seq_dir, "velodyne_points", "data",
                                   os.path.basename(p)[:-4] + ".bin") for p in self.images]
        with open(os.path.join(self.seq_dir, "image_02", "timestamps.txt")) as f:
            ts = [_seconds(l) for l in f if l.strip()]
        self.t = np.array(ts[:len(self.images)]) - ts[0]
        self._n = len(self.images)
        H, W = np.asarray(Image.open(self.images[0])).shape[:2]
        self._camera = Camera(self.K, (H, W), CAM_HEIGHT)

    @property
    def camera(self):
        return self._camera

    def _load(self, i):
        rgb = np.asarray(Image.open(self.images[i]).convert("RGB"))
        gt = {}
        if os.path.exists(self.velos[i]):
            pts = np.fromfile(self.velos[i], dtype=np.float32).reshape(-1, 4)[:, :3]
            homo = np.hstack([pts, np.ones((len(pts), 1), np.float32)])
            gt["lidar"] = (homo @ self.velo_to_cam.T)[:, :3].astype(np.float32)
        return Frame(i, float(self.t[i]), rgb, self._camera, gt, name=os.path.basename(self.images[i]))
