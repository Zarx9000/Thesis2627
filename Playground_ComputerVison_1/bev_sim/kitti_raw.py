#!/usr/bin/env python3
"""
kitti_raw.py -- A KITTI raw sequence as a simulated camera stream.

Expected layout (unzipped [synced+rectified data] + calib zip of the same date):
    data/kitti_raw/2011_09_26/calib_cam_to_cam.txt
    data/kitti_raw/2011_09_26/calib_velo_to_cam.txt
    data/kitti_raw/2011_09_26/2011_09_26_drive_0005_sync/image_02/data/0000000000.png
    data/kitti_raw/2011_09_26/2011_09_26_drive_0005_sync/image_02/timestamps.txt
    data/kitti_raw/2011_09_26/2011_09_26_drive_0005_sync/velodyne_points/data/0000000000.bin

image_02 is the left colour camera; all 3D points are returned in its
rectified frame (x right, y down, z forward).
"""

import glob
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image


def _read_calib_file(path):
    """'key: v1 v2 ...' lines -> {key: float array}. Non-numeric lines are skipped."""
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
    """
    Returns (K, velo_to_cam):
        K           3x3 intrinsics of rectified camera 2
        velo_to_cam 4x4 transform, Velodyne frame -> rectified camera-2 frame
    """
    cam = _read_calib_file(os.path.join(date_dir, "calib_cam_to_cam.txt"))
    velo = _read_calib_file(os.path.join(date_dir, "calib_velo_to_cam.txt"))

    P2 = cam["P_rect_02"].reshape(3, 4)
    R0 = np.eye(4)
    R0[:3, :3] = cam["R_rect_00"].reshape(3, 3)
    Tr = np.eye(4)
    Tr[:3, :3] = velo["R"].reshape(3, 3)
    Tr[:3, 3] = velo["T"]

    # P2 = K [I | t]: the 4th column holds camera 2's offset from camera 0
    K = P2[:, :3]
    T2 = np.eye(4)
    T2[:3, 3] = np.linalg.solve(K, P2[:, 3])
    return K, T2 @ R0 @ Tr


def load_velo(path, velo_to_cam):
    """Velodyne .bin (x, y, z, reflectance float32) -> (N, 3) points in the camera frame."""
    pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]
    homo = np.hstack([pts, np.ones((len(pts), 1), np.float32)])
    return (homo @ velo_to_cam.T)[:, :3].astype(np.float32)


def _parse_timestamp(line):
    """'2011-09-26 13:02:25.964389445' -> seconds since midnight."""
    clock = line.split()[1]
    h, m, s = clock.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


@dataclass
class Frame:
    idx: int
    t: float              # seconds since the first frame of the sequence
    rgb: np.ndarray       # (H, W, 3) uint8
    lidar: np.ndarray     # (N, 3) points in the camera frame


class CameraStream:
    """Indexable stream of Frames; also gives the calibration (K) and image shape."""

    def __init__(self, seq_dir):
        seq_dir = os.path.normpath(seq_dir)
        if not os.path.isdir(os.path.join(seq_dir, "image_02", "data")):
            raise FileNotFoundError(
                f"{seq_dir}/image_02/data not found.\n"
                "Download a KITTI raw sequence ([synced+rectified data]) and the calib zip "
                "of the same date, and unzip both into data/kitti_raw/ (see bev_sim/run_sim.py)."
            )
        self.seq_dir = seq_dir
        self.name = os.path.basename(seq_dir)
        self.K, self.velo_to_cam = load_calib(os.path.dirname(seq_dir))

        self.images = sorted(glob.glob(os.path.join(seq_dir, "image_02", "data", "*.png")))
        velo_dir = os.path.join(seq_dir, "velodyne_points", "data")
        self.velos = [os.path.join(velo_dir, os.path.basename(p)[:-4] + ".bin") for p in self.images]

        with open(os.path.join(seq_dir, "image_02", "timestamps.txt")) as f:
            ts = [_parse_timestamp(l) for l in f if l.strip()]
        self.t = np.array(ts[:len(self.images)]) - ts[0]

        self.img_shape = np.asarray(Image.open(self.images[0])).shape[:2]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.get(i)

    def get(self, i, lidar=True):
        """Frame i; lidar=False skips reading the point cloud (empty array instead)."""
        rgb = np.asarray(Image.open(self.images[i]).convert("RGB"))
        pts = load_velo(self.velos[i], self.velo_to_cam) if lidar and os.path.exists(self.velos[i]) \
            else np.zeros((0, 3), np.float32)
        return Frame(i, float(self.t[i]), rgb, pts)
