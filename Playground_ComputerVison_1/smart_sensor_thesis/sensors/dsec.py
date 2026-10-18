"""
dsec.py -- A DSEC sequence: RGB frames plus the REAL event stream between them (R1).

Not tested yet (no DSEC data on this laptop). Needs:  pip install h5py hdf5plugin

Expected layout (one sequence from https://dsec.ifi.uzh.ch, train split):
    <seq_dir>/images/left/rectified/000000.png
    <seq_dir>/images/timestamps.txt            (microseconds, one per image)
    <seq_dir>/events/left/events.h5            (events/x, events/y, events/t, events/p, ms_to_idx, t_offset)

Note: the event camera (640x480) and the RGB camera (1440x1080) are different sensors.
The events are passed on unrectified, in the event camera's own pixel grid.
"""

import glob
import os

import numpy as np
from PIL import Image

from sensors.base import Camera, Frame, FrameSource

EVENT_SHAPE = (480, 640)


class DsecSource(FrameSource):
    is_video = True
    gt_kinds = ()

    def __init__(self, seq_dir, max_frames=None):
        super().__init__(max_frames)
        import h5py
        import hdf5plugin  # noqa: F401  (registers the compression filter DSEC uses)

        self.images = sorted(glob.glob(os.path.join(seq_dir, "images", "left", "rectified", "*.png")))
        if not self.images:
            raise FileNotFoundError(f"No DSEC images in {seq_dir}/images/left/rectified")
        self.ts_us = np.loadtxt(os.path.join(seq_dir, "images", "timestamps.txt"), dtype=np.int64)
        self.h5 = h5py.File(os.path.join(seq_dir, "events", "left", "events.h5"), "r")
        self.t_offset = int(self.h5["t_offset"][()])
        self.ms_to_idx = self.h5["ms_to_idx"][()]
        self.name = "dsec_" + os.path.basename(os.path.normpath(seq_dir))
        self.fps = 1e6 / float(np.median(np.diff(self.ts_us)))
        self._n = len(self.images)

    def _event_slice(self, t0_us, t1_us):
        """Events with t0 <= t < t1 (absolute us), using the ms index to avoid reading the whole file."""
        ev = self.h5["events"]
        a = (t0_us - self.t_offset) // 1000
        b = (t1_us - self.t_offset) // 1000 + 1
        i0 = int(self.ms_to_idx[max(0, min(a, len(self.ms_to_idx) - 1))])
        i1 = int(self.ms_to_idx[max(0, min(b, len(self.ms_to_idx) - 1))])
        t = ev["t"][i0:i1].astype(np.int64) + self.t_offset
        keep = (t >= t0_us) & (t < t1_us)
        out = np.zeros(int(keep.sum()), dtype=[("x", "<u2"), ("y", "<u2"), ("t", "<i8"), ("p", "i1")])
        out["x"] = ev["x"][i0:i1][keep]
        out["y"] = ev["y"][i0:i1][keep]
        out["t"] = t[keep] - self.ts_us[0]
        out["p"] = np.where(ev["p"][i0:i1][keep] > 0, 1, -1)
        return out

    def _load(self, i):
        rgb = np.asarray(Image.open(self.images[i]).convert("RGB"))
        t_us = int(self.ts_us[i])
        events = self._event_slice(int(self.ts_us[i - 1]) if i > 0 else t_us, t_us)
        cam = Camera.from_fov(rgb.shape[:2], 60.0, 1.3)
        return Frame(i, (t_us - self.ts_us[0]) / 1e6, rgb, cam, events=events,
                     name=os.path.basename(self.images[i]))
