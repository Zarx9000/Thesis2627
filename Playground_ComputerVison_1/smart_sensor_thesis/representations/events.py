"""
events.py -- R1 event stream: per-pixel brightness changes (x, y, t, polarity).

Real event data comes from DSEC (sensors/dsec.py). For the other datasets this module
EMULATES an event camera from two consecutive frames, like v2e / ESIM without the
noise model:

    every pixel fires one event each time its log intensity changes by `threshold` (C);
    the timestamps are spread evenly between the two frames (linear interpolation).

Caveats, worth stating in the thesis:
  - from 10 Hz video the emulator cannot see what happens between frames, so fast
    motion produces fewer and less precise events than a real sensor would;
  - no sensor noise, refractory period or bandwidth limit is modelled.
"""

import cv2
import numpy as np

EVENT_DTYPE = np.dtype([("x", "<u2"), ("y", "<u2"), ("t", "<i8"), ("p", "i1")])


def _log_gray(rgb, scale):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return np.log(g.astype(np.float32) / 255 + 1e-3)


class EventEmulator:
    def __init__(self, threshold=0.25, max_per_pixel=8, scale=1.0):
        self.C = float(threshold)
        self.max_pp = int(max_per_pixel)
        self.scale = float(scale)

    def __call__(self, prev_rgb, prev_t, rgb, t):
        """Two frames -> (events structured array sorted by t (us), sensor shape (H, W), t0 (us))."""
        a = _log_gray(prev_rgb, self.scale)
        b = _log_gray(rgb, self.scale)
        d = b - a
        n = np.minimum(np.floor(np.abs(d) / self.C), self.max_pp).astype(np.int64)
        ys, xs = np.nonzero(n)
        counts = n[ys, xs]
        total = int(counts.sum())
        t0, t1 = int(round(prev_t * 1e6)), int(round(t * 1e6))

        pix = np.repeat(np.arange(len(ys)), counts)
        k = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)   # 0 .. count-1 per pixel
        ev = np.empty(total, EVENT_DTYPE)
        ev["x"] = xs[pix]
        ev["y"] = ys[pix]
        ev["t"] = t0 + ((k + 1) / (counts[pix] + 1) * (t1 - t0)).astype(np.int64)
        ev["p"] = np.where(d[ys, xs] > 0, 1, -1)[pix]
        ev = ev[np.argsort(ev["t"], kind="stable")]
        return ev, b.shape, t0


def render(ev, shape):
    """Events -> RGB image: positive (brighter) blue, negative (darker) red, on black."""
    img = np.zeros(tuple(shape) + (3,), np.uint8)
    if len(ev):
        pos = ev["p"] > 0
        img[ev["y"][pos], ev["x"][pos]] = (80, 160, 255)
        img[ev["y"][~pos], ev["x"][~pos]] = (255, 70, 70)
    return img
