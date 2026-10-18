"""
smart_sensor_node.py -- The simulated smart sensor node.

    node = SmartSensorNode(mode="OBJECTS")
    out = node.process(frame)      # -> NodeOutput: representation, wire bytes, stage timings

The node runs only the stages that come BEFORE its cut point (see central_unit/pipelines.py)
and sends the result in the wire format of representations/wire.py.

Several nodes with different modes can share one NodeModels: the networks then run once
per frame, and every node still reports the full chain of stages it would need on its own
(so the per-mode numbers are what a single-mode node would cost).
"""

import time
from dataclasses import dataclass, field

from representations import REPS, wire
from representations.events import EventEmulator
from representations.occupancy import GridSpec, grid_from_mask, occupancy_rep
from representations.segmentation import downsample_mask


def _ms(t0):
    return (time.perf_counter() - t0) * 1000


@dataclass
class NodeOutput:
    mode: str
    topic: str
    frame_id: int
    t: float
    representation: dict
    payload: bytes
    stages: list = field(default_factory=list)      # [(stage name, ms)], already scaled

    @property
    def size_bytes(self):
        return len(self.payload)

    @property
    def node_ms(self):
        return sum(ms for _, ms in self.stages)


class NodeModels:
    """The networks a node can run, created on first use, results memoised per frame."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._det = None
        self._seg = None
        e = cfg["node"]["events"]
        self.emulator = EventEmulator(e["threshold"], e["max_per_pixel"], e["scale"])
        self.spec = GridSpec.from_cfg(cfg["node"]["occupancy"])
        self._memo, self._memo_idx = {}, None
        self._last = None              # (idx, rgb, t) of the previous frame, for emulated events

    @property
    def detector(self):
        if self._det is None:
            from representations.objects import Detector
            o = self.cfg["node"]["objects"]
            print("  loading YOLO11n ...")
            self._det = Detector(o["weights"], o["imgsz"], o["conf"], o.get("classes"))
        return self._det

    @property
    def segmenter(self):
        if self._seg is None:
            from representations.segmentation import Segmenter
            s = self.cfg["node"]["segmentation"]
            print("  loading SegFormer-B0 ...")
            self._seg = Segmenter(s["model"], s["input_width"])
        return self._seg

    def _cached(self, frame, key, fn):
        if frame.idx != self._memo_idx:
            self._memo, self._memo_idx = {}, frame.idx
        if key not in self._memo:
            self._memo[key] = fn()
        return self._memo[key]

    def objects(self, frame):
        return self._cached(frame, "objects", lambda: self.detector(frame.rgb))

    def features(self, frame):
        return self._cached(frame, "features", lambda: self.segmenter.encode(frame.rgb))

    def mask(self, frame):
        def run():
            feats, s1 = self.features(frame)
            mask, s2 = self.segmenter.head(feats, frame.rgb.shape[:2])
            return mask, s1 + s2
        return self._cached(frame, "mask", run)

    def occupancy(self, frame):
        def run():
            mask, s = self.mask(frame)
            o = self.cfg["node"]["occupancy"]
            t0 = time.perf_counter()
            grid = grid_from_mask(mask, frame.camera, self.spec, o["col_bin"], o["min_obstacle_rows"],
                                  o["obstacle_thickness"])
            return grid, s + [("mask -> occupancy grid", _ms(t0))]
        return self._cached(frame, "occupancy", run)

    def events(self, frame):
        """(events, shape, t0_us, stages) or None when there is no previous frame to compare with."""
        def run():
            if frame.events is not None:                          # real event camera (DSEC)
                from sensors.dsec import EVENT_SHAPE
                t0 = int(frame.events["t"][0]) if len(frame.events) else int(frame.t * 1e6)
                return frame.events, EVENT_SHAPE, t0, [("event pixels (in sensor)", 0.0)]
            prev = None
            if frame.prev_rgb is not None:
                prev = (frame.prev_rgb, frame.prev_t)
            elif self._last is not None and self._last[0] == frame.idx - 1:
                prev = (self._last[1], self._last[2])
            if prev is None:
                return None
            t0 = time.perf_counter()
            ev, shape, t0_us = self.emulator(prev[0], prev[1], frame.rgb, frame.t)
            return ev, shape, t0_us, [("event emulation (in sensor)", _ms(t0))]
        out = self._cached(frame, "events", run)
        self._last = (frame.idx, frame.rgb, frame.t)
        return out


class SmartSensorNode:
    def __init__(self, mode="OBJECTS", cfg=None, models=None):
        if cfg is None:
            from config import load_config
            cfg = load_config()
        mode = mode.upper()
        if mode not in REPS:
            raise ValueError(f"unknown mode {mode!r}, pick one of {list(REPS)}")
        self.mode, self.info, self.cfg = mode, REPS[mode], cfg
        self.models = models or NodeModels(cfg)
        self.scale = float(cfg["node"].get("compute_scale", 1.0))
        n = cfg["node"]
        self.wire_opts = dict(rgb_codec=n["rgb"]["codec"], jpeg_quality=n["rgb"]["jpeg_quality"],
                              occ_codec=n["occupancy"]["codec"], mask_codec=n["mask"]["codec"])

    def process(self, frame):
        """Frame -> NodeOutput, or None if this mode has nothing to send for the frame."""
        rep, stages = self._represent(frame)
        if rep is None:
            return None
        t0 = time.perf_counter()
        payload = wire.encode(rep, frame.idx, frame.t, **self.wire_opts)
        stages = [(name, ms * self.scale) for name, ms in stages] + [("serialise", _ms(t0) * self.scale)]
        return NodeOutput(self.mode, self.info.topic, frame.idx, frame.t, rep, payload, stages)

    def _represent(self, frame):
        m = self.models
        if self.mode == "RGB":
            return {"type": "rgb", "image": frame.rgb}, [("readout", 0.0)]
        if self.mode == "EVENT":
            r = m.events(frame)
            if r is None:
                return None, []
            ev, shape, t0, stages = r
            return {"type": "events", "events": ev, "shape": shape, "t0_us": t0}, stages
        if self.mode == "OBJECTS":
            objects, stages = m.objects(frame)
            return {"type": "objects", "objects": objects}, stages
        if self.mode == "OCCUPANCY":
            grid, stages = m.occupancy(frame)
            return occupancy_rep(grid, m.spec), stages
        if self.mode == "MASK":
            mask, stages = m.mask(frame)
            t0 = time.perf_counter()
            small = downsample_mask(mask, int(self.cfg["node"]["mask"]["downsample"]))
            return {"type": "mask", "mask": small, "src_shape": mask.shape}, stages + [("downsample", _ms(t0))]
        if self.mode == "FEATURES":
            feats, stages = m.features(frame)
            return {"type": "features", "tensors": feats, "src_shape": frame.rgb.shape[:2]}, stages
        raise AssertionError(self.mode)
