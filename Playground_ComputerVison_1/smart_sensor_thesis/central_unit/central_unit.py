"""
central_unit.py -- The simulated central unit (stand-in for the Jetson Orin).

It only receives and evaluates: no planning, no control, no driving.

For every message it records:
  - received size and transfer time on the link model (metrics/links.py)
  - decode time
  - the central stages still needed to reach the two products (objects, occupancy grid),
    which it runs on what it received when central.complete_products is true
    (so lossy representations are scored on what the central unit really ends up with)
"""

import time
from dataclasses import dataclass, field

from central_unit.pipelines import CUTS
from representations import TOPIC_TO_MODE, wire
from representations.occupancy import GridSpec, grid_from_mask
from representations.segmentation import upsample_mask


def _ms(t0):
    return (time.perf_counter() - t0) * 1000


@dataclass
class CentralResult:
    mode: str
    frame_id: int
    size_bytes: int
    link_ms: float
    decode_ms: float
    stages: list = field(default_factory=list)      # central stages [(name, ms)], scaled
    products: dict = field(default_factory=dict)    # "objects", "occupancy", "mask" (None if not available)
    representation: dict = None                     # decoded message

    @property
    def central_ms(self):
        return self.decode_ms + sum(ms for _, ms in self.stages)


class CentralUnit:
    def __init__(self, cfg, link, camera, models=None):
        """models: NodeModels whose networks the central unit may reuse (same weights, no memo)."""
        self.cfg, self.link, self.camera = cfg, link, camera
        self.models = models
        self.complete = bool(cfg["central"]["complete_products"]) and models is not None
        self.scale = float(cfg["central"].get("compute_scale", 1.0))
        self.spec = GridSpec.from_cfg(cfg["node"]["occupancy"])
        self.occ = cfg["node"]["occupancy"]
        self.inbox = {}                                  # mode -> latest CentralResult
        self.bytes_received = {}

    def attach(self, bus, modes):
        from representations import REPS
        for m in modes:
            bus.subscribe(REPS[m].topic, self.on_message)

    def on_message(self, topic, payload):
        res = self.receive(TOPIC_TO_MODE[topic], payload)
        self.inbox[res.mode] = res
        self.bytes_received[res.mode] = self.bytes_received.get(res.mode, 0) + res.size_bytes

    def _grid(self, mask, stages):
        t0 = time.perf_counter()
        g = grid_from_mask(mask, self.camera, self.spec, self.occ["col_bin"], self.occ["min_obstacle_rows"],
                           self.occ["obstacle_thickness"])
        stages.append(("mask -> occupancy grid", _ms(t0)))
        return g

    def receive(self, mode, payload):
        n = len(payload)
        t0 = time.perf_counter()
        rep = wire.decode(payload)
        decode_ms = _ms(t0)
        stages, products = [], {"objects": None, "occupancy": None, "mask": None}

        if mode == "OBJECTS":
            products["objects"] = rep["objects"]
        elif mode == "OCCUPANCY":
            products["occupancy"] = rep["grid"]
        elif self.complete and mode == "RGB":
            img = rep["image"]
            objects, s = self.models.detector(img)
            stages += s
            products["objects"] = objects
            feats, s = self.models.segmenter.encode(img)
            stages += s
            mask, s = self.models.segmenter.head(feats, img.shape[:2])
            stages += s
            products["mask"] = mask
            products["occupancy"] = self._grid(mask, stages)
        elif self.complete and mode == "MASK":
            t1 = time.perf_counter()
            mask = upsample_mask(rep["mask"], rep["src_shape"])
            stages.append(("upsample mask", _ms(t1)))
            products["mask"] = mask
            products["occupancy"] = self._grid(mask, stages)
        elif self.complete and mode == "FEATURES":
            mask, s = self.models.segmenter.head(rep["tensors"], rep["src_shape"])
            stages += s
            products["mask"] = mask
            products["occupancy"] = self._grid(mask, stages)
        # EVENT: nothing derivable in this simulation (see pipelines.CUTS)

        stages = [(name, ms * self.scale) for name, ms in stages]
        return CentralResult(mode, rep["frame_id"], n, self.link.transfer_ms(n), decode_ms * self.scale,
                             stages, products, rep)

    @staticmethod
    def derivable(mode):
        return CUTS[mode]["products"]
