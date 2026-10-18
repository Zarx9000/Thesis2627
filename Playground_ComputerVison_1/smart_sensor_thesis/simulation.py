"""
simulation.py -- Wires the pieces together for one frame:

    source[i] -> SmartSensorNode (one per mode) -> bus topic -> CentralUnit -> Evaluator -> MetricsLogger
"""

import os
import time
from dataclasses import dataclass, field

from central_unit.bus import make_bus
from central_unit.central_unit import CentralUnit
from central_unit.pipelines import ordered_modes
from metrics.accuracy import Evaluator
from metrics.links import get_link
from metrics.logger import MetricsLogger
from sensors import HERE, make_source
from sensors.smart_sensor_node import NodeModels, SmartSensorNode


@dataclass
class FrameResult:
    frame: object
    outputs: dict = field(default_factory=dict)     # mode -> NodeOutput
    results: dict = field(default_factory=dict)     # mode -> CentralResult
    rows: dict = field(default_factory=dict)        # mode -> metrics row
    wall_s: float = 0.0


class Simulation:
    def __init__(self, cfg, source=None):
        self.cfg = cfg
        self.source = source or make_source(cfg)
        self.link = get_link(cfg["link"]["preset"])
        self.modes = ordered_modes([m.upper() for m in cfg["node"]["modes"]])
        print(self.source.describe())
        print(f"Node modes: {', '.join(self.modes)}   link: {self.link.description}")
        print("Loading models (first run downloads them) ...")
        self.models = NodeModels(cfg)
        self.nodes = {m: SmartSensorNode(m, cfg, self.models) for m in self.modes}
        if any(m in self.modes for m in ("OBJECTS", "RGB")):
            self.models.detector
        if any(m in self.modes for m in ("RGB", "OCCUPANCY", "MASK", "FEATURES")):
            self.models.segmenter
        self.bus = make_bus(cfg.get("bus", "inprocess"))
        self.central = CentralUnit(cfg, self.link, self.source.camera, self.models)
        self.central.attach(self.bus, self.modes)
        self.evaluator = Evaluator(cfg)
        m = cfg["metrics"]
        run = m.get("run_name") or f"{self.source.name}_{time.strftime('%Y%m%d_%H%M%S')}"
        out_dir = m["out_dir"] if os.path.isabs(m["out_dir"]) else os.path.join(HERE, m["out_dir"])
        self.out_dir = os.path.join(out_dir, run)
        self.logger = MetricsLogger(self.out_dir, self.link, self.source.fps)
        self._rows = {}            # (mode, frame idx) -> row, so revisited frames are not counted twice
        print("Ready.\n")

    def set_link(self, name):
        self.link = get_link(name)
        self.central.link = self.link
        self.logger.link = self.link

    def step(self, i):
        t_start = time.perf_counter()
        frame = self.source[i]
        res = FrameResult(frame)
        self.central.camera = frame.camera          # shared calibration
        self.central.inbox.clear()
        for m in self.modes:
            out = self.nodes[m].process(frame)
            if out is not None:
                res.outputs[m] = out
                self.bus.publish(out.topic, out.payload)
        self.bus.spin_once()
        for m, out in res.outputs.items():
            cr = self.central.inbox.get(m)
            if cr is None:
                continue
            res.results[m] = cr
            key = (m, frame.idx)
            if key not in self._rows:
                scores = self.evaluator.score(frame, cr)
                self._rows[key] = self.logger.add(out, cr, scores)
            res.rows[m] = self._rows[key]
        res.wall_s = time.perf_counter() - t_start
        return res

    def save(self):
        if not self.logger.rows:
            return None
        return self.logger.save(self.evaluator)
