"""silhouettes.py -- instance-segmentation cameras for the node ROI emulator (amendment A14).

The emulator (tools/node_roi_emulator.py) needs, per tick and per pod camera, the bounding box of every road user's
VISIBLE pixels (what a real detector draws). The cameras live here, in the bridge, because the bridge is the CARLA
client that ticks the world: spawning them in the emulator deadlocked its CARLA client (sensor callbacks waiting for
the Python lock while the main thread blocked in world.cast_ray; MEASURED 2026-11-20, 30 s time-out).

Protocol:
  /baseline/seg_cameras  (std_msgs/String, latched, published by the emulator): JSON {"w": 800, "h": 450,
                         "cams": [{"i": pod index, "x", "y", "z" (CARLA actor frame of the ego, m), "yaw" (deg,
                         CARLA convention), "fov" (deg)}]}
  /baseline/silhouettes  (std_msgs/String, every tick once all cameras delivered that tick): JSON {"t": simulation
                         time of the capture tick (the same value as the LiDAR / camera header stamps of that tick),
                         "frame": CARLA frame, "w", "h", "pods": {i: {instance id: [x0, y0, x1, y1, pixels]}},
                         "ego": 4x4 CARLA transform matrix of the ego at that tick (row-major list),
                         "actors": [[id, type_id, base_type, 4x4 matrix, bb location xyz, bb extent xyz], ...]}
                         The actor states come from the bridge's local world snapshot of the capture tick, so the
                         emulator needs no CARLA client of its own (a second client's calls are answered only every
                         few seconds while the segmentation cameras render, MEASURED 2026-11-20).
Instance id = CARLA actor id & 0xFFFF (instance-segmentation encoding G + 256 B; checked with
carla_checks/lidar_silhouette_check.py). Pixel boxes: x1 / y1 exclusive.
"""
import json
import threading

import carla
import numpy as np
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

SEG_TAGS = np.array([12, 13, 14, 15, 16, 18, 19], dtype=np.uint8)   # pedestrian, rider, car, truck, bus, motorcycle, bicycle


def seg_boxes(raw, w, h):
    a = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)              # BGRA: R tag, G + 256 B instance id
    m = np.isin(a[:, :, 2], SEG_TAGS)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return {}
    ids = a[:, :, 1][m].astype(np.int64) + a[:, :, 0][m].astype(np.int64) * 256
    o = np.argsort(ids, kind="stable")
    ids, xs, ys = ids[o], xs[o], ys[o]
    st = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    n = np.diff(np.r_[st, len(ids)])
    x0, x1 = np.minimum.reduceat(xs, st), np.maximum.reduceat(xs, st)
    y0, y1 = np.minimum.reduceat(ys, st), np.maximum.reduceat(ys, st)
    return {int(ids[s]): [int(x0[j]), int(y0[j]), int(x1[j]) + 1, int(y1[j]) + 1, int(n[j])] for j, s in enumerate(st)}


class SilhouetteCams:
    def __init__(self, node, log):
        self.log = log
        self.spec, self.cams, self.raw = None, [], {}
        self.states, self.actor_list, self.actor_list_frame = {}, [], -10 ** 9
        self.phase_ok, self.respawns = False, 0
        self.lock = threading.Lock()
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, "/baseline/seg_cameras", self.on_spec, latched)
        self.pub = node.create_publisher(String, "/baseline/silhouettes", QoSProfile(depth=50))
        self.n_pub = 0

    def on_spec(self, msg):
        self.spec = json.loads(msg.data)

    def _on_image(self, i, img):                                  # CARLA client thread
        boxes = seg_boxes(img.raw_data, self.spec["w"], self.spec["h"])
        with self.lock:
            self.raw.setdefault(int(img.frame), {})[i] = boxes

    def step(self, world, ego, sim_t, frame, dt, lidar_frame=None):
        """Called once per tick from the bridge's tick hook (main thread). With spec "tick" > 0 (e.g. 0.1 s, the
        LiDAR rate; A14 option A against the VRAM limit) the cameras must fire on the LiDAR's ticks: if their first
        images come on the other tick parity they are destroyed and respawned one tick later."""
        if self.spec is None or ego is None:
            return
        tick = float(self.spec.get("tick", 0.0))
        if self.cams and tick > 0 and not self.phase_ok and lidar_frame is not None:
            with self.lock:
                seen = sorted(self.raw)
            if seen:
                period = max(1, int(round(tick / dt)))
                if (seen[0] - lidar_frame) % period == 0:
                    self.phase_ok = True
                    self.log(f"silhouette cameras in phase with the LiDAR (frame {seen[0]}, LiDAR {lidar_frame})")
                else:
                    self.destroy()
                    with self.lock:
                        self.raw.clear()
                    self.respawns += 1
                    return
        if not self.cams:
            if tick > 0 and lidar_frame is None:
                return                                         # wait for the first LiDAR sweep to know the phase
            lib = world.get_blueprint_library()
            for c in self.spec["cams"]:
                bp = lib.find("sensor.camera.instance_segmentation")
                for k, v in dict(image_size_x=str(self.spec["w"]), image_size_y=str(self.spec["h"]),
                                 fov=str(c["fov"]), sensor_tick=str(tick)).items():
                    bp.set_attribute(k, v)
                cam = world.spawn_actor(bp, carla.Transform(carla.Location(float(c["x"]), float(c["y"]), float(c["z"])),
                                                            carla.Rotation(yaw=float(c["yaw"]))), attach_to=ego)
                cam.listen(lambda img, i=int(c["i"]): self._on_image(i, img))
                self.cams.append(cam)
            self.log(f"silhouette cameras: {len(self.cams)} ({self.spec['w']}x{self.spec['h']}, sensor_tick {tick}, respawns {self.respawns})")
            return
        if tick > 0 and not self.phase_ok:
            return
        # actor states of this tick from the local snapshot (no server call); the actor list itself every 40 ticks
        snap = world.get_snapshot()
        if frame - self.actor_list_frame > 40:
            self.actor_list = [(a.id, a.type_id, a.attributes.get("base_type", ""), a.bounding_box)
                               for a in world.get_actors() if (a.type_id.startswith("vehicle.") or a.type_id.startswith("walker."))
                               and a.id != ego.id]
            self.actor_list_frame = frame
        st = []
        for aid, tid, base, bb in self.actor_list:
            s = snap.find(aid)
            if s is None:
                continue
            st.append([aid, tid, base, [round(v, 4) for row in s.get_transform().get_matrix() for v in row],
                       [bb.location.x, bb.location.y, bb.location.z], [bb.extent.x, bb.extent.y, bb.extent.z]])
        es = snap.find(ego.id)
        if es is not None:
            self.states[snap.frame] = ([round(v, 5) for row in es.get_transform().get_matrix() for v in row], st)
        with self.lock:
            ready = sorted(f for f, d in self.raw.items() if len(d) == len(self.cams) and f <= frame)
            out = [(f, self.raw.pop(f)) for f in ready]
            for f in [f for f in self.raw if f < frame - 40]:
                del self.raw[f]
        for f, pods in out:
            t = sim_t - (frame - f) * dt if f != frame else sim_t
            ego_m, actors = self.states.get(f, (None, []))
            self.pub.publish(String(data=json.dumps(dict(t=t, frame=f, w=self.spec["w"], h=self.spec["h"], pods=pods,
                                                         ego=ego_m, actors=actors))))
            self.n_pub += 1
        for f in [f for f in self.states if f < frame - 40]:
            del self.states[f]

    def destroy(self):
        for c in self.cams:
            try:
                c.stop()
                c.destroy()
            except Exception:
                pass
        self.cams = []
