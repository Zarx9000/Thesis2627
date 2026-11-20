#!/usr/bin/env python3
"""
node_roi_emulator.py -- Tier 3: camera ROIs for Autoware from CARLA ground truth through a calibrated perception
model, per camera node, merged per pod into one virtual camera (node-placement copy of the stack).

Why: rendering 25 to 35 node crops plus LiDAR, radar and Autoware does not fit one 6 GB GPU in the loop. The
perception model is calibrated on the rendered Tier 1 images (carla_checks/fit_curves.py); the same emulator with
the conventional model emulates the nuScenes cameras (REF-emu), and REF-real (stock YOLOX on rendered images) runs
next to it, so the emulator bias (REF-real minus REF-emu) is measured in the same runs.

Per tick at the node rate, for every camera (node crop or REF camera) of the layout and every vehicle / walker
within 120 m:
    in view        target centre inside the crop's horizontal and vertical FOV (lens model: equisolid for wide
                   'full' crops, pinhole otherwise)
    visible share  CARLA world.cast_ray from the camera to the target at 25 / 50 / 85 % of its height; hits inside the
                   ego's own box (+0.3 m) and unlabelled geometry (ASSUMED invisible) are skipped; a ray counts as clear when its first
                   remaining hit lies inside the target's box (+0.3 m) or there is none (fraction of clear rays)
    pixels         full target height through the lens model x visible share
    detected       Bernoulli draw with p = pmax / (1 + exp(-(a + b ln px))) of the class (model json), seeded per
                   (run seed, frame, camera, actor) -> deterministic
    box            (A14 default, --boxes silhouette) the bounding box of the target's VISIBLE pixels in the pod's virtual
                   camera, from a CARLA instance-segmentation camera at the pod pose rendered by the bridge
                   (nusc_carla_bridge/silhouettes.py; 400 x 225 on the LiDAR ticks, scaled to
                   the 1600 x 900 virtual image), with Gaussian noise (sigma from the model json) on its edges; a real
                   detector draws the visible silhouette. The earlier projected 3D box (--boxes cuboid) is wider than
                   a car's visible outline (fusion IoU about 0.52 < 0.65 car threshold) and narrower than a walker
                   (CARLA walker box 0.38 m wide; the LiDAR cluster then fails the fusion's inside gate), MEASURED
                   with carla_checks/fusion_geometry_check.py, so no ORACLE box was ever fused.
    class          walker -> PEDESTRIAN; vehicle by CARLA base_type: bicycle -> BICYCLE, motorcycle -> MOTORCYCLE,
                   truck / bus / vans -> TRUCK, else CAR (A14; before, two-wheelers were published as CAR)
ORACLE-CAM (--oracle, WP0 camera-value bracket): every target in view with visible share >= 0.25 is detected with
its true class and an exact (noise-free) box (silhouette by default), independent of its pixel size: the most any camera of
this layout could hand to Autoware's fusion through this box type.
Per pod one virtual pinhole camera (centre = pod centre, yaw = mean of its crops, HFOV = crop span + widest crop,
capped at 150 deg, 1600 px wide) publishes camera_info and rois{i}; static TF base_link -> pod{i}/camera_optical_link.

    ros2 run ... python3 tools/node_roi_emulator.py --layout /home/aw/placement/layouts/C90_mixed_native_sides.yaml
        --model /home/aw/carla_checks/perception_model.json --seed 0
"""
import argparse
import hashlib
import json
import math
import sys
import time

import numpy as np
import yaml

import carla
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, PointCloud2, RegionOfInterest
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import String
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from tier4_perception_msgs.msg import DetectedObjectsWithFeature, DetectedObjectWithFeature
from autoware_perception_msgs.msg import ObjectClassification

EGO_ORIGIN = None          # ego origin in the CARLA actor frame (y left), from the layout file
VW, VH = 1600, 900         # virtual camera image size
SW, SH = 400, 225          # instance-segmentation render size (x4 to the virtual image); A14 option A: 800 x 450 every
                           # tick ran CARLA out of the 6 GB VRAM next to Autoware (2026-11-20)
SEG_TICK = 0.1             # rendered on the LiDAR ticks only (10 Hz)
MIN_SIL_PX = 1             # ASSUMED: at least one visible pixel at 400 x 225 (4 x 4 px of the virtual image)
BICYCLES = ("vehicle.bh.crossbike", "vehicle.diamondback.century", "vehicle.gazelle.omafiets")


def roi_label(type_id, base_type):
    if type_id.startswith("walker."):
        return ObjectClassification.PEDESTRIAN
    if base_type == "bicycle" or type_id in BICYCLES:
        return ObjectClassification.BICYCLE
    if base_type == "motorcycle":
        return ObjectClassification.MOTORCYCLE
    if base_type in ("truck", "bus", "van") or any(k in type_id for k in ("truck", "ambulance", "sprinter")):
        return ObjectClassification.TRUCK
    return ObjectClassification.CAR


def quat_from_euler(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2), math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def axes(yaw_deg, pitch_deg):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    fwd = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    left = np.array([-math.sin(y), math.cos(y), 0.0])
    return fwd, left, np.cross(fwd, left)


class Emulator(Node):
    def __init__(self, a):
        super().__init__("node_roi_emulator")
        lay = yaml.safe_load(open(a.layout))
        self.lay = lay
        self.model = json.load(open(a.model))
        self.seed = a.seed
        self.oracle = bool(getattr(a, "oracle", False))
        self.conv = lay["name"].startswith("REF")
        origin = lay["vehicle"]["ego_origin_in_actor_frame_m"]   # actor frame with y LEFT
        self.origin = np.array(origin)
        # cameras in the ego frame (x forward, y left, z up; origin rear-axle centre on the ground)
        self.cams = lay["cameras"]
        pods = {}
        for c in self.cams:
            pods.setdefault(c["pod"], []).append(c)
        self.pods = []
        for i, (pname, cs) in enumerate(sorted(pods.items())):
            pod = next(p for p in lay["pods"] if p["name"] == pname)
            yaws = np.radians([c["pose_xyz_rpy"][5] for c in cs])
            myaw = math.degrees(math.atan2(np.sin(yaws).mean(), np.cos(yaws).mean()))
            span = max(abs(((c["pose_xyz_rpy"][5] - myaw + 180) % 360) - 180) * 2 + c["hfov_deg"] for c in cs)
            hfov = min(150.0, span)
            f = VW / (2 * math.tan(math.radians(hfov) / 2))
            self.pods.append(dict(i=i, name=pname, pos=np.array(pod["centre_m"]), yaw=myaw, hfov=hfov, f=f,
                                  frame=f"pod{i}/camera_optical_link", cams=cs))
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_roi = [self.create_publisher(DetectedObjectsWithFeature, f"/perception/object_recognition/detection/rois{p['i']}", qos) for p in self.pods]
        self.pub_info = [self.create_publisher(CameraInfo, f"/sensing/camera/camera{p['i']}/camera_info", qos) for p in self.pods]
        self.tfb = StaticTransformBroadcaster(self)
        self.publish_static_tf()
        self.client = self.world = None
        if a.boxes == "cuboid":                                 # silhouette mode needs no CARLA client (A14)
            self.client = carla.Client(a.host, 2000)
            self.client.set_timeout(30.0)
            self.world = self.client.get_world()
        self.ego = None
        self.rate = max(c["rate_hz"] for c in self.cams)
        self.next_t = 0.0
        self.stats = dict(actors=0, in_view=0, visible=0, detected=0, person=0, vehicle=0)
        self.next_log = 0.0
        self.create_subscription(Clock, "/clock", self.on_clock, QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.cache, self.n_pub, self.n_miss, self.pending, self.last_miss, self.n_nosil = {}, 0, 0, [], None, 0
        self.cb_time, self.actor_list, self.actors_at = {}, [], 0.0
        # A14 silhouette boxes: the bridge renders one instance-segmentation camera per pod (pose and FOV announced
        # here on the latched /baseline/seg_cameras) and publishes per tick the visible-pixel box of every road user
        # with the capture tick's simulation time (/baseline/silhouettes, nusc_carla_bridge/silhouettes.py). Rendering
        # them in this process deadlocked its CARLA client (callbacks vs. blocking cast_ray, MEASURED 2026-11-20).
        self.boxes = a.boxes
        self.sil = {}
        if self.boxes == "silhouette":
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.pub_segspec = self.create_publisher(String, "/baseline/seg_cameras", latched)
            cams = [dict(i=p["i"], x=float(p["pos"][0] + self.origin[0]), y=float(-(p["pos"][1] + self.origin[1])),
                         z=float(p["pos"][2] + self.origin[2]), yaw=float(-p["yaw"]), fov=float(p["hfov"])) for p in self.pods]
            self.pub_segspec.publish(String(data=json.dumps(dict(w=SW, h=SH, tick=SEG_TICK, cams=cams))))
            self.create_subscription(String, "/baseline/silhouettes", self.on_sil, QoSProfile(depth=200))
        # the LiDAR frame triggers the ROI publication (A14); the raw top LiDAR is published best-effort
        self.create_subscription(PointCloud2, "/sensing/lidar/top/pointcloud_before_sync", self.on_lidar,
                                 QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.get_logger().info(f"{lay['name']}: {len(self.cams)} cameras in {len(self.pods)} pods, rate {self.rate} Hz, "
                               f"model {self.model.get('source')}" + (", ORACLE (perfect detection)" if self.oracle else ""))

    # ------------------------------------------------------------------ static TF + camera_info
    def publish_static_tf(self):
        msgs = []
        for p in self.pods:
            t = TransformStamped()
            t.header.frame_id = "base_link"
            t.child_frame_id = p["frame"]
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, p["pos"])
            # optical frame: z forward, x right, y down; yaw about base_link z
            R_body = np.array([[math.cos(math.radians(p["yaw"])), -math.sin(math.radians(p["yaw"])), 0], [math.sin(math.radians(p["yaw"])), math.cos(math.radians(p["yaw"])), 0], [0, 0, 1]])
            R_opt = R_body @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
            q = mat_to_quat(R_opt)
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
            msgs.append(t)
        self.tfb.sendTransform(msgs)

    def camera_info(self, p, stamp):
        m = CameraInfo()
        m.header.stamp, m.header.frame_id = stamp, p["frame"]
        m.width, m.height = VW, VH
        m.distortion_model = "plumb_bob"
        m.d = [0.0] * 5
        m.k = [p["f"], 0.0, VW / 2, 0.0, p["f"], VH / 2, 0.0, 0.0, 1.0]
        m.r = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
        m.p = [p["f"], 0.0, VW / 2, 0.0, 0.0, p["f"], VH / 2, 0.0, 0.0, 0.0, 1.0, 0.0]
        return m

    # ------------------------------------------------------------------ main loop
    def on_clock(self, msg):
        if self.boxes == "silhouette":                          # silhouette mode works from /baseline/silhouettes
            return
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        if t + 1e-6 < self.next_t:
            return
        self.next_t = t + 1.0 / self.rate
        if self.ego is None:
            for x in self.world.get_actors().filter("vehicle.*"):
                if x.attributes.get("role_name") == "ego_vehicle":
                    self.ego = x
            if self.ego is None:
                return
        etf = self.ego.get_transform()
        E = np.array(etf.get_matrix())                          # actor (y right) -> world
        Einv = np.array(etf.get_inverse_matrix())
        actors = [x for x in self.world.get_actors() if (x.type_id.startswith("vehicle.") or x.type_id.startswith("walker.")) and x.id != self.ego.id
                  and x.get_location().distance(etf.location) < 120.0]
        frame = int(round(t * 1000))
        self.stats["actors"] += len(actors)
        outs = {p["i"]: [] for p in self.pods}
        if self.boxes == "silhouette":
            outs = ("sil", [e for e in (self.sil_entry(x, E) for x in actors) if e])
        for x in (actors if self.boxes != "silhouette" else []):
            cls = "person" if x.type_id.startswith("walker.") else "vehicle"
            bb = x.bounding_box
            corners_w = [np.array([v.x, v.y, v.z]) for v in bb.get_world_vertices(x.get_transform())]
            centre_w = np.mean(corners_w, axis=0)
            top_z, bot_z = max(c[2] for c in corners_w), min(c[2] for c in corners_w)
            best = None
            vis_cache = {}                                     # one ray set per pod (its cameras share one position, mm apart)
            for c in self.cams:
                cam_w = self.ego_to_world(E, c["pose_xyz_rpy"][:3])
                fwd, left, up = axes(c["pose_xyz_rpy"][5], c["pose_xyz_rpy"][4])
                fwd_w, up_w = self.dir_to_world(E, fwd), self.dir_to_world(E, up)
                left_w = self.dir_to_world(E, left)
                d = centre_w - cam_w
                z = d @ fwd_w
                if z <= 0.3:
                    continue
                ang_h = math.degrees(math.atan2(-(d @ left_w), z))
                ang_v = math.degrees(math.atan2(d @ up_w, z))
                if abs(ang_h) > c["hfov_deg"] / 2 or abs(ang_v) > c["vfov_deg"] / 2:
                    continue
                rng = float(np.linalg.norm(d))
                full_px = self.lens_px(c, (top_z - bot_z), rng)
                if c["pod"] not in vis_cache:
                    vis_cache[c["pod"]] = self.visible_share(cam_w, centre_w, bot_z, top_z, x, etf)
                vis = vis_cache[c["pod"]]
                px = full_px * vis
                if best is None or px > best[1]:
                    best = (c, px, vis)
            if best is None:
                continue
            c, px, vis = best
            self.stats["in_view"] += 1
            self.stats["visible"] += int(vis >= 0.25)
            m = self.model["conv" if self.conv else "node"][cls]
            pdet = m["pmax"] / (1 + math.exp(-(m["a"] + m["b"] * math.log(max(px, 1e-3)))))
            h = int(hashlib.sha256(f"{self.seed}/{frame}/{c['name']}/{x.id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            if vis < 0.25 or (h >= pdet and not self.oracle):
                continue
            pod = next(p for p in self.pods if p["name"] == c["pod"])
            sig = 0.0 if self.oracle else self.model.get("box_sigma_frac", 0.05)
            noise = np.random.default_rng(int(h * 1e9)).normal(0, 1, 4) * sig
            lab = roi_label(x.type_id, x.attributes.get("base_type", ""))
            box = self.project_box(pod, E, corners_w)
            if box is None:
                continue
            outs[pod["i"]].append((lab, noise, box))
            self.stats["detected"] += 1
            self.stats[cls] += 1
        # A14: the boxes are cached per tick and published when the LiDAR frame of that tick arrives, with the LiDAR
        # frame's stamp (simulation of cameras triggered by the LiDAR sweep); publishing on /clock at 30 Hz put two
        # ROI messages into one fusion collector and stamped them with the received clock, not the capture tick
        self.cache[round(t, 3)] = outs
        for k in [k for k in self.cache if k < t - 1.0]:
            del self.cache[k]
        self.flush()
        if t >= self.next_log:                                 # running totals, so an empty emulator is visible in the log
            self.next_log = t + 10.0
            self.get_logger().info(f"stats t={t:.1f}: " + json.dumps(self.stats) + f" lidar-synced publishes {self.n_pub}, misses {self.n_miss}"
                                   + (f", silhouette frames {len(self.sil)}, missing silhouettes {self.n_nosil}" if self.boxes == "silhouette" else "")
                                   + (f", last miss: lidar t={self.last_miss[0]:.3f}, cache {self.last_miss[1]}" if self.last_miss else ""))

    # ------------------------------------------------------------------ silhouette mode (A14)
    def sil_entry(self, a, E):
        """Per actor state of the capture tick ([id, type_id, base_type, 4x4 matrix, bb location, bb extent], from the
        bridge's world snapshot): the cameras that have it in their FOV, with its full (unoccluded) pixel height through
        the node lens model and its projected-box height in the pod's virtual image. No CARLA calls here: while the
        segmentation cameras render, a second CARLA client is answered only every few seconds (MEASURED 2026-11-20)."""
        aid, tid, base, M, bl, be = a
        M = np.array(M).reshape(4, 4)
        loc = np.array([[bl[0] + sx * be[0], bl[1] + sy * be[1], bl[2] + sz * be[2], 1.0]
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        corners_w = list((M @ loc.T).T[:, :3])
        centre_w = np.mean(corners_w, axis=0)
        if np.linalg.norm(centre_w[:2] - E[:2, 3]) > 120.0:
            return None
        height = max(c[2] for c in corners_w) - min(c[2] for c in corners_w)
        cands, cub = [], {}
        for c in self.cams:
            cam_w = self.ego_to_world(E, c["pose_xyz_rpy"][:3])
            fwd, left, up = axes(c["pose_xyz_rpy"][5], c["pose_xyz_rpy"][4])
            fwd_w, up_w, left_w = self.dir_to_world(E, fwd), self.dir_to_world(E, up), self.dir_to_world(E, left)
            d = centre_w - cam_w
            z = d @ fwd_w
            if z <= 0.3:
                continue
            if abs(math.degrees(math.atan2(-(d @ left_w), z))) > c["hfov_deg"] / 2 or abs(math.degrees(math.atan2(d @ up_w, z))) > c["vfov_deg"] / 2:
                continue
            pod = next(p for p in self.pods if p["name"] == c["pod"])
            if pod["i"] not in cub:
                bx = self.project_box(pod, E, corners_w)
                cub[pod["i"]] = (bx[3] - bx[1]) if bx else None
            if cub[pod["i"]]:
                cands.append((c["name"], pod["i"], self.lens_px(c, height, float(np.linalg.norm(d))), cub[pod["i"]]))
        if not cands:
            return None
        cls = "person" if tid.startswith("walker.") else "vehicle"
        return dict(cls=cls, lab=roi_label(tid, base), xid=aid, id16=aid & 0xFFFF, cands=cands)

    def resolve_sil(self, entries, sil, t):
        """Silhouette-mode detection at the LiDAR tick t: visible share = visible-pixel box height / projected-box
        height in that pod's image (clipped to 1); best camera by visible pixels; same pdet curve, seeding and noise
        as the cuboid mode; box = the visible-pixel box."""
        outs = {p["i"]: [] for p in self.pods}
        frame = int(round(t * 1000))
        for e in entries:
            best = None
            for cname, pi, full_px, cub_h in e["cands"]:
                sb = sil.get(pi, {}).get(e["id16"])
                if sb is None or sb[4] < MIN_SIL_PX:
                    continue
                vis = float(min(1.0, (sb[3] - sb[1]) / max(float(cub_h), 1e-3)))
                if best is None or full_px * vis > best[1]:
                    best = (cname, full_px * vis, vis, pi, sb)
            if best is None:
                continue
            cname, px, vis, pi, sb = best
            self.stats["in_view"] += 1
            self.stats["visible"] += int(vis >= 0.25)
            m = self.model["conv" if self.conv else "node"][e["cls"]]
            pdet = m["pmax"] / (1 + math.exp(-(m["a"] + m["b"] * math.log(max(px, 1e-3)))))
            h = int(hashlib.sha256(f"{self.seed}/{frame}/{cname}/{e['xid']}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            if vis < 0.25 or (h >= pdet and not self.oracle):
                continue
            sig = 0.0 if self.oracle else self.model.get("box_sigma_frac", 0.05)
            outs[pi].append((e["lab"], np.random.default_rng(int(h * 1e9)).normal(0, 1, 4) * sig, sb[:4]))
            self.stats["detected"] += 1
            self.stats[e["cls"]] += 1
        return outs

    @staticmethod
    def _t(st):
        return round(st.sec + st.nanosec * 1e-9, 3)

    # ------------------------------------------------------------------ silhouettes from the bridge (A14)
    def on_sil(self, msg):
        t0 = time.time()
        d = json.loads(msg.data)
        if d.get("ego") is None:
            return
        k = VW / d["w"]
        t = round(d["t"], 3)
        self.sil[t] = dict(pods={int(i): {int(a): (b[0] * k, b[1] * k, b[2] * k, b[3] * k, b[4]) for a, b in pod.items()}
                                 for i, pod in d["pods"].items()},
                           E=np.array(d["ego"]).reshape(4, 4), actors=d["actors"])
        for x in [x for x in self.sil if x < t - 2.0]:
            del self.sil[x]
        self.flush()
        self.cb_time["sil"] = self.cb_time.get("sil", 0.0) + time.time() - t0

    def ready(self, t):
        if self.boxes == "silhouette":                         # everything needed comes with the tick's silhouettes
            return t in self.sil
        return bool(self.cache) and t <= max(self.cache) + 1e-6

    def flush(self):
        newest = max(list(self.sil) + list(self.cache), default=None)
        for st in list(self.pending):
            t = self._t(st)
            if self.ready(t):
                self.pending.remove(st)
                self.try_publish(st)
            elif newest is not None and t < newest - 1.0:      # gave up on this frame
                self.pending.remove(st)
                self.n_miss += 1
                self.last_miss = (t, "no silhouettes" if self.boxes == "silhouette" else "no decisions")

    def on_lidar(self, msg):
        t0 = time.time()
        t = self._t(msg.header.stamp)
        self.pending.append(msg.header.stamp)
        self.pending = self.pending[-20:]
        self.flush()
        self.cb_time["lidar"] = self.cb_time.get("lidar", 0.0) + time.time() - t0
        if self.boxes == "silhouette" and t >= self.next_log:
            self.next_log = t + 10.0
            self.get_logger().info(f"stats t={t:.1f}: " + json.dumps(self.stats) + f" lidar-synced publishes {self.n_pub}, misses {self.n_miss}"
                                   + f", silhouette frames {len(self.sil)}, callback time s {json.dumps({k: round(v, 1) for k, v in self.cb_time.items()})}"
                                   + (f", last miss: lidar t={self.last_miss[0]:.3f}, {self.last_miss[1]}" if self.last_miss else ""))

    def try_publish(self, st):
        t = self._t(st)
        if self.boxes == "silhouette":
            s = self.sil[t]
            t1 = time.time()
            entries = [e for e in (self.sil_entry(a, s["E"]) for a in s["actors"]) if e]
            self.stats["actors"] += len(s["actors"])
            outs = self.resolve_sil(entries, s["pods"], t)
            self.cb_time["resolve"] = self.cb_time.get("resolve", 0.0) + time.time() - t1
            self.n_pub += 1
            self.publish_rois(outs, st)
            return
        outs = self.cache.get(t)
        if outs is None:                                       # emulator ran at a lower rate: nearest cached tick within 0.05 s
            near = min(self.cache, key=lambda k: abs(k - t), default=None)
            if near is None or abs(near - t) > 0.051:
                self.n_miss += 1
                self.last_miss = (t, (min(self.cache), max(self.cache), len(self.cache)) if self.cache else None)
                return
            outs = self.cache[near]
        self.n_pub += 1
        self.publish_rois(outs, st)

    def publish_rois(self, outs, stamp):
        for p in self.pods:
            o = DetectedObjectsWithFeature()
            o.header.stamp, o.header.frame_id = stamp, p["frame"]
            for lab, noise, box in outs[p["i"]]:
                w_, h_ = box[2] - box[0], box[3] - box[1]
                x0, y0, x1, y1 = box[0] + noise[0] * w_, box[1] + noise[1] * h_, box[2] + noise[2] * w_, box[3] + noise[3] * h_
                x0, y0, x1, y1 = max(0, x0), max(0, y0), min(VW - 1, x1), min(VH - 1, y1)
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                f = DetectedObjectWithFeature()
                f.object.existence_probability = 0.9
                f.object.classification = [ObjectClassification(label=lab, probability=0.9)]
                f.feature.roi = RegionOfInterest(x_offset=int(x0), y_offset=int(y0), width=int(x1 - x0), height=int(y1 - y0), do_rectify=False)
                o.feature_objects.append(f)
            self.pub_roi[p["i"]].publish(o)
            self.pub_info[p["i"]].publish(self.camera_info(p, stamp))

    # ------------------------------------------------------------------ geometry helpers
    def ego_to_world(self, E, xyz):
        """Ego frame point (y left, origin rear axle on the ground) -> world."""
        a = np.array([xyz[0] + self.origin[0], -(xyz[1] + self.origin[1]), xyz[2] + self.origin[2], 1.0])
        return (E @ a)[:3]

    def dir_to_world(self, E, d):
        return E[:3, :3] @ np.array([d[0], -d[1], d[2]])

    def lens_px(self, c, height_m, rng):
        W = c["crop"]["network_input_px"][0]
        if c["crop"]["mode"] == "full":                      # equisolid, centre focal length
            fo = (W / 2) / (2 * math.sin(math.radians(c["hfov_deg"]) / 4))
            return fo * height_m / rng
        if c["crop"]["mode"] == "conv1280":
            return c["f_network_px"] * height_m / rng
        return c["f_network_px"] * height_m / rng

    @staticmethod
    def grown(bb, m):
        return carla.BoundingBox(bb.location, carla.Vector3D(bb.extent.x + m, bb.extent.y + m, bb.extent.z + m))

    def visible_share(self, cam_w, centre_w, bot_z, top_z, actor, etf):
        clear = 0
        ego_bb, ego_tf = self.grown(self.ego.bounding_box, 0.3), etf
        tgt_bb, tgt_tf = self.grown(actor.bounding_box, 0.3), actor.get_transform()
        for frac in (0.25, 0.5, 0.85):
            tgt = carla.Location(float(centre_w[0]), float(centre_w[1]), float(bot_z + frac * (top_z - bot_z)))
            hits = self.world.cast_ray(carla.Location(*map(float, cam_w)), tgt)
            # skip the ego's own body and unlabelled (CityObjectLabel.NONE) geometry: invisible collision volumes that
            # do not hide anything from a camera (MEASURED: a NONE plane 2.3 m in front of a walker blocked every ray)
            first = next((h.location for h in hits if not ego_bb.contains(h.location, ego_tf)
                          and (h.label != carla.CityObjectLabel.NONE or tgt_bb.contains(h.location, tgt_tf))), None)
            if first is None or tgt_bb.contains(first, tgt_tf):
                clear += 1
        return clear / 3.0

    def project_box(self, pod, E, corners_w):
        pod_w = self.ego_to_world(E, pod["pos"])
        fwd, left, up = axes(pod["yaw"], 0.0)
        fwd_w, left_w, up_w = self.dir_to_world(E, fwd), self.dir_to_world(E, left), self.dir_to_world(E, up)
        us, vs = [], []
        for cw in corners_w:
            d = cw - pod_w
            z = d @ fwd_w
            if z <= 0.1:
                return None
            us.append(VW / 2 - pod["f"] * (d @ left_w) / z)
            vs.append(VH / 2 - pod["f"] * (d @ up_w) / z)
        return [min(us), min(vs), max(us), max(vs)]


def mat_to_quat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return (0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="host.docker.internal")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--boxes", choices=("silhouette", "cuboid"), default="silhouette")
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Emulator(a)
    rclpy.spin(node)


if __name__ == "__main__":
    main()
