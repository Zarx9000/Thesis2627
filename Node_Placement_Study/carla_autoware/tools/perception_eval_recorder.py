#!/usr/bin/env python3
"""
perception_eval_recorder.py -- object-level record of Autoware perception next to CARLA ground truth, for the
camera-value analysis (WP0). ROS only: the ground truth comes from the bridge on /baseline/gt_actors (2 Hz sim),
so no extra CARLA client is connected (a third client was present in both CARLA crashes of 2026-11-19).

One line per /baseline/gt_actors message in <run_dir>/perception_eval.jsonl:
    t            sim time (s)
    ego_carla    ego [x, y, z, yaw_deg] in CARLA coordinates
    ego_map      ego [x, y, yaw_rad] from /localization/kinematic_state (Autoware map frame), for the frame check
    gt           [[carla_id, kind, type_id, x, y, z, yaw_deg, ext_x, ext_y, ext_z, speed], ...] vehicles and walkers
                 within 120 m of the ego (CARLA coordinates)
    det          Autoware detection output before tracking (/perception/object_recognition/detection/objects):
                 [[label, prob, x, y, yaw_rad, dim_x, dim_y], ...] in its header frame
    det_frame    that frame
    obj          final objects (/perception/object_recognition/objects, map frame): [[label, prob, x, y, vx, vy], ...]
    stages       (A13 probe) every DetectedObjects / DetectedObjectsWithFeature topic under
                 /perception/object_recognition/detection, discovered at run time: {topic: [frame, [[label, x, y], ...]]}
                 (cluster objects without a pose: centroid of the cluster points)
    pts          LiDAR points of /sensing/lidar/concatenated/pointcloud (base_link) inside each GT box (2D box + 0.2 m,
                 0.2 to 2.5 m above the ground): {carla_id: n}
Labels: 0 unknown, 1 car, 2 truck, 3 bus, 4 trailer, 5 motorcycle, 6 bicycle, 7 pedestrian.

    python3 perception_eval_recorder.py <run_dir> --ros-args -p use_sim_time:=true
"""
import json
import math
import sys

import rclpy
import numpy as np
from autoware_perception_msgs.msg import DetectedObjects, PredictedObjects
from sensor_msgs.msg import PointCloud2
from tier4_perception_msgs.msg import DetectedObjectsWithFeature
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


def yaw_q(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def best(o):
    c = max(o.classification, key=lambda c: c.probability) if o.classification else None
    return (int(c.label), round(float(c.probability), 3)) if c else (0, 0.0)


class Rec(Node):
    def __init__(self, run_dir):
        super().__init__("perception_eval_recorder")
        self.out = open(f"{run_dir}/perception_eval.jsonl", "a", buffering=1)
        self.det, self.det_frame, self.obj, self.ego_map = [], "", [], None
        be = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        rel = QoSProfile(depth=5)
        for q in (be, rel):
            self.create_subscription(DetectedObjects, "/perception/object_recognition/detection/objects", self.on_det, q)
            self.create_subscription(PredictedObjects, "/perception/object_recognition/objects", self.on_obj, q)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.on_odom, rel)
        self.create_subscription(String, "/baseline/gt_actors", self.on_gt, QoSProfile(depth=20))
        self.create_subscription(PointCloud2, "/sensing/lidar/concatenated/pointcloud", self.on_cloud, be)
        self.cloud = None
        self.stages, self.stage_subs = {}, set()
        self.create_timer(5.0, self.discover)

    def discover(self):
        for name, types in self.get_topic_names_and_types():
            if not name.startswith("/perception/object_recognition/detection") or name in self.stage_subs:
                continue
            for t in types:
                cls = {"autoware_perception_msgs/msg/DetectedObjects": DetectedObjects,
                       "tier4_perception_msgs/msg/DetectedObjectsWithFeature": DetectedObjectsWithFeature}.get(t)
                if cls is None:
                    continue
                self.stage_subs.add(name)
                for q in (QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT), QoSProfile(depth=2)):
                    self.create_subscription(cls, name, lambda m, n=name: self.on_stage(n, m), q)

    def on_stage(self, name, m):
        out = []
        if hasattr(m, "feature_objects"):
            for f in m.feature_objects:
                o = f.object
                p = o.kinematics.pose_with_covariance.pose.position
                x, y = p.x, p.y
                if abs(x) < 1e-6 and abs(y) < 1e-6 and f.feature.cluster.width * f.feature.cluster.height > 0:
                    c = self.xyz(f.feature.cluster)
                    if len(c):
                        x, y = float(c[:, 0].mean()), float(c[:, 1].mean())
                out.append([best(o)[0], round(x, 2), round(y, 2)])
        else:
            for o in m.objects:
                p = o.kinematics.pose_with_covariance.pose.position
                out.append([best(o)[0], round(p.x, 2), round(p.y, 2)])
        self.stages[name] = [m.header.frame_id, out]

    @staticmethod
    def xyz(pc):
        n = pc.width * pc.height
        if n == 0:
            return np.zeros((0, 3), np.float32)
        off = {f.name: f.offset for f in pc.fields}
        buf = np.frombuffer(bytes(pc.data), dtype=np.uint8).reshape(n, pc.point_step)
        return np.stack([buf[:, off[k]:off[k] + 4].copy().view(np.float32)[:, 0] for k in ("x", "y", "z")], axis=1)

    def on_cloud(self, m):
        self.cloud = m

    def count_points(self, g):
        if self.cloud is None:
            return {}
        P = self.xyz(self.cloud)
        ex, ey, _, eyaw = g["ego_carla"]
        c, s_ = math.cos(math.radians(eyaw)), math.sin(math.radians(eyaw))
        out = {}
        for a in g["gt"]:
            aid, kind, tid, x, y, z, yaw, lx, ly = a[:9]
            dx, dy = x - ex, y - ey
            fx, fy = dx * c + dy * s_ + 1.399, -(-dx * s_ + dy * c)       # CARLA centre -> base_link (rear axle, y left)
            if math.hypot(fx, fy) > 120:
                continue
            ya = -math.radians(yaw - eyaw)
            rx = (P[:, 0] - fx) * math.cos(ya) + (P[:, 1] - fy) * math.sin(ya)
            ry = -(P[:, 0] - fx) * math.sin(ya) + (P[:, 1] - fy) * math.cos(ya)
            m = (np.abs(rx) <= lx + 0.2) & (np.abs(ry) <= ly + 0.2) & (P[:, 2] > 0.2) & (P[:, 2] < 2.5)
            out[str(aid)] = int(m.sum())
        return out

    def on_det(self, m):
        self.det_frame = m.header.frame_id
        self.det = []
        for o in m.objects:
            p = o.kinematics.pose_with_covariance.pose
            self.det.append([*best(o), round(p.position.x, 2), round(p.position.y, 2), round(yaw_q(p.orientation), 3),
                             round(o.shape.dimensions.x, 2), round(o.shape.dimensions.y, 2)])

    def on_obj(self, m):
        self.obj = []
        for o in m.objects:
            k = o.kinematics
            p, v = k.initial_pose_with_covariance.pose, k.initial_twist_with_covariance.twist.linear
            self.obj.append([*best(o), round(p.position.x, 2), round(p.position.y, 2), round(v.x, 2), round(v.y, 2)])

    def on_odom(self, m):
        p = m.pose.pose
        self.ego_map = [round(p.position.x, 3), round(p.position.y, 3), round(yaw_q(p.orientation), 4)]

    def on_gt(self, m):
        g = json.loads(m.data)
        g.update(ego_map=self.ego_map, det=self.det, det_frame=self.det_frame, obj=self.obj, stages=dict(self.stages))
        try:
            g["pts"] = self.count_points(g)
        except Exception as e:                       # never lose the record for the point count
            g["pts_error"] = str(e)[:100]
        self.out.write(json.dumps(g) + "\n")


def main():
    rclpy.init(args=sys.argv)
    node = Rec(sys.argv[1])
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
