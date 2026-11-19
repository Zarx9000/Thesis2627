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
Labels: 0 unknown, 1 car, 2 truck, 3 bus, 4 trailer, 5 motorcycle, 6 bicycle, 7 pedestrian.

    python3 perception_eval_recorder.py <run_dir> --ros-args -p use_sim_time:=true
"""
import json
import math
import sys

import rclpy
from autoware_perception_msgs.msg import DetectedObjects, PredictedObjects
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
        g.update(ego_map=self.ego_map, det=self.det, det_frame=self.det_frame, obj=self.obj)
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
