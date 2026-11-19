#!/usr/bin/env python3
"""
perception_eval_recorder.py -- object-level record of Autoware perception next to CARLA ground truth, for the
camera-value analysis (WP0). Read-only CARLA client (same pattern as node_roi_emulator.py).

Every 0.5 s of sim time writes one line to <run_dir>/perception_eval.jsonl:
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

import carla
import rclpy
from autoware_perception_msgs.msg import DetectedObjects, PredictedObjects
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock


def yaw_q(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def best(o):
    c = max(o.classification, key=lambda c: c.probability) if o.classification else None
    return (int(c.label), round(float(c.probability), 3)) if c else (0, 0.0)


class Rec(Node):
    def __init__(self, run_dir, host="host.docker.internal"):
        super().__init__("perception_eval_recorder")
        self.out = open(f"{run_dir}/perception_eval.jsonl", "a", buffering=1)
        self.client = carla.Client(host, 2000)
        self.client.set_timeout(30.0)
        self.world = self.client.get_world()
        self.ego, self.last_t, self.det, self.det_frame, self.obj, self.ego_map = None, -1.0, [], "", [], None
        be = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        rel = QoSProfile(depth=5)
        self.create_subscription(Clock, "/clock", self.on_clock, be)
        for q in (be, rel):
            self.create_subscription(DetectedObjects, "/perception/object_recognition/detection/objects", self.on_det, q)
            self.create_subscription(PredictedObjects, "/perception/object_recognition/objects", self.on_obj, q)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.on_odom, rel)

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

    def on_clock(self, msg):
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        if t - self.last_t < 0.5:
            return
        self.last_t = t
        try:
            if self.ego is None or not self.ego.is_alive:
                eg = [a for a in self.world.get_actors().filter("vehicle.*") if a.attributes.get("role_name") == "ego_vehicle"]
                if not eg:
                    return
                self.ego = eg[0]
            et = self.ego.get_transform()
            gt = []
            for a in self.world.get_actors():
                if a.id == self.ego.id or not (a.type_id.startswith("vehicle.") or a.type_id.startswith("walker.")):
                    continue
                tf = a.get_transform()
                if tf.location.distance(et.location) > 120.0:
                    continue
                e, v = a.bounding_box.extent, a.get_velocity()
                gt.append([a.id, "walker" if a.type_id.startswith("walker.") else "vehicle", a.type_id,
                           round(tf.location.x, 2), round(tf.location.y, 2), round(tf.location.z, 2), round(tf.rotation.yaw, 1),
                           round(e.x, 2), round(e.y, 2), round(e.z, 2), round(math.hypot(v.x, v.y), 2)])
            rec = dict(t=round(t, 3), ego_carla=[round(et.location.x, 3), round(et.location.y, 3), round(et.location.z, 3),
                                                 round(et.rotation.yaw, 2)],
                       ego_map=self.ego_map, gt=gt, det=self.det, det_frame=self.det_frame, obj=self.obj)
            self.out.write(json.dumps(rec) + "\n")
        except RuntimeError as e:          # CARLA timeout while the server stalls: skip this sample
            self.get_logger().warning(f"carla: {e}")


def main():
    rclpy.init(args=sys.argv)
    node = Rec(sys.argv[1])
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
