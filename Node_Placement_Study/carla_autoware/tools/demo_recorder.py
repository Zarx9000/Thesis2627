#!/usr/bin/env python3
"""Record what each stage of the Autoware pipeline produces, for the demo video.

Everything is keyed by simulation (game) time, the same clock the bridge uses for the
passenger/chase camera JPEGs. Output in <out_dir>:
  cams/camera{i}/<t>.jpg          320x180 thumbnails of the 6 nuScenes cameras (sensing)
  rois.jsonl                      YOLOX 2D boxes per camera (perception, camera)
  lidar/<t>.npy                   LiDAR points after preprocessing, base_link, float16 (sensing)
  radar.jsonl                     clustered radar objects, base_link (sensing)
  objects.jsonl                   final perception output: tracked + predicted objects, map
  trajectory.jsonl                planned trajectory, map (planning)
  ego.jsonl                       localisation pose + speed (localization)
  control.jsonl                   control command (steer angle, target speed, accel)
  actuation.jsonl                 actuation command (throttle, brake, steering wheel)
  lights.jsonl, mode.jsonl, factors.jsonl   traffic lights, operation mode, stop reasons
  (A15, fusion video) stage_lidar.jsonl / stage_fusion.jsonl / stage_merged.jsonl: CenterPoint (LiDAR only), camera-
  LiDAR fusion clusters, merged detection, base_link; front/<t>.jpg: CAM_FRONT at 960x540; calib_front.json: CAM_FRONT
  intrinsics and the base_link -> camera transform (to project LiDAR points into the front image)

Usage: python3 demo_recorder.py <out_dir>
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy

from autoware_adapi_v1_msgs.msg import OperationModeState, VelocityFactorArray
from autoware_control_msgs.msg import Control
from autoware_perception_msgs.msg import DetectedObjects, PredictedObjects, TrafficLightGroupArray
from autoware_planning_msgs.msg import Trajectory
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, PointCloud2
from tier4_perception_msgs.msg import DetectedObjectsWithFeature
from tier4_vehicle_msgs.msg import ActuationCommandStamped

LABELS = ["unknown", "car", "truck", "bus", "trailer", "motorcycle", "bicycle", "pedestrian"]


def ts(stamp):
    return round(stamp.sec + stamp.nanosec * 1e-9, 3)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Recorder(Node):
    def __init__(self, out):
        super().__init__("demo_recorder", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.out = Path(out)
        self.files = {}
        self.last = {}
        for i in range(6):
            (self.out / "cams" / f"camera{i}").mkdir(parents=True, exist_ok=True)
            self.create_subscription(Image, f"/sensing/camera/camera{i}/image_raw",
                                     lambda m, i=i: self.on_image(i, m), qos_profile_sensor_data)
            self.create_subscription(DetectedObjectsWithFeature, f"/perception/object_recognition/detection/rois{i}",
                                     lambda m, i=i: self.on_rois(i, m), 10)
        (self.out / "lidar").mkdir(parents=True, exist_ok=True)
        self.create_subscription(PointCloud2, "/sensing/lidar/concatenated/pointcloud", self.on_lidar,
                                 qos_profile_sensor_data)
        self.create_subscription(DetectedObjects, "/sensing/radar/detected_objects", self.on_radar, 10)
        self.create_subscription(PredictedObjects, "/perception/object_recognition/objects", self.on_objects, 10)
        self.create_subscription(Trajectory, "/planning/trajectory", self.on_traj, 10)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.on_ego, 10)
        self.create_subscription(Control, "/control/command/control_cmd", self.on_control, 10)
        self.create_subscription(ActuationCommandStamped, "/control/command/actuation_cmd", self.on_act, 10)
        self.create_subscription(TrafficLightGroupArray, "/perception/traffic_light_recognition/traffic_signals",
                                 self.on_lights, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OperationModeState, "/api/operation_mode/state",
                                 lambda m: self.write("mode", dict(t=ts(m.stamp), mode=int(m.mode))), latched)
        self.create_subscription(VelocityFactorArray, "/api/planning/velocity_factors", self.on_factors, 10)
        D = "/perception/object_recognition/detection"
        for name, topic in (("stage_lidar", f"{D}/centerpoint/objects"),
                            ("stage_fusion", f"{D}/clustering/camera_lidar_fusion/objects"),
                            ("stage_merged", f"{D}/objects"),
                            ("stage_irregular", f"{D}/irregular_object/objects")):
            self.create_subscription(DetectedObjects, topic, lambda m, name=name: self.on_stage(name, m), 10)
        # tracker internals (2026-11-23, FUSION_FIX problem 12: why a crossing pedestrian is confirmed later with the
        # camera channels): confirmed tracks with their id, and the tentative (not yet published) tracks, which the
        # tracker publishes when publish_tentative_objects is true (overlay multi_object_tracker_node.param.yaml)
        from autoware_perception_msgs.msg import TrackedObjects
        T = "/perception/object_recognition/tracking"
        for name, topic in (("trk_confirmed", f"{T}/objects"),
                            ("trk_tentative", f"{T}/multi_object_tracker/debug/tentative_objects")):
            self.create_subscription(TrackedObjects, topic, lambda m, name=name: self.on_tracked(name, m), 10)
        (self.out / "front").mkdir(parents=True, exist_ok=True)
        from sensor_msgs.msg import CameraInfo
        from tf2_ros import Buffer, TransformListener
        self.tfb = Buffer()
        self.tfl = TransformListener(self.tfb, self)
        self.calib_done = False
        self.create_subscription(CameraInfo, "/sensing/camera/camera0/camera_info", self.on_info0, 10)

    def write(self, name, rec):
        f = self.files.get(name)
        if f is None:
            f = self.files[name] = open(self.out / f"{name}.jsonl", "w")
        f.write(json.dumps(rec) + "\n")
        f.flush()  # low-rate streams (mode) would otherwise sit in the buffer until exit

    def throttle(self, key, t, period):
        if t - self.last.get(key, -1e9) < period:
            return True
        self.last[key] = t
        return False

    def on_image(self, i, m):
        t = ts(m.header.stamp)
        ch = 4 if m.encoding in ("bgra8", "rgba8") else 3
        img = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.width, ch)[:, :, :3]
        small = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
        if i == 0:
            cv2.imwrite(str(self.out / "front" / f"{t:010.3f}.jpg"), cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(self.out / "cams" / f"camera{i}" / f"{t:010.3f}.jpg"), small,
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
        self.write("caminfo", dict(t=t, cam=i, w=m.width, h=m.height))

    def on_info0(self, m):
        if self.calib_done:
            return
        try:
            tr = self.tfb.lookup_transform(m.header.frame_id, "base_link", rclpy.time.Time())
        except Exception:
            return
        q, p = tr.transform.rotation, tr.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        json.dump(dict(w=m.width, h=m.height, P=list(m.p), R_cam_from_base=R, t_cam_from_base=[p.x, p.y, p.z]),
                  open(self.out / "calib_front.json", "w"))
        self.calib_done = True

    def on_stage(self, name, m):
        objs = []
        for o in m.objects:
            p = o.kinematics.pose_with_covariance.pose
            lab = LABELS[max(o.classification, key=lambda c: c.probability).label] if o.classification else "unknown"
            objs.append([round(p.position.x, 2), round(p.position.y, 2), round(yaw_of(p.orientation), 3),
                         round(o.shape.dimensions.x, 2), round(o.shape.dimensions.y, 2), lab])
        self.write(name, dict(t=ts(m.header.stamp), frame=m.header.frame_id, objects=objs))

    def on_tracked(self, name, m):
        objs = []
        for o in m.objects:
            p = o.kinematics.pose_with_covariance
            tw = o.kinematics.twist_with_covariance.twist.linear
            lab = LABELS[max(o.classification, key=lambda c: c.probability).label] if o.classification else "unknown"
            objs.append(dict(id=bytes(o.object_id.uuid).hex()[:8], x=round(p.pose.position.x, 2),
                             y=round(p.pose.position.y, 2), cxx=round(p.covariance[0], 3), cyy=round(p.covariance[7], 3),
                             v=round(math.hypot(tw.x, tw.y), 2), ex=round(float(o.existence_probability), 3),
                             l=round(o.shape.dimensions.x, 2), w=round(o.shape.dimensions.y, 2), label=lab))
        self.write(name, dict(t=ts(m.header.stamp), frame=m.header.frame_id, objects=objs))

    def on_rois(self, i, m):
        boxes = []
        for fo in m.feature_objects:
            r = fo.feature.roi
            c = fo.object.classification
            lab = LABELS[c[0].label] if c and c[0].label < len(LABELS) else "unknown"
            boxes.append([r.x_offset, r.y_offset, r.width, r.height, lab,
                          round(float(fo.object.existence_probability), 2)])
        self.write("rois", dict(t=ts(m.header.stamp), cam=i, boxes=boxes))

    def on_lidar(self, m):
        t = ts(m.header.stamp)
        if self.throttle("lidar", t, 0.099):
            return
        names = [f.name for f in m.fields]
        off = {f.name: f.offset for f in m.fields}
        raw = np.frombuffer(m.data, dtype=np.uint8).reshape(-1, m.point_step)
        xyz = np.stack([raw[:, off[k]:off[k] + 4].copy().view(np.float32)[:, 0] for k in ("x", "y", "z")], axis=1)
        np.save(self.out / "lidar" / f"{t:010.3f}.npy", xyz[::2].astype(np.float16))
        _ = names

    def on_radar(self, m):
        objs = []
        for o in m.objects:
            p = o.kinematics.pose_with_covariance.pose
            objs.append([round(p.position.x, 2), round(p.position.y, 2), round(yaw_of(p.orientation), 3),
                         round(o.kinematics.twist_with_covariance.twist.linear.x, 2)])
        self.write("radar", dict(t=ts(m.header.stamp), objects=objs))

    def on_objects(self, m):
        objs = []
        for o in m.objects:
            k = o.kinematics
            p = k.initial_pose_with_covariance.pose
            lab = LABELS[o.classification[0].label] if o.classification else "unknown"
            path = []
            if k.predicted_paths:
                best = max(k.predicted_paths, key=lambda pp: pp.confidence)
                path = [[round(q.position.x, 1), round(q.position.y, 1)] for q in best.path[::2]]
            objs.append(dict(x=round(p.position.x, 2), y=round(p.position.y, 2), yaw=round(yaw_of(p.orientation), 3),
                             l=round(o.shape.dimensions.x, 2), w=round(o.shape.dimensions.y, 2), label=lab,
                             v=round(k.initial_twist_with_covariance.twist.linear.x, 2), path=path))
        self.write("objects", dict(t=ts(m.header.stamp), objects=objs))

    def on_traj(self, m):
        t = ts(m.header.stamp)
        if self.throttle("traj", t, 0.099):
            return
        pts = [[round(p.pose.position.x, 2), round(p.pose.position.y, 2), round(p.longitudinal_velocity_mps, 2)]
               for p in m.points[::3]]
        self.write("trajectory", dict(t=t, points=pts))

    def on_ego(self, m):
        t = ts(m.header.stamp)
        if self.throttle("ego", t, 0.049):
            return
        p = m.pose.pose
        self.write("ego", dict(t=t, x=round(p.position.x, 3), y=round(p.position.y, 3),
                               yaw=round(yaw_of(p.orientation), 4), v=round(m.twist.twist.linear.x, 3)))

    def on_control(self, m):
        t = ts(m.stamp)
        if self.throttle("ctrl", t, 0.049):
            return
        self.write("control", dict(t=t, steer=round(m.lateral.steering_tire_angle, 4),
                                   v_target=round(m.longitudinal.velocity, 3),
                                   accel=round(m.longitudinal.acceleration, 3)))

    def on_act(self, m):
        t = ts(m.header.stamp)
        if self.throttle("act", t, 0.049):
            return
        a = m.actuation
        self.write("actuation", dict(t=t, throttle=round(a.accel_cmd, 3), brake=round(a.brake_cmd, 3),
                                     steer=round(a.steer_cmd, 4)))

    def on_lights(self, m):
        t = ts(m.stamp)
        if self.throttle("lights", t, 0.49):
            return
        self.write("lights", dict(t=t, groups={str(g.traffic_light_group_id): int(g.elements[0].color)
                                              for g in m.traffic_light_groups if g.elements}))

    def on_factors(self, m):
        t = ts(m.header.stamp)
        if self.throttle("factors", t, 0.19):
            return
        self.write("factors", dict(t=t, factors=[[f.behavior, round(f.distance, 1), int(f.status)]
                                                 for f in m.factors]))


def main():
    rclpy.init()
    n = Recorder(sys.argv[1])
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    for f in n.files.values():
        f.close()


if __name__ == "__main__":
    main()
