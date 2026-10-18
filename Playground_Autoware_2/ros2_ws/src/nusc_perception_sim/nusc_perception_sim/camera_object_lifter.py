"""2D boxes from 6 cameras -> one list of 3D objects ("lifting").

Input : /perception/object_recognition/detection/rois{i}   (Autoware YOLOX, 2D boxes in pixels)
        /sensing/camera/camera{i}/camera_info               (intrinsics K)
        /tf, /tf_static                                     (where each camera is, where the car is)
Output: /perception/object_recognition/detection/objects    (DetectedObjects in base_link)

THE IDEA (flat-ground assumption)
  A 2D box says "something is in this direction" but not how far. If we assume the
  object stands on a flat road, the bottom-centre pixel (u, v) of its box is where it
  touches the ground. That pixel defines a ray from the camera:
        d_cam = K^-1 [u, v, 1]^T            (direction in the camera frame)
        d     = R_base_cam d_cam            (same direction in base_link)
  The camera sits at height h above the ground (z = 0 in base_link), so the ray hits
  the ground after travelling   s = -c_z / d_z   (c = camera position), giving
        p_ground = c + s * d.
  That is the visible contact point. The object's centre is a bit further along the
  ray (we see its near face), so we push the point back by half the object's depth.

WHY IT BREAKS DOWN WITH DISTANCE
  For a pixel row v below the horizon row v0, distance ~ f * h / (v - v0).
  Differentiate: dDistance/dv = -distance^2 / (f * h). With f ~ 1260 px and h ~ 1.5 m,
  one pixel of box error is ~5 cm at 10 m but ~1.3 m at 50 m. We put exactly that into
  the position covariance so the tracker knows far detections are vague.
  Also wrong when: the road slopes, the box bottom is occluded or cut off by the image
  edge, or the object is not on the ground at all.

ORIENTATION AND SIZE
  A 2D box gives neither. We use per-class typical sizes (config/cameras.yaml) and
  assume objects are aligned with the ego car (true for most traffic in a lane), and
  tell the tracker the orientation is not trustworthy (orientation_availability).

MERGING 6 CAMERAS INTO ONE MESSAGE
  The cameras fire at different times (spread ~50 ms). Every camera result is first
  stored in the fixed `map` frame using the car pose at THAT camera's timestamp. When
  the anchor camera (front) arrives we collect the latest result of every camera,
  move them all into base_link at the anchor time (motion compensation) and remove
  duplicates seen by two overlapping cameras.
"""
import math

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from autoware_perception_msgs.msg import (DetectedObject, DetectedObjects,
                                          ObjectClassification, Shape)
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from tier4_perception_msgs.msg import DetectedObjectsWithFeature

from . import geometry as geo
from . import labels as lab
from .common import TfRetryQueue, on_time_jump_back


class CameraObjectLifter(Node):
    def __init__(self):
        super().__init__('camera_object_lifter')
        cfg_path = get_package_share_directory('nusc_perception_sim') + '/config/cameras.yaml'
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        self.declare_parameter('cameras', list(cfg['cameras'].keys()))
        self.declare_parameter('max_range', 60.0)          # [m] ignore ground hits further away
        self.declare_parameter('merge_distance', 2.0)      # [m] same-class objects closer than this = duplicate
        self.declare_parameter('max_camera_age', 0.15)     # [s] camera result older than this is not merged
        self.declare_parameter('pixel_sigma', 3.0)         # [px] assumed box-bottom error, sets covariance
        self.declare_parameter('min_score', 0.35)
        self.cameras = list(self.get_parameter('cameras').value)
        self.max_range = self.get_parameter('max_range').value
        self.merge_distance = self.get_parameter('merge_distance').value
        self.max_age = self.get_parameter('max_camera_age').value
        self.pixel_sigma = self.get_parameter('pixel_sigma').value
        self.min_score = self.get_parameter('min_score').value
        self.priors = {name: v for name, v in cfg['size_priors'].items()}
        self.anchor = self.cameras[0]

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.K = {}             # camera -> 3x3 intrinsics
        self.img_size = {}      # camera -> (width, height)
        self.latest = {}        # camera -> (stamp_sec, [object dicts in map frame])

        for cam in self.cameras:
            idx = cam.replace('camera', '')
            self.create_subscription(CameraInfo, f'/sensing/camera/{cam}/camera_info',
                                     lambda m, c=cam: self.on_info(c, m), qos_profile_sensor_data)
            self.create_subscription(DetectedObjectsWithFeature,
                                     f'/perception/object_recognition/detection/rois{idx}',
                                     lambda m, c=cam: self.on_rois(c, m), 10)
        self.pub = self.create_publisher(DetectedObjects, '/perception/object_recognition/detection/objects', 10)
        # Dashboard switch to simulate a failed camera: its detections are ignored.
        self.disabled = set()
        self.create_subscription(String, '/sim/disabled_cameras', self.on_disabled, 1)
        self.pending = TfRetryQueue(self, self.process_rois)
        on_time_jump_back(self, self.tf_buffer, self.reset)
        self.get_logger().info(f'lifting 2D boxes from {self.cameras}, anchor={self.anchor}')

    def reset(self):
        self.latest.clear()
        self.pending.clear()

    def on_disabled(self, msg):
        self.disabled = {c for c in msg.data.split(',') if c}
        for c in self.disabled:
            self.latest.pop(c, None)
        alive = [c for c in self.cameras if c not in self.disabled]
        self.anchor = alive[0] if alive else self.cameras[0]

    # ------------------------------------------------------------------------------
    def on_info(self, cam, msg):
        self.K[cam] = np.array(msg.k, dtype=float).reshape(3, 3)
        self.img_size[cam] = (msg.width, msg.height)

    def on_rois(self, cam, msg):
        if cam not in self.K or cam in self.disabled:
            return  # no intrinsics yet, or camera switched off
        try:
            self.process_rois(cam, msg)
        except TransformException:
            self.pending.add(cam, msg)   # TF for this instant not received yet: retry shortly

    def process_rois(self, cam, msg):
        stamp = Time.from_msg(msg.header.stamp)
        # T_base_cam is static; T_map_base comes from /tf at this camera's capture time
        t_bc = self.tf_buffer.lookup_transform('base_link', msg.header.frame_id or f'{cam}/camera_optical_link', Time())
        t_mb = self.tf_buffer.lookup_transform('map', 'base_link', stamp)
        T_base_cam = geo.transform_msg_to_T(t_bc.transform)
        T_map_base = geo.transform_msg_to_T(t_mb.transform)

        objects = []
        for fo in msg.feature_objects:
            obj = self.lift_one(cam, fo, T_base_cam)
            if obj is None:
                continue
            p_map = T_map_base @ np.array([obj['x'], obj['y'], 0.0, 1.0])
            obj['x_map'], obj['y_map'] = p_map[0], p_map[1]
            obj['yaw_map'] = obj['yaw'] + math.atan2(T_map_base[1, 0], T_map_base[0, 0])
            objects.append(obj)
        self.latest[cam] = (stamp.nanoseconds * 1e-9, objects)

        if cam == self.anchor:
            self.publish_merged(msg.header.stamp, T_map_base)

    def lift_one(self, cam, fo, T_base_cam):
        cls = fo.object.classification
        if not cls:
            return None
        label, score = cls[0].label, cls[0].probability
        if score < self.min_score or label not in lab.NAMES:
            return None
        roi = fo.feature.roi
        if roi.width == 0 or roi.height == 0:
            return None
        u = roi.x_offset + roi.width / 2.0
        v = roi.y_offset + roi.height          # bottom edge = ground contact
        truncated = v >= self.img_size[cam][1] - 2  # box runs off the bottom of the image

        d_cam = np.linalg.solve(self.K[cam], np.array([u, v, 1.0]))
        d = T_base_cam[:3, :3] @ d_cam
        c = T_base_cam[:3, 3]
        if d[2] >= -1e-6:
            return None                        # ray points at or above the horizon
        s = -c[2] / d[2]
        p = c + s * d
        rng = math.hypot(p[0], p[1])
        if rng > self.max_range:
            return None

        length, width, height = self.priors[lab.NAMES[label]]
        # push from the visible face to the centre along the horizontal viewing direction
        ray_xy = np.array([d[0], d[1]]) / max(1e-6, math.hypot(d[0], d[1]))
        half_depth = (length + width) / 4.0
        x, y = p[0] + ray_xy[0] * half_depth, p[1] + ray_xy[1] * half_depth

        # range uncertainty from pixel error: sigma_r = r^2 / (f * h) * sigma_px
        f = self.K[cam][1, 1]
        sigma_r = rng * rng / (f * c[2]) * self.pixel_sigma + 0.3
        sigma_t = rng * self.pixel_sigma / f + 0.3  # lateral: much smaller
        if truncated:
            sigma_r *= 3.0
        return {'label': label, 'score': score, 'x': x, 'y': y, 'yaw': 0.0,
                'size': (length, width, height), 'sigma_r': sigma_r, 'sigma_t': sigma_t,
                'bearing': math.atan2(ray_xy[1], ray_xy[0]), 'camera': cam}

    # ------------------------------------------------------------------------------
    def publish_merged(self, stamp_msg, T_map_base_anchor):
        t_anchor = Time.from_msg(stamp_msg).nanoseconds * 1e-9
        T_base_map = geo.invert_T(T_map_base_anchor)
        yaw_base_map = math.atan2(T_base_map[1, 0], T_base_map[0, 0])
        candidates = []
        for cam, (t, objs) in self.latest.items():
            if abs(t - t_anchor) > self.max_age:
                continue
            for o in objs:
                q = T_base_map @ np.array([o['x_map'], o['y_map'], 0.0, 1.0])
                candidates.append({**o, 'x': q[0], 'y': q[1], 'yaw': o['yaw_map'] + yaw_base_map})

        # greedy duplicate removal: highest score first, drop same-class neighbours
        candidates.sort(key=lambda o: -o['score'])
        kept = []
        for o in candidates:
            if all(not (k['label'] == o['label'] and
                        math.hypot(k['x'] - o['x'], k['y'] - o['y']) < self.merge_distance) for k in kept):
                kept.append(o)

        out = DetectedObjects()
        out.header.stamp = stamp_msg
        out.header.frame_id = 'base_link'
        for o in kept:
            out.objects.append(self.to_msg(o))
        self.pub.publish(out)

    @staticmethod
    def to_msg(o):
        m = DetectedObject()
        m.existence_probability = float(o['score'])
        m.classification = [ObjectClassification(label=o['label'], probability=float(o['score']))]
        pose = m.kinematics.pose_with_covariance
        pose.pose.position.x, pose.pose.position.y = float(o['x']), float(o['y'])
        pose.pose.position.z = o['size'][2] / 2.0
        q = geo.quat_to_ros(geo.yaw_to_quat(o['yaw']))
        pose.pose.orientation.x, pose.pose.orientation.y = q['x'], q['y']
        pose.pose.orientation.z, pose.pose.orientation.w = q['z'], q['w']
        # covariance: rotate the (range, lateral) ellipse into x/y
        b = o['bearing']
        R = np.array([[math.cos(b), -math.sin(b)], [math.sin(b), math.cos(b)]])
        C = R @ np.diag([o['sigma_r'] ** 2, o['sigma_t'] ** 2]) @ R.T
        cov = [0.0] * 36
        cov[0], cov[1], cov[6], cov[7] = C[0, 0], C[0, 1], C[1, 0], C[1, 1]
        cov[14] = 1.0
        cov[35] = (math.pi / 4) ** 2
        pose.covariance = cov
        m.kinematics.has_position_covariance = True
        m.kinematics.orientation_availability = 0  # UNAVAILABLE
        m.shape.type = Shape.BOUNDING_BOX
        m.shape.dimensions.x, m.shape.dimensions.y, m.shape.dimensions.z = map(float, o['size'])
        return m


def main():
    rclpy.init()
    rclpy.spin(CameraObjectLifter())


if __name__ == '__main__':
    main()
