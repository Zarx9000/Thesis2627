"""2D boxes from 6 cameras -> one list of 3D objects ("lifting").

Input : /perception/object_recognition/detection/rois{i}   (Autoware YOLOX, 2D boxes in pixels)
        /sensing/camera/camera{i}/camera_info               (intrinsics K)
        /tf, /tf_static                                     (where each camera is, where the car is)
        /ground_truth/objects, /sensing/lidar/top/pointcloud_raw   (only in the oracle modes below)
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

ORACLE MODES (diagnostics, off by default; see docs/03_error_budget.md)
  To find out WHERE the 3D error comes from, two parts of the pipeline can be replaced
  by "perfect" versions built from data a real car would not have:
    input_mode:=gt_2d_oracle   ignore the YOLOX boxes and use the ground-truth 3D boxes
                               projected into each image instead (a perfect 2D detector:
                               GT class, score 1). Still triggered by each rois message,
                               so the timing is the same as with YOLOX. GT exists only at
                               2 Hz keyframes; in between, boxes are moved with their GT
                               velocity (constant-velocity extrapolation).
    range_source:=lidar_oracle take the distance from the LiDAR instead of the flat-ground
                               ray cast: the median depth of the LiDAR points (road
                               removed) that project into the central half of the 2D box
                               (or the whole box if the centre has too few points).
                               Needs a bag made with `nuscenes_to_bag --lidar`. If fewer
                               than lidar_min_points fall in the box, that box falls back
                               to flat ground (counted in the log).
  gt_2d_oracle isolates the detector, lidar_oracle isolates the range estimate. Together
  they leave only what the lifter itself adds (size priors, yaw = ego yaw, merging).
  That is the ceiling for what a node sending better boxes or a depth map could unlock.
"""
import math
import struct
from collections import deque

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from autoware_perception_msgs.msg import (DetectedObject, DetectedObjects,
                                          ObjectClassification, Shape)
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, PointCloud2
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
        self.declare_parameter('input_mode', 'yolox')         # 'yolox' | 'gt_2d_oracle'
        self.declare_parameter('range_source', 'flat_ground')  # 'flat_ground' | 'lidar_oracle'
        self.declare_parameter('lidar_topic', '/sensing/lidar/top/pointcloud_raw')
        self.declare_parameter('lidar_min_points', 3)       # fewer points in a box -> flat-ground fallback
        self.cameras = list(self.get_parameter('cameras').value)
        self.max_range = self.get_parameter('max_range').value
        self.merge_distance = self.get_parameter('merge_distance').value
        self.max_age = self.get_parameter('max_camera_age').value
        self.pixel_sigma = self.get_parameter('pixel_sigma').value
        self.min_score = self.get_parameter('min_score').value
        self.input_mode = self.get_parameter('input_mode').value
        self.range_source = self.get_parameter('range_source').value
        self.lidar_min_points = self.get_parameter('lidar_min_points').value
        if self.input_mode not in ('yolox', 'gt_2d_oracle'):
            raise ValueError(f'input_mode must be yolox or gt_2d_oracle, not {self.input_mode}')
        if self.range_source not in ('flat_ground', 'lidar_oracle'):
            raise ValueError(f'range_source must be flat_ground or lidar_oracle, not {self.range_source}')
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

        # oracle inputs, only subscribed when a mode asks for them
        self.gt_hist = deque(maxlen=3)      # (stamp_sec, [GT objects in map frame])
        self.lidar_hist = deque(maxlen=4)   # [stamp_sec, raw CDR bytes or decoded 3xN map points]
        self.n_lidar_fallback = 0
        if self.input_mode == 'gt_2d_oracle':
            self.create_subscription(DetectedObjects, '/ground_truth/objects', self.on_gt, 10)
            self.pending_gt = TfRetryQueue(self, self.process_gt)
        if self.range_source == 'lidar_oracle':
            self.create_subscription(PointCloud2, self.get_parameter('lidar_topic').value,
                                     self.on_lidar, qos_profile_sensor_data, raw=True)
            self.create_timer(10.0, lambda: self.n_lidar_fallback and self.get_logger().info(
                f'lidar_oracle: {self.n_lidar_fallback} boxes had no LiDAR points so far, '
                'lifted with flat ground instead'))
        on_time_jump_back(self, self.tf_buffer, self.reset)
        self.get_logger().info(f'lifting 2D boxes from {self.cameras}, anchor={self.anchor}, '
                               f'input_mode={self.input_mode}, range_source={self.range_source}')

    def reset(self):
        self.latest.clear()
        self.pending.clear()
        self.gt_hist.clear()
        self.lidar_hist.clear()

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

        t_cam = stamp.nanoseconds * 1e-9
        if self.input_mode == 'gt_2d_oracle':
            boxes = self.gt_boxes(cam, t_cam, T_map_base, T_base_cam)
        else:
            boxes = self.yolox_boxes(msg)
        lidar = None
        if self.range_source == 'lidar_oracle':
            lidar = self.lidar_in_camera(cam, t_cam, T_map_base, T_base_cam)

        objects = []
        for box in boxes:
            obj = self.lift_one(cam, box, T_base_cam, lidar)
            if obj is None:
                continue
            p_map = T_map_base @ np.array([obj['x'], obj['y'], 0.0, 1.0])
            obj['x_map'], obj['y_map'] = p_map[0], p_map[1]
            obj['yaw_map'] = obj['yaw'] + math.atan2(T_map_base[1, 0], T_map_base[0, 0])
            objects.append(obj)
        self.latest[cam] = (t_cam, objects)

        if cam == self.anchor:
            self.publish_merged(msg.header.stamp, T_map_base)

    # ------------------------------------------------------------------------------
    # 2D box sources. Both return a list of {label, score, x0, y0, x1, y1} (pixels).
    @staticmethod
    def yolox_boxes(msg):
        boxes = []
        for fo in msg.feature_objects:
            cls = fo.object.classification
            if not cls:
                continue
            roi = fo.feature.roi
            boxes.append({'label': cls[0].label, 'score': cls[0].probability,
                          'x0': roi.x_offset, 'y0': roi.y_offset,
                          'x1': roi.x_offset + roi.width, 'y1': roi.y_offset + roi.height})
        return boxes

    def on_gt(self, msg):
        try:
            self.process_gt(msg)
        except TransformException:
            self.pending_gt.add(msg)

    def process_gt(self, msg):
        """Store the GT boxes in the map frame, with a map-frame velocity, for gt_2d_oracle."""
        t = self.tf_buffer.lookup_transform('map', msg.header.frame_id, Time.from_msg(msg.header.stamp))
        T_map_base = geo.transform_msg_to_T(t.transform)
        objs = []
        for o in msg.objects:
            T_map_obj = T_map_base @ geo.pose_msg_to_T(o.kinematics.pose_with_covariance.pose)
            v_map = np.zeros(3)
            if o.kinematics.has_twist:   # GT twist is in the object's own frame
                tw = o.kinematics.twist_with_covariance.twist.linear
                v_map = T_map_obj[:3, :3] @ np.array([tw.x, tw.y, 0.0])
            d = o.shape.dimensions
            objs.append({'label': o.classification[0].label if o.classification else lab.UNKNOWN,
                         'T': T_map_obj, 'v': v_map, 'dims': (d.x, d.y, d.z)})
        self.gt_hist.append((Time.from_msg(msg.header.stamp).nanoseconds * 1e-9, objs))

    def gt_boxes(self, cam, t_cam, T_map_base, T_base_cam):
        """Perfect 2D detector: GT 3D boxes, moved to time t_cam, projected into this camera."""
        if not self.gt_hist:
            return []
        t_gt, objs = min(self.gt_hist, key=lambda g: abs(g[0] - t_cam))
        dt = t_cam - t_gt
        if abs(dt) > 0.6:
            return []
        T_cam_map = geo.invert_T(T_base_cam) @ geo.invert_T(T_map_base)
        boxes = []
        for o in objs:
            T = o['T'].copy()
            T[:3, 3] += o['v'] * dt
            b = geo.project_box_2d(self.K[cam], T_cam_map, T, o['dims'], self.img_size[cam])
            if b is not None:
                boxes.append({'label': o['label'], 'score': 1.0,
                              'x0': b[0], 'y0': b[1], 'x1': b[2], 'y1': b[3]})
        return boxes

    # ------------------------------------------------------------------------------
    # LiDAR range oracle
    def on_lidar(self, raw):
        """Keep the raw CDR bytes; only read the stamp (bytes 4..12, after the CDR header).

        A sweep is decoded lazily, once, when a camera image needs it, so sweeps that no
        image uses cost nothing (same idea as the dashboard, README lesson 4).
        """
        sec, nsec = struct.unpack_from('<iI', raw, 4)
        self.lidar_hist.append([sec + nsec * 1e-9, raw])  # raw is replaced by map-frame points

    def lidar_points_map(self, entry):
        """Decode a stored sweep into 3xN map-frame points (cached in the entry)."""
        if isinstance(entry[1], bytes):
            msg = deserialize_message(entry[1], PointCloud2)
            t_bl = self.tf_buffer.lookup_transform('base_link', msg.header.frame_id, Time())
            t_mb = self.tf_buffer.lookup_transform('map', 'base_link', Time.from_msg(msg.header.stamp))
            T_map_lidar = geo.transform_msg_to_T(t_mb.transform) @ geo.transform_msg_to_T(t_bl.transform)
            pts = np.frombuffer(bytes(msg.data), dtype=np.float32).reshape(-1, msg.point_step // 4)[:, :3]
            pts = pts.T.astype(float)        # x, y, z (drop intensity)
            entry[1] = T_map_lidar[:3, :3] @ pts + T_map_lidar[:3, 3:4]
        return entry[1]

    def lidar_in_camera(self, cam, t_cam, T_map_base, T_base_cam):
        """The LiDAR sweep closest in time, road removed, projected into this camera.

        Returns (uv 2xN, depth N) or None. Ego motion between sweep and image is
        compensated (the points live in map); motion of other objects in those few
        tens of milliseconds is not.
        """
        if not self.lidar_hist:
            self.get_logger().warn('lidar_oracle: no point cloud yet (bag made with --lidar?)',
                                   throttle_duration_sec=5.0)
            return None
        entry = min(self.lidar_hist, key=lambda e: abs(e[0] - t_cam))
        if abs(entry[0] - t_cam) > 0.1:
            return None
        try:
            pts_map = self.lidar_points_map(entry)
        except TransformException:
            return None
        T_base_map = geo.invert_T(T_map_base)
        pts = T_base_map[:3, :3] @ pts_map + T_base_map[:3, 3:4]
        pts = pts[:, pts[2] > 0.3]                 # drop the road (z = 0 in base_link is the ground)
        uv, depth = geo.project_points(self.K[cam], geo.invert_T(T_base_cam), pts)
        w, h = self.img_size[cam]
        ok = (depth > 1.0) & (uv[0] >= 0) & (uv[0] < w) & (uv[1] >= 0) & (uv[1] < h)
        return uv[:, ok], depth[ok]

    def lidar_depth(self, box, lidar):
        """Median optical-axis depth of the LiDAR points in the central half of the box.

        Central half (in width and height) because the box edges contain background and
        road; the median ignores the few points that still hit something else. Far away
        the 32-beam LiDAR often leaves fewer than lidar_min_points there, so we then try
        the whole box (less accurate, measured on scene-0061: within 1 m for 45% of
        20-30 m boxes, against 61% for the central half).
        """
        if lidar is None:
            return None
        uv, depth = lidar
        cx, cy = (box['x0'] + box['x1']) / 2.0, (box['y0'] + box['y1']) / 2.0
        hw, hh = (box['x1'] - box['x0']) / 2.0, (box['y1'] - box['y0']) / 2.0
        for shrink in (0.5, 1.0):
            inside = (np.abs(uv[0] - cx) <= hw * shrink) & (np.abs(uv[1] - cy) <= hh * shrink)
            if inside.sum() >= self.lidar_min_points:
                return float(np.median(depth[inside]))
        return None

    # ------------------------------------------------------------------------------
    def lift_one(self, cam, box, T_base_cam, lidar=None):
        label, score = box['label'], box['score']
        if score < self.min_score or label not in lab.NAMES:
            return None
        if box['x1'] <= box['x0'] or box['y1'] <= box['y0']:
            return None
        length, width, height = self.priors[lab.NAMES[label]]
        half_depth = (length + width) / 4.0
        f = self.K[cam][1, 1]
        c = T_base_cam[:3, 3]

        if self.range_source == 'lidar_oracle':
            z = self.lidar_depth(box, lidar)
            if z is not None:
                # ray through the box centre, scaled to optical-axis depth z
                # (K^-1 [u, v, 1] has z = 1, so multiplying by z puts the point at depth z)
                u, v = (box['x0'] + box['x1']) / 2.0, (box['y0'] + box['y1']) / 2.0
                d = T_base_cam[:3, :3] @ (np.linalg.solve(self.K[cam], np.array([u, v, 1.0])) * z)
                p = c + d
                rng = math.hypot(p[0], p[1])
                if rng > self.max_range:
                    return None
                # the LiDAR hits the near face too: same push to the centre as below
                ray_xy = np.array([d[0], d[1]]) / max(1e-6, math.hypot(d[0], d[1]))
                x, y = p[0] + ray_xy[0] * half_depth, p[1] + ray_xy[1] * half_depth
                return {'label': label, 'score': score, 'x': x, 'y': y, 'yaw': 0.0,
                        'size': (length, width, height),
                        'sigma_r': 0.3 + 0.02 * rng,            # LiDAR range error barely grows
                        'sigma_t': rng * self.pixel_sigma / f + 0.3,
                        'bearing': math.atan2(ray_xy[1], ray_xy[0]), 'camera': cam}
            # Count only. Even a throttled rclpy log call inspects the caller's stack frame
            # (~1 ms or more); once per box that stalled this node. Reported by a timer.
            self.n_lidar_fallback += 1

        u = (box['x0'] + box['x1']) / 2.0
        v = box['y1']                          # bottom edge = ground contact
        truncated = v >= self.img_size[cam][1] - 2  # box runs off the bottom of the image

        d_cam = np.linalg.solve(self.K[cam], np.array([u, v, 1.0]))
        d = T_base_cam[:3, :3] @ d_cam
        if d[2] >= -1e-6:
            return None                        # ray points at or above the horizon
        s = -c[2] / d[2]
        p = c + s * d
        rng = math.hypot(p[0], p[1])
        if rng > self.max_range:
            return None

        # push from the visible face to the centre along the horizontal viewing direction
        ray_xy = np.array([d[0], d[1]]) / max(1e-6, math.hypot(d[0], d[1]))
        x, y = p[0] + ray_xy[0] * half_depth, p[1] + ray_xy[1] * half_depth

        # range uncertainty from pixel error: sigma_r = r^2 / (f * h) * sigma_px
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
