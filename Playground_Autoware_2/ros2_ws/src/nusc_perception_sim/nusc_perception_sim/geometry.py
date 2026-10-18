"""Small geometry helpers shared by all nodes.

Conventions used everywhere in this package:
  - Quaternions are stored as (w, x, y, z), the nuScenes order. ROS messages use
    (x, y, z, w), so convert at the message boundary with quat_to_ros / ros_to_quat.
  - A 4x4 homogeneous matrix T_a_b maps points expressed in frame b into frame a:
        p_a = T_a_b @ p_b
    so T_map_cam = T_map_base @ T_base_cam (read right to left: cam -> base -> map).
"""
import math

import numpy as np


def quat_to_rot(q):
    """(w, x, y, z) unit quaternion -> 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(R):
    """3x3 rotation matrix -> (w, x, y, z). Shepperd's method, numerically stable."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)


def yaw_to_quat(yaw):
    """Rotation about +z by yaw radians, as (w, x, y, z)."""
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def quat_to_yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def make_T(translation, q):
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(q)
    T[:3, 3] = translation
    return T


def invert_T(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def quat_to_ros(q):
    """(w, x, y, z) -> geometry_msgs Quaternion fields dict (x, y, z, w)."""
    w, x, y, z = q
    return {'x': float(x), 'y': float(y), 'z': float(z), 'w': float(w)}


def ros_to_quat(msg_q):
    return (msg_q.w, msg_q.x, msg_q.y, msg_q.z)


def transform_msg_to_T(tf):
    """geometry_msgs/Transform -> 4x4."""
    t = tf.translation
    return make_T((t.x, t.y, t.z), ros_to_quat(tf.rotation))


def pose_msg_to_T(pose):
    """geometry_msgs/Pose -> 4x4."""
    p = pose.position
    return make_T((p.x, p.y, p.z), ros_to_quat(pose.orientation))


def box_corners_bev(x, y, yaw, length, width):
    """4 ground-plane corners (x, y) of an oriented box, counter-clockwise."""
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = length / 2, width / 2
    pts = [(hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw)]
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in pts]


def box_corners_3d(T_frame_obj, length, width, height):
    """8 corners (3x8) of a box whose centre pose is T_frame_obj, in that frame."""
    hl, hw, hh = length / 2, width / 2, height / 2
    xs = np.array([hl, hl, -hl, -hl, hl, hl, -hl, -hl])
    ys = np.array([hw, -hw, -hw, hw, hw, -hw, -hw, hw])
    zs = np.array([-hh, -hh, -hh, -hh, hh, hh, hh, hh])
    pts = np.vstack([xs, ys, zs, np.ones(8)])
    return (T_frame_obj @ pts)[:3]


def project_points(K, T_cam_frame, pts_frame):
    """Project 3xN points from some frame into pixels.

    Returns (uv 2xN, depth N). Points with depth <= 0 are behind the camera; callers
    must mask them out (their uv is meaningless).
    """
    pts = T_cam_frame[:3, :3] @ pts_frame + T_cam_frame[:3, 3:4]
    depth = pts[2]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = (K @ pts)[:2] / depth
    return uv, depth
