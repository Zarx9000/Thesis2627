"""Which LiDAR-in-box depth estimator is closest to the GT? Offline, from a --lidar bag.

For every keyframe, camera and GT box (projected with project_box_2d), compare candidate
estimators of the near-surface depth with the GT centre depth along the optical axis.
Usage (inside the container): python3 tools/lidar_depth_stats.py ~/data/bags/scene-0061_lidar
"""
import sys

import numpy as np
import rosbag2_py
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from nusc_perception_sim import geometry as geo

bag = sys.argv[1]
cams = list(yaml.safe_load(open(get_package_share_directory('nusc_perception_sim') + '/config/cameras.yaml'))['cameras'])
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='mcap'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
types = {t.name: t.type for t in r.get_all_topics_and_types()}
static, poses, gts, clouds, infos = {}, [], [], [], {}
imgt = {c: [] for c in cams}
st = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9  # noqa: E731
while r.has_next():
    topic, data, t = r.read_next()
    if 'image_raw' in topic:
        imgt[topic.split('/')[3]].append(t * 1e-9)   # bag time = capture stamp
        continue
    if topic not in ('/tf_static', '/tf', '/ground_truth/objects', '/sensing/lidar/top/pointcloud_raw') \
            and not topic.endswith('camera_info'):
        continue
    if topic.endswith('camera_info'):
        c = topic.split('/')[3]
        if c not in infos:
            infos[c] = deserialize_message(data, get_message(types[topic]))
        continue
    m = deserialize_message(data, get_message(types[topic]))
    if topic == '/tf_static':
        for tf in m.transforms:
            static[tf.child_frame_id] = geo.transform_msg_to_T(tf.transform)
    elif topic == '/tf':
        for tf in m.transforms:
            poses.append((st(tf.header), geo.transform_msg_to_T(tf.transform)))
    elif topic == '/ground_truth/objects':
        gts.append((st(m.header), m))
    else:
        clouds.append((st(m.header), m))
pose_at = lambda t: min(poses, key=lambda p: abs(p[0] - t))[1]  # noqa: E731

est_names = ['median_central_half', 'median_full', 'near_cluster', 'p25_full']
res = {n: [] for n in est_names}
counts = []
for t_gt, gt in gts:
    for cam in cams:
        info = infos[cam]
        K = np.array(info.k).reshape(3, 3)
        t_img = min(imgt[cam], key=lambda t: abs(t - t_gt))
        t_pc, pc = min(clouds, key=lambda e: abs(e[0] - t_img))
        T_base_cam = static[f'{cam}/camera_optical_link']
        T_cam_map = geo.invert_T(T_base_cam) @ geo.invert_T(pose_at(t_img))
        pts = np.frombuffer(bytes(pc.data), np.float32).reshape(-1, 4)[:, :3].T.astype(float)
        T_map_lidar = pose_at(t_pc) @ static['lidar_top']
        Tb = geo.invert_T(pose_at(t_img)) @ T_map_lidar
        pb = Tb[:3, :3] @ pts + Tb[:3, 3:4]
        pb = pb[:, pb[2] > 0.3]
        uv, d = geo.project_points(K, geo.invert_T(T_base_cam), pb)
        ok = (d > 1) & (uv[0] >= 0) & (uv[0] < info.width) & (uv[1] >= 0) & (uv[1] < info.height)
        uv, d = uv[:, ok], d[ok]
        T_map_gt = pose_at(t_gt)
        for o in gt.objects:
            T = T_map_gt @ geo.pose_msg_to_T(o.kinematics.pose_with_covariance.pose)
            dm = o.shape.dimensions
            b = geo.project_box_2d(K, T_cam_map, T, (dm.x, dm.y, dm.z), (info.width, info.height))
            if b is None:
                continue
            zc = (T_cam_map @ T[:, 3])[2]                  # GT centre depth
            # expected near-surface depth: centre minus the same half-depth the lifter adds
            half = (dm.x + dm.y) / 4.0
            full = (uv[0] >= b[0]) & (uv[0] <= b[2]) & (uv[1] >= b[1]) & (uv[1] <= b[3])
            cx, cy, hw, hh = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) / 4, (b[3] - b[1]) / 4
            cen = (np.abs(uv[0] - cx) <= hw) & (np.abs(uv[1] - cy) <= hh)
            counts.append((zc, full.sum(), cen.sum()))
            df = d[full]
            if len(df) >= 3:
                res['median_full'].append((zc, np.median(df) + half - zc))
                res['p25_full'].append((zc, np.percentile(df, 25) + half - zc))
                near = df[df <= np.percentile(df, 10) + 2.0]
                res['near_cluster'].append((zc, np.median(near) + half - zc))
            if cen.sum() >= 3:
                res['median_central_half'].append((zc, np.median(d[cen]) + half - zc))

counts = np.array(counts)
print(f'{len(counts)} (GT, camera) boxes; boxes with >=3 points: full {np.mean(counts[:, 1] >= 3):.2f}, '
      f'central half {np.mean(counts[:, 2] >= 3):.2f}')
for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 50)]:
    sel = (counts[:, 0] >= lo) & (counts[:, 0] < hi)
    print(f'  {lo}-{hi} m: n={sel.sum()}  >=3 pts full {np.mean(counts[sel, 1] >= 3):.2f} '
          f'central {np.mean(counts[sel, 2] >= 3):.2f}')
for n, v in res.items():
    v = np.array(v)
    line = f'{n:20s} n={len(v):4d} '
    for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 50)]:
        e = v[(v[:, 0] >= lo) & (v[:, 0] < hi), 1]
        line += f' {lo}-{hi}: med {np.median(e):+5.2f} |e|<1m {np.mean(np.abs(e) < 1):.2f} |e|<2m {np.mean(np.abs(e) < 2):.2f};'
    print(line)
