"""Convert one nuScenes scene into a ROS 2 bag that replays like a real car.

Run:  ros2 run nusc_perception_sim nuscenes_to_bag --dataroot ~/data/nuscenes \
          --scene scene-0061 --out ~/data/bags/scene-0061

How nuScenes is organised (all tables are JSON files in <dataroot>/v1.0-mini/):
  scene              a 20 s drive. Points to its first and last `sample`.
  sample             a 2 Hz "keyframe": the moment the LiDAR sweep passes the front.
                     Only samples have human box annotations.
  sample_data        one sensor reading (one JPEG, one LiDAR sweep). Cameras run at
                     12 Hz, so there are ~6 camera frames per sample. The ones in
                     between keyframes are "sweeps" (is_key_frame = false).
                     Linked list per sensor via prev / next tokens.
  calibrated_sensor  extrinsics (sensor pose in the ego frame) + camera intrinsics K.
  ego_pose           ego vehicle pose in the global (map) frame at a timestamp.
  sample_annotation  one 3D box of one object in one sample, in the global frame.

What we write (topic layout follows Autoware's sensing conventions):
  /sensing/camera/camera{i}/image_raw/compressed  sensor_msgs/CompressedImage (JPEG as-is)
  /sensing/camera/camera{i}/camera_info           sensor_msgs/CameraInfo
  /tf_static   base_link -> camera{i}/camera_optical_link (and lidar_top with --lidar)
  /tf          map -> base_link, one per sensor reading (from that reading's ego_pose)
  /ground_truth/objects   autoware_perception_msgs/DetectedObjects in base_link, 2 Hz
  /sensing/lidar/top/pointcloud_raw  sensor_msgs/PointCloud2 (only with --lidar)

Each message is stamped with the sensor's real capture time. The 6 cameras do NOT fire
together: each one triggers when the spinning LiDAR sweeps past it, so their stamps are
spread over ~50 ms. That is exactly the multi-sensor sync problem of the thesis (RQ3).
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory

from . import geometry as geo
from . import labels as lab


def load_cameras_config():
    path = os.path.join(get_package_share_directory('nusc_perception_sim'), 'config', 'cameras.yaml')
    with open(path) as f:
        return yaml.safe_load(f)


class NuScenesTables:
    """Loads the JSON tables and builds token -> record indexes."""

    def __init__(self, dataroot, version):
        self.dataroot = dataroot
        base = os.path.join(dataroot, version)
        if not os.path.isdir(base):
            sys.exit(f'Not found: {base}. Download v1.0-mini to --dataroot first (see README).')

        def load(name):
            with open(os.path.join(base, name + '.json')) as f:
                return json.load(f)

        self.scene = load('scene')
        idx = lambda rows: {r['token']: r for r in rows}  # noqa: E731
        self.sample = idx(load('sample'))
        self.sample_data = idx(load('sample_data'))
        self.calibrated_sensor = idx(load('calibrated_sensor'))
        self.sensor = idx(load('sensor'))
        self.ego_pose = idx(load('ego_pose'))
        self.instance = idx(load('instance'))
        self.category = idx(load('category'))
        self.annotations = idx(load('sample_annotation'))

        # sample_token -> {channel: sample_data_token} for keyframes
        self.sample_channels = defaultdict(dict)
        for sd in self.sample_data.values():
            if sd['is_key_frame']:
                self.sample_channels[sd['sample_token']][self.channel_of(sd)] = sd['token']
        self.sample_anns = defaultdict(list)
        for ann in self.annotations.values():
            self.sample_anns[ann['sample_token']].append(ann)

    def channel_of(self, sd):
        cs = self.calibrated_sensor[sd['calibrated_sensor_token']]
        return self.sensor[cs['sensor_token']]['channel']

    def find_scene(self, name):
        for s in self.scene:
            if s['name'] == name:
                return s
        sys.exit(f'Scene {name} not found. Available: {", ".join(s["name"] for s in self.scene)}')

    def scene_samples(self, scene):
        tok, out = scene['first_sample_token'], []
        while tok:
            out.append(self.sample[tok])
            tok = self.sample[tok]['next']
        return out

    def channel_chain(self, scene, channel):
        """All sample_data (keyframes AND sweeps) of one sensor within a scene, in time order."""
        samples = self.scene_samples(scene)
        tok = self.sample_channels[samples[0]['token']][channel]
        t_end = samples[-1]['timestamp'] + 100_000  # stop 0.1 s after the last keyframe
        out = []
        while tok:
            sd = self.sample_data[tok]
            if sd['timestamp'] > t_end:
                break
            out.append(sd)
            tok = sd['next']
        return out

    def T_global_ego(self, sd):
        ep = self.ego_pose[sd['ego_pose_token']]
        return geo.make_T(ep['translation'], ep['rotation'])

    def T_ego_sensor(self, sd):
        cs = self.calibrated_sensor[sd['calibrated_sensor_token']]
        return geo.make_T(cs['translation'], cs['rotation'])


def annotation_velocity(tables, ann):
    """Global-frame velocity of an annotated object by central difference over its track.

    Same approach as the nuScenes devkit (box_velocity): use prev and next annotation of
    the same instance. Returns (vx, vy) in m/s, or (nan, nan) if the track has 1 box.
    """
    prev = tables.annotations.get(ann['prev']) if ann['prev'] else None
    nxt = tables.annotations.get(ann['next']) if ann['next'] else None
    a, b = prev or ann, nxt or ann
    if a is b:
        return float('nan'), float('nan')
    ta = tables.sample[a['sample_token']]['timestamp']
    tb = tables.sample[b['sample_token']]['timestamp']
    dt = (tb - ta) * 1e-6
    if dt <= 0 or dt > 1.5:
        return float('nan'), float('nan')
    return ((b['translation'][0] - a['translation'][0]) / dt,
            (b['translation'][1] - a['translation'][1]) / dt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataroot', default=os.path.expanduser('~/data/nuscenes'))
    ap.add_argument('--version', default='v1.0-mini')
    ap.add_argument('--scene', default='scene-0061', help="scene name, or 'all'")
    ap.add_argument('--out', default=None, help='output bag dir (default ~/data/bags/<scene>)')
    ap.add_argument('--lidar', action='store_true', help='also write LIDAR_TOP point clouds')
    ap.add_argument('--include-static', action='store_true',
                    help='keep barriers/cones in ground truth (as UNKNOWN)')
    ap.add_argument('--min-visibility', type=int, default=2,
                    help='nuScenes visibility level 1..4 (1 = 0-40%% visible). Default 2 drops '
                         'objects that are mostly hidden: no camera can be expected to see them.')
    args = ap.parse_args(argv)

    tables = NuScenesTables(os.path.expanduser(args.dataroot), args.version)
    names = [s['name'] for s in tables.scene] if args.scene == 'all' else [args.scene]
    for name in names:
        out = args.out if (args.out and len(names) == 1) else os.path.expanduser(f'~/data/bags/{name}')
        convert_scene(tables, tables.find_scene(name), out, args)


def convert_scene(tables, scene, out, args):
    # ROS imports here so `--help` works without a sourced ROS environment.
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import CameraInfo, CompressedImage, PointCloud2, PointField
    from tf2_msgs.msg import TFMessage
    from autoware_perception_msgs.msg import (DetectedObject, DetectedObjects,
                                              ObjectClassification, Shape)

    cams = load_cameras_config()['cameras']
    if os.path.exists(out):
        sys.exit(f'{out} already exists; delete it first (rosbag2 will not overwrite).')
    os.makedirs(os.path.dirname(out), exist_ok=True)

    def stamp(us):
        return Time(sec=int(us // 1_000_000), nanosec=int(us % 1_000_000) * 1000)

    def tf_msg(us, parent, child, T):
        m = TransformStamped()
        m.header.stamp = stamp(us)
        m.header.frame_id = parent
        m.child_frame_id = child
        m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = map(float, T[:3, 3])
        q = geo.quat_to_ros(geo.rot_to_quat(T[:3, :3]))
        m.transform.rotation.x, m.transform.rotation.y = q['x'], q['y']
        m.transform.rotation.z, m.transform.rotation.w = q['z'], q['w']
        return m

    # ---- writer setup ---------------------------------------------------------------
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=out, storage_id='mcap'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    # The QoS stored per topic is what `ros2 bag play` will offer when publishing.
    sensor_qos = rosbag2_py._storage.QoS(5).reliable().durability_volatile()
    # /tf_static must be TRANSIENT_LOCAL ("latched"): late subscribers still get it.
    static_qos = rosbag2_py._storage.QoS(1).reliable().transient_local()
    topic_id = [0]

    def add_topic(name, type_name, qos):
        writer.create_topic(rosbag2_py.TopicMetadata(
            id=topic_id[0], name=name, type=type_name, serialization_format='cdr',
            offered_qos_profiles=[qos]))
        topic_id[0] += 1

    # ---- collect every event, then write in time order --------------------------------
    events = []  # (timestamp_us, priority, topic, builder)
    samples = tables.scene_samples(scene)
    t0 = samples[0]['timestamp']
    static_tfs = []
    jpeg_bytes = 0
    n_frames = 0

    for cam_name, cam in cams.items():
        chan = cam['nuscenes_channel']
        img_topic = f'/sensing/camera/{cam_name}/image_raw/compressed'
        info_topic = f'/sensing/camera/{cam_name}/camera_info'
        frame = f'{cam_name}/camera_optical_link'
        add_topic(img_topic, 'sensor_msgs/msg/CompressedImage', sensor_qos)
        add_topic(info_topic, 'sensor_msgs/msg/CameraInfo', sensor_qos)
        chain = tables.channel_chain(scene, chan)
        cs = tables.calibrated_sensor[chain[0]['calibrated_sensor_token']]
        # nuScenes camera axes are already the ROS "optical" convention: z forward,
        # x right, y down. So calibrated_sensor is directly base_link -> optical frame.
        static_tfs.append(tf_msg(t0, 'base_link', frame, tables.T_ego_sensor(chain[0])))
        K = np.array(cs['camera_intrinsic'], dtype=float)

        for sd in chain:
            path = os.path.join(tables.dataroot, sd['filename'])
            jpeg_bytes += os.path.getsize(path)
            n_frames += 1

            def build_img(sd=sd, path=path, frame=frame):
                m = CompressedImage()
                m.header.stamp = stamp(sd['timestamp'])
                m.header.frame_id = frame
                m.format = 'jpeg'
                with open(path, 'rb') as f:
                    m.data = f.read()
                return m

            def build_info(sd=sd, frame=frame, K=K):
                m = CameraInfo()
                m.header.stamp = stamp(sd['timestamp'])
                m.header.frame_id = frame
                m.width, m.height = sd['width'], sd['height']
                m.distortion_model = 'plumb_bob'
                m.d = [0.0] * 5  # nuScenes images are already undistorted
                m.k = K.flatten().tolist()
                m.r = np.eye(3).flatten().tolist()
                m.p = np.hstack([K, np.zeros((3, 1))]).flatten().tolist()
                return m

            def build_tf(sd=sd):
                return TFMessage(transforms=[tf_msg(sd['timestamp'], 'map', 'base_link',
                                                    tables.T_global_ego(sd))])

            # priority: tf first so the pose exists before anything asks for it
            events.append((sd['timestamp'], 0, '/tf', build_tf))
            events.append((sd['timestamp'], 1, info_topic, build_info))
            events.append((sd['timestamp'], 2, img_topic, build_img))

    if args.lidar:
        add_topic('/sensing/lidar/top/pointcloud_raw', 'sensor_msgs/msg/PointCloud2', sensor_qos)
        chain = tables.channel_chain(scene, 'LIDAR_TOP')
        static_tfs.append(tf_msg(t0, 'base_link', 'lidar_top', tables.T_ego_sensor(chain[0])))
        for sd in chain:
            def build_pc(sd=sd):
                raw = np.fromfile(os.path.join(tables.dataroot, sd['filename']), dtype=np.float32)
                pts = raw.reshape(-1, 5)[:, :4].copy()  # x y z intensity (drop ring index)
                m = PointCloud2()
                m.header.stamp = stamp(sd['timestamp'])
                m.header.frame_id = 'lidar_top'
                m.height, m.width = 1, pts.shape[0]
                m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                            for i, n in enumerate(['x', 'y', 'z', 'intensity'])]
                m.point_step, m.row_step = 16, 16 * pts.shape[0]
                m.is_dense = True
                m.data = pts.tobytes()
                return m

            def build_tf(sd=sd):
                return TFMessage(transforms=[tf_msg(sd['timestamp'], 'map', 'base_link',
                                                    tables.T_global_ego(sd))])
            events.append((sd['timestamp'], 0, '/tf', build_tf))
            events.append((sd['timestamp'], 2, '/sensing/lidar/top/pointcloud_raw', build_pc))

    # ---- ground truth at every keyframe ----------------------------------------------
    add_topic('/ground_truth/objects', 'autoware_perception_msgs/msg/DetectedObjects', sensor_qos)
    n_gt = 0
    for smp in samples:
        lidar_sd = tables.sample_data[tables.sample_channels[smp['token']]['LIDAR_TOP']]
        T_ego_global = geo.invert_T(tables.T_global_ego(lidar_sd))
        R_ego_global = T_ego_global[:3, :3]
        msg = DetectedObjects()
        msg.header.stamp = stamp(smp['timestamp'])
        msg.header.frame_id = 'base_link'
        for ann in tables.sample_anns[smp['token']]:
            cat = tables.category[tables.instance[ann['instance_token']]['category_token']]['name']
            label = lab.nuscenes_to_autoware(cat, args.include_static)
            if label is None or int(ann['visibility_token']) < args.min_visibility:
                continue
            if ann['num_lidar_pts'] + ann['num_radar_pts'] == 0:
                continue  # official nuScenes eval also drops these: nothing measured them
            T_ego_obj = T_ego_global @ geo.make_T(ann['translation'], ann['rotation'])
            o = DetectedObject()
            o.existence_probability = 1.0
            o.classification = [ObjectClassification(label=label, probability=1.0)]
            p = o.kinematics.pose_with_covariance.pose
            p.position.x, p.position.y, p.position.z = map(float, T_ego_obj[:3, 3])
            yaw = geo.quat_to_yaw(geo.rot_to_quat(T_ego_obj[:3, :3]))
            q = geo.quat_to_ros(geo.yaw_to_quat(yaw))
            p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q['x'], q['y'], q['z'], q['w']
            o.kinematics.orientation_availability = 2  # AVAILABLE
            vx, vy = annotation_velocity(tables, ann)
            if not np.isnan(vx):
                # velocity in the object's own frame (Autoware convention: twist is body-frame)
                v_ego = R_ego_global[:2, :2] @ np.array([vx, vy])
                c, s = np.cos(yaw), np.sin(yaw)
                o.kinematics.twist_with_covariance.twist.linear.x = float(c * v_ego[0] + s * v_ego[1])
                o.kinematics.twist_with_covariance.twist.linear.y = float(-s * v_ego[0] + c * v_ego[1])
                o.kinematics.has_twist = True
            o.shape.type = Shape.BOUNDING_BOX
            w, l, h = ann['size']  # nuScenes stores (width, length, height)
            o.shape.dimensions.x, o.shape.dimensions.y, o.shape.dimensions.z = float(l), float(w), float(h)
            msg.objects.append(o)
        n_gt += len(msg.objects)
        events.append((smp['timestamp'], 3, '/ground_truth/objects', lambda m=msg: m))
        if not args.lidar:  # with --lidar the LiDAR sweeps already carry this pose
            events.append((smp['timestamp'], 0, '/tf', lambda sd=lidar_sd: TFMessage(transforms=[
                tf_msg(sd['timestamp'], 'map', 'base_link', tables.T_global_ego(sd))])))

    # ---- write ----------------------------------------------------------------------
    add_topic('/tf', 'tf2_msgs/msg/TFMessage', sensor_qos)
    add_topic('/tf_static', 'tf2_msgs/msg/TFMessage', static_qos)
    writer.write('/tf_static', serialize_message(TFMessage(transforms=static_tfs)), (t0 - 1000) * 1000)
    events.sort(key=lambda e: (e[0], e[1]))
    for i, (t_us, _, topic, build) in enumerate(events):
        writer.write(topic, serialize_message(build()), t_us * 1000)
        if i % 500 == 0:
            print(f'\r  writing {i}/{len(events)}', end='', flush=True)
    del writer  # closes the bag

    dur = (samples[-1]['timestamp'] - t0) * 1e-6
    raw_rate = n_frames * 1600 * 900 * 3 / dur
    print(f'\r{scene["name"]}: "{scene["description"]}"')
    print(f'  -> {out}')
    print(f'  {dur:.1f} s, {n_frames} camera frames ({n_frames / dur:.1f} fps over 6 cams), '
          f'{len(samples)} keyframes, {n_gt} GT boxes')
    print('  Bandwidth for all 6 cameras (the thesis motivation, in numbers):')
    print(f'    raw RGB8 1600x900 : {raw_rate / 1e6:7.1f} MB/s')
    print(f'    JPEG (as stored)  : {jpeg_bytes / dur / 1e6:7.1f} MB/s  ({raw_rate * dur / jpeg_bytes:.0f}x smaller)')
    print(f'    GT object list    : {n_gt * 40 / dur / 1e3:7.1f} kB/s  (~40 B per object)')


if __name__ == '__main__':
    main()
