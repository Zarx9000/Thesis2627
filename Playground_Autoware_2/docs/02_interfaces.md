# Interfaces: every topic in the pipeline

Rates are per camera at replay rate 1.0. "Latency" is measured from sensor capture.

## Sensing (published by `ros2 bag play`)

| Topic | Type | Frame | Rate | Notes |
|---|---|---|---|---|
| `/sensing/camera/camera{0..5}/image_raw/compressed` | `sensor_msgs/CompressedImage` | `camera{i}/camera_optical_link` | ~11.5 Hz | original nuScenes JPEG, 1600x900 |
| `/sensing/camera/camera{0..5}/camera_info` | `sensor_msgs/CameraInfo` | same | ~11.5 Hz | K, no distortion |
| `/tf` | `tf2_msgs/TFMessage` | `map -> base_link` | ~70 Hz | one per sensor reading + keyframe |
| `/tf_static` | `tf2_msgs/TFMessage` | `base_link -> camera{i}/camera_optical_link` | once | transient local |
| `/clock` | `rosgraph_msgs/Clock` | | 50-100 Hz | drives `use_sim_time` |
| `/ground_truth/objects` | `autoware_perception_msgs/DetectedObjects` | `base_link` | 2 Hz | nuScenes boxes, >= 40% visible, no cones/barriers |
| `/sensing/lidar/top/pointcloud_raw` | `sensor_msgs/PointCloud2` | `lidar_top` | 20 Hz | only if converted with `--lidar` |

Camera mapping (`config/cameras.yaml`): camera0 FRONT, 1 FRONT_RIGHT, 2 BACK_RIGHT,
3 BACK, 4 BACK_LEFT, 5 FRONT_LEFT.

## Perception, Autoware nodes (container `camera_perception_container`)

| Node | In | Out | Type |
|---|---|---|---|
| `image_transport_decompressor_{i}` | `.../camera{i}/image_raw/compressed` | `.../camera{i}/image_raw` | `sensor_msgs/Image` bgr8 |
| `tensorrt_yolox_{i}` | `.../camera{i}/image_raw` | `/perception/object_recognition/detection/rois{i}` | `tier4_perception_msgs/DetectedObjectsWithFeature` (2D box in `feature.roi`, class in `object.classification`) |
| | | `/perception/object_recognition/detection/mask{i}` | `sensor_msgs/Image`, 960x540, run-length encoded (5-byte records: uint8 class, int32 count) |
| `multi_object_tracker` | `/perception/object_recognition/detection/objects` (channel `camera_lifted`), `/tf` | `/perception/object_recognition/tracking/objects` | `autoware_perception_msgs/TrackedObjects`, `map` frame |

YOLOX classes after remapping: CAR 1, TRUCK 2, BUS 3, MOTORCYCLE 5, BICYCLE 6, PEDESTRIAN 7,
generic UNKNOWN -> 9 (HAZARD, ignored by our lifter).
Mask classes: 0 others, 1 building, 2 wall, 3 obstacle, 4 traffic light, 5 traffic sign,
6 person, 7 vehicle, 8 bike, 9 road, 10 sidewalk, 11 road paint, 12 curb, 13 crosswalk,
14 vegetation, 15 sky.

## Perception, our nodes

| Node | In | Out | Type / frame |
|---|---|---|---|
| `camera_object_lifter` | `rois{i}`, `camera_info`, `/tf` | `/perception/object_recognition/detection/objects` | `DetectedObjects`, `base_link`, one message per front-camera frame, covariance = range uncertainty |
| `simple_predictor` | `tracking/objects` | **`/perception/object_recognition/objects`** | `PredictedObjects`, `map`, 5 s straight path |
| `camera_occupancy_grid` | `mask{i}`, `detection/objects`, `/tf` | **`/perception/occupancy_grid_map/map`** | `nav_msgs/OccupancyGrid`, `map`, 0.5 m, 200x200, 10 Hz |
| | | `/debug/occupancy/mask_small/camera{i}`, `/debug/occupancy/mask_stats` | dashboard helpers |
| `evaluator` | ground truth, detection/objects, tracking/objects, grid | `/evaluation/summary` (JSON `std_msgs/String`), `~/data/results/eval_*.csv/.json` | |
| `dashboard` | everything above | web page :8080 | also owns `ros2 bag play` and the tracker process |
| (control) | | `/sim/disabled_cameras` | `std_msgs/String`, e.g. `camera2,camera3`: lifter and grid ignore them (simulated camera failure) |

## What Autoware planning expects from perception

| Input | Provided here? |
|---|---|
| `/perception/object_recognition/objects` (`PredictedObjects`) | yes, camera-only |
| `/perception/occupancy_grid_map/map` (`OccupancyGrid`) | yes, camera-only |
| `/perception/obstacle_segmentation/pointcloud` (obstacle points for emergency stops) | no, needs LiDAR |
| `/perception/traffic_light_recognition/traffic_signals` | no (Autoware has a camera traffic-light pipeline; it needs a Lanelet2 map to know where lights are) |
| `/localization/kinematic_state`, `/tf` | only `/tf` (from nuScenes ego pose) |
| Lanelet2 HD map (`/map/vector_map`) | no: nuScenes ships its own map format |

That last row is why planning is not run on nuScenes here: Autoware plans along lanes of a
Lanelet2 map. To close the loop, run the planning simulator (or AWSIM / CARLA) with a
Lanelet2 map and feed it perception outputs in this exact format.

## Changing a stage

Because stages only meet at topics, replacing one is a launch-file change:

- another 2D detector: publish `DetectedObjectsWithFeature` on `rois{i}`;
- another 3D method (e.g. StreamPETR, a GAP9 node's obstacle list): publish
  `DetectedObjects` on `/perception/object_recognition/detection/objects`, or add it as a
  second tracker input channel in `config/tracker_input_channels.yaml` + `tracker.launch.py`;
- a real predictor: replace `simple_predictor` with `autoware_map_based_prediction` (needs a map).
