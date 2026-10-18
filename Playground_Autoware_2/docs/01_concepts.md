# Concepts you need to read the code

Short, practical explanations of everything this playground relies on. Each section ends
with where to see it in this project.

## 1. ROS 2 in five ideas

**Node.** One program with one job (e.g. "detect objects in camera 0"). Our Python nodes
are classes that inherit `rclpy.node.Node`.

**Topic + message.** Nodes never call each other; they publish typed messages on named
topics, and anyone interested subscribes. A message type is a struct defined in a `.msg`
file, e.g. `sensor_msgs/CompressedImage` or `autoware_perception_msgs/DetectedObjects`.
Show one with `ros2 interface show <type>`. Every message here starts with a
`std_msgs/Header`: `stamp` (when the data was *captured*) and `frame_id` (which coordinate
frame the numbers are in).

**DDS.** The middleware underneath that actually moves bytes between processes (we use
CycloneDDS). Messages are serialised to CDR bytes and sent over (loopback) UDP. That copy
is why sending raw images between processes is expensive, and why nodes that exchange
big data are loaded as *components* into one process, where messages are passed as
pointers (intra-process communication). See `launch/camera_perception.launch.py`.

**QoS.** Per-topic delivery rules: *reliable* vs *best effort*, *volatile* vs
*transient local* (late subscribers still get the last message, used for `/tf_static`),
queue depth. Publisher and subscriber must be compatible or nothing arrives, silently.
`ros2 topic info -v <topic>` shows them.

**Launch file.** A Python (or XML) script that starts many nodes with parameters and topic
remappings. `full_pipeline.launch.py` starts everything here.

## 2. Time: why `use_sim_time` matters

A recorded drive must replay as if it happened now. `ros2 bag play --clock` publishes
`/clock` with the recording's time, and every node started with `use_sim_time:=true`
reads "now" from it. Consequences:

- Pausing the bag freezes time for the whole system; changing the rate speeds everything up.
- Restarting the bag makes time jump **backwards**. Anything that keeps history (TF buffer,
  tracker, occupancy grid) must reset. See `common.on_time_jump_back`.
- Never wait (sleep, blocking lookup) on sim time inside a callback: the node can only see
  time advance by processing `/clock`, which it cannot do while it waits. See `common.TfRetryQueue`.

"Latency since capture" in the dashboard = time of arrival minus `header.stamp`, i.e. how
old the information is when it reaches that stage.

## 3. Coordinate frames and TF

Every position is "in some frame". The frames here:

```
map                       fixed world frame (nuScenes "global"), metres
 └── base_link            the car: origin under the rear axle on the ground, x forward, y left, z up
      ├── camera0/camera_optical_link   (z forward out of the lens, x right, y down)
      ├── ...  camera5/camera_optical_link
      └── lidar_top        (only with --lidar)
```

`map -> base_link` changes every instant (the car drives) and is published on `/tf`.
`base_link -> camera` is fixed (the camera is bolted on) and published once on `/tf_static`.
The TF library (`tf2`) stores these with timestamps and answers "where was frame A in frame
B at time t", interpolating between messages. In code a transform is a 4x4 matrix:

```
T_map_cam = T_map_base(t) @ T_base_cam        p_map = T_map_cam @ p_cam
```

Rule used throughout: `T_a_b` maps points expressed in frame `b` into frame `a`.
See `geometry.py`.

## 4. Camera geometry (pinhole model)

A camera maps a 3D point `(X, Y, Z)` in its optical frame to a pixel:

```
u = fx * X / Z + cx        v = fy * Y / Z + cy        K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
```

`K` (intrinsics) comes from `/camera_info`. The inverse, `K^-1 [u, v, 1]`, gives the
*direction* of the ray through a pixel, never the distance. Distance needs extra
information: a second camera, a LiDAR, a learned depth network, or an assumption. We assume
a **flat ground** (`camera_object_lifter.py`, `camera_occupancy_grid.py`). For nuScenes
cameras fx is about 1260 px, so one pixel at 50 m spans about 4 cm sideways but, because
range error grows with distance squared, about 1.3 m in depth.

## 5. Autoware's architecture

Autoware is a full self-driving stack built from ROS 2 nodes, grouped in layers:

| Layer | Does | Main output |
|---|---|---|
| Sensing | driver + preprocessing per sensor | `/sensing/...` |
| Localization | where the car is on the map | `/tf map->base_link`, `/localization/kinematic_state` |
| Perception | what is around the car | `/perception/object_recognition/objects`, `/perception/occupancy_grid_map/map`, traffic lights |
| Planning | route, behaviour, trajectory | `/planning/scenario_planning/trajectory` |
| Control | steering / throttle to follow it | `/control/command/control_cmd` |

Layers only talk through these topics, so any layer can be replaced as long as the topic
contract is kept. That is what this project does: our "sensing" is a bag, our localization
is the nuScenes ego pose on `/tf`, and our perception is a mix of Autoware nodes (YOLOX,
decompressor, tracker) and simpler Python stand-ins (lifter, predictor, grid) that publish
exactly the topics planning expects.

Autoware's own perception is LiDAR-centred: 3D detection (CenterPoint), the occupancy grid
and obstacle point clouds come from LiDAR; cameras add classes (fusion) and traffic lights.
A camera-only stack, as here, is the hard case, and the one relevant for the thesis.

## 6. The nuScenes data model

Ten 20-second drives in `v1.0-mini` (Boston and Singapore, day and night). JSON tables in
`data/nuscenes/v1.0-mini/`, linked by tokens (random IDs):

| Table | One row is | Used for |
|---|---|---|
| `scene` | one 20 s drive | scene picker |
| `sample` | a 2 Hz keyframe (when the LiDAR passes the front) | ground truth timing |
| `sample_data` | one sensor reading (a JPEG, a LiDAR sweep); `prev`/`next` form a chain per sensor; `is_key_frame` marks the ones at a sample | the camera stream (12 Hz) |
| `calibrated_sensor` | extrinsics (sensor pose in `base_link`) and `camera_intrinsic` K | `/tf_static`, `/camera_info` |
| `ego_pose` | car pose in the global frame at a timestamp | `/tf map->base_link` |
| `sample_annotation` | one human-labelled 3D box (global frame) with visibility and LiDAR point count | `/ground_truth/objects` |

Two details that matter: the six cameras fire at *different* times (each when the LiDAR
sweeps past it, spread over ~50 ms), and only keyframes have labels. See `nuscenes_to_bag.py`.

## 7. Detection, tracking, prediction

- **Detection**: per frame, "there is a car here" (no memory). Noisy, sometimes missing.
- **Tracking**: across frames, "this is the same car as before". A Kalman filter per object
  predicts where each track should be, associates new detections to tracks, and updates.
  It gives stable IDs and estimates **velocity**, which detection cannot.
- **Prediction**: "where will it be in the next seconds". Planning checks its own future
  path against these predicted paths.

## 8. Occupancy grids and log-odds

A grid of cells (here 0.5 m) each holding the probability that it is occupied. Starting at
0.5 (unknown), each observation updates it with Bayes' rule. In log-odds,
`l = log(p / (1 - p))`, that update is a simple addition, which is why every grid
implementation uses it. Convert back with `p = 1 / (1 + exp(-l))`. Autoware publishes it
as `nav_msgs/OccupancyGrid` with values 0..100 (50 = unknown).

## 9. How the evaluation works

Ground truth exists at keyframes only. For each keyframe the evaluator takes the closest
output of each stage, puts both sets in the map frame, and pairs them with the Hungarian
algorithm (`scipy.optimize.linear_sum_assignment`), which finds the pairing with the
smallest total distance. Pairs further apart than the gate (2 m + 5% of range) are
rejected. Recall = found / existing, precision = correct / reported. See `evaluator.py`.
