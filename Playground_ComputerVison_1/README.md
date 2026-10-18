# Computer vision playground: smart sensor node thesis

Experiments for the thesis *Integration of Smart Sensor Nodes in Software-Defined Vehicles*
(node track). The scripts look at what a small camera node could compute (depth, segmentation)
and what it would cost to send that result to a central computer instead of raw pixels.

Everything runs on a CPU laptop with pretrained models from Hugging Face; no training.

## Folder layout

```
Playground_ComputerVison_1/
├── README.md                 this file
├── requirements.txt          Python packages
├── data/                     (not in git) datasets, download them yourself, see Data below
│   ├── depth_selection/      KITTI depth benchmark (1,000 single frames with LiDAR ground truth)
│   └── kitti_raw/            KITTI raw drives (continuous 10 Hz video + LiDAR + calibration)
├── depth/                    depth estimation: tutorials, live viewer, first thesis experiment
├── segmentation/             semantic segmentation: tutorial, live viewer
├── bev_sim/                  camera stream -> smart node -> bird's-eye-view simulation
├── smart_sensor_thesis/      node representations (RGB, events, objects, occupancy, ...) -> central unit benchmark
└── output/                   (not in git) figures written by the depth/ and segmentation/ scripts
```

`data/`, `output/`, `bev_sim/cache/` and `bev_sim/output/` are created locally and are not in
the git repository (see the `.gitignore` in the repo root).

All commands below are run **from this project folder** (`Playground_ComputerVison_1/`).
Every script finds the data and output folders by itself, so no paths are needed.

## Setup

```
pip install -r requirements.txt
```

The models download automatically the first time a script uses them (cached afterwards):

| Model | Used for | Used by |
|---|---|---|
| Depth Anything V2 Small, metric outdoor (~99 MB) | depth in metres from one image | all depth scripts, `bev_sim` |
| Mask2Former Swin-T, Cityscapes (~180 MB) | 19-class segmentation, accurate but slow | `segmentation/` scripts, `bev_sim --seg mask2former` |
| SegFormer-B0, Cityscapes (~30 MB) | 19-class segmentation, ~4x faster on CPU (0.25 s vs 1 s per frame) | `bev_sim` (default) |

### Data

Both datasets need a free KITTI account.

| Folder | What to download | Contents |
|---|---|---|
| `data/depth_selection/` | `data_depth_selection.zip` from the [KITTI depth benchmark](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction) | `val_selection_cropped/`: 1,000 frames (1216x352) with image, LiDAR ground-truth depth, raw LiDAR, intrinsics. Frames are samples from many drives, **not** a continuous video. |
| `data/kitti_raw/` | From [KITTI raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php): drive `2011_09_26_drive_0005` **[synced+rectified data]** and `2011_09_26_calib.zip` | `2011_09_26/` with the calibration files and `2011_09_26_drive_0005_sync/` (154 frames at 10 Hz from 4 cameras, Velodyne LiDAR, GPS/IMU). |

Unzip so that the paths look exactly like this:
```
data/depth_selection/val_selection_cropped/image/...
data/kitti_raw/2011_09_26/calib_cam_to_cam.txt
data/kitti_raw/2011_09_26/2011_09_26_drive_0005_sync/image_02/data/...
```
More raw drives can go next to drive 0005 (same date: no extra calibration needed).

---

## The scripts

Suggested order if you are new to the topic: 1 → 2 → 4 → 5 → 3 → 6 → 7.

| # | Script | Type | What it shows | Time on CPU |
|---|---|---|---|---|
| 1 | `depth/depth_education.py` | tutorial, figures | how monocular depth estimation and its metrics work | ~2 min |
| 2 | `depth/learn_depth_kitti.py` | tutorial, console + figures | depth accuracy over several frames, explained step by step | ~1 min / 20 frames |
| 3 | `depth/kitti_depth_weekend.py` | **thesis experiment** | accuracy vs MCU output size, emulated 8x8 ToF, bytes per output type | ~10 min / 200 frames |
| 4 | `depth/depth_live.py` | live viewer | depth frame by frame with error map and running metrics | ~3 s / frame |
| 5 | `segmentation/learn_seg_kitti.py` | tutorial, figures | how semantic segmentation differs from depth, mIoU explained | a few min |
| 6 | `segmentation/seg_live.py` | live viewer | segmentation frame by frame with class statistics | ~1 s / frame |
| 7 | `bev_sim/run_sim.py` | **interactive simulation** | camera stream -> node output -> bird's-eye-view map, scored vs LiDAR | ~8 min once, then real time |
| 8 | `smart_sensor_thesis/main.py` | **architecture simulation** | same scene as R0 RGB / R1 events / R2 objects / R3 occupancy (+ mask, features): bytes, latency, fidelity, central compute; where the node/central cut sits | ~0.9 s / frame |

Every script prints its options with `--help`.

### 1. `depth/depth_education.py`: depth estimation explained
A visual walkthrough on one KITTI frame: what the inputs are, why LiDAR ground truth is sparse,
what the model predicts, where it is wrong, and what AbsRel, RMSE and delta1 mean.
Ends with metrics over 20 frames.
```
python depth/depth_education.py
python depth/depth_education.py --multi-frame 50
```
Output: `output/depth_education/fig_01 ... fig_06_*.png`

### 2. `depth/learn_depth_kitti.py`: depth accuracy on many frames
Runs Depth Anything V2 on several frames, prints the metrics per frame and on average with
explanations, and saves example figures (RGB, prediction, ground truth, error).
```
python depth/learn_depth_kitti.py
python depth/learn_depth_kitti.py --frames 100 --visualise 10
```
Output: `output/learn_depth_kitti/depth_example_*.png`

### 3. `depth/kitti_depth_weekend.py`: first thesis numbers (RQ1, H1-H3)
Answers four early questions on the depth-selection set:
1. How accurate is a good depth model on KITTI (AbsRel, RMSE, delta1)?
2. What does shrinking the output to MCU-sized grids (48x48, 64x64, ...) and 8-bit cost?
3. How many zones of an emulated 8x8 ToF sensor (VL53L5CX-like, 45 deg) see anything within
   4 m, and does using them to fix the depth scale help? (H1)
4. How close is a 16-sector obstacle list to the ground truth, and how many bytes does each
   representation cost on the link? (H2)
```
python depth/kitti_depth_weekend.py --n 200
python depth/kitti_depth_weekend.py --n 1000 --tof-range 4 --viz 5
```
Output: tables in the console, figures in `output/kitti_depth_weekend/example_*.png`

### 4. `depth/depth_live.py`: live depth viewer
Opens a window that updates per frame: RGB input, predicted depth, LiDAR ground truth,
error map and running AbsRel / RMSE / delta1 charts.
```
python depth/depth_live.py
python depth/depth_live.py --frames 50 --delay 0.3
```
`--delay` = seconds to pause on each frame. Close the window to exit.

### 5. `segmentation/learn_seg_kitti.py`: segmentation explained
Classification per pixel vs regression per pixel, what the 19 Cityscapes classes are,
the class distribution in KITTI frames, and how mIoU works. KITTI depth-selection has no
segmentation labels, so this shows predictions only.
```
python segmentation/learn_seg_kitti.py
python segmentation/learn_seg_kitti.py --frames 8
```
Output: `output/learn_seg_kitti/fig_01 ... fig_05_*.png`

### 6. `segmentation/seg_live.py`: live segmentation viewer
Window with RGB, segmentation mask, overlay, pixels per class and road / sky / car trends.
```
python segmentation/seg_live.py
python segmentation/seg_live.py --frames 30 --delay 0.5
```

### 7. `bev_sim/run_sim.py`: camera node to bird's-eye-view simulation

Replays one front camera of a KITTI raw drive as a 10 Hz stream and simulates the thesis
pipeline:

```
camera --> node: depth + segmentation --> encode (node mode) --> link --> central: decode --> BEV map
LiDAR  ---------------------------------------------------------------------------------> ground-truth BEV map
```

The **BEV (bird's-eye view) map** is a 40 x 40 m top-down grid (0.2 m cells) of what the
front camera can see: road, sidewalk, vehicles, people/cyclists, other obstacles, free space,
and occluded areas. It is built geometrically (depth + class per pixel, projected onto a flat
road), not with a trained BEV network.

The **node mode** is what the camera node sends to the central computer:

| Mode | Payload | Bytes/frame |
|---|---|---|
| `raw` | RGB image; the central unit runs the models itself (BEV identical to `full`) | 1,397,250 |
| `full` | full-resolution depth (float16) + class map | 1,397,250 |
| `grid64` | 64x64 depth (uint8) + 64x64 class map (4 bit) | 6,144 |
| `polar` | 64 directions: distance to the nearest obstacle + its class | 192 |

**Run it:**
```
python bev_sim/run_sim.py                              # interactive player
python bev_sim/run_sim.py --mode polar --speed 0.5     # choose start mode and speed
python bev_sim/run_sim.py --compare                    # score all modes on all frames
python bev_sim/run_sim.py --check-calib                # check LiDAR/camera alignment
python bev_sim/run_sim.py --no-gui --save-video bev_sim/output/demo.mp4
python bev_sim/selftest.py                             # geometry checks, no data needed
```
The first run computes depth and segmentation for every frame (about 3 s per frame, ~8 min
for drive 0005) and caches it in `bev_sim/cache/`. After that the player starts in seconds.

**Player controls** (buttons at the bottom of the window, or keys):

| Action | Key |
|---|---|
| play / pause (at the end: replay) | space |
| one frame back / forward | left / right |
| skip back / forward by the `skip (s)` amount (type a value, press Enter) | down / up |
| restart | home |
| node mode raw / full / grid64 / polar | 1 / 2 / 3 / 4 |
| half / double speed (x0.1 to x4) | - / + |
| LiDAR obstacle outline on the predicted map on / off (`LiDAR outline` button) | l |
| jump to a frame | frame slider |

The window shows: camera + segmentation, predicted depth, the payload the node sends, the BEV
map built from it (with the LiDAR obstacles outlined in white on top), the LiDAR BEV map,
accuracy per frame, and bytes / link time / model time.

**Scores** (against the LiDAR map, inside the camera's field of view):
- *obstacle F1 (1 m)*: obstacle cells that match a LiDAR obstacle within 1 m (precision and recall combined)
- *free-space IoU*: overlap of the free-space areas
- *nearest-obstacle error / recall*: per direction, how far off the nearest obstacle is, and how
  often it is found within max(1 m, 10%)
- *link time*: payload transfer time on the simulated link (`--link-mbps`, default 100 Mbit/s);
  "LINK TOO SLOW" means one frame does not fit in the 100 ms between frames

Other options: `--seq <drive folder>` (other KITTI raw drive), `--frames N`, `--link-mbps 10`,
`--seg mask2former`.

Output: `bev_sim/output/compare_<drive>.csv`, `calib_check_<drive>.png`, videos.

**Files:**

| File | Role |
|---|---|
| `run_sim.py` | entry point: player, comparison, video export, calibration check |
| `kitti_raw.py` | reads a KITTI raw drive as a camera stream (images, timestamps, LiDAR, calibration) |
| `perception.py` | depth and segmentation models + the per-frame disk cache |
| `node.py` | the four node modes: encode on the node, decode on the central unit |
| `bev.py` | BEV map from depth + classes or from LiDAR, and the scores |
| `selftest.py` | checks the geometry on a synthetic scene (flat road + one car) |

---

### 8. `smart_sensor_thesis/`: which representation should the node send?

Separate project with its own README: `smart_sensor_thesis/README.md`.
```
python smart_sensor_thesis/main.py               # live dashboard
python smart_sensor_thesis/main.py --no-gui      # benchmark, CSV + figures
python smart_sensor_thesis/main.py --pipelines   # node/central cut-point figure
```

---

## Generated files (safe to delete)

| Folder | Made by | Regenerated by |
|---|---|---|
| `output/<script name>/` | scripts 1, 2, 3, 5 | running the script again |
| `bev_sim/cache/` | `run_sim.py` (model outputs, ~80 MB per drive) | next `run_sim.py` start (~8 min) |
| `bev_sim/output/` | `run_sim.py --compare / --check-calib / --save-video` | running that option again |
| `__pycache__/` | Python | automatically |

## Notes

- All timings are for this laptop (CPU only). A GPU is used automatically when available.
- `--speed` and other options need **two** dashes (`--speed 0.5`, not `-speed 0.5`).
- Model times shown in `bev_sim` are laptop CPU times, not GAP9 times.
