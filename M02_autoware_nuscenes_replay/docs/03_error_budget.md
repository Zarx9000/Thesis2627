# Error budget: where does the camera-only 3D error come from?

The default pipeline (YOLOX 2D boxes, lifted to 3D with the flat-ground assumption) finds
23% of the objects within 50 m. Before emulating what a smart sensor node could send
(depth, masks, boxes), we want to know which part of the chain loses the most. The trick
is an **oracle experiment**: replace one stage with a perfect version built from data the
car would not have, and see how much the result improves. The improvement is the
ceiling for what fixing that stage can unlock; what is left over is somebody else's fault.

## The four modes

The lifter (`camera_object_lifter.py`) has two opt-in parameters. Both default to the
normal behaviour, so the pipeline is unchanged unless you ask for an oracle.

| Mode | `input_mode` | `range_source` | What is perfect | What it isolates |
|---|---|---|---|---|
| A | `yolox` | `flat_ground` | nothing (the default) | baseline |
| B | `yolox` | `lidar_oracle` | the distance | everything the flat-ground range estimate costs |
| C | `gt_2d_oracle` | `flat_ground` | the 2D boxes | everything the 2D detector costs (misses, false boxes, loose box edges) |
| D | `gt_2d_oracle` | `lidar_oracle` | boxes and distance | what is left: the lifter itself (size priors, yaw, near-face push, merging) and the tracker |

How the oracles work:

- **`gt_2d_oracle`**: every ground-truth 3D box is projected into each camera image and the
  tightest 2D box around its 8 projected corners is used as a "detection" (GT class,
  score 1). It is the perfect 2D detector, with one subtlety: it also "sees" objects that are
  hidden behind other objects in that particular image (nuScenes only tells us an object is
  at least 40% visible over all cameras together). GT exists at 2 Hz; between keyframes the
  boxes are moved with their GT velocity.
- **`lidar_oracle`**: the LiDAR points (road removed: more than 0.3 m above the ground) are
  projected into the image. The range is the median depth of the points in the central half
  of the 2D box, or of the whole box if the centre has fewer than 3 points. This is the
  best a perfectly calibrated *sparse depth map* would give. It is **not** perfect depth: the
  32-beam LiDAR leaves few points on far objects, and the box may contain an occluder. An
  offline check over all GT boxes of scene-0061 (`tools/lidar_depth_stats.py`) gives:
  depth within 1 m of the truth for 82% of boxes at 0-10 m, 61% at 20-30 m, 38% at 30-50 m.
  So modes B and D are a lower bound on what perfect depth would give.

Run them (needs a bag with LiDAR, made with `nuscenes_to_bag --lidar`):

```bash
ros2 run nusc_perception_sim nuscenes_to_bag --scene scene-0061 --lidar --out ~/data/bags/scene-0061_lidar
bash tools/error_budget_runs.sh ~/data/bags/scene-0061_lidar s0061      # 4 modes, ~6 min, headless, rate 0.5
python3 tools/error_budget_table.py ~/data/results/error_budget s0061  # the tables below
# or one mode by hand:
ros2 launch nusc_perception_sim full_pipeline.launch.py gui:=false bag:=... range_source:=lidar_oracle
```

## What the evaluator reports now

The original numbers (Hungarian matching, gate 2 m + 5% of range) are unchanged. New keys
in the evaluator JSON and in the printed summary:

- **`by_threshold`**: the same matching with fixed gates of 0.5 / 1 / 2 / 4 m (the nuScenes
  detection thresholds) and a range-relative gate (10% of the range, at least 1 m). Read it
  as a curve: if recall keeps climbing from 2 m to 4 m, the objects were seen but placed
  in the wrong spot. Precision per range bin bins detections by their own range.
- **`error_split`**: the position error of pairs matched within 4 m, split into **radial**
  (along the line of sight; signed, + means "too far") and **lateral** (across it).
- **`image_2d`**: YOLOX scored in the image: GT 3D boxes projected into each camera, matched
  to YOLOX boxes by IoU (class-agnostic, like the 3D metric). Also the signed error of the
  bottom box edge in pixels, because that edge is what flat ground turns into range.
- **`decomposition`**: per GT object visible in at least one image, `p_2d` (found in 2D at
  IoU 0.5 in any camera) and `p_3d_given_2d` (of those, matched in 3D by the lifted stage).
  Low `p_2d` is a detection failure; low `p_3d_given_2d` is a lifting failure.

## Results: scene-0061 (36 keyframes, 1071 GT objects within 50 m, 6 cameras, rate 0.5)

Lifted objects, default gate. Each cell: recall, mean BEV error of the matched pairs.

| Mode | recall / precision | 0-10 m | 10-20 m | 20-30 m | 30-50 m |
|---|---|---|---|---|---|
| A. YOLOX + flat ground (default) | **23%** / 40% | 41%, 1.23 m | 33%, 1.14 m | 24%, 1.58 m | 13%, 2.06 m |
| B. YOLOX + LiDAR range | **43%** / 63% | 54%, 0.49 m | 54%, 0.75 m | 44%, 1.04 m | 32%, 1.24 m |
| C. GT 2D boxes + flat ground | **34%** / 47% | 47%, 0.81 m | 48%, 1.19 m | 30%, 1.79 m | 24%, 2.06 m |
| D. GT 2D boxes + LiDAR range | **52%** / 61% | 65%, 0.59 m | 68%, 0.70 m | 47%, 0.79 m | 43%, 1.14 m |

Recall by fixed gate (all ranges), lifted:

| Mode | 0.5 m | 1 m | 2 m | 4 m | 10% of range |
|---|---|---|---|---|---|
| A | 4% | 10% | 20% | 31% | 20% |
| B | 21% | 31% | 41% | 48% | 43% |
| C | 6% | 13% | 25% | 42% | 28% |
| D | 29% | 41% | 52% | 59% | 54% |

Error of pairs within 4 m, radial bias / mean |radial| / mean |lateral| [m]:

| Mode | 0-10 m | 10-20 m | 20-30 m | 30-50 m |
|---|---|---|---|---|
| A | +1.23 / 1.39 / 0.48 | +0.38 / 1.22 / 0.42 | +0.15 / 1.59 / 0.78 | +0.04 / 1.51 / 1.00 |
| B | +0.45 / 0.64 / 0.36 | +0.31 / 0.69 / 0.35 | +0.23 / 0.93 / 0.47 | +0.27 / 1.03 / 0.46 |
| C | +0.96 / 1.19 / 0.16 | -0.32 / 1.43 / 0.32 | -0.42 / 1.77 / 0.91 | -0.69 / 1.66 / 0.83 |
| D | +0.17 / 0.63 / 0.32 | +0.21 / 0.75 / 0.32 | +0.20 / 0.67 / 0.32 | +0.08 / 0.89 / 0.34 |

Tracked objects (Autoware tracker on the lifted objects), default gate:

| Mode | recall / precision | 0-10 m | 10-20 m | 20-30 m | 30-50 m |
|---|---|---|---|---|---|
| A | 23% / 47% | 44% | 36% | 20% | 11% |
| B | 45% / 70% | 63% | 57% | 49% | 30% |
| C | 30% / 47% | 49% | 46% | 26% | 17% |
| D | 55% / 67% | 75% | 66% | 54% | 45% |

The 2D detector on its own (same in every mode: YOLOX always runs), 1157 (GT, camera) boxes:

| | all | 0-10 m | 10-20 m | 20-30 m | 30-50 m |
|---|---|---|---|---|---|
| YOLOX recall at IoU 0.3 (precision 62%) | 62% | 61% | 73% | 62% | 56% |
| YOLOX recall at IoU 0.5 (precision 45%) | 45% | 41% | 59% | 42% | 39% |
| bottom edge, YOLOX minus GT [px] (mean abs) | | -19 (19) | -17 (18) | -8 (8) | -5 (6) |

Detection versus lifting, per GT object:

| | 0-10 m | 10-20 m | 20-30 m | 30-50 m |
|---|---|---|---|---|
| objects visible in an image | 73 | 281 | 295 | 414 |
| `p_2d`: found by YOLOX (IoU 0.5) | 40% | 59% | 42% | 40% |
| `p_3d_given_2d`, flat ground (A) | 59% | 50% | 30% | 18% |
| `p_3d_given_2d`, LiDAR range (B) | 86% | 74% | 63% | 49% |

## Cross-check: scene-0103 (37 keyframes, 1136 GT objects, same settings)

A calmer drive (fewer pedestrians, more vehicles). Same pattern, different baseline.

| Mode | recall / precision | 0-10 m | 10-20 m | 20-30 m | 30-50 m | tracked recall / precision |
|---|---|---|---|---|---|---|
| A | **35%** / 42% | 64%, 1.04 m | 49%, 1.32 m | 28%, 1.62 m | 22%, 2.00 m | 31% / 42% |
| B | **60%** / 61% | 72%, 0.70 m | 69%, 0.70 m | 64%, 0.86 m | 47%, 1.12 m | 58% / 57% |
| C | **38%** / 54% | 75%, 0.79 m | 58%, 1.34 m | 29%, 1.64 m | 19%, 1.92 m | 35% / 54% |
| D | **62%** / 76% | 73%, 0.63 m | 72%, 0.63 m | 61%, 0.64 m | 53%, 0.89 m | 62% / 75% |

Recall by fixed gate 0.5 / 1 / 2 / 4 m / 10%: A 5 / 14 / 29 / 47 / 28%, B 32 / 49 / 59 / 68 / 61%,
C 8 / 15 / 29 / 48 / 28%, D 35 / 52 / 61 / 66 / 61%.

Here YOLOX itself is good: 69% recall at IoU 0.5 (86% at 0-10 m), but its precision against
GT is only 38% (2261 boxes for 1248 GT boxes). Not all of those are real false alarms: the GT
leaves out objects that are less than 40% visible, and any YOLOX box on one of them counts
as false (not checked one by one). Perfect boxes
therefore barely help recall (35% to 38%) but raise precision (42% to 54%), while LiDAR
range lifts recall from 35% to 60%. Of the objects YOLOX finds, flat ground keeps 68% at
0-10 m but only 28-30% beyond 20 m; LiDAR range keeps 61-75% at every range.

## What this says

1. **Range is the biggest single loss, in both scenes.** In scene-0061, giving the lifter
   LiDAR depth for the same YOLOX boxes (A to B) almost doubles recall (23% to 43%) and
   precision (40% to 63%), and at 30-50 m more than doubles recall (13% to 32%). Perfect 2D
   boxes with flat ground (A to C) gain only 11 points. In scene-0103: +25 points for LiDAR
   range, +3 for perfect boxes. Per object: once YOLOX has found an object, flat ground still
   loses it in 3D 41% of the time at 0-10 m and 82% at 30-50 m; with LiDAR range that drops
   to 14% and 51%.
2. **The flat-ground error is along the line of sight.** In mode A the radial error is 1.5 to
   3 times the lateral error in every range bin, and the 0.5 m / 1 m gates are almost empty
   (4% / 10% recall). The direction to an object is easy for a camera; its distance is not.
3. **Loose 2D boxes feed the range error.** YOLOX box bottoms sit 17-19 px higher than the
   bottom of the projected GT box at 0-20 m. Flat ground turns "higher in the image" into
   "further away", which is the +1.2 m radial bias at 0-10 m in mode A. Part of these
   pixels is a definition difference (a cuboid's silhouette reaches lower than a tight box
   around the visible object), so the IoU 0.5 recall of 45% understates YOLOX somewhat;
   at IoU 0.3 it finds 62%.
4. **Perfect boxes without good depth do not fix far objects.** Mode C at 30-50 m: 2%
   recall within 0.5 m, same as the baseline. One pixel of box bottom is ~1.3 m of range
   at 50 m (see `camera_object_lifter.py`), and road slope or raised sidewalks break the
   flat-ground assumption no matter how good the box is.
5. **The ceiling with both oracles is only 52% (scene-0103: 62%).** The rest is the lifter
   itself: fixed per-class sizes, yaw assumed equal to the ego yaw, a fixed "near face to
   centre" push of (length + width) / 4, duplicate merging, plus the limits of the LiDAR
   oracle (sparse points far away, occluders inside a box) and GT boxes for objects that are
   hidden in that image. Even in mode D only 29% is within 0.5 m.

For the smart sensor node this means: **a node that sends a range per object (from a depth
map or a stereo / mono-depth estimate) is worth more than a node that sends better boxes.**
Depth that is as good as a sparse LiDAR roughly doubles what the central unit can track
(tracked recall 23% to 45% and 31% to 58%); better boxes alone add 4 to 7 points of
tracked recall, mostly at close range, plus precision. Only the combination approaches what
this simple lifter can do at all; beyond that, the central 3D model (size, orientation) has to improve.

## Caveats

- Two scenes only (73 keyframes). scene-0061 is a 20 s drive (construction site,
  intersection, many pedestrians and parked vehicles). Mode A run three times (with and without LiDAR in the
  bag, with an extra LiDAR subscriber) gave identical numbers, so the run-to-run noise is
  small, but the size of each effect differs between scenes (compare scene-0103).
- Run at replay rate 0.5 so no stage drops frames. The README numbers at rate 1.0
  (24% / 42%) are within a point or two of mode A here.
- The LiDAR oracle is a sparse-depth oracle, not perfect depth (see above). Boxes without
  enough LiDAR points (mostly far or small ones) fall back to flat ground.
- The 2D metric and the decomposition use GT boxes that ignore occlusion within one image,
  so "missed in 2D" includes objects hidden behind others in that camera.
