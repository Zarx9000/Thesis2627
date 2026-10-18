# smart_sensor_thesis: sensor-side representations, simulated

Proof of concept of the student 1 architecture, before any hardware is bought. It is **not**
an autonomous vehicle: there is no planning, control or driving. It sends the same driving scene
from a simulated smart sensor node to a simulated central unit (the Orin stand-in) in several
representations and measures, per representation:

- **bandwidth**: real serialised bytes per frame on the link
- **latency**: node stages + link transfer + central decode and remaining stages
- **fidelity**: how good the objects / occupancy grid that the central unit ends up with are
- **central compute reduction**: central ms compared with sending raw RGB

```
camera (dataset / CARLA)
   |
   v
SmartSensorNode(mode)  --wire bytes-->  topic  --link model-->  CentralUnit  -->  metrics CSV + dashboard
```

## The main idea: where does the node stop?

Every representation is a **cut point** in the same perception chain. Left of the cut runs on
the node, right of it on the central unit. `python main.py --pipelines` draws this figure:

| Code | Mode | Node runs | Crosses the link | Central still runs | Central gets objects / occupancy |
|---|---|---|---|---|---|
| R0 | `RGB` | nothing | raw pixels | YOLO + SegFormer + grid | yes / yes |
| R1 | `EVENT` | event pixels (in sensor) | events (x, y, t, p) | an event network (not in this sim) | no / no |
| R2 | `OBJECTS` | YOLO11n + NMS | object list | nothing | yes / no |
| R3 | `OCCUPANCY` | SegFormer + mask -> grid | occupancy grid | nothing | no / yes |
| R4 | `MASK` | SegFormer | class mask (1/4 res) | mask -> grid | no / yes |
| R5 | `FEATURES` | SegFormer encoder | int8 feature maps | SegFormer head + grid | no / yes |
| R2+R3 | both | YOLO + SegFormer + grid | objects + grid | nothing | yes / yes |

R0 to R3 are the representations of the thesis plan. R4 and R5 are extra cut points in the
segmentation chain, added to show the whole range. R2+R3 is the reference architecture of the
plan (the node sends both).

Questions this lets you discuss with numbers instead of words:
- What does the central unit **lose** when the node sends the answer instead of the data (R2 has no free space, R3 has no object identities)?
- When is split computing (R5) worse than sending pixels? (On KITTI the feature maps are about as big as the image.)
- Which representations fit which link (CAN FD, SPI, 100BASE-T1, ...) at 10 Hz?
- How slow may the node be (`--node-scale`) before its latency eats the bandwidth gain?

## First results (KITTI drive 0005, 154 frames, laptop CPU, 100BASE-T1)

| | bytes/frame | node ms | link ms | central ms | end to end ms | occupancy mIoU | central compute saved |
|---|---|---|---|---|---|---|---|
| R0 raw RGB | 1,397,275 | 1 | 124 | 285 | 411 | 0.42 | 0 % |
| R1 events (emulated) | 3,803,332 | 83 | 338 | 6 | 426 | n/a | n/a (no product) |
| R2 object list | 108 | 26 | 0.06 | 0.1 | 26 | n/a (no box GT) | 100 % |
| R3 occupancy grid | 6,431 | 258 | 0.6 | 0.1 | 259 | 0.42 | 100 % |
| R4 class mask | 1,487 | 257 | 0.2 | 2 | 259 | 0.39 | 99 % |
| R5 feature maps | 1,269,825 | 100 | 113 | 165 | 377 | 0.42 | 42 % |
| R2+R3 bundle | 6,539 | 284 | 0.6 | 0.2 | 285 | 0.42 | 100 % |

What it already shows: R0 and R5 do not fit 100BASE-T1 at 10 Hz (more than 100 ms on the link
alone); R2+R3 gives the central unit both products at about 1/200 of the bytes with the same
occupancy score as R0; R4 is even smaller but costs a little accuracy (1/4 resolution mask);
emulated events are the largest of all on a moving car. The occupancy mIoU of about 0.4 is
limited by the flat-road geometry, not by the representation (R0 and R3 score the same).

These are laptop CPU times, not node-MCU or Orin times; use `node.compute_scale` and
`central.compute_scale` (or `--node-scale`, `--central-scale`) once you have measured ratios.

## Model-size sweep: how small can the node network get?

The first results show that bandwidth is solved by any compact representation; the hard part
is running the network on the node within the frame budget. `sweep.py` therefore shrinks the
node networks step by step and measures cost against quality:

```
python smart_sensor_thesis/sweep.py               # all frames (~10 min first time, reference models cached)
python smart_sensor_thesis/sweep.py --stride 3    # every 3rd frame, faster
```

| Swept | Settings (config `sweep:`) | Quality measured against |
|---|---|---|
| SegFormer-B0 input width (R4 mask, R3 grid) | 1024 ... 128 px | occupancy: KITTI LiDAR (real ground truth); mask: Mask2Former (reference model) |
| YOLO11n input size (R2 objects) | 640 ... 160 px | YOLO11x at 1280 px (reference model), recall per box height (small < 25, medium 25-40, large >= 40 px, as in KITTI) |
| Baseline | node sends JPEG q90, central runs the largest settings | same |

"Reference model" scores are **agreement with a much bigger network**, not true accuracy:
KITTI raw has no box or mask labels. Use them to compare settings with each other, not as
absolute numbers.

Cost per setting: GFLOPs (counted, hardware independent), measured laptop ms, and an
estimated node time `GFLOPs / sweep.node_effective_gops`. The node MCU is not chosen yet:
the STM32N6 (Neural-ART NPU, about 600 GOPS int8 peak, 4.2 MB RAM) is the front-runner, GAP9
(about 150 GOPS, 1.6 MB) the alternative. The default of 30 GOPS is GAP9 at about 20 % of peak,
i.e. the conservative case; STM32N6 at 20 % would be about 120 GOPS. **Replace it with a
measured number on the chosen MCU**; the "fits the 100 ms budget" conclusion depends on it, and
so does whether the NPU runs SegFormer's attention layers at all.

## Interactive explorer

`python smart_sensor_thesis/export_explorer.py` renders 16 sample frames and the latest
benchmark and sweep results into `output/explorer/index.html`, an interactive page that
explains the whole study: move the cut point, scrub through frames in every representation,
pick a link and number of cameras, and choose the node MCU (STM32N6, GAP9 or custom) and its
utilisation to see which network sizes fit. Open the file in a browser after exporting.

Output in `output/sweep_<source>_<time>/`: `sweep_frames.csv`, `sweep_summary.csv`,
`sweep_report.png` (quality vs GFLOPs, node time vs budget, bytes per frame).

**First sweep (KITTI drive 0005, all 154 frames, node estimate at 30 GOPS):**

| Setting | GFLOPs | est. node ms | bytes | occupancy mIoU | mask agreement | mAP50 vs ref | recall small / large |
|---|---|---|---|---|---|---|---|
| JPEG baseline (central, full size) | - | - | 138,595 | 0.42 | 0.37 | 0.34 | 0.11 / 0.69 |
| SegFormer 1024 px | 17.0 | 567 | 1,316 (R4) | 0.41 | 0.37 | | |
| SegFormer 512 px | 4.3 | 142 | 525 (R4) | 0.38 | 0.33 | | |
| SegFormer 384 px | 2.6 | 85 | 388 (R4) | 0.37 | 0.30 | | |
| SegFormer 256 px | 0.9 | 28 | 190 (R4) | 0.32 | 0.19 | | |
| YOLO11n 640 px | 2.3 | 76 | 108 | | | 0.35 | 0.11 / 0.68 |
| YOLO11n 416 px | 0.8 | 28 | 84 | | | 0.19 | 0.00 / 0.51 |
| YOLO11n 256 px | 0.4 | 13 | 52 | | | 0.08 | 0.00 / 0.25 |
| R2+R3 384 + 320 px | 3.2 | 107 | 6,506 | 0.37 | | 0.13 | 0.00 / 0.41 |
| R2+R3 256 + 256 px | 1.2 | 41 | 6,483 | 0.32 | | 0.08 | 0.00 / 0.25 |

What it shows:
- Each network alone fits the 100 ms estimate only at reduced size (SegFormer about 384 px,
  YOLO11n 640 px); **both together** only fit around 256 px, where detection has collapsed.
  Two separate networks on one node is the expensive part: an argument for one shared
  backbone with two heads, or for choosing one product per node.
- Detection quality falls much faster than segmentation quality when the input shrinks, and
  **small objects disappear first** (recall of boxes under 25 px is 0 below 512 px): support for H3.
- Bytes stay tiny everywhere (under 7 KB), so bandwidth is not what limits the cut point.
- Occupancy mIoU is a noisy measure at the extremes (128 px scores higher than 192 px because
  a nearly blank mask happens to match LiDAR free space); trust mask agreement for the trend.

## Setup

From `Playground_ComputerVison_1/`:
```
pip install -r requirements.txt
```
YOLO11n (`weights/yolo11n.pt`, 5 MB) and SegFormer-B0 (Hugging Face cache, shared with
`bev_sim`) download on first use. Data: see `datasets/README.md`. The KITTI drive already in
`../data/kitti_raw/` is found automatically, so the default run works as is.

## Run

```
python smart_sensor_thesis/main.py                                   # live dashboard, KITTI drive
python smart_sensor_thesis/main.py --no-gui                          # benchmark: CSV + figures
python smart_sensor_thesis/main.py --pipelines                       # cut-point figure, no data needed
python smart_sensor_thesis/main.py --modes OBJECTS OCCUPANCY --link can-fd
python smart_sensor_thesis/main.py --rgb-codec jpeg                  # compressed R0
python smart_sensor_thesis/main.py --node-scale 8                    # node 8x slower than this laptop
python smart_sensor_thesis/main.py --source cityscapes               # once the data is in datasets/
python smart_sensor_thesis/main.py --report output/<run>/summary.csv
python smart_sensor_thesis/selftest.py                               # checks without data or models
```
About 0.9 s per frame on this laptop with all six modes (the central unit really reruns the
models for R0 and R5). Fewer `--modes` is faster.

**Dashboard keys:** space play/pause, right one frame, `0`-`5` choose which R-code the split
diagram shows, `l` next link model, `s` save CSV, `q` quit (CSV is saved on exit).

Panels: R0 image, R2 objects (dashed cyan = ground-truth boxes on BDD100K), R1 events, a table
of what the central unit can do with each representation, the R3 occupancy grid (cyan = LiDAR
obstacles), bytes per frame against the link budget, latency against the frame period, the
node/central split of the selected representation with measured stage times, and bandwidth over time.

**Output** in `output/<source>_<date>_<time>/`:

| File | Content |
|---|---|
| `frames.csv` | one row per frame and representation: `representation, frame_id, latency_ms, size_bytes, accuracy` (the record of the plan) plus node/link/central ms, product flags and every score |
| `summary.csv` | per representation (+ R2+R3): means, p95 latency, mAP@0.5, mIoU, central compute saved |
| `report.png` | bandwidth, latency breakdown, fidelity vs bytes, compute saved |
| `pipelines.png` | the cut-point figure with this run's numbers |

## Scores and where they come from

| Score | Needs | Meaning |
|---|---|---|
| `occ_miou` | KITTI (LiDAR) or Cityscapes (GT mask) | mIoU of {free, occupied} against a ground-truth grid built with the same ray model; unknown predictions count as wrong |
| `obj_f1`, `map50` | BDD100K boxes | F1 at IoU 0.5 per frame, mAP@0.5 over the run (COCO classes mapped to BDD names) |
| `seg_miou` | Cityscapes | 19-class mIoU of the mask the central unit ends up with (R0, R4, R5) |

Without matching ground truth a score is `n/a`. KITTI raw has no box labels, so object scores
need BDD100K.

## Design choices you should know about

- **Occupancy without depth network.** The grid comes from the class mask plus a flat-road
  assumption: each image column is a ray, free space ends where the first obstacle touches the
  road, `z = h * fy / (v - v_horizon)`. Cheap (fits a node), but errors grow with z squared,
  and hills or pitch break it. `bev_sim/` has the depth-based alternative.
- **Events are emulated** from consecutive frames (log intensity change over threshold C,
  timestamps interpolated). From 10 Hz video this underestimates what a real event camera
  sees and has no noise model. On KITTI the stream is several MB per frame at C = 0.25:
  ego-motion makes the whole image change. Use `events.threshold` / `events.scale` to explore,
  DSEC for real data.
- **Wire format** (`representations/wire.py`): 20-byte header with frame id and microsecond
  timestamp, then a compact binary body (8 B per event, 10 B per object, 2 bits per grid cell,
  zlib class mask, int8 features). All sizes are `len()` of real messages. This is the shared
  message format Student 2 can decode.
- **Link** (`metrics/links.py`): bit rate x efficiency + fixed latency. Placeholder numbers.
- **The central unit really completes the products** (`central.complete_products`): for R0 it
  runs YOLO and SegFormer on the decoded image, for R5 the SegFormer head on the dequantised
  features. So quantisation or JPEG losses show up in the scores.
- **Models are memoised per frame**, so running six modes costs one pass of each network, but
  every mode still reports the full chain of stages it would need on its own.

## ROS 2 and CARLA

- `--bus ros2` publishes the wire bytes as `std_msgs/UInt8MultiArray` on `/camera/rgb`,
  `/sensor/events`, `/sensor/objects`, `/sensor/occupancy`, `/sensor/mask`, `/sensor/features`
  and the central unit subscribes to them. Needs ROS 2 Humble (Ubuntu 22.04 or the
  `ros:humble` Docker image). **Untested**: there is no ROS 2 on this laptop.
- `--source carla` (phase 2) replaces the dataset with a CARLA RGB camera on an autopilot car.
  Nothing downstream changes. **Untested**: CARLA is not installed.
- `--source dsec` reads real events. **Untested**: no DSEC data yet.

## Files

| Path | Role |
|---|---|
| `main.py` | CLI: dashboard, benchmark, figures |
| `simulation.py` | one frame through node -> bus -> central -> metrics |
| `config.py`, `configs/default.yaml` | all settings; `--config my.yaml` overrides only the keys it sets |
| `sensors/` | frame sources (`kitti_raw`, `cityscapes`, `bdd100k`, `image_folder`, `dsec`, `carla_camera`) and `smart_sensor_node.py` |
| `representations/` | `wire.py` message format, `objects.py` YOLO11n, `segmentation.py` SegFormer split in encoder/head, `occupancy.py` grid from mask or LiDAR, `events.py` emulator |
| `central_unit/` | `central_unit.py`, `bus.py` (in-process / ROS 2), `pipelines.py` (the cut-point table) |
| `metrics/` | `links.py`, `accuracy.py` (mAP, mIoU, occupancy IoU), `logger.py` (CSV) |
| `visualizations/` | `dashboard.py`, `pipeline_diagram.py`, `report.py` |
| `selftest.py` | wire round trips, occupancy geometry on a synthetic scene, events, AP |
| `datasets/`, `weights/`, `output/` | data, model weights, results (not in git) |
