# M03: offline analysis (the "many-nodes study")

**Question:** can many cheap low-resolution smart sensor nodes (STM32N6-class MCU with NPU,
model input 256x256 or smaller, a few KB per frame) replace a conventional SDV sensor suite
(nuScenes rig: 6 cameras 1600x900, 1 LiDAR, 5 radars) without losing perception or end-to-end
driving performance?

**Follow-up (fusion studies):** what should the nodes send (raw data, ROIs, masks or object lists),
how does that change perception when fused with LiDAR and radar the way Autoware does, which designs
still feed Autoware planning, and what happens to central compute? See `fusion/README.md`.

Start with `meeting_brief.md`, then `report.md` (methods, all numbers, references; Sections 9 and 11
cover the fusion studies). The fusion results also exist as an interactive web report (link in
`fusion/README.md`).
`PROGRESS.md` is the running log, `INVENTORY.md` lists the earlier work this study builds on.

## Layout

| Path | Contents |
|---|---|
| `configs/sensor_configs.yaml` | The single description of all sensor configurations (types, poses, FOV, resolution, fps, bytes, cost, power). Baseline `nuscenes_rig` included. |
| `configs/constants.yaml` | Every constant with its label MEASURED / SOURCED [n] / ASSUMED, a low/high range, and the IEEE reference list. |
| `common.py` | Config loading, sensor placement generators, pinhole helpers, recall-curve fit. |
| `analytic/` | Phase 1: one closed-form model per hypothesis (`h1` to `h8`) and disadvantage (`d1` to `d3`). |
| `sim/` | Phase 2: CPU-only geometric Monte Carlo simulator (ray casting, coverage, failure injection). |
| `emulation/` | Phase 3 and calibration: small YOLO11n runs at node resolution on KITTI and nuScenes mini, scored against real labels. |
| `fusion/` | Fusion studies: edge interface levels for camera, LiDAR and radar, Autoware-style fusion operators, Autoware-complete designs, tracking, free space, computational scaling and the web report. Own README. |
| `results/` | CSV and JSON outputs, one folder per phase. |
| `figures/` | Generated plots. |
| `data/` | Downloaded label files and detection / mask caches (git-ignored). |

Existing files outside this folder are read-only. Scripts import earlier code by path
(`common.SST`, `common.NUSC_SIM`), they never copy it.

## Environment

Python 3.12 venv in `M03_offline_analysis/.venv` with CUDA PyTorch (see `requirements.txt`).
GPU users (all well under 1 GB VRAM, MEASURED): the `emulation/` detector scripts, and in
`fusion/` the scripts `edge_seg.py` (SegFormer-B0 at 256 px) and `sweep_detections.py`. The latter
includes YOLO11n at 1280 px for the central reference, a user-approved exception to the 256 px input
rule. Everything else is CPU only.

```
python -m venv M03_offline_analysis/.venv
M03_offline_analysis/.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
M03_offline_analysis/.venv/Scripts/python -m pip install ultralytics numpy pandas scipy matplotlib pyyaml opencv-python onnxruntime transformers
```

Data needed (not in git):
- nuScenes v1.0-mini in `M02_autoware_nuscenes_replay/data/nuscenes/` (already there).
- KITTI raw drive 2011_09_26_0005 in `M01_cv_kitti_playground/data/kitti_raw/` (already there).
- KITTI tracklet labels for that drive: download `2011_09_26_drive_0005_tracklets.zip` from the KITTI raw data page and unzip into `M03_offline_analysis/data/kitti_tracklets/`.

## How to run

All commands from the repository root, with `PY=M03_offline_analysis/.venv/Scripts/python`.

```
# calibration and dataset emulation (GPU, small)
$PY M03_offline_analysis/emulation/kitti_recall_vs_pixels.py        # about 1 min
$PY M03_offline_analysis/emulation/nuscenes_node_emulation.py       # about 30 to 40 min
$PY M03_offline_analysis/emulation/nuscenes_analyse.py              # CPU, seconds; writes the detection model

# Phase 1 analytic models (CPU, seconds each)
for s in h1_pixels_on_target h2_triangulation h3_bandwidth_compute h4_degradation h5_wiring \
         h6_occlusion h7_cost_power h8_latency d1_range_vs_speed d2_reliability d3_sync_calibration; do
  $PY M03_offline_analysis/analytic/$s.py
done

# Phase 2 simulator (CPU, under a minute per layout)
$PY M03_offline_analysis/sim/run_mc.py --layout urban
$PY M03_offline_analysis/sim/run_mc.py --layout highway
```

The fusion studies have their own run order and runtimes in `fusion/README.md`.

Every analytic and simulator script accepts `--config <yaml>` to use another sensor configuration file. To test a
new idea, add a configuration to `configs/sensor_configs.yaml` and rerun; to test another
assumption, change the value in `configs/constants.yaml`.

## Reading the numbers

Every number in the brief and the report carries one of three labels:
- **MEASURED**: produced by a script in this repository (the file is named).
- **SOURCED [n]**: taken from reference n in `configs/constants.yaml`.
- **ASSUMED**: a placeholder with a stated range; conclusions that depend on it are flagged.
