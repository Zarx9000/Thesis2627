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
[`PROGRESS.md`](PROGRESS.md) is the running log (current phase first; results up to 2026-11-16 in [`PROGRESS_ARCHIVE.md`](PROGRESS_ARCHIVE.md)), [`INVENTORY.md`](INVENTORY.md) lists the earlier work this study builds on.

## Layout

| Path | Contents |
|---|---|
| `configs/sensor_configs.yaml` | The single description of all sensor configurations (types, poses, FOV, resolution, fps, bytes, cost, power). Baseline `nuscenes_rig` included. |
| `configs/constants.yaml` | Every constant with its label MEASURED / SOURCED [n] / ASSUMED, a low/high range, and the IEEE reference list. |
| `common.py` | Config loading, sensor placement generators, pinhole helpers, recall-curve fit. |
| `analytic/` | Phase 1: one closed-form model per hypothesis (`h1` to `h8`) and disadvantage (`d1` to `d3`), plus `r1_requirement_layout.py` (perception requirements to the smallest node layout, writes `configs/generated_layouts.yaml`) and `r2_odd_sweep.py` (nodes needed per ODD maximum speed); `p2_curve_swap.py` (interim tests P2 and P4: r1's solver with M06's node curves and Autoware's detector as reference, under the relative and an absolute recall criterion, plus a layout consistency check at an equal FP budget per vehicle; does not touch r1's outputs). |
| `sim/` | Phase 2: CPU-only geometric Monte Carlo simulator (`run_mc.py`: ray casting, coverage, failure injection). Helper modules: `scene.py` (random street scenes with occluders), `raycast.py` (line of sight past box occluders), `detect_model.py` (per-sensor detection probability). |
| `emulation/` | Phase 3 and calibration: small YOLO11n runs at node resolution on KITTI and nuScenes mini, scored against real labels. `nuscenes_detectors_analyse.py` analyses the cached detections (recall relative to the 1280 px reference, recall vs pixels per detector, tile-boundary fusion penalty). |
| [`model_comparison/`](model_comparison/README.md) | STM32N6 detectors vs Autoware's camera detector (answer to the supervisor remark of 29 Nov 2026). Table: [`model_comparison.md`](model_comparison/model_comparison.md). |
| `research_notes/` | Literature and datasheet notes: [interim inputs 2026-11-30](research_notes/Interim%20inputs%202026-11-30/README.md) (fact sheets for the 4 Dec report: deployment and memory, CARLA week 8, block diagram, candidate claims), [central unit, what needs a GPU](research_notes/Central%20unit%20requirements/central_unit_facts.md) (fact sheet with CPU timings), [central SoC input limits](research_notes/Central%20SoC%20input%20limits/central_soc_limits.md), [node device throughput](research_notes/Node%20device%20throughput/node_device_throughput.md), and in `Smart%20camera%20node%20research%20gaps/`: [edge vs central architectures](research_notes/Smart%20camera%20node%20research%20gaps/edge_vs_central_architectures.md), [MCU/NPU camera nodes](research_notes/Smart%20camera%20node%20research%20gaps/mcu_npu_camera_nodes.md), [ROI cascade attention](research_notes/Smart%20camera%20node%20research%20gaps/roi_cascade_attention.md), [stixels and compact representations](research_notes/Smart%20camera%20node%20research%20gaps/stixels_compact_representations.md). |
| `reports/` | Copromotor meeting prep: `make_meeting_docx.py` (Word brief), `make_meeting_pptx.py` (20-slide deck), `capture_sources.py` (highlighted source screenshots for the deck, into `figures/sources/`); outputs `meeting_prep_copromotor.*` are generated. Literature summary: [`Smart camera node research gaps.md`](reports/Smart%20camera%20node%20research%20gaps.md). |
| [`HANDOFF_COWORK.md`](HANDOFF_COWORK.md) | Frozen handoff snapshot of 2026-11-23 (setup proposal, for continuing in Claude Cowork). |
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
         h6_occlusion h7_cost_power h8_latency d1_range_vs_speed d2_reliability d3_sync_calibration \
         r1_requirement_layout r2_odd_sweep; do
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
