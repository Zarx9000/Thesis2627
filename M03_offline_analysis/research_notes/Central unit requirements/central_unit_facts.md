# Central unit: what needs a GPU (fact sheet, 2026-11-29)

Input for the author's numbers-backed answer to the promotor on the central unit (owed reply, local
`SUPERVISOR_FEEDBACK.md` section 3). Data and sources only, not a reply text. Every number is labelled; the CPU
timings come from `../../model_comparison/scripts/ort_cpu_timing.py`.

## 1. What Autoware documents (SOURCED)

- Minimum hardware: 8-core CPU, 16 GB RAM, NVIDIA GPU with 4 GB "optional" [1].
- "Although GPU is not required to run basic functionality, it is mandatory to enable the following neural network
  related functions: LiDAR based object detection, camera based object detection, traffic light detection and
  classification" [1].
- CPU-only alternatives [2]:
  - LiDAR 3D detection: `lidar_detection_model:=clustering` (rule-based, no neural network). The options
    `centerpoint` (default), `transfusion`, `bevfusion`, `apollo` and `pointpainting` all run TensorRT and need CUDA.
  - Traffic lights: map-based detector instead of the YOLOX fine detector (`use_high_accuracy_detection:=false`) and
    the HSV-filter classifier (`classifier_type:=0`) instead of the CNN or lamp classifier.
  - Camera 2D object detection (YOLOX, the input of the camera-LiDAR fusion): no CPU path is described in [2].
  - Also keep `use_cuda_ground_segmentation`, `use_semantic_segmentation_ptv3` and `cuda_pointcloud_preprocessing` at
    `false`.
- 19 Autoware Universe packages declare a CUDA or TensorRT build dependency [3]: 16 in perception, 2 in sensing
  (`autoware_cuda_pointcloud_preprocessor`, `autoware_calibration_status_classifier`) and 1 in planning
  (`autoware_diffusion_planner`). No localization or control package, and no other planning package, appears in the
  search (a code search can miss files). Whether a listed package also has a CPU path was not checked package by
  package (e.g. `autoware_probabilistic_occupancy_grid_map`).

## 2. Measured on this laptop (MEASURED)

Machine: AMD Ryzen 7 5800H, 8 cores / 16 threads, 27.9 GB RAM, RTX 3060 Laptop 6 GB. This meets the documented
minimum (8 cores, 16 GB, GPU optional) [1].

**Autoware's own networks on the CPU** (onnxruntime 1.31.1, CPU provider, FP32 graphs as shipped, all 16 threads,
random inputs, median of 10 runs after 2 warm-up runs; `../../model_comparison/results/ort_cpu_timing.csv`):

| Network (Autoware model file) | Input | Median ms | p90 ms |
|---|---|---|---|
| YOLOX-s+ opt seg16cls, camera default | 1 x 3 x 960 x 960 | 568.6 | 611.7 |
| YOLOX-s+ detection-only at 256 px (bridge) | 1 x 3 x 256 x 256 | 19.4 | 22.5 |
| YOLO11n at 256 px (zoo-size node detector) | 1 x 3 x 256 x 256 | 5.4 | 5.7 |
| CenterPoint voxel encoder, 40,000 voxels (worst case) | 40000 x 32 x 9 | 486.0 | 497.1 |
| CenterPoint backbone + neck + head | 1 x 32 x 480 x 480 | 1313.9 | 1345.0 |
| CenterPoint tiny backbone + neck + head | 1 x 32 x 480 x 480 | 304.9 | 328.6 |

A second run gave the same values within 3 % for the large networks; the 256 px bridge varied 19 to 24 ms.
Grid 480 x 480 and 40,000 voxels from Autoware's CenterPoint parameter file; 32 points per voxel ASSUMED (Autoware
default).

**The same camera network on the GPU** (M02 replay, nuScenes scene-0061, 6 cameras) [4]: six INT8 TensorRT YOLOX
engines keep up with the full camera rate (about 11.5 Hz per camera, 69 images/s), YOLOX output 27 ms after capture,
GPU about 55 % utilised, 1.3 GB GPU memory. In the CARLA runs (GPU shared with CARLA): full perception peaked at
4.48 GB VRAM [5]; Tier 3 VRAM peak 4.4 GiB with real YOLOX on 6 cameras vs 2.4 GiB with ground-truth perception [6].

## 3. What follows from the numbers (DERIVED, at 10 Hz per sensor as in the CARLA runs)

- Camera path on the CPU: 6 cameras x 10 Hz x 568.6 ms = 34 s of all-core CPU time per second, 34x more than real
  time; one camera alone is 5.7x. Even at 256 px the Autoware weights need 6 x 10 x 19.4 ms = 1.2 s per second.
  A zoo-size model at 256 px (YOLO11n) needs 0.32 s per second for 6 inputs, about 185 inferences per second at most.
- LiDAR path on the CPU: CenterPoint 486.0 + 1313.9 = 1.80 s per sweep against a 100 ms sweep period (18x over);
  CenterPoint tiny 486.0 + 304.9 = 0.79 s (7.9x over; the backbone alone is 3x over).
- So: Autoware runs on a CPU only after replacing its neural perception (rule-based clustering, map-based and HSV
  traffic lights) and without camera object detection. With camera ROIs coming from the nodes, the camera network
  leaves the central unit entirely; what remains GPU-bound in the default stack is the LiDAR detector.
- What clustering instead of CenterPoint would cost is not measured in Autoware here. Related evidence, different
  setups: in the M03 fusion testbench (simplified offline reimplementation, nuScenes 32-beam), classical clustering
  with camera ROIs reached class-aware recall 0.17 to 0.26 and pedestrian AP near 0 (MEASURED, `../../PROGRESS_ARCHIVE.md`,
  "Fusion-level testbench"); CenterPoint tiny in CARLA (128-channel LiDAR, one probe run) detected cars at 90 to 98 %
  to 40 m (MEASURED, `../../../M05_carla_node_layouts/docs/PROGRESS.md`, probe sm16).

## 4. Corrections to the earlier reply (AMD thread)

- "The central unit needs an NVIDIA GPU": true for the neural perception nodes and the default configuration, not
  for Autoware as such [1], [2].
- "Porting to AMD would take 3 to 4 weeks": an estimate without basis (ASSUMED); drop it or justify it.
- The Orin Nano and AGX Orin specifications in that reply were SOURCED from NVIDIA [7] but nothing was measured on
  either board.

## 5. Not measured yet

- CPU inference with int8 or an optimised CPU runtime (the FP32 times above are an upper bound for that path).
- The other Autoware stages on the CPU (localization, planning, control load); can be logged with `top` in the next
  CARLA run.
- Any run on the AMD board (CPU, iGPU or NPU) or on a Jetson.
- The traffic-light pipeline timing.

## References

[1] Autoware Foundation, "Installation," Autoware Documentation, `docs/installation/index.md`, commit b6ea990, Oct. 30,
    2026. [Online]. Available: https://autowarefoundation.github.io/autoware-documentation/main/installation/
    (accessed Nov. 29, 2026).
[2] Autoware Foundation, "Running Autoware without CUDA," Autoware Documentation,
    `docs/tutorials/others/running-autoware-without-cuda.md`, commit 6be0a1c, Oct. 30, 2026. [Online]. Available:
    https://autowarefoundation.github.io/autoware-documentation/main/tutorials/others/running-autoware-without-cuda/
    (accessed Nov. 29, 2026).
[3] Autoware Foundation, "autoware_universe," `package.xml` files, GitHub code search on the default branch, Nov. 29,
    2026; list and command in `../../model_comparison/results/autoware_cuda_packages_2026-11-29.txt`.
[4] Unpublished measurement, `M02_autoware_nuscenes_replay/README.md`, "Measured on this laptop", Oct. 2026.
[5] Unpublished measurement, `M04_carla_autoware_baseline/docs/SETUP.md`, hardware table, Nov. 2026.
[6] Unpublished measurement, `M05_carla_node_layouts/docs/PROGRESS.md`, night pilot 2026-11-19 (wall time and VRAM per
    Tier 3 run).
[7] NVIDIA, "Jetson Orin technical specifications." [Online]. Available:
    https://www.nvidia.com/en-eu/autonomous-machines/embedded-systems/jetson-orin/ (cited in the author's reply; not
    re-checked here).
