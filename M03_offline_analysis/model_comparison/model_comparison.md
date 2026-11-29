# STM32N6 vs Autoware camera detectors: preliminary comparison (DRAFT, 2026-11-29)

**Message (preliminary).** Nothing Autoware ships fits the 33.3 ms frame budget on the STM32N6: its default
detector, even cut to 256 px, is about 5x over budget, and its smaller YOLOX-tiny is nearly 2x over at 256 px and
at best borderline at 192 px (all estimates, DERIVED, not measured on the board).

The numbers behind this: the zoo detectors that fit need about 100x to 260x fewer MACs than the detection part of
Autoware's default detector (0.20 and 0.52 vs 51.07 GMACs for the two zoo models profiled, MEASURED). Both zoo
models reach about 20 GMAC/s on the N6 NPU (DERIVED). At that rate Autoware's weights at 256 px (3.63 GMACs, 14.13
MiB of int8 weights) need about 175 to 185 ms, and YOLOX-tiny needs about 60 ms at 256 px and 33 to 34 ms at 192 px.
The open question is therefore whether a model of zoo size detects road users well enough at the angular resolution
(px/deg) the node layout gives it. Reference caveat: Autoware runs at 960 px, 14.9 px/deg on the nuScenes front
camera (DERIVED), while the node tile results so far used YOLO11n at 1280 px as reference (interim plan test P4).

Question asked (promotor, 29 Nov 2026): how big is the gap between what fits on the STM32N6 at 30 fps (33.3 ms per
frame) and the default 2D detector Autoware ships? The STM32N6 is a candidate node device, used here because the
promotor asked for it; the node MCU/MPU is not chosen. Labels: MEASURED (own runs), SOURCED [n], DERIVED (own
arithmetic from labelled inputs), ASSUMED. "Not profiled" and "not measured" mark cells left open on purpose. Raw
data: `model_comparison.csv`. Memory in KiB / MiB (2^10 / 2^20 bytes) unless a vendor figure is quoted as stated.

## Table 1. Camera 2D detectors

Report-ready versions (PNG and PDF, built by `scripts/make_figures.py` from `model_comparison.csv`):
[`figures/table1_model_comparison.png`](figures/table1_model_comparison.png) and the chart
[`figures/fig_gmacs_vs_latency.png`](figures/fig_gmacs_vs_latency.png) (compute per frame vs N6 latency, 33.3 ms budget).

All N6 latencies are for the network only; the Autoware GPU latency is end to end (note b). Sources per group in
note i.

| Model | Source | Trained on (classes) | Input px | px/deg, 1 node per camera (note g) | Params (M) | GMACs | Device / precision | Latency (ms) | RAM / weights flash (KiB) | Fits 33 ms? |
|---|---|---|---|---|---|---|---|---|---|---|
| **Autoware side** | | | | | | | | | | |
| YOLOX-s+ opt seg16cls (default, det + seg) | Autoware `tensorrt_yolox` | TIER IV data (8 det, 16 seg) | 960 | 14.9 | 15.52 MEASURED | 60.60 MEASURED | RTX 3060 Laptop, TensorRT int8 | 27 MEASURED, end to end (note b) | GPU | n/a (scope differs) |
| same, detection part only | | 8 classes | 960 | 14.9 | 14.82 MEASURED | 51.07 MEASURED | GPU, int8 | | | |
| YOLOX-tiny | Autoware `tensorrt_yolox` | not checked (model card) | 960 x 608 | 14.9 | 5.21 MEASURED | 10.73 MEASURED | GPU, fp16 | | | |
| **Bridge (Autoware weights on the node; estimates, not measured)** | | | | | | | | | | |
| YOLOX-s+ opt, det only | this study | TIER IV data (8) | 320 | 5.0 | 14.82 MEASURED | 5.67 MEASURED | STM32N6570-DK, int8 | about 270 to 290 DERIVED (note c) | not measured / 14,468 DERIVED (note d) | no (DERIVED) |
| YOLOX-s+ opt, det only | this study | TIER IV data (8) | 256 | 4.0 | 14.82 MEASURED | 3.63 MEASURED | STM32N6570-DK, int8 | about 175 to 185 DERIVED (note c) | not measured / 14,468 DERIVED (note d) | no (DERIVED) |
| YOLOX-tiny | this study (Autoware weights) | not checked (model card) | 256 | 4.0 | 5.21 MEASURED | 1.20 MEASURED (note h) | STM32N6570-DK, int8 | about 58 to 61 DERIVED (note c) | not measured / 5,084 DERIVED (note d) | no (DERIVED) |
| YOLOX-tiny | this study (Autoware weights) | not checked (model card) | 224 | 3.5 | 5.21 MEASURED | 0.92 MEASURED (note h) | STM32N6570-DK, int8 | about 44 to 47 DERIVED (note c) | not measured / 5,084 DERIVED (note d) | no (DERIVED) |
| YOLOX-tiny | this study (Autoware weights) | not checked (model card) | 192 | 3.0 | 5.21 MEASURED | 0.68 MEASURED (note h) | STM32N6570-DK, int8 | about 33 to 34 DERIVED (note c) | not measured / 5,084 DERIVED (note d) | at best borderline (DERIVED) |
| **STM32N6 side (ST model zoo, note e)** | | | | | | | | | | |
| YOLO11n (node detector) | Ultralytics, ST zoo | COCO (zoo: person) | 256 | 4.0 | 2.62 MEASURED (note a) | 0.52 MEASURED (note a) | STM32N6570-DK, int8 | 26.39 SOURCED, checked | 656 / 2535.83 SOURCED, checked (unit not stated in the README; assumed KiB) | yes |
| YOLOv8n | ST zoo | COCO person | 192 / 256 / 320 / 416 | 3.0 / 4.0 / 5.0 / 6.4 | not profiled | not profiled | STM32N6570-DK, int8 | 16.33 / 23.83 / 29.93 / 54.67 SOURCED, checked | 270 / 624 / 758.31 / 2067.88 RAM; 2936.52 to 2972.00 flash SOURCED, checked | yes / yes / marginal / no |
| YOLO26n | ST zoo | COCO person | 256 | 4.0 | not profiled | not profiled | STM32N6570-DK, int8 | 20.99 SOURCED | 722 / 2341 SOURCED | yes |
| ST YOLOX-nano d033_w025 | ST zoo | COCO person | 192 / 256 / 320 / 416 | 3.0 / 4.0 / 5.0 / 6.4 | 0.92 MEASURED at 256 | 0.196 MEASURED at 256 | STM32N6570-DK, int8 | 6.63 / 9.42 / 13.29 / 21.30 SOURCED, checked | 333 / 624 / 1125 / 2676.12 RAM; 877.66 to 904.03 flash SOURCED, checked | yes (all) |
| ST YOLOX-nano d050_w040 | ST zoo | COCO person | 256 | 4.0 | not profiled | not profiled | STM32N6570-DK, int8 | 20.12 SOURCED, checked | 833 / 2414.64 SOURCED, checked | yes |
| ST YOLO-LC v1 | ST zoo | COCO person | 192 / 224 / 256 | 3.0 / 3.5 / 4.0 | not profiled | not profiled | STM32N6570-DK, int8 | 1.90 / 2.26 / 2.90 SOURCED | not extracted | yes |

Notes:

- (a) YOLO11n params and MACs are MEASURED on the Ultralytics COCO-80 `yolo11n.onnx`; the 26.39 ms is SOURCED for ST's
  person-only export, whose head is slightly smaller. The row combines two different exports.
- (b) The Autoware 27 ms is end to end in the M02 replay pipeline [6] (about 11.5 Hz per camera, 6 INT8 engines on one
  RTX 3060 Laptop GPU): it contains more than the network (decompression, pre- and post-processing, transport between
  nodes), while every N6 row is network only. The two are therefore not ranked against each other.
- (c) The bridge latencies are estimates, not measurements. They use the N6 rate the zoo models reach: YOLO11n runs
  0.52 GMACs in 26.39 ms (19.7 GMAC/s) and YOLOX-nano d033 runs 0.196 GMACs in 9.42 ms (20.8 GMAC/s; MACs counted on
  the W4A8 QDQ export, time SOURCED for the int8 export of the same network) (DERIVED). Each estimate is the model's
  MEASURED GMACs divided by these two rates (ASSUMED to carry over), so it does not depend on the clock or peak
  figures of [5] and [9]. Those figures enter only the compute floor at 100 % utilisation (ASSUMED), 3.63 GMAC / 288
  GMAC/s = 12.6 ms at 256 px, the "about 7 % of peak" of the zoo models, and the 4.2 MB SRAM. The estimates are
  optimistic for the larger models: the anchors have 0.86 MiB (YOLOX-nano d033, SOURCED [4]) and 2.48 MiB (YOLO11n,
  SOURCED [4] value, unit assumed KiB; converted, DERIVED) of weights and reach the same rate, while the bridge has 14.13 MiB, 5.7x the larger anchor (DERIVED); if those
  weights are read from flash every frame that is about 424 MiB/s at 30 fps (DERIVED), so the bridge may be limited
  by memory bandwidth and slower than estimated. YOLOX-tiny (4.96 MiB) is 2x the larger anchor, so this caveat is
  weaker for it than for the bridge. Only a Developer Cloud run gives the real figure. The author's own Developer
  Cloud runs of the zoo models (week-8 logbook; reports not yet in the repository) gave 9.70 ms (d033_w025, 256 px),
  20.13 ms (d050_w040, 256 px) and 13.51 ms (d033_w025, 320 px), within 3 % of the zoo values, and ST's report states
  29 to 34 GMAC/s NPU throughput, about 10 % of the 600 GOPS peak. That rate is higher than the 20 GMAC/s derived here,
  probably because ST counts MACs differently or times only the NPU part (the two Resize layers run on the CPU and
  take 16 to 24 % of the time); to check against the reports. At 34 GMAC/s the bridge would still need about 107 ms at
  256 px (DERIVED), so the conclusion does not change.
- (d) Params x 1 byte, int8 (DERIVED; ignores quantisation scales and biases): bridge 14,468 KiB = 14.13 MiB, YOLOX-tiny
  5,084 KiB = 4.96 MiB (1.7x the 2,959.08 KiB of YOLOv8n at 256 px [4]). The zoo READMEs report the weights in flash
  separately from internal RAM, with external RAM 0 [4], so the zoo models do not hold their weights in the 4.2 MB
  on-chip SRAM [9] either. The issue for the bridge is therefore not SRAM capacity but 16x the weights of YOLOX-nano
  d033 (14,468 vs 884.91 KiB) kept in flash; how the NPU reads them (memory-mapped or copied, per frame or not) is
  still to be sourced. Activation RAM of the bridge and of YOLOX-tiny: not measured (Developer Cloud).
- (e) Zoo values are SOURCED [4]. Rows marked "checked" were compared on 2026-11-29 with the READMEs at zoo commit
  1423c78 (ST Edge AI Core 4.0.0); the rows used are saved verbatim in
  [`results/yolov11n_readme_excerpt_1423c78.md`](results/yolov11n_readme_excerpt_1423c78.md),
  [`results/yolov8n_readme_excerpt_1423c78.md`](results/yolov8n_readme_excerpt_1423c78.md) and
  [`results/st_yoloxn_readme_excerpt_1423c78.md`](results/st_yoloxn_readme_excerpt_1423c78.md). YOLO26n and YOLO-LC
  come via the research note [8] and are not checked yet; the message does not depend on them. A different YOLOv8n
  256 px figure (35.6 ms, from a search summary, `../research_notes/Smart camera node research gaps/mcu_npu_camera_nodes.md`)
  is not in the README at this commit, which gives 23.83 ms. Cut from this table because they do not fit and add
  nothing to the message (still in `model_comparison.csv`): ST YOLOX-nano d100_w025 480 px, ST YOLOD v2 Tiny, SSD
  MobileNetV2.
- (f) Accuracy, indicative only (moved out of the table): COCO-person AP SOURCED [4]: YOLOv8n 53.58 % at 192 px, ST
  YOLOX-nano d033 38.16 % at 192 px, ST YOLO-LC v1 33.94 / 34.99 / 36.87 % (W4A8) at 192 / 224 / 256 px. Zoo models
  detect 1 class (person), Autoware's model 8 classes, and no mAP was found for Autoware's model (2026-11-29). Not
  comparable until a same-data test (step 4, postponed to semester 2).
- (g) px/deg = input width / 64.6 deg, the horizontal FOV of the nuScenes front camera (DERIVED from the SOURCED
  nuScenes intrinsics in `calibrated_sensor.json`, fx = 1266 px; `../configs/sensor_configs.yaml`), i.e. one node
  covering one camera (DERIVED). A node with a narrower lens gets more: a 256 px node reaches Autoware's 14.9 px/deg at
  a 17.2 deg FOV, about 3.8 nodes per camera (DERIVED). Autoware letterboxes the 1600 x 900 image to 960 x 540 [1], so
  its width keeps 960 px.
- (h) YOLOX-tiny at 256, 224 and 192 px: graph counts at an overridden input size (`onnx_profile.py --size`); the model
  has not been run at these sizes, and its accuracy there is unknown (it is configured for 960 x 608).
- (i) Sources: Autoware rows [1], [2], [3], [6]; bridge rows this study and [5]; zoo rows [4], YOLO11n also [7].

Precision: the default Autoware model is configured as **int8** in TensorRT (`precision: "int8"`, Entropy
calibration [1]), so the comparison is int8 NPU vs int8 GPU, not int8 vs FP16. Only YOLOX-tiny is configured as fp16
[1]. Locally, the M02 replay built its YOLOX engines as INT8 [6].

MACs: `scripts/onnx_profile.py` counts Conv, ConvTranspose, MatMul and Gemm only. Its YOLO11n count at 640 px (3.27
GMACs, MEASURED) is consistent with Ultralytics' 6.5 GFLOPs [7], which is 3.25 GMACs (DERIVED, assuming 1 MAC = 2
FLOPs); one model checked. YOLOX-nano was profiled from ST's W4A8 QDQ export of the same network; its 0.92 M params
(about 899 KiB at 1 byte per param) are consistent within 2 % with the 884.91 KiB weights flash of the int8 version [4].

## Conclusions (provisional, to finish after the bridge test)

- Compute gap (DERIVED, provisional): Autoware's detection part needs 51.07 GMACs per frame at 960 px; the two zoo
  models profiled that fit 33.3 ms on the N6 need 0.52 (YOLO11n, note a) and 0.196 GMACs (YOLOX-nano d033): a factor
  of about 100 to 260.
- The Autoware network itself is not tied to 960 px: the same weights run at 256 px (3.63 GMACs, MEASURED), 7x the
  MACs of YOLO11n 256. This was checked in FP32 with onnxruntime only (functional check); accuracy at 256 px is
  unknown because the model was trained at 960 px. At the N6 rate of the zoo models it would take about 175 to 185 ms
  (DERIVED, optimistic, note c), and it has 16x the weights of YOLOX-nano in flash (note d).
- Autoware's smaller YOLOX-tiny is the closest Autoware model: about 58 to 61 ms at 256 px and 33 to 34 ms at 192 px
  (DERIVED, note c), so at 192 px (3.0 px/deg with one node per camera) it is at best borderline rather than ruled out. Its 4.96 MiB of weights are 2x those of
  YOLO11n, so the estimate is only mildly optimistic, less so than for the bridge (note c); its accuracy at that size
  is unknown (note h). Latencies of all bridge rows: not measured (Developer Cloud).
- Reference caveat (interim plan test P4): the Autoware baseline is YOLOX at 960 px (14.9 px/deg), while the node tile
  test used YOLO11n at 1280 px as its reference.
- Research question for semester 2 (a hypothesis, not a result of this table): can a zoo-sized int8 detector at 256 px,
  fine-tuned on driving data (BDD100K or nuImages, Autoware's road-user classes), reach Autoware-level recall for cars
  and pedestrians at the px/deg a node layout gives it? This table shows only that a model of this size is what fits.
  Related evidence: with one 256 px node per camera (4.0 px/deg) pedestrian recall falls to 0.00 beyond 20 m, while 6
  nodes per camera (23.8 px/deg) match or beat YOLO11n on the full image at 1280 px at 20 to 40 m, both scored on the
  same nuScenes labels (MEASURED, `../PROGRESS_ARCHIVE.md`, "Findings so far", H1; YOLO11n in an onnxruntime node
  emulation, not a deployable node model: interim tests P2 and P4). The same section shows the cost: narrow nodes miss
  near objects (vehicle recall 0.29 at 0 to 10 m, 0.97 with an added wide node), and matching the conventional 24.8
  px/deg over 360 deg takes 32 nodes for one ring, 63 with 2x overlap (DERIVED, analytic h1). This suggests that the answer depends on narrow node FOVs, that is,
  on many nodes.

## References

[1] Autoware Foundation, "autoware_tensorrt_yolox," `autoware_universe/perception/autoware_tensorrt_yolox` (launch
    `yolox.launch.xml`, `yolox_s_plus_opt.launch.xml`, `yolox_tiny.launch.xml`; config `yolox_s_plus_opt.param.yaml`,
    `yolox_tiny.param.yaml`; `src/tensorrt_yolox.cpp`), GitHub, commit c992af1, Nov. 13, 2026. [Online]. Available:
    https://github.com/autowarefoundation/autoware_universe (accessed Nov. 29, 2026).
[2] Autoware Foundation, "autoware_launch," `autoware_universe_launch/autoware_perception_launch/launch/object_recognition/object_recognition_camera_lidar_radar.launch.xml`
    and `.../detection/detector/camera_2d_detector.launch.xml`, GitHub, commit 2620d43, Nov. 25, 2026. [Online].
    Available: https://github.com/autowarefoundation/autoware_launch (accessed Nov. 29, 2026).
[3] Autoware Foundation, "autoware," `ansible/roles/artifacts/tasks/main.yaml` (model download URLs and sha256
    checksums; `yolox-tiny.onnx` downloaded and checksum-verified on Nov. 29, 2026), local clone at commit 1071878
    (accessed Nov. 29, 2026).
[4] STMicroelectronics, "STM32 model zoo," `object_detection/{yolov8n, yolov11n, yolo26n, st_yoloxn, st_yololcv1}/README.md`,
    GitHub, commit 1423c78, Apr. 21, 2026. [Online]. Available: https://github.com/STMicroelectronics/stm32ai-modelzoo
    (`yolov11n`, `yolov8n` and `st_yoloxn` READMEs checked Nov. 29, 2026, excerpts in `results/`; `yolo26n` and
    `st_yololcv1` values transcribed Nov. 2026 via [8], to re-check).
[5] STMicroelectronics, "STM32N657 product page" (Neural-ART NPU, 600 GOPS, 288 MAC/cycle, up to 1 GHz). [Online].
    Available: https://www.st.com/en/microcontrollers-microprocessors/stm32n657i0.html (accessed Nov. 2026, read via a
    search snippet; exact access date not recorded; to verify against datasheet DS14791 Rev 1).
[6] Unpublished measurement, `M02_autoware_nuscenes_replay/README.md`, section "Measured on this laptop" (RTX 3060
    Laptop, nuScenes scene-0061, 6 cameras), Oct. 2026.
[7] Ultralytics, "YOLO11," Ultralytics documentation. [Online]. Available: https://docs.ultralytics.com/models/yolo11/
    (YOLO11n: 2.6 M params, 6.5 GFLOPs at 640 px; to re-check).
[8] Unpublished research note, `M03_offline_analysis/research_notes/Node device throughput/node_device_throughput.md`,
    collected Nov. 16, 2026 (secondary transcription of [4], [5], [9]).
[9] STMicroelectronics, "STM32N6570-DK Discovery kit," data brief DB5351 Rev 1. [Online]. Available:
    https://st.com/resource/en/data_brief/stm32n6570-dk.pdf (read via a search snippet in [8]; to re-check).
