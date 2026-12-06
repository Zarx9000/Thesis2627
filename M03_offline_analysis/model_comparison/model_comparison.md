# STM32N6 vs Autoware camera detectors: preliminary comparison (DRAFT, 2026-11-30)

**Message (preliminary).** Accuracy, not latency, is the gap. On the same nuScenes mini frames (pedestrians only,
note f) Autoware's detector finds 0.67 of pedestrians at 0 to 50 m, while the node models as they are (COCO person,
int8, 256 px, not fine-tuned) find 0.25 to 0.48 (YOLO11n) and 0.18 to 0.39 (ST YOLOX-nano), depending on the number
of nodes per camera (MEASURED, pilot-level; Autoware ran FP32 in onnxruntime, not its deployed TensorRT int8).
Latency per frame is met on both sides: the node detectors need 0.196 to 0.52 GMACs (MEASURED) and take 9.42 to
26.39 ms on the STM32N6 (SOURCED [4]; own board runs 9.70 to 20.13 ms, MEASURED, note e), within the 33.3 ms budget
(ASSUMED target of 30 fps); the TIER IV YOLOX-S+-Opt detection network (about 51 GMACs; it matches the detection part
of Autoware's current default in params and GMACs, same network not confirmed, note j) takes 10.05 ms on a Jetson AGX
Xavier GPU, int8 (SOURCED [10]). Compute per frame differs by about 100x to 260x (DERIVED); per vehicle and second,
35 nodes x 0.52 GMACs x 30 Hz = 546 GMAC/s on the nodes against 6 cameras x 51.07 GMACs x 30 Hz = 9,193 GMAC/s on
one central computer (DERIVED, detection part only, every node and camera at 30 Hz ASSUMED). Pixels per degree also
differ: 14.9 vs 4.0 px/deg with one node per camera (DERIVED). The zoo models detect 1 class (person, COCO),
Autoware's 8. The open question is therefore whether a model of zoo size, fine-tuned on driving data, detects road
users well enough at the angular resolution the node layout gives it.
Reference caveat: Autoware runs at 960 px, 14.9 px/deg on the nuScenes front camera (DERIVED); the earlier node tile
results used YOLO11n at 1280 px as reference (interim plan test P4, now replaced by Autoware in note f).

Question asked (promotor, 29 Nov 2026): a table of models tested on the STM32N6 next to the ones that run with Autoware,
for a preliminary assessment. Each side is shown on its own class of hardware: Autoware's detector on Jetson boards of
the kind listed as Autoware-tested [11] (computers with Jetson AGX Orin, Orin NX and Orin Nano; the Jetson AGX Xavier,
which carries the sourced numbers, is not in that list), the node detectors on the STM32N6. Running Autoware's weights on the N6 was not the question (estimates moved out of the
table, note c). The STM32N6 is a candidate node device, used here because the promotor asked for it; the node MCU/MPU
is not chosen. Labels: MEASURED (own runs), SOURCED [n], DERIVED (own arithmetic from labelled inputs), ASSUMED. "Not
profiled" and "not measured" mark cells left open on purpose. Raw data: `model_comparison.csv`. Memory in KiB / MiB
(2^10 / 2^20 bytes) unless a vendor figure is quoted as stated.

## Table 1. Camera 2D detectors

Report-ready versions (PNG and PDF, built by `scripts/make_figures.py` from `model_comparison.csv`):
[`figures/table1_model_comparison.png`](figures/table1_model_comparison.png) and the chart
[`figures/fig_gmacs_vs_latency.png`](figures/fig_gmacs_vs_latency.png) (compute per frame vs network latency on each side's device, 33.3 ms budget).

All N6 latencies are for the network only; the Xavier latencies list preprocessing separately and the Orin ones are
ASSUMED network only (note j); postprocessing is not stated for the Jetson rows. The RTX 3060 latency is end to end
(note b). Sources per group in
note i.

| Model | Source | Trained on (classes) | Input px | px/deg, 1 node per camera (note g) | Params (M) | GMACs | Device / precision | Latency (ms) | RAM / weights flash (KiB) | Fits 33 ms? |
|---|---|---|---|---|---|---|---|---|---|---|
| **Autoware side** | | | | | | | | | | |
| YOLOX-s+ opt seg16cls (default, det + seg) | Autoware `tensorrt_yolox` | Autoware's own data, not public (note k; 8 det, 16 seg) | 960 | 14.9 | 15.52 MEASURED | 60.60 MEASURED | RTX 3060 Laptop, TensorRT int8 | 27 MEASURED, end to end (note b) | GPU | n/a (scope differs) |
| same, detection part only | | 8 classes | 960 | 14.9 | 14.82 MEASURED | 51.07 MEASURED | GPU, int8 | | | |
| YOLOX-tiny | Autoware `tensorrt_yolox` | not documented (note k; 8 classes) | 960 x 608 | 14.9 | 5.21 MEASURED | 10.73 MEASURED | GPU, fp16 | | | |
| **Autoware detector on Jetson (TIER IV measurements, note j)** | | | | | | | | | | |
| YOLOX-S+-Opt (detection; params and GMACs match the det part above, note j) | TIER IV [10] | not public (note k) | 960 x 960 | 14.9 | 14.8 SOURCED | 51.45 DERIVED (102.9 GFLOPS SOURCED) | Jetson AGX Orin GPU, int8 | 4.1 SOURCED, mapping to verify, network only ASSUMED (note j) | GPU | yes (DERIVED) |
| same | | | 960 x 960 | 14.9 | | | Jetson AGX Orin DLA, int8 | 11.69 SOURCED, mapping to verify, network only ASSUMED (note j) | DLA | yes (DERIVED) |
| same | | | 960 x 960 | 14.9 | | | Jetson AGX Xavier GPU, int8 | 10.05 SOURCED | GPU | yes (DERIVED) |
| same | | | 960 x 960 | 14.9 | | | Jetson AGX Xavier DLA, int8 | 31.17 SOURCED | DLA | yes (DERIVED) |
| YOLOX-tiny | TIER IV [10] | not public (note k) | 960 x 608 | 14.9 | 5.02 / 5.03 SOURCED (slide 49 / 38) | 10.75 / 10.85 DERIVED (21.5 / 21.7 GFLOPS SOURCED, slide 49 / 38) | Jetson AGX Xavier GPU, int8 / fp16 | 6.74 / 11 SOURCED | GPU | yes (DERIVED) |
| **STM32N6 side (ST model zoo, note e)** | | | | | | | | | | |
| YOLO11n (node detector) | Ultralytics, ST zoo | COCO (zoo: person) | 256 | 4.0 | 2.58 MEASURED (note a) | 0.506 MEASURED (note a) | STM32N6570-DK, int8 | 26.39 SOURCED, checked | 656 / 2535.83 SOURCED, checked (unit not stated in the README; assumed KiB) | yes |
| YOLOv8n | ST zoo | COCO person | 192 / 256 / 320 / 416 | 3.0 / 4.0 / 5.0 / 6.4 | 3.04 at 256 MEASURED | 0.647 at 256 MEASURED | STM32N6570-DK, int8 | 16.33 / 23.83 / 29.93 / 54.67 SOURCED, checked | 270 / 624 / 758.31 / 2067.88 RAM; 2936.52 to 2972.00 flash SOURCED, checked | yes / yes / marginal / no |
| YOLO26n | ST zoo | COCO person | 256 | 4.0 | 2.42 MEASURED | 0.417 MEASURED | STM32N6570-DK, int8 | 20.99 SOURCED | 722 / 2341 SOURCED | yes |
| ST YOLOX-nano d033_w025 | ST zoo | COCO person | 192 / 256 / 320 / 416 | 3.0 / 4.0 / 5.0 / 6.4 | 0.92 MEASURED | 0.110 / 0.196 / 0.307 at 192 / 256 / 320 MEASURED | STM32N6570-DK, int8 | 6.63 / 9.42 / 13.29 / 21.30 SOURCED, checked | 333 / 624 / 1125 / 2676.12 RAM; 877.66 to 904.03 flash SOURCED, checked | yes (all) |
| ST YOLOX-nano d050_w040 | ST zoo | COCO person | 256 | 4.0 | 2.51 MEASURED | 0.509 MEASURED | STM32N6570-DK, int8 | 20.12 SOURCED, checked | 833 / 2414.64 SOURCED, checked | yes |
| ST YOLO-LC v1 | ST zoo | COCO person | 192 / 224 / 256 | 3.0 / 3.5 / 4.0 | not profiled | not profiled | STM32N6570-DK, int8 | 1.90 / 2.26 / 2.90 SOURCED | not extracted | yes |

Notes:

- (a) YOLO11n params and MACs in the table are MEASURED (2026-12-04, `scripts/tflite_profile.py`) on ST's person-only
  `.tflite`, the file behind the 26.39 ms. The message and conclusions use 0.52 GMACs, counted on the Ultralytics
  COCO-80 `yolo11n.onnx` (2.62 M params), about 3 % higher.
- (b) The Autoware 27 ms is end to end in the M02 replay pipeline [6] (about 11.5 Hz per camera, 6 INT8 engines on one
  RTX 3060 Laptop GPU): it contains more than the network (decompression, pre- and post-processing, transport between
  nodes), while every N6 row is network only. The two are therefore not ranked against each other.
- (c) Autoware's weights on the N6 (the former "bridge" rows): estimates only, kept in `model_comparison.csv` (group
  `bridge`) and in git history (commit a1e71fd), not in the table, because they answer a question that was not asked.
  In short: MEASURED GMACs divided by the 20 GMAC/s the zoo models reach on the N6 (DERIVED end to end from two 256 px
  models: 0.196 GMACs / 9.42 ms and 0.52 GMACs / 26.39 ms; the own board run gives 0.196 / 9.70 ms, about 20 GMAC/s;
  includes the Resize layers on the CPU) gave about 175 to 185 ms for the YOLOX-s+ detection part at 256 px and about
  33 to 61 ms for YOLOX-tiny at 192 to 256 px (DERIVED, optimistic; that the rate carries over to a model with far more
  weights is ASSUMED). The 29 to 34 GMAC/s in note e is ST's NPU-only figure from an unsaved report.
- (d) Weights in the table, Autoware side: not applicable (GPU/DLA memory); zoo side as in note e.
- (e) Zoo values are SOURCED [4]. Rows marked "checked" were compared on 2026-11-29 with the READMEs at zoo commit
  1423c78 (ST Edge AI Core 4.0.0); the rows used are saved verbatim in
  [`results/yolov11n_readme_excerpt_1423c78.md`](results/yolov11n_readme_excerpt_1423c78.md),
  [`results/yolov8n_readme_excerpt_1423c78.md`](results/yolov8n_readme_excerpt_1423c78.md) and
  [`results/st_yoloxn_readme_excerpt_1423c78.md`](results/st_yoloxn_readme_excerpt_1423c78.md). YOLO26n was checked on
  2026-12-04 ([`results/yolo26n_readme_excerpt_1423c78.md`](results/yolo26n_readme_excerpt_1423c78.md)); YOLO-LC
  comes via the research note [8] and is not checked yet; the message does not depend on it. A different YOLOv8n
  256 px figure (35.6 ms, from a search summary, `../research_notes/Smart camera node research gaps/mcu_npu_camera_nodes.md`)
  is not in the README at this commit, which gives 23.83 ms. Cut from this table because they do not fit and add
  nothing to the message (still in `model_comparison.csv`): ST YOLOX-nano d100_w025 480 px, ST YOLOD v2 Tiny, SSD
  MobileNetV2.
  The author's own Developer Cloud runs on an STM32N6570-DK (2026-11-26; benchmark CSVs in
  `results/devcloud_2026-11-26/`, summary `results/devcloud_summary.csv` by `scripts/devcloud_summary.py`, models
  matched by sha256) gave 9.70 ms (d033_w025, 256 px, 3 repeats, spread 0.001 ms), 13.51 ms (d033_w025, 320 px) and
  20.13 ms (d050_w040, 256 px), 0.1 to 3.0 % above the zoo values (MEASURED), at 800 MHz (DERIVED, cycles / duration; the N6 is specified up to 1 GHz with a 600 GOPS NPU peak, SOURCED [5], to verify).
  The CSV's `internal_ram` equals the zoo's internal RAM plus weights flash for all three models (1508.91, 2020.03,
  3247.64 KiB) and its external flash and external RAM are 0 (MEASURED), so in these runs the weights were counted in
  internal RAM, not read from external flash (interpretation; to confirm in the Developer Cloud memory report).
  The 29 to 34 GMAC/s NPU throughput and the 16 to 24 % Resize-on-CPU share come from the Developer Cloud web report,
  which was not saved (week-8 logbook only); not traceable to a file until those runs are repeated and saved.
- (f) Accuracy, indicative only (moved out of the table): COCO-person AP SOURCED [4]: YOLOv8n 53.58 % at 192 px, ST
  YOLOX-nano d033 38.16 % at 192 px, ST YOLO-LC v1 33.94 / 34.99 / 36.87 % (W4A8) at 192 / 224 / 256 px. Zoo models
  detect 1 class (person), Autoware's model 8 classes, and no mAP was found for Autoware's model (2026-11-29). Not
  comparable until a same-data test (step 4, postponed to semester 2).
  Same-data test for pedestrians, done in M06 on 2026-11-30 (`../../M06_node_perception_model/PROGRESS.md`, steps 1
  and 2; MEASURED on nuScenes mini, 2,424 camera images, IoU 0.3 on projected 3D boxes, visibility >= 2, 0 to 50 m,
  node thresholds set to at most Autoware's 0.46 false positives per image, 0.37 to 0.46 reached, on the evaluation frames): pedestrian recall
  Autoware YOLOX-s+ 960 px 0.67; YOLO11n int8 256 px 0.25 with one node per camera (4.0 px/deg) to 0.48 with 5 nodes
  per camera, each seeing a third of the view with 50 % overlap (n3_o50, 11.9 px/deg); ST YOLOX-nano d033 int8 256 px 0.18 to 0.39, at 320 px with 5 nodes 0.46. Autoware minus
  YOLO11n at 5 nodes (n3_o50): +0.19 (95 % scene-bootstrap interval 0.12 to 0.23). ST YOLOX-nano is a COCO-person model, YOLO11n the COCO 80-class model with its person output; both
  run in onnxruntime, not fine-tuned and not run on the board; the YOLO11n is M03's own int8 quantisation, not ST's
  person-only export of note a. Autoware's model also ran in onnxruntime (FP32 on the CPU), not as the deployed
  TensorRT int8 engine (delta not measured). Thresholds chosen on the evaluation frames (interim plan item P5).
  nuScenes mini has 10 scenes, 9 with labelled pedestrians, so this is a pilot-level result. Vehicles and the other
  classes: not compared on the node side yet.
- (g) px/deg = input width / 64.6 deg, the horizontal FOV of the nuScenes front camera (DERIVED from the SOURCED
  nuScenes intrinsics in `calibrated_sensor.json`, fx = 1266 px; `../configs/sensor_configs.yaml`), i.e. one node
  covering one camera (DERIVED). A node with a narrower lens gets more: a 256 px node reaches Autoware's 14.9 px/deg at
  a 17.2 deg FOV, about 3.8 nodes per camera (DERIVED). Autoware letterboxes the 1600 x 900 image to 960 x 540 [1], so
  its width keeps 960 px.
- (i) Sources: Autoware rows [1], [2], [3], [6]; Jetson rows [10]; zoo rows [4], YOLO11n also [7].
- (j) Jetson rows: TIER IV talk by D. Umeda, July 2023 [10], JetPack 5.0.1, MAXN, jetson_clocks on (slides 12 and 21;
  power consumption given as about 60 W for Orin and about 30 W for Xavier, nominal for the mode, not measured here). Xavier values from the table on slide 49 (labelled GPU time and DLA time, int8).
  Orin values from slide 50, which places 4 cameras on the Orin GPU and 2 on each DLA (YOLOX-S+-Opt, int8, 960 x 960);
  the slide text gives 4.1 ms and 11.69 ms without a readable GPU/DLA label, so the mapping (4.1 ms GPU, 11.69 ms DLA)
  is read from layout and is consistent with the Xavier GPU:DLA ratio of slide 49 (DERIVED); to verify on the slide
  image (https://www.docswell.com/s/TIER_IV/KGX2L8-2023-07-24-120048#p50). TIER IV's YOLOX-S+-Opt has 14.8 M params and
  102.9 GFLOPS (51.45 GMACs at 1 MAC = 2 FLOPs, DERIVED), matching the 14.82 M params and 51.07 GMACs MEASURED here
  for the detection part of Autoware's current default within 0.7 % (DERIVED); that it is the same network is not
  confirmed; the current default adds a segmentation head (9.52
  GMACs), so its Jetson latency is somewhat higher (not sourced). The 2023 model may differ in detail from the one
  Autoware ships now (not checked). Pre-processing (0.5 ms on GPU, slide 38) is listed separately from the DNN time;
  whether post-processing (decode, NMS) is included is not stated (for YOLOX-tiny fp16 slide 14 lists about 1 ms of
  post-processing separately). For Orin, "network only" is ASSUMED. The slide 50 figures come from a layout with 4
  cameras on the GPU and 2 per DLA; whether they are per frame or per batch is not stated. YOLOX-tiny: slide 49 gives
  5.02 M params and 21.5 GFLOPS, slide 38 gives 5.03 M and 21.7 GFLOPS. Jetson Orin Nano / Orin NX: listed as Autoware-tested [11]; no latency for Autoware's detector found
  (searched 2026-11-30).
- (k) Training data of the Autoware models: the model card says the training data of its TIER IV fine-tuned (T4)
  variants is not publicly documented and states nothing for yolox-tiny [12] (read 2026-12-06). The default
  model's file name contains T4, so training on TIER IV driving data is likely but not documented; earlier versions
  of this table said "TIER IV data".

Precision: the default Autoware model is configured as **int8** in TensorRT (`precision: "int8"`, Entropy
calibration [1]), so the comparison is int8 NPU vs int8 GPU, not int8 vs FP16. Only YOLOX-tiny is configured as fp16
[1]. Locally, the M02 replay built its YOLOX engines as INT8 [6].

MACs: `scripts/onnx_profile.py` counts Conv, ConvTranspose, MatMul and Gemm only. Its YOLO11n count at 640 px (3.27
GMACs, MEASURED) is consistent with Ultralytics' 6.5 GFLOPs [7], which is 3.25 GMACs (DERIVED, assuming 1 MAC = 2
FLOPs); one model checked. YOLOX-nano was profiled from ST's W4A8 QDQ export of the same network; its 0.92 M params
(about 899 KiB at 1 byte per param) are consistent within 2 % with the 884.91 KiB weights flash of the int8 version [4].

## Conclusions (provisional)

- Compute gap (DERIVED, provisional): Autoware's detection part needs 51.07 GMACs per frame at 960 px; the two zoo
  models profiled that fit 33.3 ms on the N6 need 0.52 (YOLO11n, note a) and 0.196 GMACs (YOLOX-nano d033): a factor
  of about 100 to 260.
- Latency per frame is not the gap: the TIER IV detection network takes 10.05 ms on a Xavier GPU (SOURCED [10]) and
  4.1 ms on an Orin GPU (SOURCED [10], mapping to verify, note j); the two profiled zoo models take 9.42 to 26.39 ms
  on the N6 (SOURCED [4]). Both fit 33.3 ms per frame; this is not a sustained throughput for several cameras. The
  zoo models detect 1 class, Autoware's 8; accuracy is compared for pedestrians only (note f). TIER IV's test used MAXN mode, about
  60 W nominal for Orin (SOURCED [10], not measured), with 8 cameras on one board; per-node power is not in this table.
- Accuracy gap, pedestrians only (MEASURED, note f): Autoware 0.67 vs node models 0.25 to 0.48 at 256 px on the same
  frames, without fine-tuning; Autoware minus YOLO11n at 5 nodes per camera (n3_o50) +0.19 (0.12 to 0.23). This, not latency,
  is the gap that semester 2 has to close.
- Running Autoware's own weights on the N6 is out of scope (note c).
- Reference caveat (interim plan test P4): the Autoware baseline is YOLOX at 960 px (14.9 px/deg), while the node tile
  test used YOLO11n at 1280 px as its reference.
- Research question for semester 2 (a hypothesis, not a result of this table): can a zoo-sized int8 detector at 256 px,
  fine-tuned on driving data (BDD100K or nuImages, Autoware's road-user classes), reach Autoware-level recall for cars
  and pedestrians at the px/deg a node layout gives it? This table shows only that a model of this size is what fits.
  Related evidence: with one 256 px node per camera (4.0 px/deg) pedestrian recall falls to 0.00 beyond 20 m, while 6
  nodes per camera (23.8 px/deg) match or beat YOLO11n on the full image at 1280 px at 20 to 40 m, both scored on the
  same nuScenes labels (MEASURED, `../PROGRESS_ARCHIVE.md`, "Findings so far", H1; YOLO11n in an onnxruntime node
  emulation, not a deployable node model: interim tests P2 and P4). The same section shows the cost: narrow nodes miss
  near objects (vehicle recall 0.29 at 0 to 10 m, 0.97 with an added wide node), and matching the conventional
  camera's focal length (24.8 px/deg at the image centre, so an 11.6 deg lens on a 256 px node) over 360 deg takes 32
  nodes for one ring, 63 with 2x overlap (DERIVED, `../analytic/h1_pixels_on_target.py`). This suggests that the answer depends on narrow node FOVs, that is,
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
    (`yolov11n`, `yolov8n` and `st_yoloxn` READMEs checked Nov. 29, 2026, excerpts in `results/`; `yolo26n` checked
    Dec. 4, 2026; `st_yololcv1` values transcribed Nov. 2026 via [8], to re-check).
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
[10] D. Umeda (TIER IV), "Edge AIのためのDNN推論処理の最適化" (Optimising DNN inference for edge AI), talk at
    "自動運転におけるAIコンピューティング" (organiser not stated in the slides read), Jul. 13, 2023 (slides posted
    Jul. 24, 2023), slides 12, 14, 21, 38, 49, 50. [Online]. Available:
    https://www.docswell.com/s/TIER_IV/KGX2L8-2023-07-24-120048 (accessed Nov. 30, 2026; read as extracted page text,
    slide 50 image not yet checked).
[11] Autoware Foundation, "AD computers," Autoware documentation, reference design, reference hardware. [Online].
    Available: https://docs.autoware.org/main/reference-design/reference-hw/ad-computers/ (accessed Nov. 30, 2026;
    "Autoware Tested" = Y for Advantech AFE-R750 (AGX Orin), MIIVII APEX AD10 (AGX Orin), APEX ORIN NX, APEX ORIN NANO;
    the page names no recommended ECU).
[12] Autoware Foundation, "tensorrt_yolox," Hugging Face model card. [Online]. Available:
    https://huggingface.co/AutowareFoundation/tensorrt_yolox (accessed Dec. 5, 2026; "The training datasets,
    schedules, and evaluation metrics of the T4 finetuned variants are not publicly documented").
