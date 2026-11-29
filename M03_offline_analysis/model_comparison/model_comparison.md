# STM32N6 vs Autoware camera detectors: preliminary comparison (DRAFT, 2026-11-29)

Question: how big is the gap between what fits on the STM32N6 at 30 fps (33.3 ms per frame) and the 2D detector
Autoware runs today? The STM32N6 is a candidate node device, used here because the promotor asked for it; the node
MCU/MPU is not chosen. Labels: MEASURED (own runs), SOURCED [n], DERIVED (own arithmetic from labelled inputs),
ASSUMED. Rows marked TODO are not filled yet. Raw data: `model_comparison.csv`. Memory in KiB / MiB (2^10 / 2^20
bytes) unless a vendor figure is quoted as stated.

## Table 1. Camera 2D detectors

| Model | Source | Trained on (classes) | Input px | Params (M) | GMACs | mAP (dataset, metric) | Device / precision | Latency (ms) | Latency scope | RAM / weights flash (KiB) | Fits 33 ms? | Ref |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Autoware side** | | | | | | | | | | | | |
| YOLOX-s+ opt seg16cls (default, det + seg) | Autoware `tensorrt_yolox` | TIER IV data (8 det, 16 seg) | 960 | 15.52 MEASURED | 60.60 MEASURED | none found (2026-11-29) | RTX 3060 Laptop, TensorRT int8 | 27 MEASURED | pipeline: capture time to YOLOX output, 6 cameras sharing the GPU (note b) | GPU | n/a (scope differs) | [1], [2], [6] |
| same, detection part only | | 8 classes | 960 | 14.82 MEASURED | 51.07 MEASURED | none found (2026-11-29) | GPU, int8 | | | | | [1] |
| YOLOX-tiny | Autoware `tensorrt_yolox` | TODO | TODO | TODO | TODO | none found (2026-11-29) | GPU, fp16 | | | | | [1], [3] |
| **Bridge (Autoware weights on the node)** | | | | | | | | | | | | |
| YOLOX-s+ opt, det only | this study | TIER IV data (8) | 320 | 14.82 MEASURED | 5.67 MEASURED | unknown (trained at 960) | STM32N6570-DK, int8 | TODO Dev Cloud; about 290 DERIVED (note c) | network only | TODO / 14,468 DERIVED (note d) | unlikely (DERIVED) | this study, [5] |
| YOLOX-s+ opt, det only | this study | TIER IV data (8) | 256 | 14.82 MEASURED | 3.63 MEASURED | unknown (trained at 960) | STM32N6570-DK, int8 | TODO Dev Cloud; about 185 DERIVED (note c) | network only | TODO / 14,468 DERIVED (note d) | unlikely (DERIVED) | this study, [5] |
| **STM32N6 side (ST model zoo, note e)** | | | | | | | | | | | | |
| YOLO11n (node detector) | Ultralytics, ST zoo | COCO (zoo: person) | 256 | 2.62 MEASURED (note a) | 0.52 MEASURED (note a) | see README | STM32N6570-DK, int8 | 26.39 SOURCED | network only | not extracted | yes | [4], [7] |
| YOLOv8n | ST zoo | COCO person | 192 / 256 / 320 / 416 | TODO | TODO | 53.58 % AP at 192 SOURCED | STM32N6570-DK, int8 | 16.33 / 23.83 / 29.93 / 54.67 SOURCED | network only | 270 / 624 / 758 / 2068 RAM; about 2960 flash SOURCED | yes / yes / marginal / no | [4] |
| YOLO26n | ST zoo | COCO person | 256 | TODO | TODO | see README | STM32N6570-DK, int8 | 20.99 SOURCED | network only | 722 / 2341 SOURCED | yes | [4] |
| ST YOLOX-nano d033_w025 | ST zoo | COCO person | 192 / 256 / 320 / 416 | TODO | TODO | 38.16 % AP at 192 SOURCED | STM32N6570-DK, int8 | 6.63 / 9.42 / 13.29 / 21.30 SOURCED | network only | 333 / 624 / 1125 / 2676 RAM; about 880 to 904 flash SOURCED | yes (all) | [4] |
| ST YOLOX-nano d050_w040 | ST zoo | COCO person | 256 | TODO | TODO | see README | STM32N6570-DK, int8 | 20.12 SOURCED | network only | 833 / 2414.6 SOURCED | yes | [4] |
| ST YOLOX-nano d100_w025 | ST zoo | COCO person; COCO 80 (W4A8) | 480 | TODO | TODO | see README | STM32N6570-DK, int8; W4A8 | 35.80; 49.34 SOURCED | network only | 2707.5 / 1173.3; 3491.5 / 1217.6 SOURCED | no | [4] |
| ST YOLO-LC v1 | ST zoo | COCO person | 192 / 224 / 256 | TODO | TODO | 33.94 / 34.99 / 36.87 % AP (W4A8) SOURCED | STM32N6570-DK, int8 | 1.90 / 2.26 / 2.90 SOURCED | network only | not extracted | yes | [4] |
| ST YOLOD v2 Tiny | ST zoo | COCO 80; COCO person | 192, 288; 256 | TODO | TODO | see README | STM32N6570-DK, int8 | 24.69, 62.71; 33.97 SOURCED (note f) | network only | not extracted | 192 yes, others no | [4] |
| SSD MobileNetV2 | ST zoo | COCO 80; COCO person | 300 | TODO | TODO | see README | STM32N6570-DK, int8 | 157.17; 125.87 SOURCED | network only | not extracted | no | [4] |

Notes:

- (a) YOLO11n params and MACs are MEASURED on the Ultralytics COCO-80 `yolo11n.onnx`; the 26.39 ms is SOURCED for ST's
  person-only export, whose head is slightly smaller. The row combines two different exports.
- (b) The Autoware 27 ms is end to end in the M02 replay pipeline [6] (about 11.5 Hz per camera, 6 INT8 engines on one
  RTX 3060 Laptop GPU): it contains more than the network (decompression, pre- and post-processing, transport between nodes), while
  every N6 row is network only. The two latency columns are therefore not ranked against each other.
- (c) The compute floor at 100 % NPU utilisation (ASSUMED) is 3.63 GMAC / 288 GMAC/s = 12.6 ms at 256 px and 19.7 ms at
  320 px (DERIVED; 288 MAC/cycle at 1 GHz [5]). The zoo data show that this floor is not realistic: YOLO11n runs 0.52
  GMACs in 26.39 ms, about 20 GMAC/s or 7 % of peak (DERIVED). At that efficiency (ASSUMED to carry over) the bridge
  needs about 185 ms at 256 px and about 290 ms at 320 px (DERIVED). Rough estimate: efficiency differs per model
  (note a), and weights streamed from external flash (note d) would add time. Only the Developer Cloud run gives the
  real figure.
- (d) 14.82 M params x 1 byte = 14,468 KiB = 14.13 MiB of int8 weights (DERIVED; ignores quantisation scales and
  biases, and 4-bit variants). That is about 4.9x the zoo YOLOv8n (2,959 KiB = 2.89 MiB weights flash [4]) and more
  than the on-chip SRAM (4.2 MB as stated by ST [9]), so the weights would stream from external flash.
- (e) All zoo values are SOURCED [4] through the research note [8], not yet re-checked against each README. The ST
  model zoo commit, ST Edge AI version and board clock behind each latency are not recorded yet.
- (f) The research note [8] lists 23.83 ms for the person model at 192 px, the same value as YOLOv8n at 256 px; possibly a
  transcription slip. Check against the README before use.

mAP column: indicative only. Zoo values are COCO-person AP (1 class), the Autoware model detects 8 classes and no mAP
for it was found. Not comparable across rows until step 4 (same nuScenes frames, car and pedestrian recall).

Precision: the default Autoware model is configured as **int8** in TensorRT (`precision: "int8"`, Entropy
calibration [1]), so the comparison is int8 NPU vs int8 GPU, not int8 vs FP16. Only YOLOX-tiny is configured as fp16
[1]. Locally, the M02 replay built its YOLOX engines as INT8 [6].

MACs: `scripts/onnx_profile.py` counts Conv, ConvTranspose, MatMul and Gemm only. Its YOLO11n count at 640 px (3.27
GMACs, MEASURED) is consistent with Ultralytics' 6.5 GFLOPs [7], which is 3.25 GMACs (DERIVED, assuming 1 MAC = 2
FLOPs); one model checked.

## Conclusions (provisional, to finish after the bridge test)

- Compute gap (DERIVED, provisional): Autoware's detection part needs 51.07 GMACs per frame at 960 px; YOLO11n at
  256 px, which fits in 26.39 ms on the N6 [4], needs 0.52 GMACs (note a): a factor of about 98. To update once the
  MACs of the larger fitting zoo models (YOLOv8n 320, YOLOX-nano 416) are counted.
- The Autoware network itself is not tied to 960 px: the same weights run at 256 px (3.63 GMACs, MEASURED), 7x the
  MACs of YOLO11n 256. This was checked in FP32 with onnxruntime only (functional check); accuracy at 256 px is
  unknown because the model was trained at 960 px. Two obstacles: memory, 14.13 MiB of int8 weights (DERIVED) vs 2.89
  MiB for the zoo YOLOv8n [4] and 4.2 MB of on-chip SRAM [9]; and latency, about 185 ms at 256 px if the bridge runs
  at YOLO11n's efficiency (DERIVED, note c), far above 33.3 ms. Bridge latency: TODO Developer Cloud.
- Reference caveat (interim plan test P4): the Autoware baseline is YOLOX at 960 px, while the node tile test used
  YOLO11n at 1280 px as its reference.
- Implication for semester 2 (to confirm): a zoo-sized model fine-tuned on driving data (BDD100K or nuImages, Autoware's
  road-user classes) is the realistic node detector; the bridge row bounds how far it is from Autoware's own model.

## References

[1] Autoware Foundation, "autoware_tensorrt_yolox," `autoware_universe/perception/autoware_tensorrt_yolox` (launch
    `yolox.launch.xml`, `yolox_s_plus_opt.launch.xml`, `yolox_tiny.launch.xml`; config `yolox_s_plus_opt.param.yaml`,
    `yolox_tiny.param.yaml`; `src/tensorrt_yolox.cpp`), GitHub, commit c992af1, Nov. 13, 2026. [Online]. Available:
    https://github.com/autowarefoundation/autoware_universe (accessed Nov. 29, 2026).
[2] Autoware Foundation, "autoware_launch," `autoware_universe_launch/autoware_perception_launch/launch/object_recognition/object_recognition_camera_lidar_radar.launch.xml`
    and `.../detection/detector/camera_2d_detector.launch.xml`, GitHub, commit 2620d43, Nov. 25, 2026. [Online].
    Available: https://github.com/autowarefoundation/autoware_launch (accessed Nov. 29, 2026).
[3] Autoware Foundation, "autoware," `ansible/roles/artifacts/tasks/main.yaml` (model download URLs and checksums),
    local clone at commit 1071878 (accessed Nov. 29, 2026).
[4] STMicroelectronics, "STM32 model zoo," `object_detection/{yolov8n, yolov11n, yolo26n, st_yoloxn, st_yololcv1,
    st_yolodv2tiny_pt, ssd_mobilenetv2_pt}/README.md`, GitHub. [Online]. Available:
    https://github.com/STMicroelectronics/stm32ai-modelzoo (values transcribed Nov. 2026 via [8]; to re-check).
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
