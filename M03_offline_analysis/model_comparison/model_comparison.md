# STM32N6 vs Autoware camera detectors: preliminary comparison (DRAFT, 2026-11-29)

Question: how big is the gap between what fits on the STM32N6 at 30 fps (33.3 ms per frame) and the 2D detector
Autoware runs today? Labels: MEASURED (own runs), SOURCED [n], ESTIMATED / DERIVED (own arithmetic from labelled
inputs). Rows marked TODO are not filled yet. Raw data: `model_comparison.csv`.

## Table 1. Camera 2D detectors

| Model | Source | Trained on (classes) | Input px | Params (M) | GMACs | mAP (dataset, metric) | Device / precision | Latency (ms) | Latency scope | RAM / weights flash (KiB) | Fits 33 ms? | Ref |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Autoware side** | | | | | | | | | | | | |
| YOLOX-s+ opt seg16cls (default, det + seg) | Autoware `tensorrt_yolox` | TIER IV data (8 det, 16 seg) | 960 | 15.52 MEASURED | 60.60 MEASURED | not published | RTX 3060 Laptop, TensorRT int8 | 27 MEASURED | capture to rois, 6 cameras | GPU | yes | [1], [2], [6] |
| same, detection part only | | 8 classes | 960 | 14.82 MEASURED | 51.07 MEASURED | not published | GPU, int8 | | | | | [1] |
| YOLOX-tiny | Autoware `tensorrt_yolox` | TODO | TODO | TODO | TODO | not published | GPU, fp16 | | | | | [1], [3] |
| **Bridge (Autoware weights on the node)** | | | | | | | | | | | | |
| YOLOX-s+ opt, det only | this study | TIER IV data (8) | 320 | 14.82 MEASURED | 5.68 MEASURED | unknown (trained at 960) | STM32N6570-DK, int8 | TODO Dev Cloud | network only | TODO / about 14,470 DERIVED | TODO | this study |
| YOLOX-s+ opt, det only | this study | TIER IV data (8) | 256 | 14.82 MEASURED | 3.63 MEASURED | unknown (trained at 960) | STM32N6570-DK, int8 | TODO Dev Cloud (floor 12.6 ESTIMATED) | network only | TODO / about 14,470 DERIVED | TODO | this study, [5] |
| **STM32N6 side (ST model zoo)** | | | | | | | | | | | | |
| YOLO11n (node detector) | Ultralytics, ST zoo | COCO (zoo: person) | 256 | 2.62 MEASURED | 0.52 MEASURED | see README | STM32N6570-DK, int8 | 26.39 SOURCED | network only | not extracted | yes | [4], [7] |
| YOLOv8n | ST zoo | COCO person | 192 / 256 / 320 / 416 | TODO | TODO | 53.58 % AP at 192 SOURCED | STM32N6570-DK, int8 | 16.33 / 23.83 / 29.93 / 54.67 SOURCED | network only | 270 / 624 / 758 / 2068 RAM; about 2960 flash SOURCED | yes / yes / marginal / no | [4] |
| YOLO26n | ST zoo | COCO person | 256 | TODO | TODO | see README | STM32N6570-DK, int8 | 20.99 SOURCED | network only | 722 / 2341 SOURCED | yes | [4] |
| ST YOLOX-nano d033_w025 | ST zoo | COCO person | 192 / 256 / 320 / 416 | TODO | TODO | 38.16 % AP at 192 SOURCED | STM32N6570-DK, int8 | 6.63 / 9.42 / 13.29 / 21.30 SOURCED | network only | 333 / 624 / 1125 / 2676 RAM; about 880 to 904 flash SOURCED | yes (all) | [4] |
| ST YOLOX-nano d050_w040 | ST zoo | COCO person | 256 | TODO | TODO | see README | STM32N6570-DK, int8 | 20.12 SOURCED | network only | 833 / 2414.6 SOURCED | yes | [4] |
| ST YOLOX-nano d100_w025 | ST zoo | COCO person; COCO 80 (W4A8) | 480 | TODO | TODO | see README | STM32N6570-DK, int8; W4A8 | 35.80; 49.34 SOURCED | network only | 2707.5 / 1173.3; 3491.5 / 1217.6 SOURCED | no | [4] |
| ST YOLO-LC v1 | ST zoo | COCO person | 192 / 224 / 256 | TODO | TODO | 33.94 / 34.99 / 36.87 % AP (W4A8) SOURCED | STM32N6570-DK, int8 | 1.90 / 2.26 / 2.90 SOURCED | network only | not extracted | yes | [4] |
| ST YOLOD v2 Tiny | ST zoo | COCO 80; COCO person | 192, 288; 256 | TODO | TODO | see README | STM32N6570-DK, int8 | 24.69, 62.71; 33.97 SOURCED | network only | not extracted | 192 yes, others no | [4] |
| SSD MobileNetV2 | ST zoo | COCO 80; COCO person | 300 | TODO | TODO | see README | STM32N6570-DK, int8 | 157.17; 125.87 SOURCED | network only | not extracted | no | [4] |

mAP column: indicative only. Zoo values are COCO-person AP; Autoware publishes no mAP for its model. Not comparable
across rows until step 4 (same nuScenes frames, car and pedestrian recall).

Precision: the default Autoware model runs **int8** in TensorRT (`precision: "int8"`, Entropy calibration [1]), so
the comparison is int8 NPU vs int8 GPU, not int8 vs FP16. Only YOLOX-tiny is configured as fp16 [1].

## Conclusions (provisional, to finish after the bridge test)

- Compute gap (DERIVED, provisional): Autoware's detection part needs 51.07 GMACs per frame at 960 px; YOLO11n at
  256 px, which fits in 26.39 ms on the N6 [4], needs 0.52 GMACs: a factor of about 98. To update once the MACs of
  the larger fitting zoo models (YOLOv8n 320, YOLOX-nano 416) are counted.
- The Autoware network itself is not tied to 960 px: the same weights run at 256 px (3.63 GMACs, MEASURED), only 7x
  the MACs of YOLO11n 256. The obstacle is memory: about 14.5 MB of int8 weights (DERIVED) vs about 2.9 MB for the zoo
  YOLOv8n [4] and 4.2 MB of on-chip SRAM. Bridge latency: TODO Developer Cloud.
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
    https://github.com/STMicroelectronics/stm32ai-modelzoo (values transcribed Nov. 2026; to re-check).
[5] STMicroelectronics, "STM32N657 product page" (Neural-ART NPU, 600 GOPS, 288 MAC/cycle, up to 1 GHz). [Online].
    Available: https://www.st.com/en/microcontrollers-microprocessors/stm32n657i0.html (accessed Nov. 2026).
[6] Own measurement, `M02_autoware_nuscenes_replay/README.md`, "Measured on this laptop" (RTX 3060 Laptop, scene-0061,
    6 cameras), Oct. 2026.
[7] Ultralytics, "YOLO11," Ultralytics documentation. [Online]. Available: https://docs.ultralytics.com/models/yolo11/
    (YOLO11n: 2.6 M params, 6.5 GFLOPs at 640 px; to re-check).
