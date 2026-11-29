# Excerpt: ST model zoo, st_yoloxn README (zoo commit 1423c78)

Source: https://raw.githubusercontent.com/STMicroelectronics/stm32ai-modelzoo/main/object_detection/st_yoloxn/README.md,
fetched 2026-11-29 (repository HEAD at that time: commit 1423c78953a830903485135febe1dd98ff31aed8, 2026-04-21).
Copied verbatim inside code blocks (the README's relative links only resolve in the ST repository): the section title, table header and the rows used in model_comparison.md (runs of spaces
collapsed). Copyright STMicroelectronics; quoted only to make the SOURCED values in model_comparison.md checkable.

README lines 54 to 61:

```text
### Reference **NPU** memory footprint based on COCO Person dataset (see Accuracy for details on dataset)
| Model | Hyperparameters (depth_width) | Dataset | Format | Resolution | Series | Internal RAM (KiB) | External RAM (KiB) | Weights Flash (KiB) | STEdgeAI Core version |
|-----------------------------------------------------------------------------------------------------------------------------------|-------------------------------|------------------|----------|--------------|----------|----------------------|----------------------|------------------------|-------------------------|
| [st_yoloxn](ST_pretrainedmodel_public_dataset/coco_2017_person/st_yoloxn_d033_w025_192/st_yoloxn_d033_w025_192_int8.tflite) | d033_w025 | COCO-Person | Int8 | 192x192x3 | STM32N6 | 333 | 0 | 877.66 | 4.0.0 |
| [st_yoloxn](ST_pretrainedmodel_public_dataset/coco_2017_person/st_yoloxn_d033_w025_256/st_yoloxn_d033_w025_256_int8.tflite) | d033_w025 | COCO-Person | Int8 | 256x256x3 | STM32N6 | 624 | 0 | 884.91 | 4.0.0 |
| [st_yoloxn](ST_pretrainedmodel_public_dataset/coco_2017_person/st_yoloxn_d033_w025_320/st_yoloxn_d033_w025_320_int8.tflite) | d033_w025 | COCO-Person | Int8 | 320x320x3 | STM32N6 | 1125 | 0 | 895.03 | 4.0.0 |
| [st_yoloxn](ST_pretrainedmodel_public_dataset/coco_2017_person/st_yoloxn_d033_w025_416/st_yoloxn_d033_w025_416_int8.tflite) | d033_w025 | COCO-Person | Int8 | 416x416x3 | STM32N6 | 2676.12| 0 | 904.03 | 4.0.0 |
| [st_yoloxn](ST_pretrainedmodel_public_dataset/coco_2017_person/st_yoloxn_d050_w040_256/st_yoloxn_d050_w040_256_int8.tflite) | d050_w040 | COCO-Person | Int8 | 256x256x3 | STM32N6 | 833 | 0 | 2414.64 | 4.0.0 |
```

README lines 77 to 84:

```text
### Reference **NPU** inference time based on COCO Person dataset (see Accuracy for details on dataset)
| Model | Hyperparameters (depth_width) | Dataset | Format | Resolution | Board | Execution Engine | Inference time (ms) | Inf / sec | STEdgeAI Core version |
|-----------------------------------------------------------------------------------------------------------------------------------|-------------------------------|----------------------|----------|--------------|---------------|--------------------|-----------------------|-------------|-------------------------|
| [st_yoloxn](ST_pretrainedmodel_public_dataset/coco_2017_person/st_yoloxn_d033_w025_192/st_yoloxn_d033_w025_192_int8.tflite) | d033_w025 | COCO-Person | Int8 | 192x192x3 | STM32N6570-DK | NPU/MCU | 6.63 | 150.74 | 4.0.0 |
| [st_yoloxn](ST_pretrainedmodel_public_dataset/coco_2017_person/st_yoloxn_d033_w025_256/st_yoloxn_d033_w025_256_int8.tflite) | d033_w025 | COCO-Person | Int8 | 256x256x3 | STM32N6570-DK | NPU/MCU | 9.42 | 106.17 | 4.0.0 |
| [st_yoloxn](ST_pretrainedmodel_public_dataset/coco_2017_person/st_yoloxn_d033_w025_320/st_yoloxn_d033_w025_320_int8.tflite) | d033_w025 | COCO-Person | Int8 | 320x320x3 | STM32N6570-DK | NPU/MCU | 13.29 | 75.26 | 4.0.0 |
| [st_yoloxn](ST_pretrainedmodel_public_dataset/coco_2017_person/st_yoloxn_d033_w025_416/st_yoloxn_d033_w025_416_int8.tflite) | d033_w025 | COCO-Person | Int8 | 416x416x3 | STM32N6570-DK | NPU/MCU | 21.3 | 46.95 | 4.0.0 |
| [st_yoloxn](ST_pretrainedmodel_public_dataset/coco_2017_person/st_yoloxn_d050_w040_256/st_yoloxn_d050_w040_256_int8.tflite) | d050_w040 | COCO-Person | Int8 | 256x256x3 | STM32N6570-DK | NPU/MCU | 20.12 | 49.70 | 4.0.0 |
```
