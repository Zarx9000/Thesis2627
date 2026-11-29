# Excerpt: ST model zoo, yolov11n README (zoo commit 1423c78)

Source: https://raw.githubusercontent.com/STMicroelectronics/stm32ai-modelzoo/main/object_detection/yolov11n/README.md,
fetched 2026-11-29 (repository HEAD at that time: commit 1423c78953a830903485135febe1dd98ff31aed8, 2026-04-21).
Copied verbatim inside a code block (the README's relative links only resolve in the ST repository; runs of
spaces collapsed): the NPU memory and NPU inference time sections. Copyright STMicroelectronics; quoted only to
make the SOURCED values in model_comparison.md checkable.

README lines 59 to 68:

```text
### Reference **NPU** memory footprint based on COCO Person dataset (see Accuracy for details on dataset)
| Model | Dataset | Format | Resolution | Series | Internal RAM | External RAM | Weights Flash | STEdgeAI Core version |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------|----------|--------------|----------|----------------|----------------|-----------------|-------------------------|
| [YOLO11n per channel](https://github.com/stm32-hotspot/ultralytics/blob/main/examples/YOLOv8-STEdgeAI/stedgeai_models/object_detection/yolo11/yolo11n_256_quant_pc_uf_od_coco-person-st.tflite) | COCO-Person | Int8 | 256x256x3 | STM32N6 | 656 | 0 | 2535.83 | 4.0.0 |
### Reference **NPU** inference time based on COCO Person dataset (see Accuracy for details on dataset)
| Model | Dataset | Format | Resolution | Board | Execution Engine | Inference time (ms) | Inf / sec | STEdgeAI Core version |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------|----------|--------------|---------------|--------------------|-----------------------|-------------|-------------------------|
| [YOLO11n per channel](https://github.com/stm32-hotspot/ultralytics/blob/main/examples/YOLOv8-STEdgeAI/stedgeai_models/object_detection/yolo11/yolo11n_256_quant_pc_uf_od_coco-person-st.tflite) | COCO-Person | Int8 | 256x256x3 | STM32N6570-DK | NPU/MCU | 26.39 | 36.5 | 4.0.0 |
```
