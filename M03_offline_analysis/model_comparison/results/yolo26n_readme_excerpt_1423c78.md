# Excerpt: ST model zoo, yolo26n README (zoo commit 1423c78)

Source: https://raw.githubusercontent.com/STMicroelectronics/stm32ai-modelzoo/1423c78953a830903485135febe1dd98ff31aed8/object_detection/yolo26n/README.md,
read 2026-12-04 through a web fetch agent. Table cells as reported, with the model link shortened to its file name
(`yolo26_256_qdq_int8_od_coco-person-st.onnx`). Not a byte-for-byte copy.

```text
NPU memory:    | YOLO26n per channel | COCO-Person | Int8 | 256x256x3 | STM32N6 | 722.04 | 0 | 2341.32 | 4.0.0 |
NPU time:      | YOLO26n per channel | COCO-Person | Int8 | 256x256x3 | STM32N6570-DK | NPU/MCU | 20.99 | 47.64 | 4.0.0 |
AP (IoU 0.5):  | YOLO26n per channel | Int8 | 256x256x3 | 52.7 % |
```
