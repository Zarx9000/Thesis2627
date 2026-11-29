# Node device throughput (30 fps = 33.3 ms per frame budget)

Collected 2026-11-16. Source labels: PRIMARY = vendor datasheet, reference manual, product brief, peer-reviewed paper. VENDOR-BENCHMARK = vendor model zoo or official benchmark page. SECONDARY = third-party, forum, mirror. "not published" = not found in the sources I could reach. Several st.com pages and PDFs timed out from this machine, so some ST hardware numbers come from ST search snippets, a reference-manual mirror or ST community staff replies (labelled). Every number is SOURCED (not MEASURED by us). Derived values are marked DERIVED.

Zoo benchmark base URL (ST): `https://github.com/STMicroelectronics/stm32ai-modelzoo/blob/main/<task>/<model>/README.md` (raw files were read). Hailo base URL: `https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/<HAILO8|HAILO8L>/<..>.rst`.

## Table 1. STM32N6 (STM32N657 / STM32N6570-DK) capabilities

| Item | Value | Label | Source (URL, document) |
|---|---|---|---|
| CPU | Arm Cortex-M55, 800 MHz | PRIMARY (ST product page, via search snippet) | https://www.st.com/en/microcontrollers-microprocessors/stm32n657i0.html , ST product page "STM32N657" |
| NPU | ST Neural-ART, 600 GOPS, clock up to 1 GHz, 288 MAC/cycle | PRIMARY (ST product page, via snippet) | same page; the datasheet is DS14791 Rev 1 (Nov 2024), https://www.st.com/resource/en/datasheet/stm32n657l0.pdf (could not be fetched, not read directly) |
| Internal SRAM | 4.2 MB contiguous (shared with NPU activations; see Table 2 footprint) | PRIMARY (ST DK data brief, via snippet) | https://st.com/resource/en/data_brief/stm32n6570-dk.pdf , DB5351 Rev 1 |
| H.264 encoder | Baseline/Main/High up to level 5.2; 1080p at 15 fps, 720p at 30 fps | PRIMARY (ST product page, via snippet) | https://www.st.com/en/microcontrollers-microprocessors/stm32n657z0.html |
| JPEG codec | Hardware JPEG codec with MJPEG listed; resolution and throughput not published in sources found | PRIMARY for existence, throughput not published | https://www.st.com/resource/en/datasheet/stm32n645i0.pdf , STM32N645 datasheet (snippet only) |
| ISP / camera pipeline | Target sensors 5 Mpixel at 30 fps max; pipe pixel rate 333 Mpixel/s peak; pipe resolution max 4094x4094; demosaic and downsize line buffer 2688 px wide max; pipe0 is an unprocessed dump pipe | SECONDARY (third-party mirror of the ST reference manual) | https://docs.dirba.io/rm0486-stm32n6x5-x7/37-camera-subsystem/ , mirror of RM0486 ch. 37 |
| CSI-2 input | 2 data lanes at 2.5 Gbps per lane; RGB888 up to 200 Mpixel/s, RAW10 up to 333 Mpixel/s | SECONDARY (same mirror) | same URL |
| Parallel camera | 120 MHz up to 16-bit (DCMIPP) | SECONDARY (same mirror) | same URL |
| ISP limit above 5 MP | ISP "designed to support up to 5Mpix"; a 12 MP RAW sensor only works via decimation (about 3 Mpix usable); a 12 MP RGB/YUV sensor works only through pipe0 with no ISP processing or downsizing, and needs about 36 MB of HyperRAM | SECONDARY (ST staff reply on ST community) | https://community.st.com/t5/edge-ai/can-the-stm32n6-be-connected-to-a-12mp-image-sensor/td-p/776772 |
| External memory (DK) | 256 Mbit (32 MB) Hexadeca-SPI PSRAM, 1 Gbit (128 MB) Octo-SPI flash | PRIMARY (ST DK data brief, via snippet) | https://st.com/resource/en/data_brief/stm32n6570-dk.pdf , DB5351 |
| XSPI bandwidth | not published in sources found (ST says frame rate must be adjusted to XSPI bandwidth) | not published | ST community link above |
| DK camera | 5 Mpx CMOS RGB sensor module on CSI | SECONDARY | https://docs.zephyrproject.org/latest/boards/st/stm32n6570_dk/doc/index.html , Zephyr board doc |
| Frame buffer, 1920x1080 | DERIVED: YUV420 = 1920*1080*1.5 = 3.11 MB; RGB888 = 6.22 MB. YUV420 would use about 74 percent of the 4.2 MB SRAM, RGB888 does not fit. 2 MP RGB888 about 6 MB, also not in SRAM. Full frames therefore live in external PSRAM (32 MB on the DK), at an unpublished XSPI bandwidth | DERIVED | arithmetic from rows above |

## Table 2. STM32N6 model benchmarks (ST Model Zoo, STM32N6570-DK, NPU/MCU, STEdgeAI Core 4.0.0, Int8 unless noted)

All rows VENDOR-BENCHMARK. Inference time is the zoo's "Reference NPU inference time" (model only; excludes camera, ISP, resize, pre/post-processing). The zoo page does not state the NPU clock in the extracted text. AP is COCO-Person AP as printed in the README (not comparable across rows of different model families). Flash is weights flash. Zoo values are used exactly as published, including non-monotonic ones (YOLOv8n 416 takes 54.67 ms vs 29.93 ms at 320).

| Model | Input | Time (ms) | Inf/s | Internal RAM KiB | Weights flash KiB | Accuracy | README |
|---|---|---|---|---|---|---|---|
| YOLOv8n (person) | 192 | 16.33 | 61.5 | 270 | 2936.5 | AP 53.58 % | object_detection/yolov8n |
| YOLOv8n | 256 | 23.83 | 41.9 | 624 | 2959.1 | see README | same |
| YOLOv8n | 320 | 29.93 | 33.4 | 758 | 2963.5 | see README | same |
| YOLOv8n | 416 | 54.67 | 18.3 | 2068 | 2972.0 | see README | same |
| YOLO11n (person) | 256 | 26.39 | 36.5 | not extracted | not extracted | see README | object_detection/yolov11n |
| YOLO26n (person) | 256 | 20.99 | 47.64 | 722 | 2341 | see README | object_detection/yolo26n |
| ST YOLOX-nano d033_w025 | 192 | 6.63 | 150.74 | 333 | 877.7 | AP 38.16 % (Int8) | object_detection/st_yoloxn |
| ST YOLOX-nano d033_w025 | 256 | 9.42 | 106.17 | 624 | 884.9 | see README | same |
| ST YOLOX-nano d033_w025 | 320 | 13.29 | 75.26 | 1125 | 895.0 | see README | same |
| ST YOLOX-nano d033_w025 | 416 | 21.30 | 46.95 | 2676 | 904.0 | see README | same |
| ST YOLOX-nano d050_w040 | 256 | 20.12 | 49.70 | 833 | 2414.6 | see README | same |
| ST YOLOX-nano d100_w025 | 480 | 35.80 | 27.93 | 2707.5 | 1173.3 | see README | same |
| ST YOLOX-nano d100_w025, W4A8, COCO-80 classes | 480 | 49.34 | 20.27 | 3491.5 | 1217.6 | see README | same |
| ST YOLO-LC v1 | 192 / 224 / 256 | 1.90 / 2.26 / 2.90 | 526 / 442 / 345 | not extracted (Int8) | not extracted | W4A8 AP 33.94 / 34.99 / 36.87 % | object_detection/st_yololcv1 |
| ST YOLOD v2 Tiny (COCO 80 classes) | 192 / 288 / 640 | 24.69 / 62.71 / 2718.00 | 40.5 / 15.9 / 0.36 | not extracted | not extracted | see README | object_detection/st_yolodv2tiny_pt |
| ST YOLOD v2 Tiny (person) | 192 / 256 / 288 | 23.83 / 33.97 / 60.96 | 41.9 / 29.4 / 16.4 | not extracted | not extracted | see README | same |
| SSD MobileNetV2 (COCO 80 classes) | 300 | 157.17 | 6.4 | not extracted | not extracted | see README | object_detection/ssd_mobilenetv2_pt |
| SSD MobileNetV2 (person) | 300 | 125.87 | 7.9 | not extracted | not extracted | see README | same |
| YOLOv8n pose (person) | 192 / 256 / 320 | 21.33 / 31.31 / 44.87 | 46.8 / 31.9 / 22.2 | not extracted | not extracted | see README | pose_estimation/yolov8n_pose |
| YOLOv8n instance seg (person) | 256 / 320 | 32.16 / 42.61 | 31.1 / 23.4 | not extracted | not extracted | see README | instance_segmentation/yolov8n_seg |
| DeepLabv3 MobileNetV2 ASPPv2 (person, 21-class derived) | 256 | 26.58 | 37.62 | 1869.9 | 882.3 | see README | semantic_segmentation/deeplabv3 |
| DeepLabv3 MobileNetV2 ASPPv2 | 320 | 40.86 | 24.47 | 2421 | 893.3 | see README | same |
| DeepLabv3 MobileNetV2 ASPPv2 | 416 | 227.55 | 4.39 | 2802.3 (+2028 KiB external RAM) | 894.1 | see README | same |
| FastDepth (NYU v2) | 224 | 24.49 | 40.83 | not extracted | not extracted | see README | depth_estimation/fastdepth |
| FastDepth | 256 | 75.01 | 13.33 | not extracted | not extracted | see README | same |
| FastDepth | 320 | 477.93 | 2.09 | not extracted | not extracted | see README | same |

Other: the YOLOv8n README also lists STM32H7 and MPU (X-LINUX-AI) rows; not used here. TinyYOLOv2 person detector on the NPU at 30 fps with 10 percent CPU load is claimed in ST material (SECONDARY snippet, not verified). Raw page base: https://raw.githubusercontent.com/STMicroelectronics/stm32ai-modelzoo/main/ .

Independent paper: Capogrosso, Bonazzi, Magno, "Performance Analysis of Edge and In-Sensor AI Processors: A Comparative Review", arXiv:2603.08725 (PRIMARY, but only abstract read). Runs a 336 M MAC segmentation model (PicoSAM2) on GAP9, STM32N6 and Sony IMX500; states STM32N6 has the lowest raw latency at a significantly higher energy cost and IMX500 the highest utilization (86.2 MAC/cycle) and lowest energy-delay product. Absolute ms not read.

## Table 3. MPU-class and small-accelerator devices

"Latency" is as published; Hailo values are throughput (FPS), which at batch 1 is only an upper bound on 1/latency pipeline rate, measured on a PCIe Gen3 x4 host with an Intel i5-9400. Hailo-8 and Hailo-8L figures are VENDOR-BENCHMARK from the Hailo Model Zoo v2.20.0 docs.

| Device | NPU TOPS | Typical power | Published model result | Automotive qualified | Label and source |
|---|---|---|---|---|---|
| Hailo-8 | 26 TOPS (INT8) | 2.5 W typical | YOLOv8n 640x640: 1036 FPS (batch 1), 1036 (batch 8), HW mAP 36.4. YOLOv11n 640: 185 FPS (b1), 541 (b8), mAP 37.5. YOLOX-S leaky 640: 385 FPS. YOLOv6n 640: 1250 FPS. NanoDet-RepVGG 416: 1261 FPS. Segmentation (1024x2048): DDRNet-23-slim 38.1 FPS, STDC1 (1024x1920) 57.6 FPS, YOLO26n-sem 143 FPS (mIoU 75.9). DeepLabv3 MobileNetV2 (513x513) 121 FPS; UNet MobileNetV2 (256x256) 662 FPS | AEC-Q100 Grade 2 and ISO 26262 ASIL-B(D) stated in Hailo product brief (one Hailo doc writes "Grade B", treat Grade 2 as the intended designation) | Perf: VENDOR-BENCHMARK, https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8/HAILO8_object_detection.rst and HAILO8_semantic_segmentation.rst (Model Zoo v2.20.0). Spec: PRIMARY, https://hailo.ai/files/hailo-8-product-brief-en (Hailo-8 product brief) |
| Hailo-8L | 13 TOPS | not published in sources found | YOLOv8n 640: 201 FPS (b1), 437 (b8). YOLOv11n 640: 157 (b1), 370 (b8). YOLOX-S leaky 640: 109 (b1), 199 (b8). DeepLabv3 MobileNetV2 513: 51.8 (b1), 89.9 (b8). UNet MobileNetV2 256: 99.1 (b1), 191 (b8). YOLO26n-sem 1024x2048: 72.6 | not published | VENDOR-BENCHMARK, HAILO8L_object_detection.rst and HAILO8L_semantic_segmentation.rst, same repo and version. 13 TOPS: SECONDARY (Hailo community/review pages, not re-verified) |
| Hailo (real host) | n/a | n/a | A user on Raspberry Pi 5 (PCIe Gen3 x1) measured about 62 FPS for YOLOv8n batch 1 vs 182 FPS in the zoo (Hailo-8L, v2.13); Hailo staff reply: zoo numbers are raw chip throughput | n/a | SECONDARY, https://community.hailo.ai/t/yolov8n-real-performance-didnt-expected-from-hailo-model-zoo-documentation/18904 |
| TI AM62A7 | 2 TOPS (C7x/MMA) | not stated on source page | YOLOX-Nano 416x416: 8.69 ms (115 FPS). SSD-MobileNetV2 512x512: 14.51 ms (68 FPS). YOLOX-Small 640x640: 38.6 ms (25 FPS). SDK 10.1; TI notes user-level timing is longer than reported value (copy time excluded) | AM62A-Q1 variants listed in TI docs; qualification grade not verified here | VENDOR-BENCHMARK, https://www.ti.com/technologies/edge-ai/use-cases/visual-people-detection.html , TI "Object detection in vision systems" |
| TI TDA4VE-Q1 (AM68A family) | 8 TOPS | not stated on source page | YOLOX-Nano 416: 4.23 ms (236 FPS). SSD-MobileNetV2 512: 5.46 ms (183 FPS). YOLOX-Small 640: 10.1 ms (99 FPS) | "-Q1" automotive part; ASIL grade not verified here | VENDOR-BENCHMARK, same TI page |
| NXP i.MX 8M Plus | 2.3 TOPS | not published in sources found | No NXP-published YOLO latency found. Forum reports (SECONDARY, unreliable configs): YOLOv7-tiny 224x224 127 ms on NPU; YOLOv5 640x640 223.5 ms; YOLOv8 CPU 513.8 ms (4 threads) | not published (no AEC-Q100 statement found) | NPU TOPS: PRIMARY, https://www.nxp.com/docs/en/preview/PREVIEW_IMX8MPIEC.pdf (datasheet preview). Latencies: SECONDARY, https://community.nxp.com/t5/i-MX-Processors/How-to-deploy-YOLO8-on-IMX8MP/m-p/2019974 and /yolov7-onnx-model-too-slow-on-NPU/m-p/1616592 |
| NXP i.MX 95 | 2 eTOPS (eIQ Neutron N3-1024S; "eTOPS" is NXP's equivalent-TOPS metric, not raw) | not published in sources found | not published | Designed to enable ISO 26262 ASIL-B and IEC 61508 SIL-2; AEC-Q100 only seen as a package-level roadmap note (Grade 2, 19x19 mm); part-level claim not verified | PRIMARY, https://nxp.com/docs/en/fact-sheet/IMX95FS.pdf (fact sheet, via snippet); https://nxp.com/products/iMX95 |
| Renesas RZ/V2H | 8 TOPS dense, 80 TOPS sparse (pruned models; DRP-AI3) | not published in sources found | No ms/FPS found. Renesas claims about 9x YOLOv2 and 14x ResNet50 speed vs RZ/V2L (unpruned), relative only. AI SDK ships YOLOX and YOLOv2 demos | not published | PRIMARY for TOPS, https://www.renesas.com/en/about/newsroom/renesas-unveils-powerful-single-chip-rzv2h-mpu-next-gen-robotics-vision-ai-and-real-time-control ; relative claim SECONDARY, https://eetimes.itmedia.co.jp/ee/articles/2403/08/news162_3.html |
| Renesas RZ/V2L | 0.5 to 1.0 TOPS (DRP-AI) | not published | not published | not published | SECONDARY (Renesas page snippet) |
| NVIDIA Jetson Orin Nano (Super) | 67 INT8 TOPS (sparse; 33 dense cited by retailers) | 7 W to 25 W configurable | Community YOLOv8n 640 batch 1, MAXN SUPER, TensorRT INT8: 286.2 FPS (3.49 ms GPU latency), FP16 225.3, FP32 119.5. Power mode and end-to-end scope vary between sources. NVIDIA official jetson-benchmarks YOLO figures not retrieved | not published for Orin Nano (no AEC-Q100 statement found) | Spec: PRIMARY, https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/ . Perf: SECONDARY, https://github.com/hokwangchoi/jetson-orin-nano-benchmarks |
| NVIDIA Jetson Orin NX 8 GB / 16 GB | 117 / 157 TOPS (sparse, per NVIDIA Jetson Orin page via secondary) | module 10 W to 40 W range not verified | not published here (no clean figure retrieved) | not published | SECONDARY (CNX Software citing NVIDIA), https://nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin |
| Ambarella CV22AQ / CV25 / CV5 | Ambarella does not publish TOPS openly (reseller statement) | CV5: under 2 W for 8K30 video (video, not AI) | No YOLO fps found | CV22AQ: AEC-Q100 qualified, -40 to +105 C; CV25AQ variant exists; CV5 not listed | CV22AQ: PRIMARY, https://www.ambarella.com/wp-content/uploads/Ambarella_CV22AQ_Product_Brief.pdf ; CV5: https://www.ambarella.com/wp-content/uploads/Ambarella_CV5_Product_Brief_20SEP2021.pdf |
| Sony IMX500 (in-sensor) | not published as TOPS; 8 MB shared for weights and feature maps, models of about 3 to 10 M weights | not published in sources found | 12.4 MP (4056x3040). MobileNet SSD about 10 ms including post-processing; NanoDet-Plus about 18 ms incl. post-processing. Q-PicoSAM2 (1.3 M params) segmentation 14.3 ms (SECONDARY, arXiv 2506.18807) | not published | VENDOR-BENCHMARK, https://www.edge-ai-vision.com/wp-content/uploads/2025/06/E3W08_Servi_Sony_2025.pdf (Sony deck E3W08) |

## C. Two networks per frame, tiled inference (published numbers)

| Item | Result | Label | Source |
|---|---|---|---|
| STM32N6 two models per frame or tiled | Not published. No ST figure for model-switch time, cascade, or tiled inference. ST shows a palm detector plus hand landmark demo running two NN models consecutively, but no timings found | not published | https://www.elektormagazine.com/files/attachment/60077 (ST deck, snippet only) |
| STM32N6 NPU to CPU hand-off | Project note: activations in npuRAM need a CPU cache invalidate before reads (cost per crossing not quantified); MoveNet 22 ms and YOLOv8n 32 ms as real-time examples | SECONDARY (student project page) | https://giacomocolosio02.github.io/stm32n6-docs/results_page.html |
| Hailo-8 context switch between two HEFs | About 5.64 ms (ResNet-50) and 4.93 ms (YOLOv8s) per switch, PCIe Gen3 x4, weights reloaded from host (community measurement, Hailo-10H thread title but Hailo-8 values per its text) | SECONDARY | https://community.hailo.ai/t/context-switching-latency-on-hailo-10h/19342 |
| Hailo-8L two networks, per-frame switch | About 1.5 ms HEF context switch (maker project, Pi 5) | SECONDARY | https://specpicks.com/reviews/raspberry-pi-5-ai-hat-real-time-vision-projects-2026 |
| Hailo model scheduler | Scheduler can start the next model's context before the last frame of the current one leaves, allowing overlap; batching reduces switch overhead at latency cost | SECONDARY (Hailo staff in community) | https://community.hailo.ai/t/inquiry-on-multiple-network-groups-and-multiple-networks-in-one-network-group/133 |
| Tiled high-resolution inference (any device) | No published FPS found for tiled detection on any listed device | not published | n/a |

## DERIVED: what fits 30 fps (33.3 ms) on the STM32N6, from Table 2 only

Rules: model-only time from the zoo must be at most 33.3 ms. This ignores ISP, resize, frame copy from PSRAM, NMS post-processing and any NPU/MCU hand-off, all of which add time (not published). Treat results within about 3 ms of the limit as marginal.

Fits (model-only):
- Detection: YOLOv8n 192 (16.3 ms), 256 (23.8), 320 (29.9, marginal); YOLO11n 256 (26.4); YOLO26n 256 (21.0); ST YOLOX-nano d033_w025 192 to 416 (6.6, 9.4, 13.3, 21.3); ST YOLOX-nano d050_w040 256 (20.1); ST YOLO-LC v1 192 to 256 (1.9 to 2.9); ST YOLOD v2 Tiny 192 (24.7) and person-model 256 (34.0, does not fit).
- Segmentation: DeepLabv3 MobileNetV2 256 (26.6). Instance seg YOLOv8n-seg 256 (32.2, marginal). Pose YOLOv8n-pose 256 (31.3, marginal).
- Depth: FastDepth 224 (24.5).

Does not fit (model-only above 33.3 ms):
- YOLOv8n 416 (54.7); ST YOLOX d100_w025 480 (35.8); ST YOLOD v2 Tiny 288 and 640; SSD MobileNetV2 300 (126 to 157); DeepLabv3 320 (40.9) and 416 (227.6); YOLOv8n-pose 320; YOLOv8n-seg 320; FastDepth 256 and 320.

Two networks per frame on STM32N6, sequential, no overlap, no switch cost (DERIVED sums):
- ST YOLOX-nano 192 (6.63) + DeepLabv3 256 (26.58) = 33.21 ms: marginal, no headroom.
- ST YOLOX-nano 256 (9.42) + DeepLabv3 256 (26.58) = 36.0 ms: does not fit.
- ST YOLOX-nano 256 (9.42) + FastDepth 224 (24.49) = 33.91 ms: does not fit.
- ST YOLOX-nano 256 (9.42) + YOLOv8n-pose 192 (21.33) = 30.75 ms: fits only without overhead.
- Detector plus a small classifier or second small detector (for example YOLOX-nano 256 + YOLO-LC v1 256 = 12.3 ms): fits.

Tiled inference on STM32N6 (DERIVED): 2x2 tiles at 256x256 cost 4x the per-tile time. With ST YOLOX-nano 256 that is 37.7 ms (does not fit); with ST YOLOX-nano 192 it is 26.5 ms (fits, no overhead); with YOLOv8n 192 it is 65.3 ms (does not fit); with YOLO-LC v1 256 it is 11.6 ms (fits). Two tiles with YOLOX-nano 256: 18.8 ms (fits).

Frame buffer (DERIVED): a 1080p YUV420 frame (3.11 MB) fits in the 4.2 MB SRAM only if the NPU activations are small; for the models above, internal RAM for activations ranges 270 KiB to 2.8 MiB, so a 1080p frame plus a 1.1 MiB+ model (YOLOX 320 and larger) will not fit. Crops from a full-resolution frame require the external PSRAM (32 MB on the DK), whose bandwidth is not published. Camera path limit: ISP 5 MP at 30 fps (SECONDARY) and H.264 1080p15 (PRIMARY), so 1080p30 H.264 is not supported by the encoder.

## DERIVED: other devices (from Table 3 only)

Fits 30 fps (throughput, batch 1, model-only, host-limited caveat applies):
- Hailo-8: YOLOv8n 640 (1036 FPS), YOLOv11n 640 (185), YOLOX-S 640 (385), DDRNet-23-slim 1024x2048 (38.1), STDC1 1024x1920 (57.6), DeepLabv3 MobileNetV2 513 (121). Two networks per frame fit with large margin if switching costs about 5 ms (YOLOv8n 640 about 1 ms + ResNet-class + 5.6 ms switch is well under 33 ms), subject to host PCIe.
- Hailo-8L: YOLOv8n 640 (201), YOLOv11n 640 (157), YOLOX-S 640 (109), DeepLabv3 MobileNetV2 513 (51.8), UNet MobileNetV2 256 (99.1).
- TI AM62A7: YOLOX-Nano 416 (8.69 ms), SSD-MobileNetV2 512 (14.51 ms), YOLOX-Small 640 (38.6 ms, does not fit). TDA4VE-Q1: all three listed fit (10.1 ms at YOLOX-Small 640).
- Jetson Orin Nano: community YOLOv8n 640 INT8 at 286 FPS fits (SECONDARY, MAXN SUPER power mode).
- Sony IMX500: MobileNet SSD about 10 ms and NanoDet-Plus about 18 ms incl. post-processing fit; PicoSAM2 14.3 ms fits (SECONDARY).

Does not fit or cannot be concluded:
- Hailo-8L at 1024x1920 or larger segmentation: pp_liteseg_b (6.98 FPS), bisenetv2 (8.81 FPS), fcn8 (19.6 FPS), stdc1 (14.7 FPS) do not reach 30 fps. Hailo-8: bisenetv2 (9.69 FPS), pp_liteseg_t (9.7 FPS), pp_liteseg_b (17.9 FPS) do not reach 30 fps.
- NXP i.MX 8M Plus: no vendor-published YOLO latency; community values (127 ms YOLOv7-tiny at 224, 223.5 ms YOLOv5 640) do not fit, but are SECONDARY and configuration-unclear.
- i.MX 95, RZ/V2H, RZ/V2L, Orin NX, Ambarella CV2x/CV5: no published model latency found, so no conclusion.

## Caveats

- ST zoo times exclude capture, ISP, resize, NMS and the NPU to MCU handoff. Real frame time on the N6 will be higher; measure on the DK.
- ST pages (st.com datasheet, wiki, product pages) timed out from this machine, so the datasheet DS14791 and RM0486 were not read directly. The ISP, CSI-2 and line-buffer values come from a third-party mirror of RM0486 and should be re-checked against the ST PDF before citing in the thesis. JPEG throughput and XSPI bandwidth remain unresolved (not published in sources reached).
- Hailo numbers are chip throughput on a PCIe Gen3 x4 host, not node-level latency on an embedded host; community measurement on a Pi 5 was about one third of the zoo value for YOLOv8n.
- Sparse vs dense TOPS differ for Jetson (67 vs about 33) and Renesas RZ/V2H (80 vs 8). TOPS are not comparable across vendors (NXP "eTOPS").
