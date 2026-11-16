# MCU-class and in-sensor AI for camera perception (automotive smart camera nodes)

Labelling: every number is SOURCED (from the cited page, not measured by us). "VENDOR" marks vendor claims or vendor-run benchmarks. Search snippets were thin for several items, so unverified items are listed under Gaps. No em dashes are used on purpose.

## 1. Published benchmarks (detection, segmentation, depth) on STM32N6, GAP9, MAX78000, Alif, IMX500, Himax

### Takeaway
An STM32N6-class NPU runs a YOLOv8n person detector at 192 to 416 px in about 16 to 55 ms (VENDOR), and GAP9/MAX78000 run much smaller custom detectors (tinyissimoYOLO, 88 to 112 px class) in 2 to 11 ms at hundreds of microjoules. The IMX500 runs MobileNet-SSD class detectors in about 10 to 18 ms on-sensor but with an ~8 MB shared model budget. I found no verified segmentation or depth benchmarks on these platforms from this research pass.

### Cited Findings
- STM32N6, YOLOv8n per-channel int8, COCO-Person, STM32N6570-DK, STEdgeAI Core 4.0.0 (VENDOR, ST model zoo): 192x192 = 16.33 ms (61.5 inf/s), AP 53.58 %, 270 KiB internal RAM; 256x256 = 23.83 ms (41.9 inf/s), AP 58.40 %, 624 KiB; 320x320 = 29.93 ms, AP 61.86 %, 758 KiB; 416x416 = 54.67 ms (18.3 inf/s), AP 64.79 %, 2068 KiB. Weights flash about 2.9 MB for all. Execution engine is "NPU/MCU" (post-processing on the CPU). The AP table has no board column. ST Microelectronics, "stm32ai-modelzoo: YOLOv8n README," GitHub. — [ST model zoo yolov8n README](https://raw.githubusercontent.com/STMicroelectronics/stm32ai-modelzoo/main/object_detection/yolov8n/README.md)
- A different YOLOv8n 256x256 figure of 35.6 ms (nominal configuration) appeared in a search summary of ST's own performance tables; I could not open that table. It conflicts with the 23.83 ms above, probably due to configuration/tool version/what is timed. Treat 24 to 36 ms as the range at 256x256. — [ST wiki, STM32Cube.AI model performances](https://wiki.st.com/stm32mcu/wiki/AI:STM32Cube.AI_model_performances) (not read directly, see Gaps)
- Ultralytics (VENDOR partner page) states YOLOv8n at 256x256 on STM32N6 reaches 34 fps, about 29 ms per inference. — [Ultralytics customer page](https://ultralytics.com/customers/embedded-vision-ai-with-ultralytics-yolo-and-stmicroelectronics-mcu)
- A Politecnico di Milano student document reports YOLOv8n-pose at 32 ms on STM32N6 with 87.9 % of operations offloaded to the NPU and 18 software epochs, attributed to head operations (NMS, reshape, transpose). Not peer reviewed; resolution not stated. — [Polimi STM32N6 docs](https://giacomocolosio02.github.io/stm32n6-docs/results_page.html)
- Reproducibility warning: an ST community thread reports a model-zoo head-landmarks model measured at 3.6 s versus about 20 ms in the README, i.e. setup errors (e.g. clocks, memory placement, running on MCU instead of NPU) can change latency by orders of magnitude. — [ST community thread](https://community.st.com/edge-ai-134/model-inference-on-stm32n6570-dk-much-slower-than-reported-3-6-s-vs-20-ms-158586)
- STM32N6 hardware: Cortex-M55 at 800 MHz, Neural-ART accelerator at 1 GHz (up to 600 GOPS per the article; TOPS conversion is ours), 4.2 MB RAM, integrated ISP, MIPI CSI-2, H.264 encoder, up to 125 C ambient, SESIP/PSA Level 3 (all VENDOR). — [The Robot Report](https://www.therobotreport.com/stmicroelectronics-boosts-ai-edge-npu-accelerated-microcontroller/)
- STM32N6 independent energy/latency method: P. Bartoli et al., "Benchmarking Energy and Latency in TinyML: A Novel Method for Resource-Constrained AI," arXiv:2505.15622, May 2025 (IJCNN 2025). Measures pre-inference, inference, post-inference with energy-delay product, high-performance vs low-power configuration, 1000 runs per model. Only the abstract was read: lowering core voltage and clock improves pre/post-processing efficiency without significantly affecting network execution. No numbers retrieved. — [arXiv:2505.15622](https://arxiv.org/abs/2505.15622)
- TinyissimoYOLO (Moosmann et al., IEEE Access 2024; arXiv:2307.05999): GAP9 accelerator 2.12 ms and 150 uJ per inference (lowest of platforms tested); a 112x112, 10-class version 3.2 ms and 245 uJ on GAP9; MAX78000 reached up to 180 fps at 196 uJ per inference (422k parameters, weights under 0.5 MB, conference version); GAP9 multi-core 11.3 ms at lowest latency and 490 uJ at the most efficient configuration (different configuration from the accelerator figure, so not directly comparable). Also evaluated STM32H7, STM32L4R9, Apollo4b with 8-bit QAT. Figures taken from abstracts/snippets. — [arXiv:2307.05999](https://arxiv.org/abs/2307.05999); [IEEE Access record (DOAJ)](https://doaj.org/article/6cd963c7576346b18d744e23c4094e9d)
- GAP9 SoC: 9-core RISC-V cluster plus NE16 accelerator, 15.6 GOPS DSP and 32.2 GMAC ML (the paper title says 150 GOPS and the body does not reconcile these), up to 370 MHz, 1.6 MB L2, 2 MB non-volatile memory. Detection numbers cited in that paper come from other works: 17 ms and 1.59 mJ (smallest acceptable YOLO) and 38 ms and 2.5 mJ (modified YOLOv5 on an earlier shield). Input size not stated. — [GAP9Shield, arXiv:2407.13706](https://arxiv.org/html/2407.13706v1)
- GAP9 SSDLite-MobileNetV3 gate detection: mAP 0.79, 6.8 frame/s within 33 mW (from a search summary of a PULP paper; paper not opened). — [search summary, see GAP9Shield and related PULP work](https://arxiv.org/pdf/2407.13706)
- Sony IMX500: MobileNet V1 3.1 ms on the logic chip (Sony claim, 2020); 8 MB budget shared across firmware, weights and working memory (about 8,388,480 bytes per Hackster); Sony 2025 slides give MobileNet-SSD about 10 ms and NanoDet-Plus about 18 ms including post-processing (VENDOR). Output 30 fps metadata, image and ROI output also available. — [Sony Europe press release](https://www.sony.eu/presscentre/sony-to-release-worlds-first-intelligent-vision-sensors-with-ai-processing-functionality); [Sony slides 2025 (Edge AI Vision)](https://www.edge-ai-vision.com/wp-content/uploads/2025/06/E3W08_Servi_Sony_2025.pdf); [Hackster hands-on](https://hackster.io/news/raspberry-pi-s-ai-eye-hands-on-with-the-raspberry-pi-ai-camera-module-383fb34afcf7)
- IMX500 third-party: Q-PicoSAM2 (a small SAM-style segmentation model) reportedly 14.3 ms on IMX500, with model size under 8 MB and limited ONNX operator support (only a search summary; paper not read). Only segmentation datapoint found. — [arXiv:2506.18807](https://web3.arxiv.org/pdf/2506.18807)
- Himax WE2 (Cortex-M55 + Ethos-U55): Himax repo trains YOLOv8n at 192x192 input, int8, Vela-compiled for Ethos-U55-64. A Seeed Grove Vision AI V2 review lists 33 ms inference and 0.35 W (board level, model unspecified; weak source). Arm claims 1 to 10 mW for vision models (VENDOR, generic). — [Himax YOLOv8_on_WE2 repo](https://github.yxlr123.workers.dev/HimaxWiseEyePlus/YOLOv8_on_WE2); [Arm Himax page](https://www.arm.com/company/success-library/made-possible/himax); [Hackster board comparison](https://hackster.io/limengdu0117/2024-mcu-ai-vision-boards-performance-comparison-998505)
- Alif Ensemble: E3 (Ethos-U55) YOLO-Fastest face model about 7.3 ms and 0.25 mJ per inference versus 657 ms on CPU only. For E4/E6/E8 (Ethos-U85) Alif claims object detection under 2 ms and classification under 8 ms with no model named (VENDOR). — [Alif whitepaper listing](https://alifsemi.com/whitepaper-category/artificial-intelligence); [Hackster on Alif benchmarks](https://www.hackster.io/news/alif-publishes-brief-benchmarks-for-its-gen-ai-at-the-edge-ensemble-e4-e6-and-e8-chip-families-d71af9958779)

### Inferences
- For a node with a 256x256 input, STM32N6 YOLOv8n at about 24 to 36 ms (roughly 28 to 40 fps) is a defensible ASSUMED planning figure; use the AP caveat that the 58 % AP is for a single class (person) on COCO.
- GAP9/MAX78000 detectors in the literature use much smaller inputs and fewer classes than YOLOv8n/COCO, so their energy advantage is not like for like with STM32N6.
- The IMX500 gives the lowest system latency (no external transfer of pixels) but the tightest model budget (8 MB total).

### Gaps
- ST's official STM32N6 table (latency, energy, power per model including MobileNet v2, TinyYOLOv2) could not be fetched (timeout); energy per inference for STM32N6 is not captured here.
- No verified segmentation or depth benchmarks on STM32N6, GAP9, MAX78000, Alif or Himax. TU Delft work on depth from 64x64 grayscale on MCUs was surfaced but not read ([TU Delft repository](https://repository.tudelft.nl/file/File_1866ba1f-8565-49ab-9424-c54158cc3441)).
- Himax and Alif E8 measured YOLO latency and power from primary sources not found.
- Bartoli et al. numeric results not read.
- FOMO (Edge Impulse) benchmarks not searched.

## 2. Patch-based / tiled inference and high-resolution handling under tight SRAM; ROI readout

### Takeaway
MCUNetV2 shows patch-based inference cuts peak SRAM 4 to 8x for about 3 to 17 % extra compute, enabling VOC detection under 256 to 512 kB, but this is for CPU-only MCUs (no NPU) and gives no absolute detection latency. I found no source on MCU camera ROI/crop-on-request.

### Cited Findings
- J. Lin, W.-M. Chen, H. Cai, C. Gan, S. Han, "MCUNetV2: Memory-Efficient Patch-based Inference for Tiny Deep Learning," NeurIPS 2021, arXiv:2110.15352. Peak memory reduced 4 to 8x (abstract); MobileNetV2 peak SRAM 1372 kB to 172 kB (8x); on-device STM32F746 (320 kB SRAM) measured 4 to 6x reduction; overhead 10 to 17 % without receptive-field redistribution, MbV2 overall +3 % with redistribution. — [arXiv HTML v2](https://arxiv.org/html/2110.15352v2)
- Detection, Pascal VOC, YOLOv3-based (Table 3): MCUNetV2-H7 438 kB peak SRAM, 343M MACs, 68.3 % mAP (+16.9 % over prior MCUNet at 466 kB, 51.4 %); MCUNetV2-M4 247 kB, 172M MACs, 64.6 % mAP. Input resolution for VOC not stated in the text I retrieved. — [arXiv HTML v2](https://arxiv.org/html/2110.15352v2)
- Face detection on WIDER FACE profiled at 640x480 RGB: MCUNetV2-S 0.11 GMACs, 672 kB peak memory, mAP 0.85/0.81/0.55 (easy/medium/hard); MCUNetV2-L 1.10 GMACs, 1.89 MB, 0.92/0.90/0.70. No detection latency reported. — [arXiv HTML v2](https://arxiv.org/html/2110.15352v2)
- Stated limitations: some networks have large latency overhead, measured SRAM exceeds analytic estimates due to buffers, low-bit/mixed precision left to future work. (The paper has no dedicated limitations section; this is inferred from text.) — [arXiv HTML v2](https://arxiv.org/html/2110.15352v2)
- STM32N6 itself scales memory with input size: YOLOv8n needs 270 KiB (192 px) up to 2068 KiB (416 px) of internal RAM, so 416 px approaches the limit of the 4.2 MB on-chip RAM budget while 256 px uses 624 KiB. — [ST model zoo yolov8n README](https://raw.githubusercontent.com/STMicroelectronics/stm32ai-modelzoo/main/object_detection/yolov8n/README.md)

### Inferences
- Resolution is the main lever: going 256 to 416 px roughly doubles latency (23.8 to 54.7 ms) and triples RAM. Tiling a larger frame into 256 px tiles on the N6 would scale latency roughly linearly with tile count (our inference, not measured).
- MCUNetV2 patching is aimed at SRAM-limited CPUs; on the N6 the NPU memory planner handles tensors differently, so patch-based gains there are not demonstrated in what I found.

### Gaps
- No source found on ROI readout or crop-on-request from MCU cameras (sensor windowing). Only the IMX500 datasheet-level "ROI output" mention was found ([Sony press release](https://www.sony.eu/presscentre/sony-to-release-worlds-first-intelligent-vision-sensors-with-ai-processing-functionality)).
- No NPU-specific tiling/patch papers for STM32N6/Ethos-U.

## 3. Demonstrations on vehicles and robots (nano-drones, mini-vehicles, in-cabin)

### Takeaway
The strongest peer-reviewed demonstrations are nano-drones (PULP-Dronet on GAP8, GAP9 detectors) and mini-cars; automotive in-cabin MCU demos are mostly vendor case studies. No ADAS-grade MCU camera perception paper was found.

### Cited Findings
- D. Palossi et al., "A 64-mW DNN-based Visual Navigation Engine for Autonomous Nano-Drones," IEEE Internet of Things Journal, vol. 6, no. 5, pp. 8357-8371, 2019 (arXiv:1805.01831). GAP8-based PULP-Shield on Crazyflie 2.0 (27 g); DroNet CNN up to 18 fps; below 284 mW peak, 64 mW in the most efficient configuration. The page indexing gave volume 6(5), 2019/2020 (check year at citation time). — [arXiv:1805.01831](https://arxiv.org/pdf/1805.01831v2)
- GAP9Shield (ETH/UniBo), Crazyflie module with camera and ToF ranging; object detection, localization and mapping within about 100 mW; NanoSLAM under 250 ms at 87.9 mW; camera power 80 mW (QVGA 15 fps) to 120 mW (VGA 45 fps); WiFi 8 to 12 Mbit/s at about 250 mW. Prototype; YOLO latency quoted as 17 ms in the body and 18 to 250 ms in the introduction. European Robotics Forum 2024. — [arXiv:2407.13706](https://arxiv.org/html/2407.13706v1)
- Niculescu et al. 2021 deployed PULP-Dronet on Crazyflie 2.1 with 8-bit quantization and GAPflow. — [PULP-Dronet search summary](https://arxiv.org/pdf/1905.04166)
- Mini-vehicles: tinyCNNs with a linear camera on NXP K64F, GAP8 added to meet latency (Sensors 2021, MDPI 21(4):1339); DeepPicarMicro (Univ. of Kansas) for car control on tiny MCUs. Both from search summaries only. — [Sensors 2021](https://mdpi.com/1424-8220/21/4/1339); [DeepPicarMicro](https://ittc.ku.edu/~heechul/papers/DeepPicarMicro-rtcsa2022-camera.pdf)
- In-cabin: Autotrak built a fleet driver-monitoring camera on STM32N6 using the on-chip ISP and on-device gesture classification (VENDOR case study). Nota AI claims 10 to 50 FPS driver monitoring on Renesas RA8D1/RA8P1 MCUs (VENDOR). OmniVision OAX8000 with Cipia is a dedicated automotive ASIC, not an MCU. — [ST Autotrak case study](https://www.st.com/content/st_com/en/st-edge-ai-suite/case-studies/how-autotrak-enhances-in-cabin-monitoring-with-cost-effective-edge-ai.html); [Renesas/Nota](https://www.renesas.com/en/products/microcontrollers-microprocessors/rz-mpus/rz-partner-solutions/nota-dms); [AI Online](https://www.ai-online.com/2021/01/cipia-and-omnivision-partner-to-bring-industrys-first-mass-market-driver-monitoring-solution)

### Inferences
- Demonstrations are at low speed and low risk (indoor drones, small cars, in-cabin). Positioning a thesis around near-field, low-speed or redundancy roles is on firmer ground than claiming forward-ADAS replacement.

### Gaps
- No peer-reviewed paper found on MCU+NPU in-cabin monitoring or parking/near-field sensing.
- Palossi paper details (year, "6 fps" figure often quoted) not verified; I found 18 fps in the summary and no 6 fps source.

## 4. In-sensor computing for automotive; distributed tiny perception networks

### Takeaway
IMX500/IMX501 exist with metadata output but are marketed to retail/industrial; Sony's automotive sensor found (ISX038) does dual RAW/YUV ISP output, not AI. I found no academic work on networks of many tiny-MCU cameras for vehicle perception, so this is an open gap supporting the thesis question.

### Cited Findings
- Sony IMX500/IMX501 announced 2020 as first image sensors with on-chip AI; target markets retail and industrial; metadata output reduces data volume; user models can be written to embedded memory. — [Sony Europe](https://www.sony.eu/presscentre/sony-to-release-worlds-first-intelligent-vision-sensors-with-ai-processing-functionality); [eeNews Europe](https://www.eenewseurope.com/en/intelligent-vision-sensors-have-ai-processing-functionality/)
- Sony ISX038 (Oct 2024): 8.39 MP, 30 fps dual RAW + YUV, AEC-Q100 Grade 2, compatible with Mobileye EyeQ6; ISP on logic chip, no AI inference claimed in found sources (VENDOR). — [Sony press release](https://sony.mediaroom.com/2024-10-03-Sony-Semiconductor-Solutions-to-Release-the-Industrys-First-CMOS-Image-Sensor-for-Automotive-Cameras-That-Can-Simultaneously-Process-and-Output-RAW-and-YUV-Images)
- Distributed MCU inference: a WoWMoM 2026 paper on split CNN inference across networked MCUs was mentioned only via a LinkedIn post (unverified). LCV2I (arXiv:2502.17039) is collaborative perception with low-resolution LiDAR on normal vehicle compute, not MCUs. — [LCV2I](https://arxiv.org/pdf/2502.17039)

### Inferences
- The many-cheap-nodes premise has no direct academic precedent in what I found; nearest neighbours are nano-drone systems (single node) and collaborative perception (powerful nodes).

### Gaps
- No automotive AI-on-sensor product with on-die NN found (Sony IMX500 family is non-automotive in sources found). Whether IMX500 has an automotive-grade variant is unverified.
- Academic distributed tiny-perception networks: nothing verified; WoWMoM 2026 paper needs primary source.

## 5. Interfaces for shipping results (CAN-FD, 10BASE-T1S, Ethernet); ROI on request

### Takeaway
Detection metadata (hundreds of bytes per frame) fits easily in CAN-FD or 10BASE-T1S; crops or video need far more. No work found on MCU cameras sending ROIs on request.

### Cited Findings
- 10BASE-T1S 10 Mbit/s, up to 1500 byte payload, multidrop up to 8 nodes on one line, supports TSN; CAN FD 1 to 5 Mbit/s with 64 byte payload; classic CAN 2 Mbit/s as quoted. — [Avnet](https://www.avnet.com/americas/resources/article/will-ethernet-cancel-can/); [TI](https://ti.com/lit/pdf/ssztd02); [eeNews Europe](https://www.eenewseurope.com/en/why-10base-t1s-is-the-missing-ethernet-link-for-automotive-communications/)
- TI notes a radar sensor typically generates 0.1 to 15 Mbps and recommends reserving higher speeds for aggregated camera data from zonal modules. — [TI sprpen9](https://www.ti.com/lit/pdf/sprpen9)
- IMX500 supports metadata plus optional image/ROI output modes (VENDOR). — [Sony Europe](https://www.sony.eu/presscentre/sony-to-release-worlds-first-intelligent-vision-sensors-with-ai-processing-functionality)

### Inferences
- Per-node share on a 10BASE-T1S 8-node bus is at most about 1.25 Mbit/s if shared evenly (our arithmetic, ASSUMED even share, before protocol overhead). A thumbnail crop on request is feasible but continuous video is not.

### Gaps
- No paper on on-request ROI/crop transfer from an MCU camera.
- STM32N6 Ethernet/CAN-FD peripheral specifics not retrieved.

## 6. Limits: functional safety, temperature/qualification, quantization, OTA

### Takeaway
Standards for AI safety exist (ISO/PAS 8800:2024) but do not prescribe how an MCU NPU achieves an ASIL; STM32N6 is documented to 125 C ambient with security certification but I found no ASIL or AEC-Q100 claim for it. Quantization and OTA evidence is weak in this pass.

### Cited Findings
- ISO/PAS 8800 (first published Dec 2024) covers AI systems and AI models; ISO 26262 covers the item and non-AI elements. It does not define how such systems reach a given ASIL (secondary sources). — [arXiv:2509.03270](https://arxiv.org/pdf/2509.03270v1); [Perforce summary](https://www.perforce.com/blog/sca/iso-pas-8800); [CARIAD](https://cariad.technology/de/en/news/stories/safety-integrity-machine-learning-automotive.html)
- STM32N6: up to 125 C ambient, SESIP L3 and PSA L3 (VENDOR); no ASIL/AEC-Q100 statement in the source. — [The Robot Report](https://www.therobotreport.com/stmicroelectronics-boosts-ai-edge-npu-accelerated-microcontroller/)
- Sony ISX038 is AEC-Q100 Grade 2 (sensor only, not an MCU). — [Sony press release](https://sony.mediaroom.com/2024-10-03-Sony-Semiconductor-Solutions-to-Release-the-Industrys-First-CMOS-Image-Sensor-for-Automotive-Cameras-That-Can-Simultaneously-Process-and-Output-RAW-and-YUV-Images)
- Quantization: MCUNetV2 leaves lower-bit and mixed precision to future work; ST per-channel int8 YOLOv8n AP drops are not given against a float baseline in retrieved material. TinyissimoYOLO uses 8-bit QAT. — [arXiv:2110.15352](https://arxiv.org/html/2110.15352v2); [arXiv:2307.05999](https://arxiv.org/abs/2307.05999)
- Model update: IMX500 lets users write models to embedded memory (swappable models), constrained by the 8 MB budget. — [Sony Europe](https://www.sony.eu/presscentre/sony-to-release-worlds-first-intelligent-vision-sensors-with-ai-processing-functionality)
- Measurement trap: published latency may exclude CPU post-processing or camera pipeline; ST community example of 3.6 s vs 20 ms. — [ST community thread](https://community.st.com/edge-ai-134/model-inference-on-stm32n6570-dk-much-slower-than-reported-3-6-s-vs-20-ms-158586)

### Inferences
- A thesis should position the N6-class node as a QM/ASIL-A-at-best research prototype with a safety argument at the system level (redundancy across many nodes), not as an ASIL-certified perception element (our reading; not sourced).

### Gaps
- No source on STM32N6 AEC-Q100 grade, ASIL certification or NPU safety manual.
- No source on OTA model update for MCU NPUs (STM32N6 external flash / secure boot update flow).
- Quantization accuracy loss (float vs int8) per platform not retrieved.
- Temperature effects on NPU performance (throttling, sensor noise at 105 C+) not found.
