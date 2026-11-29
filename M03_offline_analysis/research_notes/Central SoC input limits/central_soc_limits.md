# Central SoC input and compute limits (primary-source notes)

Accessed: 2026-11-16. Labels: PRIMARY = vendor datasheet / TRM / product brief / vendor web page; SECONDARY = third-party page or press; DERIVED = my arithmetic from a PRIMARY number (flagged). "not published" = not found in a primary document I could read. Each cell carries a source key (see Sources at the end).

Coverage: full primary data for Jetson AGX Orin, Jetson Thor, DRIVE AGX Orin/Thor (platform briefs), TI TDA4VM and TDA4VH. Thin primary data for Renesas V4H, Mobileye EyeQ6H, Qualcomm Ride, Ambarella CV3-AD685 (marketing pages only; no public datasheet).

## 1. Camera input (MIPI CSI-2, virtual channels, serializer links)

| Chip | CSI-2 ports | Lanes | Max rate per lane | Total CSI bandwidth | VC / max streams | GMSL / FPD-Link | Label, source |
|---|---|---|---|---|---|---|---|
| Jetson AGX Orin 64GB / 32GB | up to 6 CSI-2 v3.0 ports concurrently (4 x4 bricks) | 16 D-PHY lanes or 16 C-PHY trios | D-PHY 2.5 Gbps; C-PHY 4.5 GSym/s (10.25 Gbps) per trio | D-PHY 40 Gbps; C-PHY 164 Gbps | 16 VCs per CSI link; up to 6 x1, 6 x2 or 4 x4 deserializer ports | external deserializers | PRIMARY [S1] sec 1, 5.16 |
| Jetson Thor T5000 / T4000 | 16 lanes MIPI CSI-2 (port count not stated) | 16 | D-PHY 2.1 (40 Gbps total), C-PHY 2.1 (10.25 Gbps) | D-PHY 40 Gbps | "up to 6 cameras through 16x lanes", "up to 32 cameras using Virtual Channels", up to 20 cameras via HSB (Ethernet) | HSB over 25GbE (devkit QSFP 4x25 GbE) | PRIMARY [S2] |
| DRIVE AGX Orin devkit (Orin-X) | not published (same SoC family as JAO) | not published | not published | "~90 Gb/s" camera bandwidth over 16 GMSL ports (web page, snippet only) | 16 camera inputs | 16x GMSL 1/2 (MATE-AX) | PRIMARY [S3]; 90 Gb/s [S4] snippet |
| DRIVE AGX Thor devkit | not published | not published | not published | not published | not published | 3x GMSL2 MAX96724 + 1x GMSL2 MAX96712 + 1x GMSL3 MAX96792 (brief text ambiguous on port count); NVIDIA web snippet: 16x GMSL2 + 2x GMSL3 | PRIMARY [S5]; count [S4] snippet |
| TI TDA4VM (J721E) | 2 x CSI2.0 4L RX (+1 x 4L TX) | 8 RX | 2.5 Gbps | 20 Gbps | "supports 8 sensors with de-serializer hubs" | external FPD-Link/GMSL deserializers | PRIMARY [S6] p.1; [S7] sec 2.1 |
| TI TDA4VH / TDA4AH (J784S4) | 3 x CSI2.0 4L RX (+2 x 4L TX); MIPI CSI 1.3 + D-PHY 1.2 | 12 RX | up to 2.5 Gbps | 30 Gbps (DERIVED 12 x 2.5) | not published in datasheet | external deserializers | PRIMARY [S8] p.1 |
| Renesas R-Car V4H | MIPI-CSI2 present; count not stated (White Hawk board exposes 2 CSI2 channels) | not published | not published | not published | not published | not published | PRIMARY [S9] |
| Mobileye EyeQ6 High | not published | not published | not published | not published | "up to 11 sensors, cameras plus radars" (press, Jan 2026) | not published | SECONDARY [S10] |
| Qualcomm Snapdragon Ride Elite | not published | not published | not published | not published | "up to 20 high-resolution cameras", 40+ multimodal sensors | not published | PRIMARY [S11] |
| Qualcomm SA8650P / SA8775P | not published (no brief retrieved); Ride SX 4.0 board page: 4 MIPI-CSI, D-PHY or C-PHY, Spectra 690 ISP | - | - | - | - | - | SECONDARY [S12] snippet |
| Ambarella CV3-AD685 | not published | not published | not published | not published | "up to 12 physical or 20 virtual cameras" (press) | not published | SECONDARY [S13] |

## 2. ISP throughput and ISP-processed streams

| Chip | ISP throughput | Max ISP streams | Label, source |
|---|---|---|---|
| Jetson AGX Orin 64GB / 32GB | up to 1.85 GPix/s, HDR | not stated beyond 6 CSI ports | PRIMARY [S1] sec 1 |
| Jetson Thor | not published (module datasheet lists no ISP figure) | not published | PRIMARY [S2] (absence) |
| DRIVE AGX Orin | 1.85 GPix/s (vendor page, snippet) | not published | PRIMARY [S4] snippet |
| DRIVE AGX Thor | not published | not published | PRIMARY [S5] (absence) |
| TI TDA4VM | VISS 1 pixel/cycle at 720 MHz = 720 Mpix/s theoretical (VPAC, time-multiplexed) | reference use case 8x 2MP@30 fps = 480 MP/s; practical share about 70 to 75% of theoretical per TI forum posts | PRIMARY [S7] sec 3, Fig 4-2; practical share SECONDARY [S14] |
| TI TDA4VH / TDA4AH | two VPACs with ISP; MP/s not in datasheet | not published | PRIMARY [S8] (absence) |
| Renesas R-Car V4H | ISP with parallel machine and human vision paths; MP/s not published | not published | PRIMARY [S9] |
| Mobileye EyeQ6H | dedicated ISP; MP/s not published | not published | PRIMARY [S10b] |
| Qualcomm Ride Elite | "advanced ISP", not quantified | not published | PRIMARY [S11] |
| Ambarella CV3-AD685 | on-chip HDR ISP, not quantified | not published | PRIMARY [S15] |

## 3. DRAM type and bandwidth

| Chip | DRAM | Bandwidth | Label, source |
|---|---|---|---|
| Jetson AGX Orin 64GB / 32GB | 256-bit LPDDR5 (64 / 32 GB) | up to 204.8 GB/s (single figure for series) | PRIMARY [S1] |
| Jetson Thor T5000 (128 GB) / T4000 (64 GB) | 256-bit LPDDR5X | 273 GB/s | PRIMARY [S2] |
| DRIVE AGX Orin devkit | 32 GB LPDDR5 at 3200 MHz | up to 200 GB/s | PRIMARY [S3] |
| DRIVE AGX Thor devkit | 64 GB LPDDR5X at 4266 MHz | 273 GB/s | PRIMARY [S5] |
| TI TDA4VM | LPDDR4, 32-bit, inline ECC, up to 4266 MT/s | not stated; 17.1 GB/s DERIVED (4266 MT/s x 4 B) | PRIMARY [S6] |
| TI TDA4VH / TDA4AH | LPDDR4, up to 4 x 32-bit, 4266 MT/s | up to 68 GB/s | PRIMARY [S8] |
| Renesas R-Car V4H | 64-bit LPDDR5 (block diagram) | not published | PRIMARY [S9] |
| Mobileye EyeQ6H | not published | not published | - |
| Qualcomm SA8650P / SA8775P / Ride Elite | not published (Ride SX 4.0 board: 3 x 12 GB LPDDR5) | not published | SECONDARY [S12] |
| Ambarella CV3-AD685 | not published | not published | - |

## 4. AI performance and accelerators

| Chip | Peak AI | Precision / sparsity | Accelerators | Label, source |
|---|---|---|---|---|
| Jetson AGX Orin 64GB | up to 275 TOPS | INT8, sparse | Ampere GPU 170 + 2x DLA 105 sparse INT8 TOPS, PVA | PRIMARY [S1] |
| Jetson AGX Orin 32GB | up to 200 TOPS | INT8, sparse | GPU 108 + DLA 98 sparse INT8 TOPS (as listed in sheet) | PRIMARY [S1] |
| Jetson Thor T5000 | 2070 TFLOPS | FP4, sparse | Blackwell GPU 2560 cores, 96 5th-gen TC, PVA v3 | PRIMARY [S2] |
| Jetson Thor T4000 | 1200 TFLOPS | FP4, sparse | 1536-core Blackwell GPU, PVA v3 | PRIMARY [S2] |
| DRIVE AGX Orin | 254 INT8 TOPS | INT8 (sparse/dense not stated) | GPU 167 + 2x DLA 87 INT8 TOPS, PVA, OFA | PRIMARY [S3] |
| DRIVE AGX Thor | 1000 INT8 TOPS; 2000 FP4 FLOPS | INT8 / FP4 (sparse/dense not stated) | Blackwell GPU, Neoverse V3AE CPU | PRIMARY [S5] |
| TI TDA4VM | 8 TOPS | INT8 (dense not stated) | MMA 8 TOPS at 1.0 GHz, C7x 256 GOPS, 2x A72 | PRIMARY [S6] |
| TI TDA4VH / TDA4AH | up to 32 TOPS | INT8 | up to 4x MMAv2 + 4x C7x, 8x A72 | PRIMARY [S8] |
| Renesas R-Car V4H | 34 TOPS | precision, sparsity not stated | DL + CV accelerators, 4x A76, GPU 150 GFLOPS | PRIMARY [S9] |
| Mobileye EyeQ6 High | 34 DL TOPS | int8 | 7 nm | PRIMARY [S10b] |
| Qualcomm SA8650P / SA8775P | not published; Ride family 10 to over 700 TOPS | n/a | Hexagon NPU | SECONDARY [S12] |
| Qualcomm Ride Elite | not published in brief | n/a | Oryon CPU, Adreno GPU, NPU | PRIMARY [S11] |
| Ambarella CV3-AD685 | 500 eTOPS (press; vendor-defined equivalent) | not stated | CVflow, "20x CV2 NN" | SECONDARY [S13]; 20x PRIMARY [S15] |

## 5. Power

| Chip | Typical / max | Label, source |
|---|---|---|
| Jetson AGX Orin 64GB | module modes 15 / 30 / 50 W, up to 60 W | PRIMARY [S1] |
| Jetson AGX Orin 32GB | 15 / 30 / 40 W | PRIMARY [S1] |
| Jetson Thor T5000 / T4000 | 40 to 130 W / 40 to 70 W | PRIMARY [S2] |
| DRIVE AGX Orin devkit | up to 200 W (system) | PRIMARY [S3] |
| DRIVE AGX Thor devkit | up to 350 W (system) | PRIMARY [S5] |
| TDA4VM, TDA4VH | not published in datasheet pages read (TI power estimation tool is separate) | PRIMARY [S6], [S8] |
| R-Car V4H | not published (marketing claim 16 TOPS/W; implies about 2 W for 34 TOPS, DERIVED, treat with caution) | PRIMARY [S9] |
| EyeQ6H, Qualcomm, Ambarella | not published | - |

## 6. Automotive qualification and safety

| Chip | AEC-Q100 | ASIL | Label, source |
|---|---|---|---|
| Jetson AGX Orin module | not stated (industrial variant, environmental screening only) | none claimed | PRIMARY [S1] |
| DRIVE AGX Orin | not stated in brief | ISO 26262 ASIL-B chip, ASIL-D systematic; ASIL-D safety island (4 R52 lock-step pairs) | PRIMARY [S3] |
| DRIVE AGX Thor | "auto-grade silicon", grade not stated | not stated in text read | PRIMARY [S5] |
| TDA4VM / TDA4VH | AEC-Q100 on part numbers ending in Q1 (grade level not in feature list) | systematic ASIL D; hardware ASIL D (MCU domain), ASIL B (main domain); TUV SUD certified | PRIMARY [S6], [S8] |
| R-Car V4H | not stated | ASIL B/D metrics for most of chain; ASIL-D systematic; 3x R52 lockstep | PRIMARY [S9] |
| Qualcomm Ride Elite | not stated | ASIL-D systems with safety island | PRIMARY [S11] |
| Ambarella CV3-AD685 | not stated | ASIL-B chip level, ASIL-D safety island | PRIMARY [S15] |
| EyeQ6H | not published | not published | - |

## 7. Example production camera sensors

| Sensor | Resolution | Frame rate | Interface / bit depth | Label, source |
|---|---|---|---|---|
| Sony IMX728 | 8.39 MP effective (about 3856 x 2176), 1/1.7 inch | 30 fps in automotive modules; one distributor lists 40 fps at 10-bit | MIPI CSI-2 | SECONDARY [S16] (Sony press release names 8.39 MP; fps from third-party pages; Sony datasheet not retrieved) |
| onsemi AR0820AT | 8.3 MP, 3840 x 2160 output (3848 x 2168 active array), 2.1 um pixel | up to 40 fps | MIPI 4-lane, RAW12 up to RAW24 HDR, ASIL-B fault detection | SECONDARY [S17] (TI reference design text; onsemi page confirms "8.3 MP, 1/2-inch"; onsemi datasheet not read) |
| Example load (DERIVED) | 8.3 MP x 30 fps = 249 MP/s per camera; at 12 bit = 3.0 Gbps raw; at 40 fps = 332 MP/s, 4.0 Gbps | - | ignores blanking and VC overhead | arithmetic |

DERIVED sanity checks: Orin ISP 1.85 GPix/s equals about 7 such 8.3 MP / 30 fps cameras by ISP alone (7.4 by arithmetic), but 40 Gbps D-PHY allows about 13 at 3 Gbps, so the ISP is the tighter limit. TDA4VM VISS 720 MP/s equals about 2.9 such cameras (practical share lower). Not vendor claims.

## Gaps (not found in primary form)

- Jetson Thor / DRIVE Thor: ISP throughput, per-port CSI limits (Thor TRM is login gated).
- TDA4VM / TDA4VH: VPAC MP/s in the TRM, power from TI power estimation tool.
- R-Car V4H hardware user manual: CSI-2 port and lane count, ISP MP/s, LPDDR rate.
- EyeQ6H, Qualcomm SA8650P/SA8775P, Ambarella CV3-AD685: NDA product briefs only.
- Sony IMX728 and onsemi AR0820AT datasheets (portal gated): verify fps and bit depth before citing.
- Items marked "snippet" were read only through search result summaries; re-verify before citing.

## Sources (accessed 2026-11-16)

- [S1] NVIDIA, Jetson AGX Orin Series Data Sheet, DS-10662-001 v1.5 (24 May 2023). https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/5380/Jetson_AGX_Orin_Series_Data_Sheet_DS-10662-001_v1.5.pdf
- [S2] NVIDIA, Jetson Thor Module Datasheet (Jan 2026, 4767587), https://dam-cdn.nvd.orangelogic.com/AssetLink/x20v2h2y15uh0ne54rpb73xh4x7s0m1s.pdf ; and Jetson AGX Thor Developer Kit Datasheet (Sep 2025, 4234001), mirror https://cdn.compacttool.ru/downloads/robotics-and-edge-ai-datasheet-jetson-thor-devkit-us-web.pdf
- [S3] NVIDIA, DRIVE AGX Orin Development Platform for Developers (Oct 2025). https://developer.download.nvidia.com/drive/docs/nvidia-drive-agx-orin-platform-for-developers.pdf
- [S4] NVIDIA DRIVE AGX and Hyperion pages (ISP 1.85 GPix/s, 90 Gb/s, Thor 16x GMSL2 + 2x GMSL3). https://developer.nvidia.com/drive/agx , https://developer.nvidia.com/drive/hyperion (snippet only)
- [S5] NVIDIA, DRIVE AGX Thor Development Platform for Developers (Dec 2025). https://developer.download.nvidia.com/drive/docs/nvidia-drive-agx-thor-platform-for-developers.pdf
- [S6] TI, TDA4VM-Q1 / TDA4VM datasheet SPRSP36L (Sep 2021, rev Jun 2026). https://www.ti.com/lit/ds/symlink/tda4vm.pdf
- [S7] TI, Jacinto 7 Camera Capture and Imaging Subsystem, SPRACX9 (Jul 2021). https://www.ti.com/lit/pdf/spracx9
- [S8] TI, TDA4VH-Q1 / TDA4AH-Q1 / TDA4VP-Q1 / TDA4AP-Q1 datasheet SPRSP79D (Feb 2023, rev Aug 2026). https://www.ti.com/lit/ds/symlink/tda4vh-q1.pdf
- [S9] Renesas, R-Car V4H product brief R33PF0010ED0100 (2022.05). https://www.renesas.com/en/document/fly/renesas-r-car-v4h?r=1594426 ; page https://www.renesas.com/en/products/r-car-v4h
- [S10] Press report (Jan 2026) of up to 11 sensors per EyeQ6H, found via search; URL not retained, re-verify. [S10b] Mobileye, https://www.mobileye.com/technology/eyeq-chip/ and https://www.mobileye.com/blog/eyeq6-system-on-chip/
- [S11] Qualcomm, Snapdragon Cockpit Elite and Ride Elite product brief. https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Snapdragon-Cockpit-Elite-Snapdragon-Ride-Elite-Product-Brief.pdf
- [S12] Lantronix Ride SX 4.0 page https://www.lantronix.com/products/ride-sx-4-0-automotive-development-platform ; Qualcomm 2021 release https://www.qualcomm.com/news/releases/2021/01/26/qualcomm-announces-expansion-scalable-snapdragon-ride-platform-portfolio
- [S13] eeNews Europe, CV3-AD685. https://www.eenewseurope.com/en/soc-integrates-high-res-image-and-radar-processing-delivers-500-etops/
- [S14] TI E2E forum, VPAC/VISS camera limits. https://e2e.ti.com/support/processors-group/processors/f/processors-forum/1183941/tda4vm-q1-question-about-the-number-of-cameras-support-in-tda4vm (snippet only)
- [S15] Ambarella, CV3-AD685 press release (5 Jan 2023). https://www.ambarella.com/news/ambarella-expands-cv3-family-of-automotive-ai-domain-controllers-with-new-cv3-ad685/
- [S16] Leopard Imaging https://leopardimaging.com/product/automotive-cameras/cameras-by-interface/maxim-gmsl-3-cameras/li-imx728-gmsl3-070h/ ; Commonlands https://commonlands.com/pages/image-sensors/imx728
- [S17] onsemi https://www.onsemi.com/products/sensors/image-sensors/AR0820AT ; TI TIDUF05 https://ti.com/document-viewer/lit/html/TIDUF05/GUID-5CAE2B19-086D-4352-AEC3-F7F9B6C51279
