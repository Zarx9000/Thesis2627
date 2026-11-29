# Edge-processing smart sensors versus centralized "satellite" raw-data architectures in automotive

Scope note: about 17 tool calls were used. Coverage is partial. Several requested vendors (Qualcomm, Ambarella, NXP, Infineon, Bosch, Continental) were not researched directly; Infineon appears only through a quoted analyst panel. Items I could not verify are listed under Gaps. Labels: SOURCED = taken from a page or PDF I read; VENDOR = vendor marketing (biased); SECONDARY = aggregator or search summary only, not verified at the primary source.

## (a) Why industry moved to centralized raw-data fusion

### Takeaway
Vendors (TI, Aptiv, NVIDIA, Renesas) give the same four reasons: better fusion decisions from low-level data, OTA/software-defined updatability, fewer ECUs/cables/cost, and simpler sensor heads. All are VENDOR claims. I found no independent measured evidence that raw fusion is more accurate than object-level fusion; the one quantitative comparison found (preprint) is a model, not a measurement. An analyst panel in 2021 shows the field was not settled.

### Cited Findings
- TI, Jan 2024 (VENDOR): the "typical architecture today is edge architecture", where radars stream processed object data over CAN or 100 Mb Ethernet; it is "giving way to satellite architectures" where sensor heads stream range-FFT data over 1 Gb Ethernet to a central ECU. Claimed benefits: effective fusion ("more accurate decision-making", brain/two-eyes analogy), scalability and modularity (change coverage by changing sensor count), "simplified satellite sensors and differentiation through software", and OTA updates. TI's AWR2544 is a radar-on-chip built for satellite use with 1 Gbps Ethernet and ASIL-B capability. No numbers are given for the accuracy gain. M. Arora, "Are you ready for the emerging automotive radar satellite architecture?," Texas Instruments Tech. Article SSZTCU7, Jan. 2024. [TI](https://www.ti.com/lit/SSZTCU7)
- NVIDIA Thor launch coverage, Sept 2022 (VENDOR via trade press): reasons given are consolidating the 100+ ECUs in a typical vehicle, "We can do sensor fusion directly instead of relying on any intermediary" (D. Shapiro), lower cost, cabling, weight and energy, fewer connectors, and one software update delivering features across functions. Thor is designed for ASIL-D, and can be partitioned into domains running several OSes. [Electronic Design](https://www.electronicdesign.com/markets/automotive/article/21251026/electronic-design-thor-soc-ups-processing-power-for-future-avs)
- NVIDIA DRIVE Hyperion page (VENDOR, retrieved 2026): "dual NVIDIA DRIVE AGX Thor" SoCs, "Software-defined and OTA-capable", higher autonomy "through software and over-the-air updates rather than new hardware", "Redundant compute, sensors, and functional safety mechanisms" to ASIL-D. Page gives no camera count or TOPS. [NVIDIA](https://www.nvidia.com/en-us/self-driving-cars/in-vehicle-computing/)
- Aptiv (VENDOR, undated page): with the satellite approach low-level sensor data is fused in the domain controller; smart sensors limit decisions to what each sensor sees; latency drops because the controller does not wait for sensor-side processing. [Aptiv](https://www.aptiv.com/insights/article/what-is-sensor-fusion) (found via search summary; not fetched in full, SECONDARY).
- Renesas (VENDOR, undated blog): smart radar sends processed objects over CAN to a domain controller; satellite radar does limited processing (range FFT) and sends over Gb Ethernet; expects both to coexist for some years. [Renesas](https://renesas.com/blogs/radar-architecture-how-connect-different-radar-sensors) (search summary, SECONDARY).
- B. Moyer, "Competing Auto Sensor Fusion Approaches," Semiconductor Engineering, 7 Oct 2021 (SOURCED, trade press, independent of any single vendor but quoting vendor staff): no consensus. Arguments for centralizing: best decisions from raw data (a "persistent belief"), Tesla routes all camera/ultrasonic/radar feeds to one central processor (T. Kouthon, Rambus), cleaner software and fewer ECUs to flash and simpler OTA (R. Schweiger, Cadence; Kouthon), and today's smart modules are a transitional stage. Arguments against going fully central: raw streaming would need over 10 Gbps versus 1 Gbps automotive Ethernet (D. Fritz, Siemens EDA, 2021, an Ethernet-limit claim now outdated by multi-gig Ethernet and SerDes, see (d)); moving some computation to the edge cut network bandwidth by about 40% (Fritz); zonal controllers pre-process data and a zonal controller cannot hold full AI performance without making silicon large and costly (Schweiger); zones help manage complexity (V. Patel, Infineon); a single central processor concentrates reliability risk (J. Swanson, Synopsys); compressing or pre-processing raw data loses information; most fusion in 2021 was still object-level (W. Tu, Xilinx). The article gives no power or latency numbers. [Semiconductor Engineering](https://semiengineering.com/competing-auto-sensor-fusion-approaches)
- Mobileye (VENDOR, 2024-2026 press): a single EyeQ6H is a centralized processor for "Surround ADAS", handling up to 11 sensors (cameras and radar); Counterpoint estimates the system at $700-$800 per vehicle. Mobileye's "True Redundancy" (April 2022 coverage) uses two independent full-world-model subsystems (camera-only, and radar plus lidar). I found no Mobileye statement explicitly contrasting central versus smart cameras. [Counterpoint](https://counterpointresearch.com/default.htm/insights/mobileyes-surround-adas-democratizing-automated-driving), [Mobileye](https://www.mobileye.com/technology/true-redundancy/) (search summaries, SECONDARY).
- A Sept 2026 preprint (preprints.org, not peer reviewed) models radar satellite vs edge and reports worst-case sensor-to-actuation latency falling from 32.8 ms to 19.6 ms and mean BOM reduction of 31.8% versus edge and 24.0% versus satellite (for what appears to be its own proposed variant). These are model outputs, not measurements. [Preprints.org](https://www.preprints.org/manuscript/202609.1346/v1) (search summary only, SECONDARY, I did not read the paper).

### Inferences
- The centralization case is mostly about organizational and software economics (OTA, ECU count, one software stack, scalable sensor count) plus the plausible but unproven fusion-accuracy gain, not about a physical limit that forbids edge inference.
- The evidence base is dominated by sellers of central compute or of "dumb" sensors, so commercial bias is high. The thesis should treat "raw fusion is more accurate" as a hypothesis its own study can test (e.g. Autoware late fusion vs early fusion), not as established.
- Evidence from radar does not transfer cleanly to cameras: a range-FFT is a lossless-ish reduction of radar data, while an object list from a camera discards the pixels a central network could re-use.

### Gaps
- No primary statements retrieved from Qualcomm, Ambarella, NXP, Infineon, Bosch or Continental on central vs smart cameras. Ambarella and Mobileye are known to ship camera-level CV SoCs for smart cameras, but I did not find a source in this session.
- No measured study found comparing early (raw) versus late (object) fusion accuracy on the same driving data, in the sources read.
- Dates for Aptiv and Renesas pages not determined.

## (b) Which edge-processing arguments survive: hard central limits that scale with camera count

### Takeaway
Central SoCs do have hard per-chip input, ISP and memory limits, which is the strongest surviving argument, but they are sized for roughly 6 to 16+ cameras, and vendors scale by adding a second SoC or deserializer hubs rather than moving inference to the sensor. Datasheet numbers below are SOURCED for Orin and TDA4VM; Thor camera count is only SECONDARY.

### Cited Findings
- Jetson AGX Orin series (NVIDIA datasheet DS-10662-001 v1.5, PDF created June 2023, SOURCED): ISP "up to 1.85 GPix/s" with HDR; six MIPI CSI-2 v3.0 links; 16 D-PHY lanes total at up to 2.5 Gbps/lane (40 Gbps total) or 16 C-PHY trios (164 Gbps total); max memory bus bandwidth 204.8 GB/s; AI up to 275 sparse INT8 TOPS (64 GB module) and 200 sparse INT8 TOPS (32 GB module); the module reports GPU plus 2 DLA, e.g. "JAO 64GB: Up to 275 Sparse TOPS (INT8)"; CPU 12 cores; 10 GbE controller. [NVIDIA datasheet](https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/5380/Jetson_AGX_Orin_Series_Data_Sheet_DS-10662-001_v1.5.pdf)
- NVIDIA technical brief (search summary, SECONDARY): up to 6 cameras directly, 16 via virtual channels; the developer guide describes 4 CSI bricks (x4/x2/x1) and max 16 virtual channels with ISP or 24 without. One NVIDIA forum thread says 8 cameras by virtual channel; informal and conflicting. [NVIDIA brief](https://nvidia.com/content/dam/en-zz/Solutions/gtcf21/jetson-orin/nvidia-jetson-agx-orin-technical-brief.pdf), [NVIDIA dev guide](https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/SD/CameraDevelopment/JetsonVirtualChannelWithGmslCameraFramework.html)
- TI TDA4VM (TI product page, SOURCED): up to 8 TOPS (8-bit) from the matrix multiply accelerator at 1.0 GHz; two CSI-2 4-lane RX ports at 2.5 Gbps/lane (20 Gbps total RX); LPDDR4 up to 4266 MT/s on a 32-bit bus; 7th-generation ISP but no MP/s figure on the page; camera count not stated. [TI TDA4VM](https://www.ti.com/product/TDA4VM)
- NVIDIA DRIVE Thor (launch coverage, Sept 2022, VENDOR): up to 2,000 TOPS in FP8 terms (marketing; secondary report gives about 1,000 INT8 TOPS dense), 77 billion transistors, about 3x more efficient than Orin (no power figure from NVIDIA), volume production slated for 2024. The Electronic Design article gives no camera count and no memory bandwidth. A third-party research page (SECONDARY, unverified) lists 16 GMSL2 plus 2 GMSL3 camera inputs and about 130 W max module TDP. Do not use those two numbers in the thesis without a primary NVIDIA datasheet. [Electronic Design](https://www.electronicdesign.com/markets/automotive/article/21251026/electronic-design-thor-soc-ups-processing-power-for-future-avs), [secondary page](https://kvynlim.github.io/industry-research/20-av-platform/compute/nvidia-drive-thor)
- Semiconductor Engineering 2021: a zonal controller cannot carry full AI without large, costly silicon (Schweiger, Cadence); single central processor concentrates reliability risk (Swanson, Synopsys). [Semiconductor Engineering](https://semiengineering.com/competing-auto-sensor-fusion-approaches)

### Inferences
- A concrete central-limit calculation for the thesis: with Orin's 1.85 GPix/s ISP, N cameras at W x H x fps fit if N*W*H*fps is under 1.85e9. Example (ASSUMED parameters, my arithmetic): 2 MP at 30 fps is 60 MPix/s per camera, so about 30 cameras in ISP terms, while the 6 CSI links / 16 lanes bound the direct count first (about 6 cameras direct). The binding limits are therefore input ports and deserializer hubs, then DNN TOPS per camera stream, not ISP throughput. For 8 TOPS (TDA4VM) split over N cameras, per-camera compute shrinks as 1/N.
- Smart nodes remove the port and ISP limit for pixel streams (only features or objects reach the central unit), which is a real advantage, but SerDes hubs (GMSL/FPD-Link) already multiplex many cameras into few CSI links, weakening it (see (d)).
- Counting only 'dense TOPS per camera' favors the central unit: Orin's 275 sparse TOPS dwarfs any MCU NPU, so the edge argument must be about topology and failure isolation rather than raw compute.

### Gaps
- No primary Thor datasheet (camera inputs, memory bandwidth, ISP Gpix/s) found. Thor figures need a primary NVIDIA source.
- TDA4VM ISP MP/s and recommended camera count not found on the product page; the TDA4VM datasheet (SPRSP36) should be read.
- No DRIVE Orin (automotive) camera-input figure retrieved; the Jetson AGX Orin figures above are the module, not the automotive part.
- Memory bandwidth per camera stream not computed from a measured pipeline.

## (c) Existing research on distributing perception between sensor and central computer (split computing, feature compression)

### Takeaway
Split computing and feature coding are mature as general topics (survey, MPEG standardization) and active for V2X and vehicle-to-cloud BEV perception, but I found almost no work on the in-vehicle sensor-to-central split for a multi-camera suite on an automotive network. This is a gap the thesis could position itself in, subject to a deeper literature search.

### Cited Findings
- Y. Matsubara, M. Levorato and F. Restuccia, "Split Computing and Early Exiting for Deep Learning Applications: Survey and Research Challenges," ACM Computing Surveys, vol. 55, no. 5, Art. 90, 2022, doi: 10.1145/3527155 (arXiv:2103.04505). Defines SC as splitting a DNN into head (device) and tail (edge server); covers early exiting; ends with research challenges. Motivation: full on-device inference drains battery, offloading suffers from channel and server variability. [arXiv](https://arxiv.org/abs/2103.04505v1) (abstract-level via search, SECONDARY for details).
- F. Hawladera, R. Meireles, G. Elghazaly, A. Aguiar, R. Frank, "Bandwidth-adaptive Cloud-Assisted 360-Degree 3D Perception for Autonomous Vehicles," arXiv:2602.23871, Feb. 2026. Splits a transformer BEV multi-camera model between vehicle and cloud over V2X, with adaptive split point and feature quantization/clipping/compression; reports 72% end-to-end latency reduction versus onboard-only (real-world test) and up to 20% accuracy gain over static settings in trace-based evaluation. Feature sizes and bandwidth were not available in the abstract page. [arXiv](https://arxiv.org/abs/2602.23871)
- Univ. of Luxembourg (authors not captured) studies transmitting intermediate BEVFormer features from six camera views, with lossless compression and different float precisions. [PDF](https://orbilu.uni.lu/bitstream/10993/63475/1/wons_main.pdf) (search summary only, SECONDARY).
- DinoLink, arXiv:2606.26398: token-based discrete representation to replace dense float feature maps in bandwidth-constrained collaborative V2X perception; states existing split frameworks typically send dense intermediate feature maps. (search summary only, SECONDARY.) [arXiv](https://arxiv.org/pdf/2606.26398)
- Rauch and Levorato (NSF PAR): split computing for camera plus LiDAR fusion segmentation in connected vehicles, keeping sparse point positions and transferring essential indices. (SECONDARY.) [NSF PAR](https://par.nsf.gov/servlets/purl/10665866)
- MPEG Feature Coding for Machines, arXiv:2512.10209: review of the FCM standard, its Feature Coding Test Model and benchmarks; notes feature tensors can need more bandwidth than streaming video. Not driving-specific, lists automated cars as a scenario. (SECONDARY.) [arXiv](https://arxiv.org/pdf/2512.10209v1)
- CoTeD (Politecnico di Torino): split DNN tensor compression for UAVs trading detection quality against bandwidth; non-automotive analogue. (SECONDARY.) [PoliTO](https://iris.polito.it/retrieve/handle/11583/3006868/960833)
- Feature maps can exceed the raw image size, so naive splitting does not reduce bandwidth, and good split points typically sit after a bottleneck layer (this is the Matsubara survey's central point; I could not verify the exact wording in this session, so treat as to-verify).

### Inferences
- The closest published setups target V2X or cloud links (Mbps, variable), not in-vehicle Ethernet or SerDes (Gbps, fixed). The thesis's sensor node is a different regime: link is plentiful, but node compute is tiny.
- For a small MCU+NPU node, the most plausible splits are (i) full detector on node, sending object lists plus optionally a low-dimensional embedding, or (ii) a short backbone on node with a bottleneck that is compressed. Option (i) is late fusion; option (ii) is the research-novel one.

### Gaps
- No paper found on split inference between cameras and a central unit inside the vehicle with an automotive network model.
- Task-oriented image coding ("coding for machines") specifically for driving datasets: not found in this session; needs a dedicated search (e.g. VCM, ICM, learned compression for detection on nuScenes/KITTI).
- Exact bandwidth numbers for BEV feature transmission not retrieved.

## (d) Dead ends and arguments that do not survive scrutiny

### Takeaway
Raw link bandwidth is mostly a dead end as a standalone argument: SerDes and multi-gig Ethernet carry many raw cameras. The 2021 ">10 Gbps vs 1 Gbps" claim is dated. The surviving edge arguments are central compute scaling per camera, per-chip port limits, single point of failure, and cost of fully capable zonal silicon.

### Cited Findings
- 2021 claim that raw data needs over 10 Gbps while automotive Ethernet tops out at 1 Gbps. (Fritz, Siemens EDA.) Contradicted in practice by Orin's 40 Gbps D-PHY CSI budget and its 10 GbE controller, per the NVIDIA datasheet, and by TI's own advertisement of 1 Gb Ethernet satellite radar (radar data is far smaller than camera). [Semiconductor Engineering](https://semiengineering.com/competing-auto-sensor-fusion-approaches), [NVIDIA datasheet](https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/5380/Jetson_AGX_Orin_Series_Data_Sheet_DS-10662-001_v1.5.pdf)
- Automotive World (search summary, SECONDARY): existing links lack bandwidth for raw radar to ECU, with MIPI A-PHY positioned as the standard. Shows industry closes the bandwidth gap with new PHYs rather than with edge compute. [Automotive World](https://www.automotiveworld.com/articles/what-does-sensor-fusion-mean-for-the-future-of-radar/)
- A per-camera raw stream example (my arithmetic, ASSUMED sensor settings): 2 MP, 12-bit, 30 fps is 2e6*12*30 = 0.72 Gbps per camera; a 6-camera rig is about 4.3 Gbps raw, well under the Orin D-PHY CSI budget of 40 Gbps (SOURCED above). GMSL/FPD-Link per-link rates were not looked up. Raw bandwidth is therefore not binding at this scale.
- Energy per operation: I found no measured source comparing edge MCU/NPU against central SoC energy per inference. Thor is claimed 3x more efficient than Orin (VENDOR, no power given). Central SoCs on advanced nodes likely win on TOPS/W; the thesis should not claim edge energy savings without a measurement.
- Single point of failure is the one argument raised by an independent-ish voice: Swanson (Synopsys), 2021. Tesla handles it by redundant wiring rings (Kouthon, Rambus). [Semiconductor Engineering](https://semiengineering.com/competing-auto-sensor-fusion-approaches)

### Inferences
- Likely dead ends for the thesis: "SerDes bandwidth saturates" and "edge is more energy efficient" (unmeasured). Likely survivors: ports/ISP per SoC at very high camera counts, central TOPS shared across N streams, compute and latency determinism, and failure isolation.
- A thesis claim that many cheap nodes can replace a suite should be framed around cost, redundancy and graceful degradation, with perception accuracy as the thing to be shown not to be lost.

### Gaps
- No sourced edge-vs-central energy-per-inference comparison.
- No cost data (BOM) for smart versus dumb camera modules beyond the unverified preprint model.

## (e) Fail-operational and redundancy arguments

### Takeaway
Literature supports independent, diverse redundant perception channels with a monitor and a minimal risk manoeuvre, which is where a distributed set of smart sensors could fit, but I found no source proposing smart camera nodes for that role.

### Cited Findings
- A "dependability cage" with a function monitor that checks consistency of outputs from redundant perception components; ISO 26262 and ISO 21448 assume comprehensive requirements and future ADS need fail-operational rather than fail-safe designs (arXiv:2412.16762). [arXiv](https://export.arxiv.org/pdf/2412.16762) (search summary, SECONDARY).
- TUM paper: monitor-control principle needs m-out-of-n, n-out-of-n or serial redundancy; plain parallel redundancy raises reliability but not necessarily safety. [TUM](https://mediatum.ub.tum.de/doc/1535122/document.pdf) (SECONDARY).
- PRYSTINE examined Simplex, 1oo2D and hybrid fail-operational computing architectures for perception. [arXiv 2404.09557](https://arxiv.org/pdf/2404.09557.pdf) (SECONDARY; exact attribution to this URL unverified).
- Minimum risk manoeuvre: a 2025 MDPI paper treats MRM as key for fail-operational ADS and notes ISO 26262 does not use the term. [MDPI](https://www.mdpi.com/2079-8954/14/1/87) (SECONDARY).
- Mobileye True Redundancy: two independent sensing subsystems (camera-only; radar plus lidar), each building a full world model; claimed higher MTBF and reduced validation effort. VENDOR, April 2022 coverage. [Mobileye](https://www.mobileye.com/technology/true-redundancy/)
- NVIDIA Hyperion advertises redundant compute, sensors and safety mechanisms to ASIL-D (VENDOR). [NVIDIA](https://www.nvidia.com/en-us/self-driving-cars/in-vehicle-computing/)
- Synopsys view that central processing concentrates reliability risk, 2021. [Semiconductor Engineering](https://semiengineering.com/competing-auto-sensor-fusion-approaches)

### Inferences
- Smart nodes could provide a diverse secondary channel (independent power, compute, software) feeding a monitor or MRM planner, which is aligned with the 1oo2D/monitor patterns, but the nodes' weak models mean the ASIL rationale rests on diversity and independence, not on accuracy.

### Gaps
- No source on ASIL decomposition applied to smart sensors specifically (ISO 26262-9 text not read).
- No source proposing smart camera nodes as the secondary perception channel.

## (f) Academic work on smart sensor nodes with tinyML / MCU NPUs

### Takeaway
There is substantial TinyML vision work on MCUs, but I found nothing demonstrating it in an automotive perception role.

### Cited Findings
- microYOLO: single-shot object detection on microcontrollers (arXiv:2408.15865). [arXiv](https://arxiv.org/pdf/2408.15865) (SECONDARY, title only).
- "An Ultra-low Power TinyML System for Real-time Visual Processing at Edge," arXiv:2207.04663: reports detection and recognition at 30 FPS at 160 mW. Same paper characterizes typical MCU TinyML systems as under 512 KB SRAM, under 2 MB flash, under 1 GOP/s, under 1 W (search summary, SECONDARY). [arXiv](https://arxiv.org/pdf/2207.04663)
- Arm blog: Himax WiseEye2 HX6538, Cortex-M55 with Ethos-U55, 512 KB TCM, 2 MB SRAM; NPU enables multiple inferences per second. [Arm](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/ml-based-embedded-computer-vision) (SECONDARY, VENDOR).
- In-sensor and near-sensor compute survey in a Nature-family paper (PMC9399136). [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9399136) (SECONDARY).

### Inferences
- The state of the art for MCU detection is far below Orin-class models in input size and accuracy; the thesis's STM32N6-class node would sit between these tinyML systems and automotive SoCs.

### Gaps
- No automotive-specific smart-sensor-node paper found. A search of IEEE IV/ITSC/IEEE Access, "intelligent camera node", "smart camera ECU", and "distributed perception zonal" is still needed. No survey of E/E architecture evolution (domain to zonal to central) was retrieved; this still needs to be done.
- I did not verify the STM32N6 NPU numbers; that belongs to the other research tracks.
