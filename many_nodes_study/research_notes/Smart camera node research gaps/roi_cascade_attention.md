> **Correction (17 Nov 2026).** The ROI cover of 5.5 % mean / 18.4 % p95 used below came from tight crops (1.2x the box, at least 64 px), which lose recall. Check A (`fusion/gating_check.py`) showed that crops which keep recall at the level of the central detector need 2x the box and at least 192 px; those cover 20 % of the image on average and 51 % in the busiest 5 % of frames (MEASURED). The central input saving of a gate + crop design is therefore about 5x on average and 2x in busy frames, and the derived Orin shares in this text (about 3.6 % and 12 %) should be read as about 13 % and 34 % under the same linear-cost assumption.

# ROI / attention-gated cascade perception for multi-camera systems

Scope note: about 19 tool calls. Most numbers come from search-result abstracts and arXiv/CVF abstract pages, not full-paper reads. Items marked (abstract only) need checking in the full paper before they go into the thesis. Own measurement (nuScenes mini ROI coverage 5.5 % mean) is MEASURED and not from these sources.

## 1. Two-stage / cascade detection: low-res proposal, then full-res crops

### Takeaway
The coarse-to-fine "look cheaply, then zoom" pattern is well established (DZ-Net, ClusDet, UFPMP-Det, SAHI, FOVEA, AdaScale). Reported savings are typically 50-70 % fewer processed pixels or about 2x speed at equal accuracy, all measured with the stage-1 and stage-2 on one device, not distributed across camera nodes.

### Cited Findings
- Dynamic Zoom-in Network (Gao, Yu, Li, Morariu, Davis, CVPR 2018): detector runs on a downsampled image, then RL-trained R-net/Q-net select regions to zoom into. Caltech Pedestrians: over 50 % fewer processed pixels with no accuracy drop. High-res YFCC100M test set: about 70 % fewer pixels and over 50 % less detection time. — [CVPR open access](https://openaccess.thecvf.com/content_cvpr_2018/html/Gao_Dynamic_Zoom-In_Network_CVPR_2018_paper.html); [arXiv 1711.05187](https://ar5iv.arxiv.org/html/1711.05187)
- AdaScale (Chin, Ding, Marculescu, MLSys 2019): predicts the best input scale for the next video frame. +1.3 and +2.7 mAP with 1.6x and 1.8x speedup on ImageNet VID and mini YouTube-BoundingBoxes. This is whole-frame scale selection, not crops. — [arXiv 1902.02910](https://arxiv.org/abs/1902.02910); [MLSys](https://proceedings.mlsys.org/paper_files/paper/2019/hash/b3ac5aacb06c91fda1af776a677100ab-Abstract.html)
- ClusDet (Yang et al., ICCV 2019): cluster proposal sub-network, scale estimation, and dedicated detector on cluster chips for aerial images; clustering cuts the number of chips needing fine detection. — [arXiv 1904.08008](https://arxiv.org/pdf/1904.08008) (numbers not retrieved)
- UFPMP-Det (Huang, Chen, Huang, AAAI 2022): coarse detector finds sub-regions, they are clustered and packed into one mosaic for a single fine inference; VisDrone and UAVDT; claims state of the art accuracy at much higher speed (abstract gives no numbers). — [arXiv 2112.10415](https://arxiv.org/abs/2112.10415)
- DMNet (density-map crop generation for aerial detection) was only seen mentioned in a survey; original paper not retrieved. — [secondary mention via search](https://arxiv.org/pdf/2407.19696)
- SAHI (Akyon, Altinuc, Temizel, ICIP 2022): fixed overlapping slicing of high-res images, no learned stage 1. AP gain +6.8/+5.1/+5.3 (FCOS/VFNet/TOOD) at inference, up to +12.7/+13.4/+14.5 with slicing-aided fine-tuning, on VisDrone and xView. Increases compute rather than saving it; it is the brute-force baseline that ROI gating improves on. — [arXiv 2202.06934](https://arxiv.org/pdf/2202.06934)
- FOVEA (Thavamani, Li, Cebron, Ramanan, ICCV 2021): saliency-guided warp (spatial or temporal prior from past detections) magnifies likely-object regions in a downsampled image; improves AP over Faster R-CNN on Argoverse-HD and BDD100K. Single warped image, not separate crops. — [arXiv 2108.12102](https://arxiv.org/abs/2108.12102)
- Telescope (Ewen, Rivkin, Bijelic, Heide, arXiv 2604.06332, 2026): two-stage detector with learnable hyperbolic foveation for objects beyond 500 m on highways; mAP beyond 250 m from 0.185 to 0.326 (+76 % relative); claims minimal compute overhead (no figures in abstract). Preprint, not peer reviewed as far as seen. — [arXiv 2604.06332](https://arxiv.org/abs/2604.06332)
- Streaming perception (Li, Wang, Ramanan, ECCV 2020): latency-aware accuracy metric (sAP) on Argoverse-HD; relevant for judging cascades by end-to-end latency not only AP. — [CMU RI](https://www.ri.cmu.edu/publications/towards-streaming-perception); StreamYOLO [arXiv 2203.12338](https://arxiv.org/pdf/2203.12338)

### Inferences
- Savings reported (50-70 % pixels) are the same order as the own measurement (ROI cover 5.5 % of pixels, i.e. about 94 % pixel reduction), but the own number is a geometric pixel ratio and not an accuracy-preserving result; DZ-Net-style "no accuracy drop" must be shown separately.
- The aerial/drone literature (ClusDet, UFPMP-Det) is the closest methodological family: stage 1 proposes, stage 2 runs on packed crops. Packing crops into a mosaic (UFPMP-Det) is a candidate for batching variable crop counts centrally.

### Gaps
- Per-paper compute numbers for ClusDet, DMNet and UFPMP-Det were not retrieved; read full papers if quoted.
- No source found that places stage 1 on a separate MCU-class device.

## 2. Automotive and multi-camera driving

### Takeaway
Automotive work exists on foveation (FOVEA, Telescope), ROI-driven BEV scheduling (RT-BEV) and spatially adaptive multi-camera 3D detection (Panopticus), but all run the selection inside the central computer, after full images have been transferred and (at least partly) processed.

### Cited Findings
- RT-BEV (Liu, Lee, Shin, IEEE RTSS 2024): generates ROIs from driving context and prior BEV detections, co-optimizes message communication and detection on nuScenes. Reports 1.5x lower average end-to-end latency, maintained mAP, 2x frames processed, 2.9x frame efficiency score, and 19.3x lower worst-case latency (abstract-level, from the search summary). Code: github.com/Torreskai0722/RT-BEV. — [UMich PDF](https://rtcl.eecs.umich.edu/rtclweb/assets/publications/2024/rtss24-liu.pdf); [SKKU record](https://pure.skku.edu/en/publications/rt-bev-enhancing-real-time-bev-perception-for-autonomous-vehicles/). PDF could not be parsed, so details of ROI definition are unverified.
- Panopticus (Lee, Jung, Kim, Cha, MobiCom 2024): multi-branch BEV 3D detector with a spatial-adaptive scheduler choosing branch and camera-view combinations on Jetson-class edge devices; +62 % accuracy at 33 ms average latency target, 2.1x lower average latency vs baseline. — [arXiv 2410.01270](https://arxiv.org/html/2410.01270v1)
- Patent literature: camera-selection by driving state (US 12552318) and variable-compute backbones per camera (GM Cruise, US 12579802). Proposals, no measured results. — [US 12552318](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12552318); [US 12579802](https://patents.justia.com/patent/12579802)
- Edge-offloading for vehicle perception: Cheng, Yang, Zhang, Hou extract RoI boxes from 4K frames with class activation mapping and offload them at an adaptive downsampling rate; up to 16 % better accuracy and up to 49 % less transmission vs benchmarks (arXiv 2023, preprint). Vehicle-to-edge-server, not intra-vehicle nodes. — [arXiv 2308.16417](https://arxiv.org/abs/2308.16417)
- SAWEC (sensing-assisted wireless edge computing): wireless sensing selects ROIs of high-res frames to send to an edge server. — [arXiv 2402.10021](https://arxiv.org/pdf/2402.10021) (details not verified)

### Inferences
- RT-BEV is the nearest automotive precedent and the most important to read in full before claiming novelty; its worst-case latency result is directly relevant to the provisioning argument.
- Prior automotive ROI work takes the frame as already present centrally; none retrieved reduces what leaves the camera.

### Gaps
- No peer-reviewed automotive paper found that does "node-side proposals, central full-res crop inference" on nuScenes/Waymo with a multi-camera scaling analysis.
- No Jetson/Orin ROI pipeline from NVIDIA (DriveWorks ROI features) was searched successfully; not found.

## 3. Event-driven, change-driven and temporally sparse processing

### Takeaway
Gating by motion/change is mature in video analytics (compressed-domain) and sensor wake-on-motion; for driving, event cameras are used for latency (Gehrig and Scaramuzza) rather than as an ROI gate for RGB, though a small event-to-RGB crop project exists.

### Cited Findings
- MV-YOLO: codec motion vectors give an approximate object ROI, then YOLO runs on the decoded frame. — [arXiv 1805.00107](https://arxiv.org/pdf/1805.00107)
- CoVA (KAIST, USENIX ATC 2022): compressed-domain blob detection; about 80.8 % less decoding and 99.4 % less inference on average (from slides). Static-camera setting. — [slides](https://www.usenix.net/sites/default/files/conference/protected-files/atc22_slides_hwang.pdf)
- Albireo notes many codec-based systems use fixed keyframe schedules rather than per-object need. — [arXiv 2609.29648](https://arxiv.org/pdf/2609.29648) (ID as returned by search; verify, it looks unusual)
- MaskVD: region masking from frame differences to skip compute in video detection. — [arXiv 2407.12067](https://arxiv.org/pdf/2407.12067v1)
- Gehrig and Scaramuzza, "Low-latency automotive vision with event cameras", Nature 2024: 20 fps RGB plus events gives latency comparable to a 5000 fps camera at 45 fps bandwidth. — [Prophesee summary](https://www.prophesee.ai/2024/06/18/low-latency-automotive-vision-event-cameras/)
- Lero project: event clusters projected into RGB to choose crops; COCO AP 37.93 to 46.89 (bicycle 21.08 to 57.38). Project page, not peer reviewed, COCO not driving. — [Lero](https://lero.ie/?p=8761)
- PEOD: pixel-aligned event-RGB dataset, 1280x720, about 340k boxes, six traffic classes. — [arXiv 2511.08140](https://arxiv.org/html/2511.08140v1)

### Inferences
- A moving ego-vehicle makes static-background change detection and CoVA-style gating much weaker than in surveillance; this is a limitation to state for frame-differencing at nodes.

### Gaps
- No driving paper found that uses event cameras purely as an ROI gate for high-res RGB crops.
- Motion-vector ROI for moving-camera automotive video not found.

## 4. Distributed versions: stage 1 in the sensor

### Takeaway
Sensor-level ROI exists as hardware features (Sony IMX500, onsemi wake-on-motion and SmartROI) and as older research imagers, but I found no published automotive system where a sensor-side detector selects ROIs and only crops go to a central perception stack.

### Cited Findings
- Sony IMX500/IMX501: on-sensor DNN; output options include image, ISP output, ROI-extracted image and metadata only. Launch-era press material; ROI API details not found (registration-gated developer portal). — [Sony Europe press](https://www.sony.eu/presscentre/sony-to-release-worlds-first-intelligent-vision-sensors-with-ai-processing-functionality); [Sony Alpha Rumors](https://www.sonyalpharumors.com/sony-to-release-worlds-first-intelligent-vision-sensors-with-ai-processing-functionality/)
- onsemi Hyperlux LP wake-on-motion: pre-detect state at low resolution and frame rate, vendor claims under 1/100 of native power; non-contiguous ROI; AR2020 20 MP SmartROI crops output to a selected area to cut bandwidth. Vendor claims. — [onsemi blog](https://www.onsemi.com/company/newsroom/blog/industrial/optimizing-power-consumption-in-vision-systems-with-wake-on-motion)
- Patent families on always-on low-res pixel subsets that trigger full-res readout and on event-pixel-derived ROI activation. — [US 11626446](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11626446); [US 12413869](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12413869)
- Academic precedent: ISSCC 2013 objective-of-interest imager (wake on motion, feature extraction, host returns 1-bit request, ROI stored in on-chip SRAM). — [UMich paper](https://vhosts.eecs.umich.edu/cmes/papers/yoon4.pdf) (authors/title not verified)
- Vehicle-to-edge ROI offload (Cheng et al., above) is the closest distributed ROI-transmission precedent.

### Inferences
- A thesis design needs the node to hold the full-res frame (or read it out on request) for a short time; sensor ROI readout (SmartROI-like) or a node frame buffer enables that. This design point (buffering versus re-exposure) is not covered by the sources found.

### Gaps
- Surveillance/IoT multi-camera ROI-bandwidth literature (e.g. smart camera networks) was not searched in depth.
- No IEEE/CVF peer-reviewed source on IMX500 ROI readout used for crops.

## 5. Failure modes and limits

### Takeaway
Retrieved sources acknowledge stage-1 dependence implicitly; explicit quantified analyses of recall bound, small/far-object loss and crop context loss were not found in what I read.

### Cited Findings
- Downsampling can make smallest objects undetectable (motivation of DZ-Net); coarse stage must therefore run at a resolution where small objects still produce a signal. — [CVPR 2018 DZ-Net](https://openaccess.thecvf.com/content_cvpr_2018/html/Gao_Dynamic_Zoom-In_Network_CVPR_2018_paper.html)
- Albireo observation: fixed keyframe schedules ignore per-object uncertainty (temporal gating risk). — [arXiv 2609.29648](https://arxiv.org/pdf/2609.29648)
- Worst-case focus: RT-BEV reports worst-case end-to-end latency reduction (19.3x). — [UMich PDF](https://rtcl.eecs.umich.edu/rtclweb/assets/publications/2024/rtss24-liu.pdf)

### Inferences
- End-to-end recall is at most stage-1 recall for objects not covered by any ROI; the thesis can measure this directly (recall of GT boxes inside ROIs vs full-image central detector).
- With 26 % empty images and p95 ROI cover 18.4 % (MEASURED, own), mean compute is low but worst case can approach full frame in crowded scenes, so provisioning must use a cap with a degradation policy.

### Gaps
- No safety-case (ISO 26262/SOTIF) argument for ROI-gated perception found.
- No quantitative study of crop context loss for 3D/BEV or tracking heads found.

## 6. What is not yet done (gaps relative to the thesis)

### Takeaway
Within what was searched, these appear unaddressed; confirm with a second pass before claiming novelty.

### Cited Findings
- None (absence claims); related partial coverage cited above: RT-BEV (central ROI, nuScenes), Panopticus (central spatial scheduling), Cheng et al. (vehicle-to-edge ROI offload).

### Inferences
- Candidate gaps: (a) node-side (MCU/NPU) detector gating a central stack, measured on nuScenes with a ROI-coverage distribution; (b) central compute and link bandwidth scaling versus number of cameras, with ROI cover as the content variable; (c) worst-case provisioning with per-camera ROI caps and measured p95/max; (d) integration with an AV stack (Autoware/Apollo) as a drop-in image source; (e) recall bound of a 256x256 int8 stage 1 on far/small objects versus central full-res detector.

### Gaps
- Searches for Autoware/Apollo integration of ROI gating were not run; absence is unverified.
- Not run: NVIDIA DriveWorks/Jetson ROI, Hailo/Ambarella/Mobileye zoom-in features, surveillance camera network ROI bandwidth, and dedicated "long-range detection ROI" papers (e.g. 3D-LiDAR-guided crop proposals).
