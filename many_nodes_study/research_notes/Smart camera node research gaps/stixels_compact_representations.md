# Stixels and compact mid-level scene representations as smart-camera-node outputs

Scope note: the StixelNExT authors are Vosshans, Ait-Aider, Mezouar and Enzweiler, not "Wirth". Several PDFs were read via text extraction (pdftotext) of the downloaded files; numbers from third-party summary sites are flagged. Labels: SOURCED = from a cited paper; INFERENCE = my reasoning, not measured.

## 1. Original Stixel work (Badino, Franke, Pfeiffer; multi-layer; semantic) and compactness claims

### Takeaway
Stixels were designed from the start as a compact interface (columns of fixed pixel width, each with a few vertical segments carrying depth), reducing millions of disparity pixels to hundreds to a few thousand primitives. Published counts depend strongly on stixel width: 128 for a VGA image at 5 px width in 2009, roughly 0.5 to 6 thousand per image in the 2016 semantic-stixel experiments.

### Cited Findings
- Original "Stixel World" (Badino, Franke, Pfeiffer, DAGM 2009): scene modelled as adjacent rectangular sticks of certain width and height; "if for example the width of the stixels is set to 5 pixels, a scene from a VGA image can be represented by 640/5 = 128 stixels only"; whole computation "takes less than 25 milliseconds" on an Intel quad-core 3.0 GHz CPU (stereo input). — [Badino et al. 2009 PDF](https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Badino2009DAGM.pdf)
- Dynamic Stixels (tracking with Kalman filters, motion per stixel): Pfeiffer and Franke, IV 2010. — [Pfeiffer 2010 PDF](https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Pfeiffer2010IV.pdf)
- Multi-layer Stixels: D. Pfeiffer and U. Franke, "Towards a global optimal multi-layer stixel representation of dense 3D data," BMVC 2011, pp. 51.1-51.12, DOI 10.5244/C.25.51. Dynamic programming gives a globally optimal segmentation; several objects at different depths per column. — [BMVC 2011 page](https://bmva-archive.org.uk/bmvc/2011/proceedings/paper51/index.html)
- Semantic Stixels: L. Schneider, M. Cordts, T. Rehfeld, D. Pfeiffer, M. Enzweiler, U. Franke, M. Pollefeys, S. Roth, "Semantic Stixels: Depth is not enough," IEEE IV 2016. Joint inference from stereo disparity and pixel-level FCN semantic labels; scene reduced "to a few hundred Stixels only" (intro claim); real-time target 15 Hz on 2 MP images. — [Preprint](https://download.visinf.tu-darmstadt.de/papers/2016-iv-schneider-semantic_stixels-preprint.pdf)
- Semantic Stixels Table I (two stixel widths, 2 px and 8 px): number of stixels per image 2.0-3.2 thousand (KITTI) and 4.5-6.2 thousand (Cityscapes) at the finer width; 0.5-0.8 thousand (KITTI) and 1.0-1.4 thousand (Cityscapes) at the coarser width; raw pixel reference 226 k (KITTI) and 1 M (Cityscapes). Stixel step ran on a 10-core Xeon at 3 GHz; frame rates of 9.8-15.1 Hz (finer) and 154-222 Hz (coarser) on KITTI; disparity outlier rate 7.8-9.8 % for the proposed model on KITTI'15 and IoU 60-61 % on Cityscapes. (Column layout of the extracted table is my reading; verify against the PDF before quoting exact cells.) — [Preprint](https://download.visinf.tu-darmstadt.de/papers/2016-iv-schneider-semantic_stixels-preprint.pdf)
- The Stixel pipeline was run on FPGA (stereo SGM) at 25 Hz under 3 W, and a vendor (SCS) reports Stixel on a low-cost FPGA in series production; embedded GPU (Tegra X1) stixel computation at 26 fps was shown by Hernandez-Juarez et al. (summary-site numbers, not verified in the paper). — [arXiv 1610.04124](https://www.arxiv.org/pdf/1610.04124); [SCS](https://www.scs.ch/?p=5460)
- Multimodal Stixels: F. Piewak, P. Pinggera, M. Enzweiler, D. Pfeiffer, M. Zoellner, "Improved semantic stixels via multimodal sensor fusion," GCPR 2018 (arXiv 1809.08993). Mid-level fusion of LiDAR plus monocular camera; defines a compression rate 1 - n_stixels/n_points; reports improved geometric and semantic accuracy and less data than either modality alone. Output can feed a higher-level occupancy grid. Exact compression figures were not extracted. — [arXiv 1809.08993](https://arxiv.org/pdf/1809.08993v2.pdf)
- Instance Stixels: T. Hehn, J. Kooij, D. Gavrila, "Fast and compact image segmentation using Instance Stixels," IEEE T-IV 2022, DOI 10.1109/TIV.2021.3067223. Code with a ROS node publishing stixel messages; tested only on Titan-class GPUs, GPL-3.0, expects disparity plus left colour image. — [GitHub](https://github.com/tudelft-iv/instance_stixels)

### Inferences
- INFERENCE: stixel width is the main bandwidth knob. At 8 px width a 256 px node image has 32 columns; one of our 64 B free-space messages is plausible per node and a few-obstacles-per-column stixel list would be roughly 100 to 300 B (my estimate, depends on encoding; ASSUMED).
- Classic stixels need dense stereo, so they do not transfer directly to monocular MCU nodes; only the output format transfers.

### Gaps
- Exact bytes per stixel and bytes per frame in the Daimler papers: not found.
- Exact full citation (volume/pages) for DAGM 2009 and IV 2010 not verified from the PDFs here.

## 2. Monocular learned stixels: StixelNet, StixelNExT, StixelNExT++

### Takeaway
StixelNet (2015) is the only per-column monocular regression with a tiny CNN, but it gives only the bottom contact point (no metric depth). StixelNExT (2024) and StixelNExT++ (2025) are large-input, GPU-class models (Full HD input, ConvNeXt-tiny) trained from LiDAR; StixelNExT++ adds depth (64 candidates) but has no embedded evaluation and reports no byte counts.

### Cited Findings
- StixelNet: D. Levi, N. Garnett, E. Fetaya, "StixelNet: A deep convolutional network for obstacle detection and road segmentation," BMVC 2015, pp. 109.1-109.12, DOI 10.5244/C.29.109. Column-wise regression of the closest obstacle's bottom pixel (image-space contact point); LeNet-like 5-layer CNN (2 conv, 3 FC), input patch 24x370 px per column, 64 filters of 11x5x3 then 200 kernels; labels auto-generated from Velodyne on KITTI (about 331 k train and 57 k test columns); CRF smoothing across columns. Result: AUC 0.87 vs stereo-based Stixels 0.82, median error under 3 px (pixel error, not metric). Training labels: obstacle columns only; 6 test sequences of KITTI raw. — [BMVC PDF](https://bmva-archive.org.uk/bmvc/2015/papers/paper109/paper109.pdf)
- StixelNet real-time claim "30 FPS" appears in a later StixelNet follow-up cited by search summaries; not verified in a primary source here. — [search summary](https://cris.biu.ac.il/en/publications/stixelnet-a-deep-convolutional-network-for-obstacle-detection-and/)
- StixelNExT: M. Vosshans, O. Ait-Aider, Y. Mezouar, M. Enzweiler, "StixelNExT: Toward monocular low-weight perception for object segmentation and free space detection," arXiv:2407.08277 (IV 2024 per the authors; venue not verified). Predicts 2D multi-layer stixels from one image, trained from LiDAR only (RANSAC ground plane plus DBSCAN auto-labels), no depth in this version. Output maps (2, 150, 240) on 1200x1920 input (8 px columns) and (2, 94, 312) on 376x1248 KITTI (4 px). Two model variants of about 0.27 M and 1.5 M parameters (the paper text is partly garbled on StixelNet's ~30 M). Training from scratch, no pretrained weights. Obstacle F1 at IoU 0.5: 0.264 (internal data) and 0.252 (KITTI) vs stereo stixels 0.169 and 0.101. Free-space comparison on Cityscapes is stated as questionable by the authors. No runtime, no embedded or bandwidth claims. — [arXiv 2407.08277](https://arxiv.org/html/2407.08277v2)
- StixelNExT code: https://github.com/MarcelVSHNS/StixelNExT, labels generator https://github.com/MarcelVSHNS/StixelGENerator, metric https://github.com/MarcelVSHNS/StixelNExT-Eval — [arXiv 2407.08277](https://arxiv.org/html/2407.08277v2)
- StixelNExT++: M. Vosshans, O. Ait-Aider, Y. Mezouar, M. Enzweiler, "StixelNExT++: Lightweight monocular scene segmentation and representation for collective perception," arXiv:2507.06687 (July 2025). ConvNeXt-Tiny (about 28 to 29.7 M parameters; the paper is inconsistent) plus light head; input 3x1280x1920; output [3, 64, 240] = 240 columns of 8 px, 64 depth candidates from 4 to 66 m (0.96 m steps, non-linear discretisation tested), with v_top, v_bottom and probability per candidate; depth-aware weighted BCE loss; one stixel per depth candidate per column. Trained on 23,691 Waymo samples with LiDAR-derived labels, validated on 3,151. F1 63.8 % best variant (WBCE plus non-linear discretisation), vs 35.6 % for a PGD detector baseline; at 30 m range and threshold 38 %: recall 89.3 %, precision 88.3 %. Accuracy degrades beyond about 30 m. Runtime 1.44 ms on RTX 4090 GPU for the backbone, 713 ms on a Ryzen 9 CPU; "as low as 10 ms per frame" in abstract. — [arXiv 2507.06687](https://arxiv.org/html/2507.06687v1)
- StixelNExT++ limitations stated: weights tied to the training focal length, single frame, constant ground plane assumption, metrics only loosely comparable with 3D box benchmarks, holistic results qualitative only. No bandwidth numbers (bytes) reported although bandwidth is the motivation; no multi-agent experiments; spatial registration is future work. — [arXiv 2507.06687](https://arxiv.org/html/2507.06687v1)
- Code: https://github.com/MarcelVSHNS/StixelNExT_Pro; README says it "will be fully published upon the official publication announcement", no weights listed, no licence seen, no ONNX or embedded notes. pyStixel-lib on PyPI. — [GitHub](https://github.com/MarcelVSHNS/StixelNExT_Pro)

### Inferences
- INFERENCE: a StixelNExT-like head on a 256 px int8 backbone is untested. The depth-candidate output (64 x columns x 3) is the expensive part; at 256 px input with 8 px columns there would be 32 columns, so output tensor 3x64x32 = 6144 values, small for the NPU. Not measured (ASSUMED).
- StixelNExT++ gives per-column monocular depth from a single focal length; our many-camera setup needs per-camera intrinsics normalisation (known limitation).
- The 2024 StixelNExT 0.27 M parameter variant is the closest published model to MCU scale, but its input is 376x1248 or larger.

### Gaps
- "StixelNet V2" or "monocular semantic stixels" by Levi et al.: not found. A web search returned no confirmation of such a paper; do not cite without verification.
- Exact StixelNExT venue/pages and the per-range depth error of StixelNExT++ (metric error vs distance): not extracted from the paper text (only F1 vs range at 30/75 m).
- Peak memory, int8 quantisation results, and any embedded benchmark for StixelNExT/++: not found.

## 3. Related compact representations and evaluation

### Takeaway
Column-wise free space or obstacle-boundary regression is established (StixelNet, Yao et al. WACV 2015, AVM-based nearest-obstacle networks), but evaluation is inconsistent (pixel AUC, stixel F1 at IoU 0.5, Cityscapes column difference, KITTI road BEV F1). I found no standard benchmark for column free space with metric range.

### Cited Findings
- Yao et al., "Estimating drivable collision-free space from monocular video," WACV 2015: free space as inference on a 1D graph over image columns; evaluated on KITTI. — [MLAnthology](https://mlanthology.org/wacv/2015/yao2015wacv-estimating)
- J. Baek et al., "Scene understanding networks for autonomous driving based on around view monitoring system," CVPR 2018 Workshops (arXiv 1805.07029): nearest obstacle per direction plus distances, high-accuracy and low-complexity network families; no hardware figures on the abstract page. Another search result mentions a CNN of this type on TI TDA2x. — [arXiv 1805.07029](https://arxiv.org/abs/1805.07029)
- KITTI Road benchmark (Fritsch and Geiger, 2013) evaluates in BEV with F1; StixelNet reached maxF 89.12 % for road segmentation (best DNN entry 93.43 %). — [StixelNet PDF](https://bmva-archive.org.uk/bmvc/2015/papers/paper109/paper109.pdf)
- StixelNExT evaluates free space on Cityscapes with a summed percentage column difference, obstacle detection with precision/recall/F1 at IoU 0.5; authors question comparability. — [arXiv 2407.08277](https://arxiv.org/html/2407.08277v2)
- NVAutoNet (multi-camera, freespace treated as detection) reportedly runs at 53 fps on NVIDIA Orin (search summary, not verified in the paper). — [search result](https://arxiv.org/pdf/2405.05173.pdf)
- Single-camera BEV occupancy-grid prediction exists (frustum lift and splat to binary OGM). — [search result](https://arxiv.org/pdf/2303.12976v2)

### Inferences
- INFERENCE: for our testbench, the metric "object footprint wrongly free" is closer to a free-space-per-column vs LiDAR comparison than to any of these published metrics; a new metric definition would have to be justified in the thesis.

### Gaps
- Tesla-style occupancy networks: no primary source found (no peer-reviewed paper from Tesla). Not covered.
- nuScenes-based column free-space benchmark: not found.
- Polar low-resolution BEV occupancy as a sensor-to-central message: not found.

## 4. MCUs, sensor-to-central interface, multi-camera fusion, Autoware/ROS

### Takeaway
I found no stixel or column free-space model deployed on an MCU or tiny NPU, no multi-camera monocular stixel fusion paper, and no Autoware stixel package. The closest items are stixels on FPGA/embedded GPU, LiDAR+camera stixel fusion, collective-perception motivation in StixelNExT++, and a ROS node for Instance Stixels.

### Cited Findings
- Stixel computation on FPGA (25 Hz, below 3 W, stereo) and on Tegra X1 (26 fps, search-summary figure): see section 1. No MCU result in any search. — [arXiv 1610.04124](https://www.arxiv.org/pdf/1610.04124)
- Stixels as sensor-fusion level: Piewak et al. fuse LiDAR and a monocular camera in one stixel model. — [arXiv 1809.08993](https://arxiv.org/pdf/1809.08993v2.pdf)
- Semantic Stixels paper frames Stixels as "a compact interface" for downstream tasks (intro). — [Preprint](https://download.visinf.tu-darmstadt.de/papers/2016-iv-schneider-semantic_stixels-preprint.pdf)
- StixelNExT++ proposes stixels for collective perception (vehicle and infrastructure sharing), with bandwidth as motivation, but no bytes or multi-agent results. — [arXiv 2507.06687](https://arxiv.org/html/2507.06687v1)
- ROS: tudelft-iv/instance_stixels publishes stixel messages (separate repo instance_stixels_msgs). No Autoware stixel package was seen in the search results. — [GitHub](https://github.com/tudelft-iv/instance_stixels)
- No hit for stixel plus radar fusion. — [search summary, negative result]

### Inferences
- INFERENCE: the novelty window is real: stixel-like per-column messages from many monocular MCU nodes, converted into an Autoware occupancy grid, appear unpublished (absence in my searches, not proof; about 20 searches/fetches only).
- INFERENCE: stixel to grid conversion is simple (ray-cast per column: free from camera to stixel base, occupied at stixel, unknown behind), which is what the thesis testbench free-space message already approximates.

### Gaps
- Did not search Google Scholar/IEEE Xplore directly; coverage of IV/ITSC/ICRA is by web search only.
- Cranfield thesis "Stixel based scene understanding for autonomous vehicles" appeared in results but was not read. — [Cranfield](https://dspace.lib.cranfield.ac.uk/items/43b8cf0e-879d-4b06-acbe-952bb951b060)
- Autoware internals (occupancy grid map input format) not checked here.

## 5. Monocular depth accuracy per column vs LiDAR, failure modes

### Takeaway
No source found giving per-column monocular stixel depth error versus distance. General monocular depth error grows with range; StixelNExT++ itself drops off beyond about 30 m and is tied to training focal length.

### Cited Findings
- StixelNExT++: evaluated to 75 m but "preferred" at 30 m; performance drops beyond that; focal-length dependence; constant ground plane error on hilly terrain. — [arXiv 2507.06687](https://arxiv.org/html/2507.06687v1)
- StixelNet: error is in pixels (median under 3 px), which maps to metric error that grows with range for a flat-ground contact-point geometry. — [BMVC PDF](https://bmva-archive.org.uk/bmvc/2015/papers/paper109/paper109.pdf)
- A 2026 long-range dataset study (KITScenes) reports systematic depth shortfall starting at 75 to 125 m and poor performance beyond 200 m for monocular methods. — [arXiv 2606.02956](https://arxiv.org/pdf/2606.02956) (search summary; paper not opened)
- StixelNExT notes noisy LiDAR labels for vegetation and narrow LiDAR vertical FOV limiting KITTI labels. — [arXiv 2407.08277](https://arxiv.org/html/2407.08277v2)

### Inferences
- INFERENCE: for flat-ground contact-point depth z = f*h/(v - v_h), depth error grows with z squared per pixel error; at 256 px this is much coarser than at Full HD (ASSUMED geometry, not measured). Worth quantifying in the thesis.
- Failure modes to expect: occlusion, vegetation, non-flat roads, elevated objects (over-hanging), unseen classes, focal length mismatch.

### Gaps
- Error-vs-distance table for monocular stixel or column depth: not found.

## 6. Gaps and thesis novelty (summary of what appears open)

### Takeaway
Open and plausibly novel: (a) tiny int8 StixelNExT-like model at 256 px with output-size accounting, (b) fusion of many monocular column messages into an Autoware-style grid, (c) bandwidth vs quality curves, (d) a free-space metric tied to footprint errors.

### Cited Findings
- StixelNExT++ gives no byte counts, no embedded benchmark, no multi-camera fusion. — [arXiv 2507.06687](https://arxiv.org/html/2507.06687v1)
- StixelNExT gives no embedded or bandwidth numbers. — [arXiv 2407.08277](https://arxiv.org/html/2407.08277v2)
- Our own testbench numbers (footprint wrongly free 15 to 23 % vs 5.6 % LiDAR; 64 B free-space message per node) are MEASURED in the thesis repo; not re-verified here.

### Inferences
- INFERENCE: concrete, testable thesis variants: (1) train a 32-column x depth-bin head on the existing 256 px backbone using LiDAR-derived column labels from our simulator, measure F1 vs bytes; (2) compare per-column free-space distance only (64 B) against multi-layer stixels (obstacle top/bottom, depth) at 2 to 4 B per stixel (ASSUMED sizes); (3) fuse overlapping camera columns by depth consistency into a polar or Cartesian grid.
- Risk: label source. StixelNExT shows LiDAR-trained labels work, but our footprint error stems from monocular localisation; stixel depth does not fix that unless range is trained directly.

### Gaps
- No verified literature on stixel message coding (entropy coding, delta coding) for low-bandwidth links.
- Whether the 2025/2026 literature has since published an MCU stixel/free-space network: could not be excluded by the searches done.
