# M06 plan: node perception model (draft, 2026-11-30)

Proposed revisions after the promotor-style review of steps 1 and 2 (R1 option a decided as D4 on 2026-11-30,
the others not yet decided):
[`PLAN_REVISION_DRAFT.md`](PLAN_REVISION_DRAFT.md).

Design for a semester-2 study: one int8 model on an STM32N6-class node NPU that detects road users in Autoware's
classes, gives a free-space output Autoware can use, and serves traffic-light requests from the central unit (send
the crop, or classify on the node when the frame budget allows). The study characterises it against Autoware's
default camera detector. Written by Claude as planning input for the author; not text for the supervisors. Moved here from
`M03_offline_analysis/research_notes/` when M06 was opened (2026-11-30); decisions taken so far are in section 9.

Labels as in the repository: MEASURED, SOURCED [n], DERIVED, ASSUMED. "To verify" marks a claim read from a search
summary, a mirror or a model card, not checked at the primary source. The STM32N6 is a candidate node device, not
the chosen part.

Context in this repository: [model comparison](../../M03_offline_analysis/model_comparison/model_comparison.md) (what fits on the N6,
Autoware on Jetson), [node device throughput](../../M03_offline_analysis/research_notes/Node%20device%20throughput/node_device_throughput.md),
[stixels and compact representations](../../M03_offline_analysis/research_notes/Smart%20camera%20node%20research%20gaps/stixels_compact_representations.md),
the traffic-light interface analysis (`M03_offline_analysis/fusion/traffic_lights.py`, M03 PROGRESS 2026-11-23/24) and
the supervisor remarks in the weekly logbook comments (wk3, wk7, wk8).

## 1. Research question and hypotheses

Question: can a model that fits the node frame budget (33.3 ms at 30 fps, ASSUMED target) reach Autoware-level
detection of road users, given the angular resolution (px/deg) a node layout gives it, while also producing the
free-space and traffic-light outputs Autoware's planning uses?

- **H1 (detection).** A zoo-sized int8 detector (about 0.2 to 0.6 GMACs at 256 px), fine-tuned on driving data in
  Autoware's 8 classes, reaches recall within X points of Autoware's YOLOX-s+ at 960 px for cars and pedestrians,
  per distance band, when the node optics give it the same px/deg (the model-level test). D4 adds the layout-level
  test: per sector of a requirement set, at an equal FP budget per vehicle, more nodes allowed. X: see D4 (section 9; set by the author on
  2026-11-30 as X = 0 per sector with more nodes allowed, still to confirm with the supervisors). So far only
  pedestrians are checked at equal FP; vehicles not yet.
- **H2 (multi-task).** A free-space head on the same backbone adds less than Y ms (to set) on the N6, so detection
  plus free space stays within 33.3 ms.
- **H3 (traffic lights).** With the ROI known from the map, a small classifier on a crop from the full sensor frame
  reaches Autoware's classifier state accuracy on the same crops, within the time left in the frame budget; if not,
  the node sends the crop.

H1 as the first task of next semester is the author's own proposal, given in a reply to the supervisors: "no public
driving-trained detector fits an MCU; a first task next semester is fine-tuning a zoo model on BDD100K or nuImages"
(author's logbook reply, wk7/wk8; attribution corrected 2026-11-30).

## 2. What the node must deliver, mapped to Autoware

| Output | What Autoware does with it | Autoware reference model | Node design choice |
|---|---|---|---|
| 2D boxes, 8 classes | camera-LiDAR ROI fusion | YOLOX-s+ detection head, int8, 960 px; classes UNKNOWN, CAR, TRUCK, BUS, BICYCLE, MOTORBIKE, PEDESTRIAN, ANIMAL (MEASURED from `label.txt` in M02 `ml_models/tensorrt_yolox/`) | detection head, same 8 classes (decision D2: all 8 kept) |
| Semantic mask, 16 classes | `segmentation_pointcloud_fusion`: removes LiDAR points that fall on "less interesting" classes (building, wall, road, vegetation by default, to verify) [A3] | seg head of the same model, 0.70 M params, 9.52 GMACs at 960 px (MEASURED); classes others, building, wall, obstacle, traffic_light, traffic_sign, person, vehicle, bike, road, sidewalk, roadPaint, curbstone, crosswalk_others, vegetation, sky (MEASURED from `semseg_color_map.csv`) | **free-space boundary per image column** (StixelNet-style [B1], [B2]) as primary output; optional coarse mask with a few classes at 1/8 resolution (decision D3). The author prefers the boundary over segmentation plus a column scan (author's logbook reply, wk3); the promotor called image-to-boundary an optimisation opportunity (wk3) |
| Traffic-light state | `traffic_light_map_based_detector` projects map lights to image ROIs, `traffic_light_fine_detector` (YOLOX-s, fp16, batch 6, about 17,000 internal images, to verify) refines them, `traffic_light_classifier` (MobileNetV2 at 224 x 224 or EfficientNet-b1 at 128 x 128, to verify) gives the state [A1], [A2] | three networks on the central GPU | ROI request from the central unit; node returns state (option T2) or crop (T1), see section 5 |

Note on the free-space choice: Autoware consumes a mask, not a boundary. A boundary can be rasterised into a
"drivable / not drivable below the boundary" mask, or fed to the occupancy grid as in M03 (`fusion/freespace.py`).
Which of the two the thesis adopts is decision D3.

## 3. Candidate starting models

| Start point | Task | Pretrained on | Why | Caveat |
|---|---|---|---|---|
| ST YOLOX-nano d033_w025 (`st_yoloxn`) | det | COCO person [C1] | 9.42 ms at 256 px on the N6 (SOURCED [C1]), same YOLOX family as Autoware's detector, so the head and loss match; ST's zoo services provide training and quantization scripts [C2] | person only: the head must be retrained for 8 classes; whether `st_yoloxn` is in the zoo training service is to verify [C2] |
| YOLO11n / YOLO26n / YOLOv8n via ST's Ultralytics fork | det | COCO-80 (includes car, truck, bus, bicycle, motorcycle, person, traffic light) | ST documents the train, export, quantize and deploy path for the N6 [C3]; COCO-80 is a closer start for road users than COCO person | 20.99 to 26.39 ms at 256 px (SOURCED [C1]): little room left for other heads |
| Megvii YOLOX-nano (official) | det | COCO-80 | same architecture as Autoware's, COCO-80 weights | uses SiLU activations; TIER IV switched to ReLU for quantization friendliness [A4] (to check for the N6) |
| TriLiteNet tiny / small | det + drivable area + lane | BDD100K | closest public multi-task model: 0.15 M params / 0.55 GFLOPs (tiny) and 0.59 M / 1.99 GFLOPs (small) [B3] | detection is vehicles only; not tested on an NPU in the sources found |
| TwinLiteNet+ Nano | drivable area + lane | BDD100K | 0.03 M params, 0.57 GFLOPs [B4]: a reference for how small a segmentation head can be | segmentation only |
| Autoware YOLOX-s+ seg16 (teacher, not deployable) | det + seg | TIER IV internal data (not public) | pseudo-labels in exactly Autoware's 8 + 16 classes, so student and baseline share a label space; ONNX already in M02 | Apache-2.0 per the model card [A5], see section 11 |
| Autoware traffic-light classifier (teacher) | TL state | 83,400 TIER IV internal images of Japanese traffic lights (vehicle classifier) [A6] | same role for H3 | Apache-2.0 per the model card [A6]; trained on Japanese lights, so states and shapes may not transfer to European data |
| Autoware `yolox_s_car_ped_tl_detector` (reference) | det: cars, pedestrians, traffic lights | not documented | one Autoware network that already combines road users and traffic lights at 960 x 960; a reference for the det + TL design | listed in the `tensorrt_yolox` repository [A5]; not profiled yet |

Recommended default: **backbone and detection head from ST YOLOX-nano** (fastest, same family as the baseline), with
COCO-80 YOLOX-nano weights as an alternative initialisation if the person-only weights fine-tune badly; YOLO11n as
the comparison arm already used in M03.

## 4. How to edit the model

1. **Detection head.** Replace the 1-class head with Autoware's 8 classes (D2). YOLOX heads are decoupled (class, box,
   objectness), so only the class branch changes shape. UNKNOWN and ANIMAL are rare in public driving data; their
   label mapping per dataset (for example nuScenes `animal`) and the number of training boxes must be reported, and
   the teacher's pseudo-labels may be the main source for them.
2. **Free-space head.** A small branch from the stride-8 or stride-16 feature map that outputs, per image column bin,
   the row of the nearest obstacle bottom plus a "no obstacle" flag (StixelNet formulation [B1]). At 256 px with 4 px
   bins that is 64 outputs per frame (DERIVED). Labels: LiDAR ray-cast projected into the image, as StixelNExT does
   [B2] and as M03's free-space reference already computes.
3. **Optional coarse mask.** If D3 asks for a mask: a light decoder at 1/8 resolution (32 x 32 at 256 px, DERIVED)
   with 4 to 6 merged classes (road, sidewalk, vehicle, person, vegetation, other; ASSUMED grouping of the 16).
4. **NPU-friendly operators.** Check every new layer against the Neural-ART operator table [C4]. Known issues: the two
   Resize layers of the zoo models run on the CPU and take 16 to 24 % of the time (wk8, author's Developer Cloud
   report); use nearest upsampling the NPU supports or a ConvTranspose (listed for Neural-ART [C4], to verify per
   configuration). A per-channel U-Net with skip connections failed Neural-ART compilation in one community report
   [C5], so add the decoder in small steps and compile after each.
5. **Quantization.** int8 weights per channel, activations per tensor (w8a8) [C4]. Start with post-training
   quantization through the zoo quantization service, calibration frames from the target data (not COCO); move to
   quantization-aware training if int8 loses more than about 1 AP point (ASSUMED threshold). One BDD100K study found a
   distilled small student lost 5.6 % mAP at int8 against 23 % for its large teacher [D1], which supports training the
   student with distillation before quantizing.
6. **Distillation.** Use the Autoware model as teacher: (a) pseudo-labels on unlabelled frames (nuScenes sweeps, CARLA)
   in its own label space, (b) optionally feature or logit distillation. Evaluate only on human labels, never on teacher
   output, to keep the comparison with the teacher fair.

## 5. Traffic lights on the node: request, crop or classify

Existing analysis (M03, `fusion/traffic_lights.py`, ASSUMED light sizes): a 256 px node sees a light head as 2.4 px at
25 m, too small; the central crop works from 10 to 37 m. Hence the chosen interface: forward nodes accept a central ROI
request; option T2 (state back, under 0.01 Mbit/s, DERIVED) preferred, T1 (crop back, about 3.9 Mbit/s for 4 lights,
64 x 64 RGB, 10 Hz; ASSUMED sizes, DERIVED) as fallback. The promotor: "we can send crops, not that critical" (wk7).

Design:

- The **ROI comes from the map** (Autoware's map-based detector, run centrally or sent ahead from the predicted pose).
  The node therefore needs no traffic-light detector, only a crop and a classifier. This replaces Autoware's fine
  detector plus classifier with one small classifier.
- The **crop is taken from the full sensor frame**, before the downscale to 256 px. On the N6 the camera pipeline
  (DCMIPP) has several pipes, one of which can deliver an unprocessed or differently scaled stream (SECONDARY source in
  the device note, to verify), so a second, cropped output is plausible in hardware.
- **Scheduler on the node:** each frame runs detection + free space first. If time remains and a request is pending,
  run the classifier on the crop (T2); otherwise send the crop (T1). The decision is logged per frame, so the study can
  report how often each path is taken.
- **Classifier:** a small CNN at 32 x 32 to 64 x 64 px (ASSUMED) with Autoware's state set; teacher: Autoware's
  classifier on the same crops. Its N6 latency is not known yet (Developer Cloud). Whether one firmware can hold two
  networks and switch between them per frame is to verify in ST Edge AI Core.
- **Data:** DTLD (more than 230,000 lights, 2 Mpx, German cities) [E1]; Bosch Small Traffic Lights (about 24,000
  lights, 1280 x 720, non-commercial licence) [E2]; BDD100K (traffic-light boxes with a colour attribute, to verify);
  CARLA lights for the closed loop (note: the M05 CARLA runs freeze all lights green, PREREGISTRATION).

## 6. Data

| Dataset | Use | Labels | Note |
|---|---|---|---|
| nuScenes (keyframes and sweeps) | evaluation on the M03 pipeline; pseudo-labels from sweeps | 3D boxes projected to 2D (M03 already does this) | same frames as all M03 results, so H1 results line up with the earlier tile test |
| nuImages | detection and surface fine-tuning | 2D boxes, instance masks, surface masks (to verify) | same sensor rig as nuScenes |
| BDD100K | detection, drivable area, traffic lights | 10 det classes, drivable area, lanes (to verify) | used by TriLiteNet and TwinLiteNet+ [B3], [B4], so their numbers are comparable |
| DTLD, BSTLD | traffic-light classifier | boxes + state | state taxonomies differ, map to Autoware's |
| CARLA (M05) | closed loop, ground truth for free space | perfect labels | domain gap to real data |

Node emulation: all training and evaluation images are made at the node's px/deg, by cropping and resizing the
nuScenes or BDD frames to the node FOV (the M03 tile emulator does this for nuScenes). Train at the px/deg you
evaluate at.

## 7. Characterisation against Autoware

| Axis | Node model | Autoware baseline | Metric |
|---|---|---|---|
| Detection | int8 on the N6 (ORT int8 emulation for accuracy, Developer Cloud or board for time) | YOLOX-s+ at 960 px, run offline from the M02 ONNX (interim test P4) | recall and AP per class and distance band (0 to 10, 10 to 20, 20 to 40, over 40 m), same nuScenes labels; sweep of px/deg and node count |
| Free space | boundary head | Autoware has no camera free space; reference is the LiDAR ray-cast of M03 | wrongly freed area, boundary row error per column |
| Traffic lights | node classifier on the requested crop | Autoware classifier on the same crop | state accuracy per distance; share of frames served on the node vs crop sent |
| Cost | latency, internal RAM, weights flash on the N6 | Jetson latency from the model comparison (SOURCED, TIER IV 2023) | ms per frame against 33.3 ms |
| End to end | node outputs in the M05 CARLA closed loop | Autoware with its own camera detector | M05 mission metrics (later, after M05) |

## 8. Plan (semester 2, order and gates; durations ASSUMED)

1. **Baseline on nuScenes** (P4): Autoware YOLOX-s+ at 960 px offline, recall per distance band. Reuses M02 ONNX and M03
   scoring. Gate: numbers exist for the same frames as the tile test. **Done 2026-11-30** (`baseline/`, PROGRESS).
2. **Zoo models as they are**: ST YOLOX-nano and YOLO11n person-only at node px/deg, int8 emulation (extends P2).
   **Done 2026-11-30** (`zoo/`, PROGRESS).
3. **Fine-tune detection** on nuImages or BDD100K in Autoware's classes, then distil from the Autoware teacher. Gate:
   H1 answered against the D4 per-sector targets on a held-out set (P5 / R2); Developer Cloud confirms latency.
4. **Add the free-space head.** Gate: compiles on Neural-ART, H2 timing.
5. **Traffic-light classifier and scheduler.** Gate: H3, and the share of frames with budget left.
6. **Quantization study**: PTQ vs QAT, per-channel, effect per class and distance.
7. **Board or Developer Cloud measurements** of the final model; closed loop in M05 if time allows.

Compute: training runs on the RTX 3060 Laptop (6 GB VRAM) for nano-sized models; larger runs on VSC or the A212
desktop (wk7, wk8). Estimate VRAM and time per run before starting.

## 9. Decisions for the author and the supervisors

- **D1 (decided 2026-11-30):** a new study, M06 (this folder).
- **D2 (decided 2026-11-30):** all 8 Autoware classes (UNKNOWN, CAR, TRUCK, BUS, BICYCLE, MOTORBIKE, PEDESTRIAN,
  ANIMAL).
- **D3 (open):** free-space output: boundary only, coarse mask, or both. Not decided yet; settle it with a small
  experiment before step 4 of the plan: build all three heads on the same backbone and compare (a) extra N6 latency
  and memory, (b) wrongly freed area against the M03 LiDAR ray-cast, (c) which Autoware consumer each can feed
  (`segmentation_pointcloud_fusion` needs a mask; the M03 occupancy route takes a boundary).
- **D4, X decided 2026-11-30 by the author; Y open:** X = 0 against Autoware. A node layout passes H1 only if, in
  every sector, the nodes reach the absolute per-frame recall of fully visible pedestrians that the conventional
  6-camera rig reaches there with Autoware's YOLOX-s+ on full images (more nodes allowed), at an equal FP budget
  per vehicle (the rig's 6 x 0.46 = 2.76 FP per frame shared by the N nodes). Today that target is 0.73 to 0.76 at
  the urban_50 ranges (up to 0.81 for urban_50_radar). Result with today's models (nuScenes mini, P5; M06 PROGRESS
  and M03 `results/analytic/p2_fp_budget_layout.csv`, DERIVED from MEASURED fits): at X = 0 no layout is
  consistent. For the emulated YOLO11n int8 (not deployed on the board, P2) the plateau stays above the highest sector target (0.757) up to N = 22 and drops below it from N = 24, but wherever it is above, the layout needs 2.0 to 2.6 times the nodes the budget allows (24 for 12, 29 for 14, 42 for 18, 56 for 22); at
  X = 0.05 34 nodes at 1x would be consistent. The deployable ST YOLOX-nano fails at every N. (Under the earlier
  per-camera FP rule the node plateaus were 0.67 and 0.54, `results/detect_model_m06.json`.) Step 3 therefore
  needs a node plateau above the highest sector target, at least 0.76 for urban_50 (0.81 for urban_50_radar), at the
  per-node budget of the layout it implies, plus room for the evaluation interval (about +/- 0.06 on nuScenes mini,
  from the step 2 gap intervals): necessary, not sufficient. Open caveats: P5; no tracking; the budget does not
  count duplicate detections of a person as FP. To confirm with the supervisors; a promotor-style review
  (2026-11-30) suggests stating it as non-inferiority on a held-out set at an equal FP-per-vehicle budget, reporting
  the X-against-node-count curve (`p2_curve_swap.csv`, `p2_fp_budget_layout.csv`) with X = 0 as one point, and R1
  option (b) as the mission-level check.
  The relative criterion of M03's r1 is reported only as the earlier result. Y (H2, free space) still to preregister.
  Background: `docs/PLAN_REVISION_DRAFT.md` R1 (option a).
- **D5 (checked 2026-11-30):** the model cards declare Apache-2.0 for the weights; see section 11 for what this does
  and does not cover.

## 10. Risks

- Accuracy at low px/deg: one 256 px node per camera gave pedestrian recall 0.00 beyond 20 m (MEASURED, M03 H1).
  Update 2026-11-30: at the n3_o50 scale the pixels are not the limit (Autoware loses no recall there); most of
  the gap is the model, with network input size up to 0.05 of it (PROGRESS, pixel-height and probe entries); the
  layout limits at a single 256 px view per camera (n1), and on t116 tiling and input weigh more than capacity.
- Operator support and memory for a multi-head model on Neural-ART [C4], [C5].
- Label-space mismatch between datasets and Autoware's classes; mapping must be documented per dataset.
- Licences: BSTLD non-commercial [E2]; Autoware weights Apache-2.0 per model card only (section 11).
- The N6 numbers transfer to "STM32N6-like" devices only roughly; keep the model description device-neutral (GMACs,
  weights, operators) so other NPUs can be compared later.

## 11. Licence of the Autoware models (checked 2026-11-30)

What was read (Hugging Face model cards of the Autoware Foundation, via a fetch on 2026-11-30):

- `AutowareFoundation/tensorrt_yolox`, `traffic_light_classifier` and `traffic_light_fine_detector`: licence field
  "apache-2.0" and a model-card row "License: Apache-2.0" on all three [A5], [A6], [A7]. No non-commercial or
  research-only clause and no extra attribution requirement was found. No separate LICENSE file sits next to the
  weights; the declaration is the uploader's metadata.
- Training data: "not publicly documented" for the T4 fine-tuned YOLOX variants (including the seg16cls default)
  [A5]; the traffic-light classifier was fine-tuned on 83,400 TIER IV internal images, the fine detector on about
  17,000 [A6], [A7]. The weights are open, the data is not.
- The weights were first hosted at `awf.ml.dev.web.auto/perception/models` (the URL Autoware's ansible role
  downloads from); that store's own licence statement was not read. TIER IV's `trt-yoloXP` repository has no LICENSE
  file and no statement on weight licences; it notes that models with lane segmentation are "exclusive to Co-MLOps
  partners" (an access restriction on other models, not on the ones used here) [A4].
- The Autoware repository LICENSE is the Apache License, Version 2.0 (January 2004), full standard text (provided by
  the author from the repository, 2026-11-30; the fetch itself got HTTP 503) [A8]. This covers the Autoware code; the
  weights carry their own Apache-2.0 declaration on the model cards. Not read: Autoware documentation pages on models
  (redirect).

What Apache-2.0 asks when redistributing the work or a derivative (sections 4 and 6 of the licence [A8]): include a
copy of the licence, mark modified files as changed, keep existing copyright and attribution notices, pass on a NOTICE
file if the work has one (none was seen next to the weights), and no use of the licensor's trademarks beyond
describing the origin. Whether a student trained on the teacher's pseudo-labels counts as a derivative work of the
weights is a legal question this note does not settle; attributing the teacher costs nothing.

Consequence for M06: using the Autoware weights as a teacher (pseudo-labels, distillation) and as the evaluation
baseline is consistent with Apache-2.0. Keep attribution (model name, source, licence) in the thesis and with any
released student weights, and ship a copy of the Apache-2.0 text with them. The open dependency is the training
data: it is TIER IV internal and undocumented, so the teacher's biases (Japanese roads, its own class definitions)
cannot be checked and must be named as a limitation.

## References

[A1] Autoware Foundation, "autoware_traffic_light_fine_detector," Autoware Universe documentation and Hugging Face
     model card `AutowareFoundation/traffic_light_fine_detector`. [Online]. Available:
     https://autowarefoundation.github.io/autoware_universe/main/perception/autoware_traffic_light_fine_detector ;
     https://huggingface.co/AutowareFoundation/traffic_light_fine_detector (read via search summary, Nov. 30, 2026; to verify).
[A2] Autoware Foundation, "autoware_traffic_light_classifier," Autoware Universe documentation. [Online]. Available:
     https://autowarefoundation.github.io/autoware_universe/main/perception/autoware_traffic_light_classifier
     (read via search summary, Nov. 30, 2026; to verify).
[A3] Autoware Foundation, "segmentation pointcloud fusion," image_projection_based_fusion documentation. [Online].
     Available: https://autowarefoundation.github.io/autoware.universe/main/perception/image_projection_based_fusion/docs/segmentation-pointcloud-fusion/
     (read via search summary, Nov. 30, 2026; default label flags to verify in the config file).
[A4] TIER IV, "trt-yoloXP," GitHub. [Online]. Available: https://github.com/tier4/trt-yoloXP (ReLU6 for quantization;
     read via search summary, Nov. 30, 2026).
[A5] Autoware Foundation, "tensorrt_yolox," Hugging Face model card and file list. [Online]. Available:
     https://huggingface.co/AutowareFoundation/tensorrt_yolox (accessed Nov. 30, 2026; licence field apache-2.0).
[A6] Autoware Foundation, "traffic_light_classifier," Hugging Face model card. [Online]. Available:
     https://huggingface.co/AutowareFoundation/traffic_light_classifier (accessed Nov. 30, 2026; licence field
     apache-2.0).
[A7] Autoware Foundation, "traffic_light_fine_detector," Hugging Face model card. [Online]. Available:
     https://huggingface.co/AutowareFoundation/traffic_light_fine_detector (accessed Nov. 30, 2026; licence field
     apache-2.0).
[A8] Apache Software Foundation, "Apache License, Version 2.0," Jan. 2004, as the LICENSE of the Autoware repository,
     https://github.com/autowarefoundation/autoware/blob/main/LICENSE (text supplied by the author, Nov. 30, 2026).
     [Online]. Available: http://www.apache.org/licenses/LICENSE-2.0
[B1] D. Levi, N. Garnett, E. Fetaya, "StixelNet: A deep convolutional network for obstacle detection and road
     segmentation," in Proc. BMVC, 2015. [Online]. Available: https://bmva-archive.org.uk/bmvc/2015/papers/paper109/index.html
[B2] "StixelNExT: Toward monocular low-weight perception for object segmentation and free space detection,"
     arXiv:2407.08277, 2024 (authors to add from the paper).
[B3] "TriLiteNet," arXiv:2509.04092, Sep. 2025 (authors and exact figures to verify; abstract says 0.14 M params for
     tiny, introduction 0.15 M).
[B4] "TwinLiteNet+: An enhanced multi-task segmentation model for autonomous driving," arXiv:2403.16958 (authors to add).
[C1] STMicroelectronics, "STM32 model zoo," commit 1423c78 (values as in the model comparison, reference [4] there).
[C2] STMicroelectronics, "STM32 model zoo services," GitHub. [Online]. Available:
     https://github.com/STMicroelectronics/stm32ai-modelzoo-services (training and quantization services; models
     supported per task to verify).
[C3] STMicroelectronics, "How to deploy Ultralytics YOLO models to STM32N6," ST wiki. [Online]. Available:
     https://wiki.st.com/stm32mcu/wiki/AI:How_to_deploy_Ultralytics_YOLO_models_to_STM32N6
[C4] STMicroelectronics, "Neural-ART: supported operators and limitations," ST Edge AI Core documentation. [Online].
     Available: https://stm32ai-cs.st.com/assets/embedded-docs/stneuralart_operator_support.html (read via search
     summary, Nov. 30, 2026).
[C5] ST Community, "STM32N6 Neural-ART optimization fails with Oauto did not find valid compile options after
     successful U-Net quantization," thread 167765. [Online]. Available: https://community.st.com/edge-ai-134/stm32n6-neural-art-optimization-fails-with-oauto-did-not-find-valid-compile-options-after-successful-u-net-quantization-167765
     (unresolved in the snippet read).
[D1] "Edge AI for automotive vulnerable road user safety: Deployable detection via knowledge distillation,"
     arXiv:2604.26857, 2026 (authors to add; figures read via search summary, to verify).
[E1] Ulm University, "DriveU Traffic Light Dataset (DTLD)." [Online]. Available:
     https://www.uni-ulm.de/en/in/institute-of-measurement-control-and-microtechnology/research/data-sets/driveu-traffic-light-dataset/
[E2] Bosch, "Bosch Small Traffic Lights Dataset," Zenodo record 12706046. [Online]. Available:
     https://zenodo.org/records/12706046
