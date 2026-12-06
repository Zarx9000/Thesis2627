# M03 offline analysis: progress

Dated log of the many-nodes study, newest first. Results up to 2026-11-16 and the full text of the longer entries
below: [`PROGRESS_ARCHIVE.md`](PROGRESS_ARCHIVE.md). Write-up of the results: [`report.md`](report.md).

## 2026-12-06: node count of n3_o50 corrected in the model comparison

`model_comparison/model_comparison.md` and the Excel workbook (`scripts/make_excel.py`, rebuilt) called the n3_o50
tiling "3 nodes per camera". It is 5 nodes per camera, each seeing a third of the view with 50 % overlap (M03
`TILINGS`: 1600 / 3 px wide, 5 tiles). Numbers unchanged (0.48, 0.46, +0.19); only the label. Found while checking
the M06 weekly update, which uses 5.
Same day: the training data of the Autoware models is now "Autoware's own data, not public" (YOLOX-s+, the
Jetson rows) and "not documented" (YOLOX-tiny) instead of "TIER IV data", with note k and reference [12] (Autoware's
Hugging Face model card: training data of the T4 fine-tuned variants not publicly documented; nothing for yolox-tiny).
Workbook rebuilt.

## 2026-12-04: params and GMACs of the remaining node models

MEASURED graph counts: st_yoloxn_d033_w025 0.110 / 0.307 GMACs at 192 / 320 px, d050_w040 256 0.509, yolo26n 256
0.417 (2.42 M), yolov8n 256 0.647 (3.04 M, person-only file; 80-class export 0.700). The workbook
holds person-only size and latency; yolov11n person-only: 2.58 M, 0.506 GMACs, counted from ST's `.tflite` with
the new `model_comparison/scripts/tflite_profile.py`. The d033 256 int8 file repeats the earlier 0.196.
Detail: [`model_comparison/README.md`](model_comparison/README.md).

## 2026-12-04: model comparison as an Excel workbook

`model_comparison/scripts/make_excel.py` writes `results/model_comparison.xlsx` (three tables with charts; Jetson
rows left out). `model_comparison.md`, its CSV and the Table 1 figure still contain the Jetson rows.
Detail: [`model_comparison/README.md`](model_comparison/README.md).

## Current phase (updated 2026-11-30)

Interim milestone: first draft of the interim report to the supervisors due Thu 17 Dec 07:00 (plan, task board and
evidence register in Notion, see the 2026-11-26 entry).

Now: the 4 Dec report: model comparison ([`model_comparison/`](model_comparison/README.md), board runs and
same-data pedestrian recall added 2026-11-30) and the replies owed (fact sheets in
[`research_notes/Interim inputs 2026-11-30/`](research_notes/Interim%20inputs%202026-11-30/README.md)).

Then: tests P1 to P6 of the interim plan. P4 (YOLOX 960 px as reference) done in M06 for pedestrians
(`../M06_node_perception_model/`); P2 and P4 carried into the layout verdict on 2026-11-30 (log below; under M06
decision D4, X = 0, no node layout passes with today's models); P5 (thresholds and fusion tuning on held-out frames) open.

Parked since 2026-11-23: Autoware closed loop (promotor feedback week 7).

## Open questions for supervisors (from 2026-11-16, updated 2026-11-29)

- Is 30 Hz a requirement or a target? At 256x256 the STM32N6 has about 4 ms of margin.
- Is highway driving in scope? If yes, a long-range radar (or tele nodes) is unavoidable.
- May nodes sit behind the windscreen or on the roof, or only in the body shell? Low mounting is exposed to dirt.
- Which bus: an SDV bus (CAN FD/XL, 10BASE-T1S, 100BASE-T1; author's preference) or SPI/UART point to point (suggested
  for an MCU node)?
- Is end-to-end mission testing part of track 1, or does track 1 end at perception (track 2 closes the loop)?
- May the nodes send ROIs or coarse masks (a few hundred bytes) instead of only objects? In the fusion testbench this changes mAP by a factor of 2 to 3.
- Must the node interface support full Autoware planning (free space, unknown obstacles, traffic lights), or only object-level tasks?

## Next steps

- The "Now" and "Then" items of the current phase.
- Replies owed to the supervisors. Fact sheet done 2026-11-30, reply still to write: week-8 CARLA results, the
  deployment pipeline, weights in external memory, the block diagram
  ([`research_notes/Interim inputs 2026-11-30/`](research_notes/Interim%20inputs%202026-11-30/README.md)). Still
  open: the numbers-backed central-unit answer (facts in `research_notes/Central unit requirements/`), the MCU
  ranking spreadsheet, whether the 24 Nov proposal draft is the promised methodology overhaul.
- After the supervisor meeting: if ROIs or masks are allowed, size the node message and the per-node compute (YOLO + SegFormer) against the STM32N6 budget; feed `results/fusion/fusion_model.json` into `sim/`; hand the bundle definitions to the CARLA study. (from 2026-11-16)

## Log

### 2026-11-30: layout check at an equal FP budget per vehicle

`analytic/p2_curve_swap.py` now also reads M06 `results/zoo_fp_budget_plateau.csv` (node curves refitted with each of
N nodes at the rig's 2.76 FP per frame / N) and checks, for urban_50 and the full-image target, whether the solver
needs at most N nodes with that curve (`results/analytic/p2_fp_budget_layout.csv`; DERIVED from MEASURED fits; grid
N = 6, 10 to 48 in steps of 2, 64, 96). At X = 0 no N on the grid is consistent (YOLO11n plateau 0.78 at N = 12 but
24 nodes needed; 0.77 at 18 but 42 needed; side sectors fail from 24 on); at X = 0.05 the smallest consistent layout
is 34 nodes at 1x; the deployable ST model is consistent nowhere. Detail and caveats (P2, P5, duplicate and NMS
leniency in the budget): M06 PROGRESS, 2026-11-30.

### 2026-11-30: P2 and P4 in the layout verdict: it holds under the relative criterion, not the absolute one

`analytic/p2_curve_swap.py` reruns r1's layout solver (urban_50, pedestrian 1.75 m, ranges and lenses ASSUMED in r1)
with curves fitted in M06 (`../M06_node_perception_model/zoo/zoo_detect_curves.py`, M03's fitter and fit rule:
view-relative for nodes, image-relative for the full-image detectors). Both scripts assert their checks: M06's fit at
score 0.25 (tile boxes pooled without cross-tile NMS, as M03) reproduces M03's node curve, and the M03 curve under
r1's relative criteria reproduces r1. Curves (MEASURED fits, nuScenes mini, fully visible pedestrians 80 to 100 %):
node YOLO11n int8 at equal FP (with cross-tile NMS, as M06 step 2) plateau 0.67, absolute recall 0.5 at 37 px
(0.72 at a fixed score 0.25, with more false positives); deployable ST YOLOX-nano 0.54, 0.5 at 70 px; Autoware
YOLOX-s+ 960 px at 0.35 on full images 0.84 (pooled with the downscaled images 0.85, 0.5 at 16 px); M03's old
reference YOLO11n 1280 px 0.75, 0.5 at 58 px.
- Relative criterion (r1's: each detector at 50 % or 90 % of its own plateau): 17 nodes (h50, 1x) for both M06 node
  models, against M03's 18; the verdict "about 18 nodes" survives this criterion.
- Absolute criterion: per sector, the per-frame recall of fully visible pedestrians that the 6-camera rig reaches
  with Autoware's detector on full images, 0.73 to 0.76 for urban_50 (0.73 to 0.81 for urban_50_radar; pooled curve
  as a sensitivity: 0.76 to 0.78), minus a margin X. With today's models and this fit (FP per camera image;
  superseded for the FP accounting by the per-vehicle check in the entry above): at X = 0 and 0.05 no node
  count passes (plateau below the target); YOLO11n int8 at equal FP needs X = 0.10 (32 nodes 1x, 64 nodes 2x; with
  the pooled target X = 0.10 still fails the front-side sectors) or 0.20 (22 / 41); the deployable ST model fails
  every tested X. YOLO11n int8 is an onnxruntime emulation, not deployed on the board. Results:
  `results/analytic/p2_curve_swap.csv`, `p2_rig_recall.csv`.
- Three similar numbers, not to confuse: 0.666 = Autoware's pedestrian recall 0 to 50 m, visibility >= 2 (M06 step 2,
  all distances pooled); 0.67 = the YOLO11n node curve's plateau (fully visible pedestrians, ample pixels; equal
  by coincidence); 0.73 to 0.76 = Autoware's full-image curve evaluated at the pixel height a pedestrian has at
  each sector's required range on the rig's cameras.
- Reading: the verdict "18 nodes equal 6 cameras" rests on the relative criterion and on a weak reference. Against
  Autoware's detector, at X <= 0.05 the node model's plateau decides; at X = 0.10 and 0.20 the layout and the lens
  catalogue set the node count. D4 decided the same day by the author: X = 0 against Autoware (absolute), so no node
  layout passes with today's models; the report's verdict (section 6) needs rewording by the author.
- Caveats: the equal-FP threshold is set per camera image, so N nodes give about N / 6 times the rig's false
  positives (addressed by the per-vehicle check in the entry above); thresholds chosen on the evaluation frames (P5); single-frame
  recall without tracking, fully visible pedestrians only (optimistic for both sides); pedestrians only, nuScenes
  mini; only the curves changed, r1's requirements remain ASSUMED.

### 2026-11-30: board runs into git, fact sheets for the 4 Dec report

Developer Cloud benchmark CSVs of 26 Nov (STM32N6570-DK) added to `model_comparison/results/devcloud_2026-11-26/`;
`model_comparison/scripts/devcloud_summary.py` matches each run to its tflite by sha256: ST YOLOX-nano d033 256 px
9.70 ms, 320 px 13.51 ms, d050 256 px 20.13 ms, 0.1 to 3.0 % above the zoo, 800 MHz (MEASURED / DERIVED); memory
reading in `deployment_pipeline_and_memory.md` (link below). Model comparison: note f with M06's same-data pedestrian
recall, message and conclusions name the accuracy gap, note c reconciles the 20 GMAC/s, figures rebuilt (reviewer).
Promotor-style review of the 4 Dec material: message now leads with the accuracy gap and a per-vehicle compute
total (DERIVED); the two CPU Resize ops located in the PAFPN neck (MEASURED, graph), so a 256 px sensor does not
remove them; block diagram marks planned blocks and shows the node internals; CARLA note states the YOLO11n reference
and the missing end-to-end result; claims list records the gaps (no cost figure, RQ list, track scope).
Fact sheets for the 4 Dec report and the interim draft (deployment and memory, CARLA week 8, block diagram, candidate
claims P-a to P-e): [`research_notes/Interim inputs 2026-11-30/`](research_notes/Interim%20inputs%202026-11-30/README.md).

### 2026-11-30: P4 done in M06 (Autoware YOLOX-s+ as reference)

Autoware's detector on the same nuScenes images and labels: recall (0 to 50 m, IoU 0.3, visibility >= 2) person
0.67, vehicle 0.88 vs YOLO11n 1280 px 0.51 / 0.74 (MEASURED; Autoware at score 0.35, YOLO11n at 0.25). Node recall
relative to Autoware: t116 int8 0.80 / 0.70, n1 int8 0.23 / 0.59 at fixed scores. Pedestrian ratios
superseded by M06 step 2 (equal false positives: YOLO11n int8 t116 0.67, n1 0.38); vehicle ratios unchanged
(fixed scores, not rechecked). Relative recalls against YOLO11n in this log and in
`report.md` (now with a note in section 5.2) overstate the nodes. FP32 run; Autoware's training data unknown. Detail:
[`../M06_node_perception_model/PROGRESS.md`](../M06_node_perception_model/PROGRESS.md).

### 2026-11-30: node model study design (draft)

Plan for semester 2: one int8 node model with Autoware's 8 detection classes, a free-space boundary head and a
traffic-light path (central ROI request; state on the node if budget is left, otherwise the crop). Starting models,
edits, distillation from the Autoware model, data, characterisation against Autoware and decisions D1 to D5.
Detail: moved the same day to the new study M06, [`../M06_node_perception_model/docs/PLAN.md`](../M06_node_perception_model/docs/PLAN.md).

### 2026-11-30: model comparison, Autoware on Jetson instead of Autoware weights on the N6

Author's correction: the question was never Autoware's weights on the STM32N6, but Autoware's detector on Jetson-class
hardware (Orin computers are listed as Autoware-tested [11]). Added SOURCED Jetson latencies (TIER IV talk 2023, [10]): YOLOX-S+-Opt int8 960 x 960, Orin
about 4.1 ms GPU / 11.69 ms DLA (mapping to verify, network only ASSUMED), Xavier 10.05 ms GPU / 31.17 ms DLA; Autoware-tested Orin
computers [11]. Bridge rows moved out of Table 1 (kept in the CSV, note c); Table 1 and the chart rebuilt.
Detail: [`model_comparison/model_comparison.md`](model_comparison/model_comparison.md), note j.

### 2026-11-29: central unit, what needs a GPU (fact sheet)

For the owed answer to the promotor: [`research_notes/Central unit requirements/central_unit_facts.md`](research_notes/Central%20unit%20requirements/central_unit_facts.md).
Autoware runs CPU-only without its neural perception (SOURCED, Autoware docs); on this laptop's CPU (FP32,
onnxruntime) YOLOX-s+ 960 px takes 568.6 ms and CenterPoint 1.80 s per sweep (MEASURED, `model_comparison/scripts/ort_cpu_timing.py`),
34x and 18x over real time at 10 Hz (DERIVED). The reply itself is for the author to write.

### 2026-11-29: writing rule, open questions updated

New rule in `../CLAUDE.md`: text for the supervisors is written by the author, every claim with a number or a source.
Open questions and owed replies updated above; the author's Developer Cloud runs cited in the model comparison.

### 2026-11-29: repository rename and Claude Code setup

Folder renamed `many_nodes_study/` -> `M03_offline_analysis/` (the CARLA study became `M05_carla_node_layouts/`); paths in code, docs
and script usage lines updated, venv works from the new place (MEASURED: torch 2.14.1+cu126 imports). The obsolete
pointer `placement_study/README.md` was removed. Reviewer, promotor and housekeeper agents in `../.claude/agents/`,
rules in `../CLAUDE.md`. Details: root `README.md`, "History".
Later the same day all study folders were numbered per author in start order (M01 to M05 for Michiel, K01 for Kian; this study is M03, the CARLA study M05); table and collaboration rules in the root `README.md`.

### 2026-11-29: model comparison STM32N6 vs Autoware (started)

Rusci's remark of 29 Nov: table of STM32N6 detectors vs Autoware's, due in the 4 Dec report; work in
[`model_comparison/`](model_comparison/README.md). Autoware's default 2D detector is YOLOX-s+ in TensorRT **int8**
at a 960x960 letterbox (traced in source). `scripts/onnx_profile.py` (consistent on YOLO11n 640: 3.27 GMACs vs 3.25
DERIVED from the published GFLOPs): detection part 14.82 M params / 51.07 GMACs at 960 px; detection-only ONNX 3.63 GMACs at 256 px and 5.67
at 320 px (MEASURED). Risks: 14.13 MiB of int8 weights in flash (DERIVED; 16x YOLOX-nano, SRAM capacity is not the issue), and about 185 ms at 256 px at the N6
efficiency of YOLO11n (DERIVED, rough; reviewer check 2026-11-29). Same day, after a promotor-style review: message
paragraph and px/deg column added, semester-2 bullet rewritten as a research question, three non-fitting rows cut;
YOLOX-nano d033 256 px profiled (0.196 GMACs, 20.8 GMAC/s on the N6, same efficiency as YOLO11n, DERIVED) and
checked against its README; YOLOX-tiny profiled (10.73 GMACs at 960x608, about 60 ms at 256 px DERIVED). Second promotor-style pass: YOLO11n and YOLOv8n checked
against their READMEs (all match); YOLOX-tiny about 33 to 34 ms at 192 px (DERIVED), at best borderline rather than ruled
out. Next: AI-use line (author), int8 quantization + Developer Cloud run. Full entry: archive.

### 2026-11-26: interim report plan

Deadlines from the promotor's emails: draft 17 Dec 07:00, Toledo 4 Jan, slides 22 Jan 07:00, presentation 29 Jan.
Plan in Notion: "Interim report + presentation plan (Dec 2026 to Jan 2027)"
(https://app.notion.com/p/424874cd3ac08130a453e06ee34e545c): task board, outline with word budget (about 4,750
words), keep/rework/drop audit with tests P1 to P6, evidence register (claim -> script -> result file -> label).
Accuracy items: reference detector YOLO11n 1280 px vs the baseline YOLOX 960 px (P4); fusion tuned on evaluation
frames (P5); node curves not from a deployable model (P2). Check the STM32N6570-DK in the Developer Cloud before P1.
Full entry: archive.

### 2026-11-23 and 24: setup proposal, thesis proposal draft, traffic lights

After the week 7 feedback the Autoware closed loop is parked; context and reply draft in
[`HANDOFF_COWORK.md`](HANDOFF_COWORK.md). 24 Nov: thesis proposal drafted as a Claude Doc
(https://claude.ai/artifact/5nRkJMhKr21eBQLPSbqMxj, private): main RQ at a fixed per-node pixel budget P, RQ1 to
RQ4, H1 to H5, evidence table, 9 decisions for the supervisors; references [11], [12], [20], [21] still to verify.
Traffic lights: interface A on all nodes + C (central ROI requests) on forward nodes, option T2 (state on request,
under 0.01 Mbit/s) preferred (`fusion/traffic_lights.py`). Full entry: archive.

### 2026-11-18: copromotor meeting prep

Meeting material from existing results only (no new measurements): web page `reports/meeting_prep_copromotor.html`,
Word version `reports/meeting_prep_copromotor.docx` (`reports/make_meeting_docx.py`) and the main deliverable, the
26-slide deck `reports/meeting_prep_copromotor.pptx` (`reports/make_meeting_pptx.py`, source screenshots by
`reports/capture_sources.py`). Full entry with the slide contents: archive.

### 2026-11-18: node placement study

Moved on 2026-11-18 to its own repository; since 2026-11-23 it lives in this repository as `../M05_carla_node_layouts/`; it imports `common.py`, `sim/` and `results/calibration/` from here read-only. physical layouts of many low-res nodes on the CARLA Prius from real camera modules, literature rigs and pixel-density profiles, shown as dimensioned 3D models before any test. Phase 0 (literature) done.

### Up to 2026-11-16: archived

Go/no-go checks for node gating, literature positioning, fusion testbench (`report.md` Section 9), Autoware-complete
bundles and scaling (Section 11), cleanup, ODD speed sweep, review round 1, the 2026-11-09/10 setup log and
"Findings so far" per hypothesis: [`PROGRESS_ARCHIVE.md`](PROGRESS_ARCHIVE.md).
