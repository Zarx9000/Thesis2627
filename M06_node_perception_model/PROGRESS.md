# M06 node perception model: progress

Dated log, newest first. Plan: [`docs/PLAN.md`](docs/PLAN.md).

## Current phase (updated 2026-11-30)

Steps 1 and 2 done. Next: plan step 3 (fine-tune and distil on driving data) and the D3 head comparison before
step 4.

## Log

### 2026-11-30: step 2, ST YOLOX-nano as it is at node px/deg (pedestrians)

ST's st_yoloxn d033_w025 (COCO person, `qdq_int8.onnx` from zoo commit 1423c78, Git LFS, sha256 checked) on the M03
node tiles of all 2,424 images: 256 px on 8 tilings (4.0 to 24.8 px/deg), 192 and 320 px on n1, n3_o50, t116.
Decode as ST's services code (one anchor 0.5, score = objectness; a variant with objectness x sigmoid(class) gave
AP 0.38 vs 0.40 on 300 images, n3_o50, so ST's choice is kept).
Main finding: at a fixed score the ST model fires very often (after cross-tile NMS 5 to 29 false positives per
image at 256 px, precision 0.06 to 0.18 lower bound: several boxes per person), so recall at a fixed score
overstates it. At Autoware's false-positive rate (0.46 per image), pedestrian recall 0 to 50 m (IoU 0.3,
visibility >= 2, MEASURED): ST 256 px 0.17 (n1, 4.0 px/deg) to 0.39 (n3_o50, 11.9 px/deg); ST 320 px n3_o50
0.44 (14.9 px/deg, 0.66 of Autoware's 0.67, best point); YOLO11n int8 256 px 0.15 to 0.43 (capped: cached only from
0.25). The two node models are close; both stay at about half to two thirds of Autoware. More nodes per camera do
not help beyond about 12 px/deg at equal false positives (t116 below n3_o50): each extra tile adds false positives.
AP (all distances, IoU 0.3): ST 0.10 to 0.46, Autoware 0.65.
Limits: ST's ONNX in onnxruntime emulates the N6 TFLite (not bit-identical); person only; nuScenes mini; tiles are
crops of nuScenes images. Code review (medium): coverage assert, check guard, AP labelled all distances, wording.
Detail: [`zoo/README.md`](zoo/README.md), `results/zoo_summary.csv`, `figures/zoo_recall_vs_pxdeg.png`.

### 2026-11-30: step 1, Autoware YOLOX-s+ baseline on nuScenes mini (P4)

Autoware's default detector (960 px, FP32 onnxruntime, score > 0.35, class-agnostic NMS 0.7) on the same 2,424 images
and projected 3D labels as the M03 tile test. Ground truth matches M03's exactly: 15,276 person / vehicle boxes
(16,057 with motorcycle and bicycle); recall uses the 10,388 with visibility >= 2.
Input format: values 0 to 255 (scaled to 0 to 1 the model detects nothing) and sigmoid in the graph (output range
check); BGR chosen over RGB on weak evidence, recall 0.85 vs 0.80 on 20 evaluation images with 75 boxes (MEASURED,
`results/baseline_input_check.csv`).
Results (MEASURED, IoU 0.3, visibility >= 2, 0 to 50 m): recall person 0.67, vehicle 0.88; YOLO11n at 1280 px 0.51 /
0.74. The gap grows with distance: person +0.04 at 0 to 10 m to +0.38 at 40 to 50 m, vehicle +0.04 to +0.20.
Relative to Autoware (ratio of 0 to 50 m recalls), 11.6 deg nodes (t116 int8) reach 0.80 (person) and 0.70
(vehicle), 1 node per camera (n1 int8) 0.23 and 0.59. AP person / vehicle 0.65 / 0.73 (IoU 0.3).
Comparability: Autoware at score 0.35 and NMS 0.7, the M03 detectors at 0.25 and NMS 0.5; Autoware's higher threshold
can only lower its recall, so the ratios against Autoware are, if anything, too generous to the nodes. Autoware's
training data is not public and may include scenes like nuScenes, so part of its lead may be domain advantage.
Person 70 to 100 m (n = 93) is not interpreted.
Weak classes (class-aware): trailer 0.00, motorcycle 0.16, bicycle 0.37. For 41 of 54 trailer labels the best
detection is a truck box that overlaps the truck label (tractor) more: one box covers tractor and trailer (MEASURED);
the 54 labels come from only 15 image positions, so few physical trailers. Precision 0.75 / 0.63 is a lower bound
(unlabelled far objects count as false).
Limits: FP32 instead of the deployed TensorRT int8 (delta not measured), nuScenes mini only, cv2 resize.
Code review (medium) and reviewer agent: fixes applied (AP matching, 100 m filter, check table saved, wording).
Detail: [`baseline/README.md`](baseline/README.md), `results/baseline_*.csv`, `figures/baseline_recall_vs_distance.png`.

### 2026-11-30: study opened

Opened from the node model design note written in M03 the same day (moved here as `docs/PLAN.md`). Decisions: D1 new
study M06; D2 all 8 Autoware classes; D3 (free-space output) open, to settle by a head comparison; D5 Autoware model
licence checked: weights Apache-2.0 per the Hugging Face model cards, Autoware repository LICENSE Apache-2.0 (text supplied by the author), training data not public (PLAN section 11).
