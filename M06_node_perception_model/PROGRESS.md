# M06 node perception model: progress

Dated log, newest first. Plan: [`docs/PLAN.md`](docs/PLAN.md).

## Current phase (updated 2026-11-30)

Step 1 done (Autoware baseline on nuScenes mini). Next: plan step 2 (zoo models as they are at node px/deg) and the
D3 head comparison before step 4.

## Log

### 2026-11-30: step 1, Autoware YOLOX-s+ baseline on nuScenes mini (P4)

Autoware's default detector (960 px, FP32 onnxruntime, score > 0.35, class-agnostic NMS 0.7) on the same 2,424 images
and projected labels as the M03 tile test; ground truth matches M03's exactly (15,276 person / vehicle boxes).
Input check: BGR, 0 to 255, sigmoid in the graph (recall 0.85 vs 0.80 RGB on 20 images; /255 gives no detections).
Results (MEASURED, IoU 0.3, visibility >= 2, 0 to 50 m): recall person 0.67, vehicle 0.88; YOLO11n at 1280 px 0.51 /
0.74, so Autoware is the stronger reference, mostly beyond 20 m (person 30 to 40 m: 0.58 vs 0.29). Relative to
Autoware, 11.6 deg nodes (t116 int8) reach 0.80 (person) and 0.70 (vehicle), 1 node per camera (n1 int8) 0.23 and
0.59. AP person / vehicle 0.65 / 0.73 (IoU 0.3). Weak classes: trailer 0.00 (one truck box covers tractor and
trailer), motorcycle 0.16, bicycle 0.37 class-aware. Precision is a lower bound (unlabelled far objects).
Limits: FP32 instead of the deployed TensorRT int8 (delta not measured), nuScenes mini only, cv2 resize.
Code review (medium): AP matching and the per-class distance filter fixed before commit.
Detail: [`baseline/README.md`](baseline/README.md), `results/baseline_*.csv`, `figures/baseline_recall_vs_distance.png`.

### 2026-11-30: study opened

Opened from the node model design note written in M03 the same day (moved here as `docs/PLAN.md`). Decisions: D1 new
study M06; D2 all 8 Autoware classes; D3 (free-space output) open, to settle by a head comparison; D5 Autoware model
licence checked: weights Apache-2.0 per the Hugging Face model cards, Autoware repository LICENSE Apache-2.0 (text supplied by the author), training data not public (PLAN section 11).
