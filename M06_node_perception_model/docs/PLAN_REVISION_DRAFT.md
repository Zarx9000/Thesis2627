# M06 plan revision: draft for the author (2026-11-30)

Proposed changes to [`PLAN.md`](PLAN.md) after a promotor-style review of steps 1 and 2 (`promotor` agent, 30 Nov).
Nothing here is decided: each item says what would change, why, what it conflicts with, and what it costs. The
author decides; `PLAN.md` changes only after that. Decisions D2 (all 8 Autoware classes) and D3 (free-space output
open) were taken by the author earlier today; items R3 and R4 touch them and are marked.

Sources for "why": the promotor-agent review (not a supervisor statement) and, where tagged, recorded supervisor
feedback in [`SUPERVISOR_FEEDBACK.md`](../../SUPERVISOR_FEEDBACK.md).

## R1. Anchor the success threshold X (decision D4) before any training

- **Change.** Fix X in H1 and Y in H2 (PLAN section 1) before step 3, and preregister them, as in M05.
- **Why.** H1 accepts recall "within X points" of Autoware, while the author's own position is that "no deterioration
  of perception quality is acceptable in a safety-critical system" (`SUPERVISOR_FEEDBACK.md` section 6). Both
  supervisors asked for end-to-end mission success as the criterion (19 Oct, wk3).
- **Options.**
  - (a) X = 0: the node layout must match Autoware's recall, with more nodes allowed. This fits the author's position
    and turns H1 into "how many nodes of which px/deg are needed for zero loss".
  - (b) X bounded by its effect in a closed loop (M05, or Kian's track): set X to the largest recall loss that does not
    change mission outcomes there. This needs a closed-loop sensitivity run first.
  - (c) a fixed number (for example 5 points at 0 to 50 m). Easy, but not anchored; the promotor review warns against it.
- **Recommendation.** (a) as the primary criterion, with (b) as a later check if M05 time allows. Under (a), step 2
  already gives the baseline gap (Autoware minus YOLO11n int8 n3_o50: +0.19, 95 % interval 0.12 to 0.24, MEASURED).
- **Cost.** Writing only; (b) needs M05 runs.

## R2. Evaluation data: no leakage, larger test set

- **Change.**
  - Train and evaluate on disjoint scenes.
  - Do not take pseudo-labels from nuScenes mini sweeps (PLAN section 4.6), because they are frames 50 ms away from
    the test keyframes of the same 10 scenes.
  - Choose score thresholds on a validation split, not on the test frames (M03 P5 caveat).
  - Move the main evaluation to a larger held-out set.
- **Why.** Step 2 chose its equal-FP thresholds on the evaluation frames. Mini has 10 scenes, and the bootstrap
  intervals are already wide (for example the t116 vs n3_o50 difference). Mini holds only 54 trailer labels at 15
  image positions.
- **Options.**
  - (a) nuScenes val keyframes, camera images only. This needs the trainval blobs, which are large (size to check;
    tens of GB at least). An install or download over 2 GB is asked first (CLAUDE.md).
  - (b) nuImages val (2D labels, same rig). This is a separate download; size and label set to check.
  - (c) Keep mini as a frozen test set only, and train and tune on other data (BDD100K, nuImages train).
- **Recommendation.** (c) now, since mini stays the shared test set with M03 and steps 1 and 2. Add (a) or (b) for the
  final numbers once the download size is known and approved.
- **Cost.** Downloads to be sized and asked for. Disk: data goes on D: (C: is nearly full).
  BDD100K is already on this machine, from another course (`D:/Uni/IIW_sem1_26-27/Deep_learning/BDD100K_dataset/`:
  `bdd100k_images_100k/`, `labels/train`, `labels/val`; found 2026-11-30, size and label version not checked). Option
  (c) may need no download; reference it from `DATA.md` before the first use.

## R3. Report three classes, train eight (touches D2)

- **Change.** Keep the 8-class head (D2), but report results for car, pedestrian and cyclist (bicycle + motorcycle)
  only, with the label count for every class.
- **Why.** Mini has too few labels for trailer, animal and unknown to support per-class claims (step 1: trailer 54
  labels at 15 image positions). The promotor review suggests reporting only well-sampled classes.
- **Conflict.** D2 said "keep all 8 classes". This proposal keeps them in the model and only limits what is claimed.
- **Cost.** None.

## R4. Free space: build the boundary head only (touches D3)

- **Change.** Replace the D3 three-head comparison (boundary, coarse mask, both) with the boundary head alone. Add a
  coarse mask only if a layout with LiDAR keeps Autoware's `segmentation_pointcloud_fusion`.
- **Why.** The boundary is the author's stated preference (`SUPERVISOR_FEEDBACK.md` section 6). The promotor called
  image-to-boundary an optimisation opportunity (wk3). Building three heads costs time the semester may not have.
- **Conflict.** D3 is open ("I don't know what is best yet"). This proposal would close it in favour of the boundary,
  with the mask as a conditional follow-up.
- **Cost.** It saves two heads' worth of work.

## R5. Traffic lights: postpone H3, use crop requests (T1)

- **Change.** Postpone the on-node classifier and the scheduler (H3, PLAN section 5). Use the crop-on-request
  interface (T1) as the interim design.
- **Why.** The promotor said traffic lights are "not that critical; we can send crops" (wk7). The M05 closed loop
  freezes every light green (PREREGISTRATION), so nothing in the current setup would test H3.
- **Cost.** It saves the classifier, the scheduler and the two-model firmware question.

## R6. Postpone the quantisation study

- **Change.** Postpone the PTQ vs QAT study (plan step 6). Use post-training int8 quantisation as in step 2.
- **Why.** It is secondary to H1. Step 2 shows that the model choice (YOLO11n vs ST YOLOX-nano: +0.09, 0.05 to 0.14)
  and the input size (+0.07) move recall more than a quantisation refinement is likely to (ASSUMED, not measured).
- **Cost.** None now.

## R7. Clear the owed replies first

- **Change.** Before more M06 work, answer the open requests recorded in `SUPERVISOR_FEEDBACK.md` section 3:
  - the deployment pipeline and the external-memory question (wk8);
  - the CARLA week-8 results;
  - the numbers-backed CPU/GPU answer (AMD thread; M03 `central_unit_facts.md` has the data);
  - the block diagram (wk3).
- **Why.** These are due with the 4 Dec report and are older than M06.
- **Cost.** Author's writing time. Data exists for most of them.

## Smaller points from the same review (already done, commit b52e9a8)

- Attribution corrected in PLAN. Fine-tuning as the first semester-2 task and the boundary preference are the author's
  own positions, not the supervisors'.
- The step 2 tiling claim is weakened, with scene-bootstrap intervals; the upsampled 320 px t116 point is flagged;
  border duplicates are counted. See PROGRESS 2026-11-30.

## Questions to prepare for (from the review)

1. Why IoU 0.3 on projected 3D boxes, and why are the equal-FP thresholds chosen on the test frames?
2. What exactly are n3_o50 and t116 (tiles, overlap, FOV, px/deg)?
3. Why BGR for Autoware's input, given that the evidence is weak (0.85 vs 0.80 on 75 boxes)?
4. Which way do FP32 Autoware and onnxruntime int8 nodes each push the ratio?
5. Who proposed fine-tuning as the first task? (Answer: the author, section 6.)
