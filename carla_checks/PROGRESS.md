# CARLA checks: progress

Plan: three tiers against the nuScenes baseline (REF) on the CARLA Prius: (1) open-loop perception on identical scripted trajectories with rendered images and real detectors, (2) closed-loop with one shared rule-based AEB, (3) Autoware end to end with per-pod ROIs; scenario catalogue S1 to S10 plus modifiers; videos linked to the exact setup; simulator artifacts (flickering boxes on trees, spurious radar points) measured and fixed before the matrix. Pilot first; the overnight matrix only on an explicit go.

## Log

- 2026-11-18, Step 0 done: study moved to `D:/Uni/Node_Placement_Study/` (own git repo, no remote); `carla_autoware/` = copy of `CARLA_Autoware_Baseline` at 2793495 (user-authorised copy; provenance in `COPIED_FROM.md`), with its own container name `nodeplace`, compose project `nodeplace`, ROS domain 44 and read-only mount of `placement/`; the existing Docker image is reused (no rebuild). Reproduction check from the new location: all placement outputs byte-identical. Thesis repo: `many_nodes_study/placement_study/` replaced by a pointer README (commit 1023607).
