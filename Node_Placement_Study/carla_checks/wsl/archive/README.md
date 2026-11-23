# Archived container helpers

One-off diagnostics from the Tier 3 bring-up (2026-11-19): fusion parameter checks, ROI and label sampling, timestamp
checks, launch-argument searches. Kept for traceability; the active helpers are in `carla_checks/wsl/`
(`tier3_run.sh`, `recreate.sh`, `rebuild.sh`, `emu_selftest.sh`, `setup_check.sh`).

These scripts are kept exactly as they were run. Some still `cd` into the pre-merge location
`/mnt/d/Uni/Node_Placement_Study/...` (the study moved into the Thesis2627 repository on 2026-11-23); adjust that
path before reusing one. All of them need the `nodeplace` container and a running Autoware stack (ROS domain 44).

| Script | What it checked |
|---|---|
| `check_fusion.sh` | fusion, ROI and clustering topics: list, rates, labels of one fused message |
| `check_fusion_params.sh` | live parameters of `roi_cluster_fusion` (IoU thresholds, trust distance, ...) and its param file |
| `check_labels.sh` | label counts on the fused objects, the emulator ROIs (pods 0 to 2) and the final objects |
| `check_labels_long.sh` | same over 45 s for all seven ROI inputs, plus the last emulator stats line |
| `check_rois.sh` | ROI topic rate, one ROI message, fusion nodes, emulator log tail |
| `check_rois2.sh` | ROI boxes per topic in 6 s for all seven pods |
| `check_stamps.sh` | header stamps of clusters, ROIs and LiDAR; ROI QoS; fusion timestamp offsets |
| `find_e2e_args.sh` | where `autoware_launch` sets the camera count (`image_number`) |
| `find_fusion_args.sh` | where `tier4_perception_launch` wires the ROI inputs |
| `find_maxvel.sh` | which `common.param.yaml` sets `max_vel` (led to the speed-cap overlay) |
| `fusion_lists.sh` | per-camera list parameters in the stock fusion param files |
| `fusion_params.sh` | timestamp offsets, timeouts and ROI count in `fusion_common.param.yaml` |
| `label_sampler.sh` | fused labels every 2 min during the night pilot, to `runs/night_fusion_labels.tsv` |
| `probe_fusion.sh` | `tier3_fusion_probe.py` for one pod |
| `probe_iou.sh` | fused labels with `iou_threshold.CAR` lowered to 0.1, then restored to 0.65 |
| `test_fusion_overlay.sh` | `tools/make_fusion_params.py` round trip: emulator lists, then back to stock (identical) |
