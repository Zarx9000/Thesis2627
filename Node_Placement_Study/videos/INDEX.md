# Videos of the CARLA tests

All videos of the study, sorted by test type. These are hard links to the files next to their data (no extra
disk space). Regenerate with `python carla_checks/make_video_index.py`.

| Folder | What it shows |
|---|---|
| `1_open_loop_perception/` | Tier 1: the same scripted scenario for every camera setup side by side, with detections |
| `2_braking_aeb/` | Tier 2: top view of all setups braking (shared emergency-brake rule) |
| `3_autoware_driving/` | Tier 3: Autoware driving (passenger, chase, camera inputs, top view, dashboard) and multi-view replays |
| `4_pilot_and_tests/` | earlier pilot, development and rehearsal videos |

## 1_open_loop_perception

| Video | Content |
|---|---|
| `1_open_loop_perception/night1/S10_v_kmh50_s0_full.mp4` | S10: stationary car ahead, 50 km/h, seed 0; full; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/S10_v_kmh50_s0_highlight.mp4` | S10: stationary car ahead, 50 km/h, seed 0; highlight; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/S1_childTrue_v_kmh50_s0_full.mp4` | S1: pedestrian steps out behind a parked van, 50 km/h, child, seed 0; full; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/S1_childTrue_v_kmh50_s0_highlight.mp4` | S1: pedestrian steps out behind a parked van, 50 km/h, child, seed 0; highlight; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/S1_extra_m2.5_v_kmh30_vanFalse_s0_full.mp4` | S1: pedestrian crossing from the near side, no van, longer walk (S1E), 30 km/h, seed 0; full; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/S1_extra_m2.5_v_kmh30_vanFalse_s0_highlight.mp4` | S1: pedestrian crossing from the near side, no van, longer walk (S1E), 30 km/h, seed 0; highlight; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/S1_v_kmh50_s0_full.mp4` | S1: pedestrian steps out behind a parked van, 50 km/h, seed 0; full; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/S1_v_kmh50_s0_highlight.mp4` | S1: pedestrian steps out behind a parked van, 50 km/h, seed 0; highlight; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/S2_farsideTrue_v_kmh50_s0_full.mp4` | S2: cyclist crossing, 50 km/h, from the far side, seed 0; full; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/S2_farsideTrue_v_kmh50_s0_highlight.mp4` | S2: cyclist crossing, 50 km/h, from the far side, seed 0; highlight; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/S2_v_kmh50_s0_full.mp4` | S2: cyclist crossing, 50 km/h, seed 0; full; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/S2_v_kmh50_s0_highlight.mp4` | S2: cyclist crossing, 50 km/h, seed 0; highlight; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/SFP_v_kmh50_s0_full.mp4` | SFP: pedestrian crossing from the far side, 50 km/h, seed 0; full; REF and the node setups side by side, camera views with detections |
| `1_open_loop_perception/night1/SFP_v_kmh50_s0_highlight.mp4` | SFP: pedestrian crossing from the far side, 50 km/h, seed 0; highlight; REF and the node setups side by side, camera views with detections |

## 2_braking_aeb

| Video | Content |
|---|---|
| `2_braking_aeb/night1/S10_v_kmh50_s0.mp4` | S10: stationary car ahead, 50 km/h, seed 0; top view, all setups braking |
| `2_braking_aeb/night1/S1_childTrue_v_kmh20_s0.mp4` | S1: pedestrian steps out behind a parked van, 20 km/h, child, seed 0; top view, all setups braking |
| `2_braking_aeb/night1/S1_childTrue_v_kmh40_s0.mp4` | S1: pedestrian steps out behind a parked van, 40 km/h, child, seed 0; top view, all setups braking |
| `2_braking_aeb/night1/S1_childTrue_v_kmh50_s0.mp4` | S1: pedestrian steps out behind a parked van, 50 km/h, child, seed 0; top view, all setups braking |
| `2_braking_aeb/night1/S1_childTrue_v_kmh60_s0.mp4` | S1: pedestrian steps out behind a parked van, 60 km/h, child, seed 0; top view, all setups braking |
| `2_braking_aeb/night1/S1_extra_m2.5_v_kmh30_vanFalse_s0.mp4` | S1: pedestrian crossing from the near side, no van, longer walk (S1E), 30 km/h, seed 0; top view, all setups braking |
| `2_braking_aeb/night1/S1_v_kmh50_s0.mp4` | S1: pedestrian steps out behind a parked van, 50 km/h, seed 0; top view, all setups braking |
| `2_braking_aeb/night1/S2_farsideTrue_v_kmh50_s0.mp4` | S2: cyclist crossing, 50 km/h, from the far side, seed 0; top view, all setups braking |
| `2_braking_aeb/night1/S2_v_kmh50_s0.mp4` | S2: cyclist crossing, 50 km/h, seed 0; top view, all setups braking |
| `2_braking_aeb/night1/SFP_v_kmh50_s0.mp4` | SFP: pedestrian crossing from the far side, 50 km/h, seed 0; top view, all setups braking |

## 3_autoware_driving

| Video | Content |
|---|---|
| `3_autoware_driving/test_runs_2026-11-19/sm10_S1_C90emu_full.mp4` | pedestrian steps out behind a parked van (S1); Autoware with C90 nodes (emulated boxes); full |
| `3_autoware_driving/test_runs_2026-11-19/sm10_S1_C90emu_highlight.mp4` | pedestrian steps out behind a parked van (S1); Autoware with C90 nodes (emulated boxes); highlight |
| `3_autoware_driving/test_runs_2026-11-19/sm10_S1_C90emu_multiview_C90_mixed_native_sides.mp4` | pedestrian steps out behind a parked van (S1); Autoware with C90 nodes (emulated boxes); multi-view replay (C90_mixed_native_sides cameras) |
| `3_autoware_driving/test_runs_2026-11-19/sm10_SFP_REFreal_full.mp4` | pedestrian crossing from the far side (SFP); Autoware with REF, 6 real cameras (YOLOX); full |
| `3_autoware_driving/test_runs_2026-11-19/sm10_SFP_REFreal_highlight.mp4` | pedestrian crossing from the far side (SFP); Autoware with REF, 6 real cameras (YOLOX); highlight |
| `3_autoware_driving/test_runs_2026-11-19/sm10_SFP_REFreal_multiview_REF_nuscenes.mp4` | pedestrian crossing from the far side (SFP); Autoware with REF, 6 real cameras (YOLOX); multi-view replay (REF_nuscenes cameras) |
| `3_autoware_driving/test_runs_2026-11-19/sm11_S1_NOCAM_full.mp4` | pedestrian steps out behind a parked van (S1); Autoware with LiDAR + radar, no cameras; full |
| `3_autoware_driving/test_runs_2026-11-19/sm11_S1_NOCAM_highlight.mp4` | pedestrian steps out behind a parked van (S1); Autoware with LiDAR + radar, no cameras; highlight |
| `3_autoware_driving/test_runs_2026-11-19/sm11_S1_NOCAM_multiview_C90_mixed_native_sides.mp4` | pedestrian steps out behind a parked van (S1); Autoware with LiDAR + radar, no cameras; multi-view replay (C90_mixed_native_sides cameras) |
| `3_autoware_driving/test_runs_2026-11-19/sm9_S2_NOCAM_full.mp4` | cyclist crossing (S2); Autoware with LiDAR + radar, no cameras; full |
| `3_autoware_driving/test_runs_2026-11-19/sm9_S2_NOCAM_highlight.mp4` | cyclist crossing (S2); Autoware with LiDAR + radar, no cameras; highlight |
| `3_autoware_driving/test_runs_2026-11-19/sm9_S2_NOCAM_multiview_C90_mixed_native_sides.mp4` | cyclist crossing (S2); Autoware with LiDAR + radar, no cameras; multi-view replay (C90_mixed_native_sides cameras) |
| `3_autoware_driving/test_runs_2026-11-19/sm9_S2_NOCAM_multiview_REF_nuscenes.mp4` | cyclist crossing (S2); Autoware with LiDAR + radar, no cameras; multi-view replay (REF_nuscenes cameras) |
| `3_autoware_driving/test_runs_2026-11-19/sm_S10_NOCAM_full.mp4` | stationary car ahead (S10); Autoware with LiDAR + radar, no cameras; full |
| `3_autoware_driving/test_runs_2026-11-19/sm_S10_NOCAM_highlight.mp4` | stationary car ahead (S10); Autoware with LiDAR + radar, no cameras; highlight |
| `3_autoware_driving/test_runs_2026-11-19/sm_S1_C90emu_rec_multiview_C90_mixed_native_sides.mp4` | pedestrian steps out behind a parked van (S1); Autoware with C90 nodes (emulated boxes); multi-view replay (C90_mixed_native_sides cameras) |
| `3_autoware_driving/test_runs_2026-11-19/sm_S1_GT_full.mp4` | pedestrian steps out behind a parked van (S1); Autoware with ground-truth objects; full |
| `3_autoware_driving/test_runs_2026-11-19/sm_S1_GT_highlight.mp4` | pedestrian steps out behind a parked van (S1); Autoware with ground-truth objects; highlight |
| `3_autoware_driving/test_runs_2026-11-19/sm_S2_NOCAM_phys2_multiview_C90_mixed_native_sides.mp4` | cyclist crossing (S2); Autoware with LiDAR + radar, no cameras; multi-view replay (C90_mixed_native_sides cameras) |
| `3_autoware_driving/test_runs_2026-11-19/sm_S2_REFreal_full.mp4` | cyclist crossing (S2); Autoware with REF, 6 real cameras (YOLOX); full |
| `3_autoware_driving/test_runs_2026-11-19/sm_S2_REFreal_highlight.mp4` | cyclist crossing (S2); Autoware with REF, 6 real cameras (YOLOX); highlight |
| `3_autoware_driving/test_runs_2026-11-19/demo_REF1600_fusion.mp4` | demo_REF1600 (demo_REF1600); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b1_S10_NOCAM_full.mp4` | b1_S10_NOCAM (b1_S10_NOCAM); Autoware with ; full |
| `3_autoware_driving/nights/b1_S10_REFreal_full.mp4` | b1_S10_REFreal (b1_S10_REFreal); Autoware with ; full |
| `3_autoware_driving/nights/b1_S10_REFreal_fusion.mp4` | b1_S10_REFreal (b1_S10_REFreal); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b1_S1E_NOCAM_full.mp4` | b1_S1E_NOCAM (b1_S1E_NOCAM); Autoware with ; full |
| `3_autoware_driving/nights/b1_S1E_NOCAM_highlight.mp4` | b1_S1E_NOCAM (b1_S1E_NOCAM); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_S1E_NOCAM_r2_full.mp4` | b1_S1E_NOCAM_r2 (b1_S1E_NOCAM_r2); Autoware with ; full |
| `3_autoware_driving/nights/b1_S1E_NOCAM_r2_highlight.mp4` | b1_S1E_NOCAM_r2 (b1_S1E_NOCAM_r2); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_S1E_NOCAM_r3_full.mp4` | b1_S1E_NOCAM_r3 (b1_S1E_NOCAM_r3); Autoware with ; full |
| `3_autoware_driving/nights/b1_S1E_NOCAM_r3_highlight.mp4` | b1_S1E_NOCAM_r3 (b1_S1E_NOCAM_r3); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_S1E_REFreal_full.mp4` | b1_S1E_REFreal (b1_S1E_REFreal); Autoware with ; full |
| `3_autoware_driving/nights/b1_S1E_REFreal_fusion.mp4` | b1_S1E_REFreal (b1_S1E_REFreal); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b1_S1E_REFreal_highlight.mp4` | b1_S1E_REFreal (b1_S1E_REFreal); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_S1E_REFreal_r2_full.mp4` | b1_S1E_REFreal_r2 (b1_S1E_REFreal_r2); Autoware with ; full |
| `3_autoware_driving/nights/b1_S1E_REFreal_r2_fusion.mp4` | b1_S1E_REFreal_r2 (b1_S1E_REFreal_r2); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b1_S1E_REFreal_r2_highlight.mp4` | b1_S1E_REFreal_r2 (b1_S1E_REFreal_r2); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_S1E_REFreal_r3_full.mp4` | b1_S1E_REFreal_r3 (b1_S1E_REFreal_r3); Autoware with ; full |
| `3_autoware_driving/nights/b1_S1E_REFreal_r3_fusion.mp4` | b1_S1E_REFreal_r3 (b1_S1E_REFreal_r3); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b1_S1E_REFreal_r3_highlight.mp4` | b1_S1E_REFreal_r3 (b1_S1E_REFreal_r3); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_S1c_NOCAM_full.mp4` | b1_S1c_NOCAM (b1_S1c_NOCAM); Autoware with ; full |
| `3_autoware_driving/nights/b1_S1c_NOCAM_highlight.mp4` | b1_S1c_NOCAM (b1_S1c_NOCAM); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_S1c_REFreal_full.mp4` | b1_S1c_REFreal (b1_S1c_REFreal); Autoware with ; full |
| `3_autoware_driving/nights/b1_S1c_REFreal_fusion.mp4` | b1_S1c_REFreal (b1_S1c_REFreal); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b1_S1c_REFreal_highlight.mp4` | b1_S1c_REFreal (b1_S1c_REFreal); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_S2_NOCAM_full.mp4` | b1_S2_NOCAM (b1_S2_NOCAM); Autoware with ; full |
| `3_autoware_driving/nights/b1_S2_NOCAM_highlight.mp4` | b1_S2_NOCAM (b1_S2_NOCAM); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_S2_REFreal_full.mp4` | b1_S2_REFreal (b1_S2_REFreal); Autoware with ; full |
| `3_autoware_driving/nights/b1_S2_REFreal_fusion.mp4` | b1_S2_REFreal (b1_S2_REFreal); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b1_S2_REFreal_highlight.mp4` | b1_S2_REFreal (b1_S2_REFreal); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_SFP_NOCAM_full.mp4` | b1_SFP_NOCAM (b1_SFP_NOCAM); Autoware with ; full |
| `3_autoware_driving/nights/b1_SFP_NOCAM_highlight.mp4` | b1_SFP_NOCAM (b1_SFP_NOCAM); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_SFP_REFreal_full.mp4` | b1_SFP_REFreal (b1_SFP_REFreal); Autoware with ; full |
| `3_autoware_driving/nights/b1_SFP_REFreal_fusion.mp4` | b1_SFP_REFreal (b1_SFP_REFreal); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b1_SFP_REFreal_highlight.mp4` | b1_SFP_REFreal (b1_SFP_REFreal); Autoware with ; highlight |
| `3_autoware_driving/nights/b1_demo_REF1600_full.mp4` | b1_demo_REF1600 (b1_demo_REF1600); Autoware with ; full |
| `3_autoware_driving/nights/b1_demo_REF1600_fusion.mp4` | b1_demo_REF1600 (b1_demo_REF1600); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b1_demo_REF1600_highlight.mp4` | b1_demo_REF1600 (b1_demo_REF1600); Autoware with ; highlight |
| `3_autoware_driving/nights/b2_S1E_NOCAM_r1_full.mp4` | b2_S1E_NOCAM_r1 (b2_S1E_NOCAM_r1); Autoware with ; full |
| `3_autoware_driving/nights/b2_S1E_NOCAM_r1_highlight.mp4` | b2_S1E_NOCAM_r1 (b2_S1E_NOCAM_r1); Autoware with ; highlight |
| `3_autoware_driving/nights/b2_S1E_NOCAM_r2_full.mp4` | b2_S1E_NOCAM_r2 (b2_S1E_NOCAM_r2); Autoware with ; full |
| `3_autoware_driving/nights/b2_S1E_NOCAM_r2_highlight.mp4` | b2_S1E_NOCAM_r2 (b2_S1E_NOCAM_r2); Autoware with ; highlight |
| `3_autoware_driving/nights/b2_S1E_NOCAM_r3_full.mp4` | b2_S1E_NOCAM_r3 (b2_S1E_NOCAM_r3); Autoware with ; full |
| `3_autoware_driving/nights/b2_S1E_NOCAM_r3_highlight.mp4` | b2_S1E_NOCAM_r3 (b2_S1E_NOCAM_r3); Autoware with ; highlight |
| `3_autoware_driving/nights/b2_S1E_REFreal_r1_full.mp4` | b2_S1E_REFreal_r1 (b2_S1E_REFreal_r1); Autoware with ; full |
| `3_autoware_driving/nights/b2_S1E_REFreal_r1_fusion.mp4` | b2_S1E_REFreal_r1 (b2_S1E_REFreal_r1); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b2_S1E_REFreal_r1_highlight.mp4` | b2_S1E_REFreal_r1 (b2_S1E_REFreal_r1); Autoware with ; highlight |
| `3_autoware_driving/nights/b2_S1E_REFreal_r2_full.mp4` | b2_S1E_REFreal_r2 (b2_S1E_REFreal_r2); Autoware with ; full |
| `3_autoware_driving/nights/b2_S1E_REFreal_r2_fusion.mp4` | b2_S1E_REFreal_r2 (b2_S1E_REFreal_r2); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b2_S1E_REFreal_r2_highlight.mp4` | b2_S1E_REFreal_r2 (b2_S1E_REFreal_r2); Autoware with ; highlight |
| `3_autoware_driving/nights/b2_S1E_REFreal_r3_full.mp4` | b2_S1E_REFreal_r3 (b2_S1E_REFreal_r3); Autoware with ; full |
| `3_autoware_driving/nights/b2_S1E_REFreal_r3_fusion.mp4` | b2_S1E_REFreal_r3 (b2_S1E_REFreal_r3); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b2_S1E_REFreal_r3_highlight.mp4` | b2_S1E_REFreal_r3 (b2_S1E_REFreal_r3); Autoware with ; highlight |
| `3_autoware_driving/nights/b2_diag_junction_REF1600_full.mp4` | b2_diag_junction_REF1600 (b2_diag_junction_REF1600); Autoware with ; full |
| `3_autoware_driving/nights/b2_diag_junction_REF1600_fusion.mp4` | b2_diag_junction_REF1600 (b2_diag_junction_REF1600); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/b2_diag_junction_REF1600_highlight.mp4` | b2_diag_junction_REF1600 (b2_diag_junction_REF1600); Autoware with ; highlight |
| `3_autoware_driving/nights/demo5_REF1600_full.mp4` | demo5_REF1600 (demo5_REF1600); Autoware with ; full |
| `3_autoware_driving/nights/demo5_REF1600_fusion.mp4` | demo5_REF1600 (demo5_REF1600); Autoware with ; video_fusion.mp4 |
| `3_autoware_driving/nights/demo5_REF1600_fusion_h264.mp4` | demo5_REF1600 (demo5_REF1600); Autoware with ; video_fusion_h264.mp4 |
| `3_autoware_driving/nights/demo5_REF1600_highlight.mp4` | demo5_REF1600 (demo5_REF1600); Autoware with ; highlight |

## 4_pilot_and_tests

| Video | Content |
|---|---|
| `4_pilot_and_tests/pilot_2026-11-18/S1_v_kmh50_s0_full.mp4` | pilot_2026-11-18: S1: pedestrian steps out behind a parked van, 50 km/h; full |
| `4_pilot_and_tests/pilot_2026-11-18/S1_v_kmh50_s0_highlight.mp4` | pilot_2026-11-18: S1: pedestrian steps out behind a parked van, 50 km/h; highlight |
| `4_pilot_and_tests/pilot_2026-11-18/S1_v_kmh50_s0_full.mp4` | pilot_2026-11-18: S1: pedestrian steps out behind a parked van, 50 km/h; full |
| `4_pilot_and_tests/pilot_2026-11-18/S1_v_kmh50_s0_highlight.mp4` | pilot_2026-11-18: S1: pedestrian steps out behind a parked van, 50 km/h; highlight |
| `4_pilot_and_tests/pilot_2026-11-18/S3_corner_vanTrue_from_leftTrue_s0_full.mp4` | pilot_2026-11-18: S3: car crossing at a junction; full |
| `4_pilot_and_tests/pilot_2026-11-18/S3_corner_vanTrue_from_leftTrue_s0_highlight.mp4` | pilot_2026-11-18: S3: car crossing at a junction; highlight |
| `4_pilot_and_tests/rehearsal_2026-11-19/S1_extra_m2.5_v_kmh30_vanFalse_s0_full.mp4` | rehearsal_2026-11-19: S1: pedestrian crossing from the near side, no van, longer walk (S1E), 30 km/h; full |
| `4_pilot_and_tests/rehearsal_2026-11-19/S1_extra_m2.5_v_kmh30_vanFalse_s0_highlight.mp4` | rehearsal_2026-11-19: S1: pedestrian crossing from the near side, no van, longer walk (S1E), 30 km/h; highlight |
| `4_pilot_and_tests/rehearsal_2026-11-19/S1_childTrue_v_kmh40_s0_aeb.mp4` | rehearsal_2026-11-19: S1: pedestrian steps out behind a parked van, 40 km/h, child; top view, all setups |
| `4_pilot_and_tests/rehearsal_2026-11-19/S1_extra_m2.5_v_kmh30_vanFalse_s0_aeb.mp4` | rehearsal_2026-11-19: S1: pedestrian crossing from the near side, no van, longer walk (S1E), 30 km/h; top view, all setups |
| `4_pilot_and_tests/smoke_2026-11-19/S1_v_kmh50_s0_aeb.mp4` | smoke_2026-11-19: S1: pedestrian steps out behind a parked van, 50 km/h; top view, all setups |
| `4_pilot_and_tests/smoke_2026-11-19/S2_farsideTrue_v_kmh50_s0_aeb.mp4` | smoke_2026-11-19: S2: cyclist crossing, 50 km/h, from the far side; top view, all setups |

