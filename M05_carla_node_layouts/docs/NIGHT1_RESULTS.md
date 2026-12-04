# Night 1 results (2026-11-19 21:46 to 2026-11-20 07:01)

The run was clean: one supervisor attempt, no CARLA watchdog events, no timeouts. All numbers are MEASURED,
CARLA Town01, Low quality, seeds 0 and 1 (Tier 1 / 2), one run per probe. Exploratory where not pre-registered.

**Scoring fix after the night:** `metrics.py` mapped the SFP pedestrian and the S2 cyclist to the vehicle class
group, so they were never matched. Fixed (person for SFP, rider for S2, per the pre-registered class groups), and
the S2 and SFP episodes were rescored. Raw detections and renders were unchanged.

## 1. Perception, Tier 1 (range at first confirmation, m; min/max over 2 seeds; '-' = never confirmed)

| Cell | REF (1280 px) | C90 | C | Cb |
|---|---|---|---|---|
| S10 stationary car, 50 km/h | 87.2 / 94.8 | 96.7 / 97.4 | 95.3 / 97.4 | 95.3 / 95.5 |
| SFP far-side pedestrian, 50 km/h | 54.3 / 64.0 | 61.2 / 65.8 | 61.2 / 65.8 | 9.1 / 44.0 |
| S2 cyclist farside, 50 km/h | 33.1 / 33.6 | 27.4 / 31.6 | 27.4 / 31.6 | 7.9 / 8.0 |
| S2 cyclist nearside, 50 km/h | 24.5 / 25.3 | 24.5 / 25.3 | 24.5 / 25.3 | 3.6 / 13.3 |
| S1E pedestrian (no van), 30 km/h | 19.7 / 20.3 | 19.7 / 20.9 | 19.7 / 20.9 | 11.2 / 11.6 |
| S1 occluded adult, 50 km/h | 12.2 / 12.6 | 11.7 / 12.6 | 11.7 / 12.6 | 7.5 / 9.9 |
| S1 occluded child, 50 km/h | 11.3 / 13.1 | 11.7 / 13.1 | 11.7 / 13.1 | 5.2 / 5.7 |

**Reading:**
- **C90 and C match or beat REF** at long range (stationary car +2 to +10 m, far-side pedestrian +2 to +7 m),
  equal it in the occluded and nearside cells, and trail it in the farside-cyclist diagonal (-2 to -6 m).
- **Cb is clearly worse in every crossing cell**, because of its 10 Hz crop rate.
- **Correction 2026-11-27:** most of this Cb gap is a scoring artefact. `metrics.py` uses 30 Hz slots for Cb (its wide
  nodes), so wide-node misses reset the count between Cb's 10 Hz crop frames. Scored at its own crop rate, Cb trails C
  by a median 2.2 m (worst 13.0 m). Tier 2's Cb collisions likewise come mostly from the AEB tracker (ego-frame
  association without ego-motion compensation). See `carla_checks/runs/night1/multicrop_rate_check.md`.
- **Note 2026-12-04 (clocks):** the ranges in this table are correct (taken from the pose at the same frame). The
  times in `metrics.json` (`first_confirm_t`, `first_physical_visibility_t`, `vis_latency_s`) are on each arm's own
  simulation clock: `gt.jsonl` t minus `poses.jsonl` t at the same frame is 3.43 to 4.18 s and differs by up to
  0.58 s between the arms of one cell (MEASURED). Compare times between arms only after subtracting that offset.
  `render_scenario_video.py` does not, so its arm panels are out of step with each other and its top view
  (pose looked up with a camera-clock time) runs about 3.6 s ahead.

## 2. Redundancy, Tier 1 rescored with the unit that detects the target most often removed

| Cell | REF minus best camera | C90 minus best node | C90 minus best pod |
|---|---|---|---|
| S10 | 8.4 / 10.0 | 96.7 / 97.4 | 9.4 / 10.1 |
| SFP | 5.4 | 7.3 / 9.1 | 6.4 / 9.1 |
| S2 farside | - | 9.0 / 12.8 | 7.5 |
| S2 nearside | - | 13.3 / 15.2 | 3.1 / 13.3 |
| S1E | - | 13.6 / 18.5 | 11.2 / 11.9 |
| S1 adult | - | 7.0 / 9.4 | 7.0 / 9.4 |
| S1 child | - | 5.2 / 5.3 | 5.2 / 5.3 |

**Reading:**
- **One failed REF camera loses the crossing VRU completely** in S1, S1E and S2. With the front camera out, the S10
  car is confirmed only at 8-10 m instead of about 90 m.
- **One failed C90 node** keeps detection in every cell, at reduced range in most (S10 unchanged).
- **Losing a whole C90 pod** costs about as much as losing one REF camera at long range, but still keeps the
  crossing VRUs.

## 3. Closed-loop braking, Tier 2 (A8 prediction rule; per seed: "stop" = no collision, "hit N" = impact km/h)

| Cell | REF | C90 | C | Cb |
|---|---|---|---|---|
| S1 occluded adult, 50 km/h | hit 12, hit 42 | stop, stop | stop, stop | hit 31, hit 49 |
| S1 occluded child, 50 km/h | hit 32, hit 9 | stop, stop | hit 12, stop | hit 47, hit 46 |
| S1E pedestrian, 30 km/h | stop, stop | stop, stop | stop, stop | stop, stop |
| S2 cyclist nearside, 50 km/h | hit 27, hit 32 | hit 32, hit 32 | hit 32, hit 32 | hit 50, hit 50 |
| S2 cyclist farside, 50 km/h | hit 43, hit 38 | hit 40, hit 38 | hit 40, hit 38 | hit 50, hit 50 |
| SFP far-side pedestrian, 50 km/h | stop, stop | stop, stop | stop, stop | hit 17, hit 15 |
| S10 stationary car, 50 km/h | stop, hit 14 | stop, hit 14 | stop, hit 14 | hit 6, hit 47 |

**L3 replication** (CarlaNCAP CPNC-50-like: child behind parked cars, 7.72 m/s^2, seed 0):

| Speed | REF | C90 | C | Cb |
|---|---|---|---|---|
| 20 km/h | stop | stop | stop | stop |
| 40 km/h | stop | stop | stop | stop |
| 60 km/h | hit 54 | hit 49 | stop | hit 46 |

Avoidance: REF 2/3, C90 2/3, C 3/3, Cb 2/3. CarlaNCAP reports 65.6 % vehicle-only avoidance for CPNC-50 over
20-60 km/h, with one front camera [A3].

**Reading:**
- **In the occluded-pedestrian cells at 50 km/h, C90 avoided all 4 episodes where REF hit all 4.** The low and
  side-mounted nodes see around and under the parked van earlier than the roof cameras.
- **The cyclist cells (S2) end in a collision for every arm.** The cyclist crosses in 1.9 s (nearside), too fast
  for the AEB at 50 km/h.
- 2 seeds only, so these are indications.
- **Correction 2026-12-04: the Tier 2 outcomes above are not valid evidence for or against any arm.** Checked
  what triggered each brake command (MEASURED: `run_aeb.py` brake_command event in `aeb/<cell>/<arm>/tracks.jsonl`,
  converted to world coordinates with `poses.jsonl` at that tick; distance from the triggering track to the true
  target, seed 0 / seed 1):

  | Cell | REF | C | C90 |
  |---|---|---|---|
  | S1 occluded adult | 1.3 / 0.1 m | 10.5 / 9.5 m | 10.5 / 9.5 m |
  | S1 occluded child | 13.4 / 1.1 m | 11.2 / 8.8 m | 10.4 / 8.8 m |
  | S1E pedestrian | 13.4 / 13.7 m | 11.4 / 11.9 m | 11.4 / 11.9 m |
  | SFP far-side pedestrian | 0.2 / 0.2 m | 0.3 / 0.0 m | 0.3 / 0.0 m |
  | S2 cyclist nearside | 5.7 / 5.9 m | 6.3 / 6.1 m | 6.3 / 6.1 m |
  | S2 cyclist farside | 3.7 / 5.2 m | 4.7 / 7.8 m | 4.7 / 7.8 m |
  | S10 stationary car | 1.7 / 0.2 m | 1.6 / 0.4 m | 1.6 / 0.4 m |

  Every C and C90 brake in the S1 cells came 0.1 to 0.6 s before the pedestrian started walking, from a track 2.3 to
  3.9 m right of the lane centre (the row of parked vehicles) with a logged lateral speed of 1.2 to 4.1 m/s, which the
  A8 crossing prediction put into the corridor. So "C90 avoided all 4" came from false triggers, and the reading
  "the low and side-mounted nodes see around and under the parked van earlier" is not supported (Tier 1 confirms the
  S1 pedestrian within 0.5 m for REF, C and C90). Every S1E stop is a false trigger too. Only SFP and S10 were braked
  on the target (within 1.7 m). The L3 replication cells show the same pattern (20 / 40 km/h: 7 of the 8 stops from tracks
  6.5 to 13.6 m away; 60 km/h: C's stop from a track 6.0 m away), so the L3 avoidance counts are not valid either.
  Next: find why static objects get a lateral speed (ego-frame association without motion compensation, ranging
  from the box bottom), fix `run_aeb.py`, rerun Tier 2. Videos with the triggering track marked:
  `carla_checks/make_week8_media.py`.

## 4. Central compute and data rate (B4)

| | REF (central) | C90 (edge) | C (edge) | Cb (edge) |
|---|---|---|---|---|
| Cameras | 6 | 35 | 25 | 25 crops on 15 modules |
| Central detection load (GPU-s per s) | 2.97 | 0 | 0 | 0 |
| Data into the central computer | 518 MB/s (YUV422, ASSUMED) | 0.010 MB/s (boxes) | 0.008 MB/s | 0.005 MB/s |
| Node inference power, all nodes (SOURCED 9.4 mJ) | - | 9.9 W | 7.1 W | 4.2 W |

GPU time per image (MEASURED, YOLO11n fp32, batch 1, RTX 3060 Laptop): 16.5 ms at 1280 px, 14.8 ms at 1600 px,
13.3 ms at 256 px. At batch 1 the per-image time is dominated by overhead, so a 256 px crop costs almost as much
as a 1280 px frame.

**Counterfactual:** processing C90's 1,050 crops/s centrally would cost about 14 GPU-s/s, 5 times REF. That is an
argument for edge processing of many small images.

## 5. Autoware detection-range probes (128-channel LiDAR, drop-off disabled; final-output share of samples)

| Run | Car 40 m | Car 50 m | Ped 5 m R | Ped 10 m R | Ped 20 m R | Ped 20 m L | Ped 30 m R |
|---|---|---|---|---|---|---|---|
| tiny NOCAM | 0.99 | 0.99 | 0.00 | 0.71 | 0.00 | 0.00 | 0.00 |
| tiny ORACLE-CAM | 0.99 | 0.99 | 0.00 | 0.99 | 0.00 | 0.00 | 0.00 |
| tiny REF-real | 0.98 | 0.98 | 0.00 | 0.98 | 0.01 | 0.00 | 0.21 |
| tiny C90-emu | 0.99 | 0.99 | 0.00 | 0.99 | 0.00 | 0.00 | 0.00 |
| full NOCAM | 0.00 | 0.00 | 0.70 | 0.99 | 0.00 | 0.99 | 0.00 |
| full ORACLE-CAM | 0.98 | 0.00 | 0.25 | 0.98 | 0.00 | 0.98 | 0.00 |
| full REF-real | 0.98 | 0.00 | 0.68 | 0.99 | 0.06 | 0.99 | 0.00 |
| tiny + camera VRU detector, REF-real | 0.99 | 0.99 | **0.96** | 0.96 | 0.01 | 0.00 | 0.18 |

**Reading:**
- **Neither CenterPoint variant meets the A13 rule** (pedestrians to 30 m, cars to 50 m). Tiny holds cars to 50 m
  but misses most pedestrians; full finds some pedestrians but loses cars beyond 40 m.
- **The stock camera fusion (`roi_cluster_fusion`) almost never labels clusters in our setup.** Its output leaves
  the pedestrian clusters UNKNOWN even with perfect camera boxes; REF's real boxes give a label in about 5 % of
  samples, C90 and ORACLE in none. Autoware's log warns "ROIs '0' already exists in the collector. Check the
  timestamp of the rois".
- **Suspects:** timestamp pairing (ROIs at camera rate against a 20 Hz LiDAR) and the IoU rule (projected cluster
  box against the ROI).
- **The near-range camera VRU detector works:** with REF-real it rescues the 5 m pedestrian (0 to 0.96).

## What this means and next steps

1. **The perception, redundancy and compute axes already favour many edge cameras** (C90 / C) over the central
   6-camera rig in this setup, with Cb as the cautionary case (crop rate). More seeds, then bootstrap intervals,
   would make these results.
2. **Fusion is now the blocker for the Autoware tier.** First fix or characterise why `roi_cluster_fusion` does
   not match (timestamp collector, IoU geometry), offline on the recorded data where possible. Then rerun the
   probes and choose the CenterPoint variant.
3. **Then the fusion survey (night 2) and the Autoware WP0 comparison (night 3)**, as in ROADMAP.md.

## 6. Detail moved from PROGRESS.md

Long progress-log entries moved here verbatim on 2026-11-29; PROGRESS.md keeps a short summary of each.

### 2026-11-20 (entry moved verbatim from PROGRESS.md, 2026-11-29)

- 2026-11-20 night-1 review: clean run (21:46-07:01, no restart). Results in NIGHT1_RESULTS.md. Scoring bug fixed (metrics.py mapped SFP and S2 targets to the vehicle group; now person / rider per the pre-registered groups; S2 and SFP rescored). Headlines (2 seeds, MEASURED): C90/C match or beat REF on range except the farside-cyclist diagonal; one failed REF camera loses crossing VRUs completely, one failed C90 node does not; Tier 2 occluded pedestrian at 50 km/h: C90 avoided 4/4 where REF hit 4/4; compute: REF 2.97 GPU-s/s + 518 MB/s centrally vs boxes only for nodes (C90 crops centrally would be about 14 GPU-s/s). Autoware probes: neither CenterPoint variant meets the A13 rule; stock roi_cluster_fusion almost never labels clusters (perfect boxes included; collector timestamp warnings) -> next: fusion diagnosis before night 2.

### 2026-11-27 (entry moved verbatim from PROGRESS.md, 2026-11-29)

- 2026-11-27 Cb (crops taken in turn, 10 to 15 Hz) vs C (same fixed crops, 30 Hz) re-examined: the night-1 Cb penalty is mostly an evaluation artefact (MEASURED, offline, `carla_checks/multicrop_rate_check.py`, output `runs/night1/multicrop_rate_check.{md,json,png}`; figure from `plot_multicrop_rate_check.py`, png git-ignored). (1) Tier 1: `metrics.py` confirms on slots at the arm's fastest rate (30 Hz from Cb's wide nodes), so wide-node misses reset Cb's count between its 10 Hz crop frames; with slots at Cb's crop rate the Cb minus C range gap drops from median -8.9 m (worst -56.7) to -2.2 m (worst -13.0; Cb behind in 12/14 cells, i.e. about the 0.2 s extra for 3 frames at 10 Hz). (2) Tier 2: `run_aeb.py` associates in the ego frame without ego-motion compensation (1.5 m gate vs 1.39 m ego travel per 10 Hz frame at 50 km/h), so Cb tracks fragment. An offline replay of the tracker and brake rule on the Tier 1 detections reproduces the real Cb minus C brake delay (median +0.75 s vs +0.73 s real; C replay within 0.1 s of the real brake time in 11/14 cells); with ego motion removed before association the delay is +0.02 s median (-0.23 to +0.17). Night-1 Cb collision outcomes are therefore not evidence against time-multiplexed crops; a Tier 2 rerun with a motion-compensated tracker (CARLA, needs the user's go) would give the corrected outcomes. Correction note added to NIGHT1_RESULTS.md.
