# Camera-LiDAR fusion in the CARLA + Autoware tier: what went wrong, what is fixed, what is open

State 2026-11-22. Amendments A14 and A15 in PREREGISTRATION.md; dated log in PROGRESS.md. All numbers MEASURED in
single SPROBE probe runs (ego standing, standing pedestrians, riders and parked cars at 5-60 m) unless labelled
otherwise. "Label rate" = share of samples in which the object at that stage carries the correct class.

## 1. Why it matters

The study compares camera setups by what they add to Autoware's LiDAR-based perception. In stock Autoware the
cameras act through camera-LiDAR fusion: YOLOX boxes from each camera label the LiDAR clusters (roi_cluster_fusion),
validate LiDAR detections (roi_detected_object_fusion) and filter points (roi_pointcloud_fusion,
segmentation_pointcloud_fusion). If that fusion does not work in the simulation, every arm looks like "LiDAR only"
and the comparison measures the simulator, not the cameras.

## 2. Symptom (night 1, 2026-11-20)

- roi_cluster_fusion labelled about 5 % of samples with REF's real YOLOX boxes and none with perfect (ORACLE) boxes.
- Autoware warned "ROIs '0' already exists in the collector".
- CenterPoint missed many pedestrians, even at 5-20 m with 30-360 LiDAR points on them.

## 3. What went wrong and how it was fixed

Each cause was measured before it was fixed; every fix applies identically to all arms.

| # | Cause | Evidence | Fix |
|---|---|---|---|
| 1 | Stock fusion timing describes the real TIER IV car: per-camera trigger offsets 0.062-0.147 s, 0.01 s windows. In CARLA every sensor is stamped at the same tick. | Fusion looked for camera boxes where none existed. | Offsets 0, windows 0.01 s (`tools/make_fusion_params.py`, mode `sim`). |
| 2 | Cameras at 12 Hz against a 20 Hz LiDAR, no common ticks. | Most LiDAR frames had no camera frame. | LiDAR 10 Hz (full sweep, 0.2 deg horizontal) and cameras 10 Hz on the same ticks: the simulation version of LiDAR-triggered cameras. |
| 3 | The CARLA interface stamped each message with the step in which it was *collected*, not the tick in which it was *captured*. | 19-74 % of camera frames 50-100 ms off the LiDAR stamp (`stamp_audit.py`). | Bridge patch 8: capture-tick stamps (current tick minus frames since capture). A first version used CARLA's own sensor time, which counts from world load: stamps 5.6 s ahead of the clock, NDT rejected every scan; corrected. |
| 4 | The interface's LiDAR conversion packed every point in a Python loop (0.2-0.4 s per sweep) and its publish worker kept only the newest frame. | LiDAR 6-7.7 Hz instead of 10 in simulation time. | Bridge patch 10: vectorised conversion (byte-identical output, `conv_equiv_test.py`), workers wait instead of dropping. |
| 5 | `get_data()` kept only the newest frame per sensor when two were queued in one step. | At 1600 x 900 the LiDAR ran at 8.4 Hz and the cameras at 7.1-9.4 Hz (`stage_rates.py`). | Bridge patch 11: the extra frame stays queued for the next step. Every stage now at 10.0 Hz. |
| 6 | The node emulator published ROIs on every clock tick with a 0.05 s window. | Two ROI messages per collector: the "already exists" warnings. | Emulator publishes once per LiDAR frame with that frame's stamp. |
| 7 | The fusion's waits run on wall-clock time. The simulation runs about 11 x slower than real time (RTF 0.087 with 6 x 1600 x 900 cameras), so camera boxes arrived 0.1-1.7 s (max 4.6 s) of wall time after the LiDAR clusters. After the clusters the stock fusion waits only `msg3d_timeout_sec` 0.05 s, then fuses without the cameras. | `roi_latency.py`: fused output a median 0.13-0.16 s after the clusters, camera boxes 0.3-1.7 s after. | Both fusion waits 3.0 s of wall time, plus the bridge's lockstep holding the simulation clock until the fusion output of the previous LiDAR frame exists (allowed lag 0.25 s of simulated time). Result: camera boxes now arrive just before the clusters (median -0.07 s), as on a real car. Lockstep on planning and control was switched off: it stalled every tick. |
| 8 | ORACLE and node-emulator boxes were CARLA's projected 3D box: wider than a car's visible outline (fusion IoU about 0.52, below the 0.65 car threshold) and narrower than a walker (0.38 m wide box; the cluster then fails the fusion's inside gate). Two-wheelers were published as CAR. | `fusion_geometry_check.py`: no ORACLE box was ever fused. | Visible-silhouette boxes from instance-segmentation cameras rendered by the bridge; BICYCLE / MOTORCYCLE classes. First version ran CARLA out of VRAM; option A (400 x 225 on LiDAR ticks) is built but not yet tested (section 5). |
| 9 | REF cameras at 800 x 450, half the nuScenes resolution; YOLOX works at 960 x 960, so small objects became a few pixels wide. | Not a clear win on its own (better at range, mixed near), measured with the older timing. | REF at the native 1600 x 900 (`sensor_mapping_nuscenes_1600x900_lidar128.yaml`). |

Checked and ruled out:

- **LiDAR geometry in CARLA.** LiDAR returns on walkers, bicycles, motorcycles and cars match their rendered
  silhouette to 1-2.5 px (`lidar_silhouette_check.py`); no collision-geometry artefact.
- **LiDAR intensity.** CARLA reports attenuation (about 243 of 255 for every point). Autoware's CenterPoint does not
  use intensity: its point features are x, y, z and the time lag between stacked sweeps (`centerpoint_config.hpp`).
  An ablation with and without a semantic intensity model gave the same detections. The semantic model stays for
  realism (other nodes read intensity). The switch to 10 Hz did fix the time lag CenterPoint sees: 0.1 s as in
  training instead of 0.05 s.
- **Walker model 0005.** It was never detected by CenterPoint in the probe, but its LiDAR footprint is identical to
  four other models (`walker_gallery.py`); its probe positions were the hardest ones. Left out of the scenarios for
  now (user decision) until a model swap at fixed positions settles it.

## 4. Result for the reference setup (REF, 1600 x 900, CenterPoint tiny, all fixes)

Stage audit: 33 perception nodes, every stage at 10.0 Hz, camera boxes on the LiDAR stamp, no collector or NDT
warnings. Label rate in Autoware's final output (fusion stage in brackets):

| Target | Before (night 1) | Now |
|---|---|---|
| Pedestrian 5 m left (CenterPoint alone: 0.00) | about 0.05 overall | 0.98 (fusion 0.99) |
| Pedestrian 10 m left / right | | 0.98 / 0.98 (fusion 0.99 / 0.90) |
| Pedestrian 20 m right (CenterPoint alone: 0.01) | | 0.98 (fusion 0.98) |
| Pedestrian 30 m right | | 0.98 (fusion 0.74) |
| Car 5-40 m | | 0.98-0.99 (fusion 0.83-0.99, except 30 m: 0.00) |
| Bicycle / motorcycle 10 m | | 0.99 / 0.99 |

Camera fusion now adds detections that the LiDAR alone misses, which is the mechanism the study measures.

## 5. Current problems

1. **Pedestrian next to another object (5 m, right kerb): final 0.07.** Euclidean clustering merges the pedestrian
   with its neighbour; the merged cluster is 1.6 x wider than the camera box and fails the fusion's inside gate
   (all cluster points inside the box + 10 %). CenterPoint misses it too (0.26). Autoware's near-range camera VRU
   detector (camera-only pedestrians within 10 m, disabled by default) raised it to 0.92 in an earlier run. A
   lockstep run with the detector was interrupted by a PC shutdown. Decision pending: include it in REF (and then in
   every arm).
2. **Rider class at 20-30 m.** Bicycles and motorcycles are detected (0.98-0.99) but rarely carry the right class
   (0.00-0.19): the merged bike + rider cluster does not fit inside YOLOX's bike box. Stock behaviour, to report.
3. **Far-kerb pedestrians at 30-40 m and everything past 50 m: no LiDAR cluster** (7-17 points). A LiDAR-range limit
   of cluster-based fusion, to report.
4. **Inside gate at small sizes.** A 1-2 px difference already violates the 10 % margin for pedestrians a few tens
   of pixels wide. A real property of the stock method; candidate for a sensitivity row in the night-2 fusion survey
   (roi_scale_factor, documented range 1.0-2.0), applied to all arms.
5. **First driving check (demo5_REF1600, 2026-11-22, one run).** Autoware drove the SDEMO straight (route completion
   0.99) past standing adults and children, a parked car and van, an oncoming car, motorcycle and cyclist. In the
   fusion video the projected LiDAR points lie on the objects in the camera image, YOLOX boxes and Autoware's final
   objects carry the right classes (CAR, PED, BIKE; the van as BUS in YOLOX and TRUCK in the final output), and the
   final objects sit on the ground-truth boxes. Scene flaw: the "crossing" pedestrian stood behind a guard rail and
   could not enter the road; Autoware predicted the crossing, planned a stop harder than the planning validator allows
   (9.8 m/s^2) and made an emergency stop, then drove on. Pedestrians behind the car (rear cameras) were not in the
   final output at 66 s. Video: `videos/3_autoware_driving/ref_baseline/demo5_REF1600_fusion.mp4`. A crossing that
   actually happens (no guard rail) is still to be shown.
6. **Node arm not yet through the fixed pipeline.** The silhouette boxes for ORACLE and C90-emu (option A) are
   untested, and the emulator's detection model is still the parent study's nuScenes placeholder. Until both are
   done, no node-vs-REF comparison in Autoware is valid.
7. **Speed.** Lockstep brings REF runs to about 0.03 x real time (MEASURED: RTF 0.031 in the probe), so one Autoware
   episode takes about an hour. A night holds about 8-10 episodes (ESTIMATE) instead of night 1's 25; the night
   plan needs fewer, better-chosen cells.
8. **Night 1's Autoware rows are superseded.** They predate these fixes. Tiers 1 and 2 (no Autoware) are unaffected.
9. **Autoware's health monitors at slow simulation speed (found 2026-11-22, fix in test).** The component-state
   monitors check topic rates on the wall clock (planning trajectory: error below 1 Hz, timeout 1 s). At 0.04 x real
   time control runs at 41 Hz in simulated time but 1.5 Hz on the wall clock, with gaps up to 5.4 s (MEASURED,
   `topic_clock_rate.py`), so healthy topics look dead and Autoware stops the car with an MRM. Fix: thresholds scaled
   by the slowdown (`tools/make_monitor_params.py`, `MONITOR_SCALE` 30 with lockstep: timeouts 30 s, error rate
   0.033 Hz), bind-mounted over Autoware's file (its config folder is read-only). Applied identically to every arm.
10. **Autoware traffic-light module crash (found 2026-11-22, open).** On the demo route's run-up, which turned through
    the signalised junction at about map x 396, y -330 (regulatory element 3694), behavior_velocity_planner's
    traffic-light module could not compute a stop point and the behaviour-planning process died
    (`std::out_of_range: unordered_map::at`) in both attempts, at the same place; planning stopped and Autoware made
    an MRM. Worked around by starting the demo scene without run-up. Cause (map, light-ID mapping or Autoware bug)
    still to investigate before routes through signalised junctions are used.

11. **Do cameras delay the crossing target? Checked 2026-11-22: no simulation fault found.** After the first three
    baseline1 cells, the summary table showed the target later in Autoware's output with cameras than without on S1E
    (2.1 s vs 1.35 s after it started walking) and S2 (1.55 s vs 1.1 s). If real, a camera penalty would point at the
    simulation (cameras make AD perception better, not worse), so it was traced stage by stage at 10 Hz
    (`target_stage_trace.py`, header stamps in sim time) before any further runs. MEASURED, one run per arm:

    | Cell, arm | CenterPoint first | camera-LiDAR fusion first | final output first |
    |---|---|---|---|
    | S1E REF | +0.70 s (24.9 m) | +1.40 s | +1.90 s (16.9 m) |
    | S1E NOCAM | +0.65 s (25.1 m) | - | +0.95 s (23.1 m) |
    | S2 REF | +0.75 s (11.0 m) | +0.95 s | +1.10 s (8.1 m) |
    | S2 NOCAM | +0.80 s (10.7 m) | - | +1.10 s (8.2 m) |
    | SFP REF | +2.60 s (35.2 m) | +2.60 s | +2.85 s (33.3 m) |
    | SFP NOCAM | +0.50 s (50.3 m) | - | +3.30 s (29.9 m) |

    (time after the target starts moving; distance from the ego front)
    - **S2: no difference.** The final output had the cyclist 1.10 s after it set off in both arms. The 0.45 s gap in
      the summary came from perception_eval.jsonl, which samples at 2 Hz (0.5 s steps). baseline_summary.py now also
      reports the 10 Hz times, and those are the ones to compare.
    - **S1E: run-to-run variation in CenterPoint, not a camera effect.** In the REF run CenterPoint, which uses LiDAR
      only, detected the pedestrian intermittently for the first 0.7 s (67.15, 67.25, gap, 67.45, 67.55, gap, then
      steadily from 67.85). The tracker confirms a track after a few consecutive hits, so the gaps cost about 1 s. In
      the NOCAM run CenterPoint detected it steadily from the first frame. YOLOX boxed the pedestrian only from 67.75
      (front cameras sit lower than the roof LiDAR, behind the parked-car line), so the fusion channel could not help
      earlier.
    - **CenterPoint is equally good in both arms** (`centerpoint_recall.py`, pedestrians found by CenterPoint, REF /
      NOCAM): S1E 0-18 m 0.61 / 0.43, 18-36 m 0.71 / 0.67; SFP 0-18 m 0.39 / 0.38, 18-36 m 0.45 / 0.55. So the
      simulation does not degrade the LiDAR path in camera runs (lockstep, frames, TF).
    - **The camera gain is large where expected:** pedestrians in the final output, REF / NOCAM: S1E 0-18 m 1.00 / 0.37,
      SFP 0-18 m 0.92 / 0.41, SFP 18-36 m 1.00 / 0.36 (L1: camera gain mainly for VRUs at short to mid range).
    - Ruled out on the way: tracker timing. Autoware's multi-channel tracker (InputManager) processes measurements
      only when its slowest input channel delivers, up to now minus that channel's latency; in the live S1c REF run
      the fusion channels' latency was 0.15 s sim (median, `tracker_channel_latency.py`), which shows up as the
      0.15-0.35 s CenterPoint-to-final gap in both arms, not 1 s. The "failed to transform" warnings of the
      irregular-object channel occur only during start-up (sim time below 21 s).
    - **Still open, stock behaviour:** with cameras the tracker sometimes keeps two pedestrian tracks for one person
      (S1E REF from 68.35: one moving, one standing): the camera-LiDAR fusion channel (polar association, cluster
      centre) and CenterPoint (BEV association) are not merged. And in both arms the tracker's first velocity
      estimate for the crossing pedestrian was 0.3 m/s (true about 1.4 m/s), so the planner brakes only when the
      pedestrian is nearly in the lane; with the later detection in S1E REF that braking exceeded the planning
      validator's limit and became an MRM. Both apply to every arm with cameras; one run per cell cannot separate
      them from chance. Repeats of S1E per arm would.
    - Decision: no change to the pipeline, the baseline night continues.
12. **Baseline1 + S1E repeats review (2026-11-23, MEASURED, `carla_checks/runs/baseline1/baseline1_summary.md`).**
    - **Junction crash reproduced with cameras, twice** (b1_demo_REF1600 at sim about 86 s, b1_diag_junction_REF1600
      at about 47 s): behaviour_planning_container and motion_planning_container both abort with
      `std::out_of_range: unordered_map::at` within the same second. The ego was driving straight north on the
      x = 396 road each time (6.4 and 7.7 m/s), 45 m past the left turn in the diagnostic and at y = -40 in the
      demo, so not at one map spot. A "failed to calculate stop point" traffic light warning (3694, resp. 3645)
      precedes it by seconds in both. Earlier: no crash with GT or LiDAR-only perception on the same route (jc1,
      jc2), so it appears only with the camera stack at about 0.04 x real time. The log does not name the module;
      a backtrace is needed (core dump or gdb prefix on the two containers). Blocks every route through junctions.
    - **S1E "stuck" in REF r3 is a scenario defect, not perception.** `walk_s` is a commanded distance (bridge
      integrates the commanded speed); the CARLA walker covers about 7 % less (7.45 m of 8.0; SFP 12.4 of 13.0), and
      the S1 target stops for good 1.8 m past the ego lane centre, inside the ego lane (identical end point in all
      six S1E runs, y = 131.8-131.95). Autoware then has to pass a standing pedestrian next to its front wing: in
      r1 / r2 (both arms) it squeezed past, in REF r3 it stopped beside it (2.2 m ahead of base_link, 1.7 m lateral)
      and never moved again. The MRM in REF r2 (83.6 s) happened at that same spot. Applies to both arms; SFP ends
      clear of the lane (4.1 m from the centre) and is not affected.
    - **S1E repeats, first in final output at 10 Hz (s after trigger / m):** REF 1.90 / 1.20 / 1.65, NOCAM 0.95 /
      1.05 / 1.05. CenterPoint (LiDAR) first: REF 0.70 / 0.65 / 0.60, NOCAM 0.65 / 0.15 / 0.75. So the REF delay
      is systematic (3 of 3), 0.15-0.95 s (this corrects the "chance" reading of problem 11), and sits between CenterPoint and the final output, not in the
      LiDAR detector. Pedestrians 0-18 m in the final output: REF 1.00 / 1.00 / 1.00, NOCAM 0.37 / 0.60 / 0.47.
      Cameras raise coverage but delay the first confirmed track of a crossing pedestrian; the duplicate-track /
      polar-association behaviour above is the prime suspect. To trace before the node comparison, since it affects
      every camera arm.
    - **NOCAM r3 MRM at 60.2 s** during the left turn before the scenario (x 333.7), cause not yet identified; the
      run arrived.
    - **Probe repeatability** (b1_probe_REF1600_rep vs rf4_tiny_REF1600, final found per target): within 0.07 for
      every target except ped_r20_left (0.47 vs 0.35). Accepted as repeatable at about 0.1.
    - **Camera VRU detector** (b1_probe_REF1600_VRU): ped_r5_right 0.07 -> 0.98, but ped_r5_left 0.98 -> 0.87,
      ped_r20_right 0.99 -> 0.86, bic_r30 0.99 -> 0.47; no false objects. Mixed, so not adopted under the rule
      (raise near pedestrians without losses elsewhere). **roidet variant**: clearly worse (ped_r5_left 0.00,
      ped_r20_right 0.01); not adopted.
    - Other cells as expected: SFP arrived in both arms (REF found the pedestrian at 0-36 m 0.91-1.00 vs NOCAM
      0.36-0.41); S2 cyclist hit in both arms with identical timing (stock Autoware too late at 30 km/h); S1c hit in
      both, REF had the child at 6.3 m, NOCAM never; S10 stuck behind the stationary car in both (correct).
    - Acceptance (plan step 4): no Autoware death outside the junction routes, REF >= NOCAM on detection in every
      cell; not yet met: junction crash, S1E scenario defect, REF confirmation delay explained.
    - **Follow-up 2026-11-23 (no GPU).**
      - Confirmation delay, offline trace (b1_S1E_REFreal, 10 Hz, all objects within 5 m of the pedestrian):
        between CenterPoint's first detection (+0.70 s) and the final output (+1.90 s) CenterPoint has the
        pedestrian at 0.0-0.1 m in most frames, while the camera-LiDAR fusion channel has only one cluster there:
        the pedestrian merged with the parked car next to it (centre 1.4 m from the car's CenterPoint centre towards
        the pedestrian, label unknown / car). Fusion first has the pedestrian as its own object at +1.40 s; the
        final output follows 0.5 s later. The tracker's confidence rule (tracker_base.cpp isConfident: at least 2
        measurements, position covariance below 0.28 m^2 or existence above 0.5 with an adaptive bound) and the
        existence update do not depend on the channel, so a CenterPoint-only track would confirm as fast as in NOCAM
        (whose tracker has CenterPoint and radar only; REF adds camera_lidar_fusion and irregular). Overlap pruning
        by the car track is ruled out: its box does not grow (3.9 x 1.8 m in both arms, pedestrian 2.0-2.5 m past
        its end). Remaining candidate: association of the merged unknown cluster with the new pedestrian track.
        Needs the tentative tracks, which the tracker does not publish by default.
      - Prepared: tracker overlay `docker/overlay/multi_object_tracker_node.param.yaml` (stock, only
        publish_tentative_objects true; debug output, every arm), demo recorder writes trk_confirmed /
        trk_tentative (track id, covariance, existence) and stage_irregular. Container recreated, overlay active.
      - S1E scenario fixed: S1 pedestrians walk across both lanes to 1 m past the far edge (walk_s = lateral +
        3 half lane widths + 1 m, 12.0 m for S1E instead of 8.0); the bridge stops a walker on the distance it
        actually covered along its direction (the speed synchronisation still uses the commanded distance, so the
        meeting timing of every cell is unchanged). actor_done events now log the covered distance.
      - Junction crash: core dumps cannot be written to the D: mount (empty file, tested); to the container's /tmp
        they can. CORES=1 (t3_episode.sh -> tier3_run.sh -> stack.sh) sets ulimit -c unlimited for Autoware; the
        queue sets the WSL-wide core_pattern to /tmp/cores for that one run, restores the WSL default and copies the
        cores into the run folder. gdb is not in the image; install it for the analysis.
      - Queue `carla_checks/baseline_night_c.sh` (Name baseline1c, ESTIMATE about 4 h): S1E fixed, 3 runs per arm
        (b2_*), then the junction diagnostic with core dumps.

13. **Baseline1c review (2026-11-23, MEASURED, `carla_checks/runs/baseline1c/baseline1c_summary.md`).** Queue
    17:44-21:48, no restart. Work stopped here (handoff); items marked OPEN are where to resume.
    - **S1E scenario fix works:** the pedestrian covers 12.03-12.07 m (commanded 12.0) in all 6 runs; every run
      arrived without collision.
    - **REF confirmation delay, smaller but still there (OPEN):** final output after the trigger at 10 Hz REF
      1.20 / 1.30 / 1.25 s vs NOCAM 0.95 / 0.90 / 1.10 s (mean difference about 0.27 s; baseline1: 0.15-0.95 s).
      CenterPoint alone is the same in both arms (REF 0.45 / -0.25 / 0.40, NOCAM 0.65 / 0.60 / -0.10), so the delay
      sits after CenterPoint. The tracker's tentative tracks are recorded in every b2 run
      (`rec/trk_tentative.jsonl`, `rec/trk_confirmed.jsonl`, `rec/stage_irregular.jsonl`) and not yet analysed.
    - **Near pedestrians:** walker 0-18 m found REF 0.81 / 0.91 / 0.95 vs NOCAM 0.41 / 0.46 / 0.42; false objects per
      sample REF 0.82-0.90 vs NOCAM 0.97-0.98. REF >= NOCAM on detection holds on S1E.
    - **Where that camera gain comes from (added at the handoff, `carla_checks/coverage_by_phase.py`, table in
      `carla_checks/runs/baseline1c/coverage_by_phase.md`; same 1.5 m gate as wp0, walker within 36 m):** not from the
      crossing. While the pedestrian walks, both arms have it in the final output equally often (S1E REF 0.85-0.90,
      NOCAM 0.80-0.90; SFP 1.00 vs 0.94). Once it stands on the far kerb, NOCAM loses it completely (S1E 0/12-0/13 per
      run ahead of the car, SFP 2/14) and REF keeps it (S1E 8/8, 9/9, 16/16; SFP 15/16), partly also after the car
      has passed it (S1E 2-6 of 14-15, SFP 12/14). Mechanism, b2 S1E standing phase ahead of the car: CenterPoint
      (LiDAR only) has the standing pedestrian in 0 of 8-10 samples in both arms; in REF roi_cluster_fusion labels its
      LiDAR cluster PEDESTRIAN in 7 of 8. So the stock fusion's measured value here is keeping a standing pedestrian
      that the LiDAR DNN drops, not an earlier crossing detection (that one is 0.27 s later, see above). Video:
      `carla_checks/render_bev_compare.py` (REF vs NOCAM bird's-eye, live "in output" check).
    - **MRMs come from localization, not perception (OPEN):** every MRM event (REF 0 / 1 / 1, NOCAM 3 / 2 / 4) follows
      an NDT score below the 2.3 threshold (1.67-1.78), which sets `/autoware/localization/scan_matching_status` to
      WARN and makes autonomous mode unavailable for about 0.5 s. At the stop behind the pedestrian (x about 214) in
      5 of 6 runs, and as a false MRM on the empty road at x about 334 in NOCAM r2 and r3. Affects every arm; to fix
      before acceptance (NDT score along the S1E route; threshold or point-cloud map at the weak spots).
    - **Junction crash located (fix OPEN, needs one test run):** reproduced at sim 75.5 s, x 396 / y -290. Cores of
      both planning containers (`carla_autoware/results/raw/b2_diag_junction_REF1600/cores/`, 390 + 711 MB, script
      `bt.sh` there; gdb 15.1 installed in the container by hand, not in the image). Backtraces:
      behavior planning in `autoware::behavior_path_planner::StaticObstacleAvoidanceModule::createObjectData`,
      motion planning in `autoware::motion_velocity_planner::ObstacleSlowDownModule::filter_slow_down_obstacle_for_predicted_object`,
      both `std::out_of_range` from `unordered_map::at` on a predicted object. Likely cause (hypothesis): YOLOX's
      stock `roi_label_remap.csv` (`autoware_tensorrt_yolox/config/`) maps UNKNOWN, HAZARD and DEBRIS to 9 (HAZARD)
      and ANIMAL to 8; `autoware_perception_msgs/ObjectClassification` defines 8-11, but these planning modules keep
      per-class parameters for 0-7 only. A camera-LiDAR fusion object carrying label 8 or 9 then crashes them.
      Supporting: only camera arms crash; the demo recorder died at the same time with an IndexError on a label
      >= 8 from a fusion stage (its label list also stops at 7); the junction route gives many small label 8/9 ROIs
      (98 in the first 45 s of recording against 24 in a whole S1E run). Proposed fix for every camera arm: a study
      copy of the remap with UNKNOWN / ANIMAL / HAZARD / DEBRIS -> 0 (UNKNOWN), passed through `roi_remap_path` in
      `nusc_carla_bridge/launch/camera_detector.launch.py`; also make the demo recorder tolerate labels >= 8. Then
      rerun `b2_diag_junction_REF1600` (one camera run, about 50 min). Check that the node ROI emulator never emits
      labels above 7.
    - **Memory (operational):** a daytime start at 12:29 failed: Windows ran out of commit memory (28 GB RAM + 16 GB
      page file = 44 GB; WSL 14.2 GB, CARLA 5.6 GB, desktop apps about 13 GB), the WSL VM panicked
      (`%LOCALAPPDATA%\Temp\wsl-crashes\kernel-panic-*.txt`) and took the container down. Camera runs need the
      desktop nearly empty (close browser, VS Code). Committed memory reached the 44 GB limit even in the evening run
      with VS Code open; it survived, but a larger page file on D: would remove the risk.

## 6. Tools

| Tool | What it shows |
|---|---|
| `carla_checks/stamp_audit.py` | Header stamps and rates of LiDAR, clusters, ROIs and fusion output |
| `carla_checks/stage_rates.py` | Every perception stage: rate, objects per message, class histogram |
| `carla_checks/roi_latency.py` | Wall-time arrival of each camera's ROIs relative to the LiDAR clusters |
| `carla_checks/fusion_geometry_check.py` | Autoware's projection reproduced: IoU, inside gate, overflow per side |
| `carla_checks/lidar_silhouette_check.py` | LiDAR returns against the rendered silhouette, directly in CARLA |
| `carla_checks/probe_report.py` | Per target and stage: found / found with the correct class |
| `carla_checks/render_fusion_video.py` | Fusion video: LiDAR projected into CAM_FRONT, YOLOX boxes, bird's-eye view of all stages |

Probe runs: `carla_autoware/results/raw/ff3_*`, `rf_*`, `rf2_*`, `rf3_*`, `rf4_*`; superseded and interrupted runs in
`results/raw/archive/`.

## 7. Detail moved from PROGRESS.md

Long progress-log entries moved here verbatim on 2026-11-29; PROGRESS.md keeps a short summary of each.

### 2026-11-20 (entry moved verbatim from PROGRESS.md, 2026-11-29)

- 2026-11-20 / 22 REF baseline fusion (A15; full account with all numbers in FUSION_FIX.md): REF cameras at the native 1600 x 900; interface no longer drops queued frames (every stage 10.0 Hz, was LiDAR 8.4 Hz, cameras 7.1-9.4 Hz); the fusion's waits run on wall time and the simulation at about 0.09 x real time, so camera boxes arrived 0.1-1.7 s after the LiDAR clusters and were mostly not fused -> fusion waits 3.0 s wall plus bridge lockstep on the fusion output (lag 0.25 s simulated; 0.15 s stalled every tick; lockstep on planning / control stalled the probe). With all fixes (rf4_tiny_REF1600, RTF 0.031): pedestrians in Autoware's final output 0.98 at 5-30 m where in view on the near kerb (5 m left: CenterPoint 0.00, fusion 0.99), cars 0.98-0.99 to 40 m, bicycle / motorcycle 0.99 at 10 m. Open: merged-cluster pedestrian at 5 m right (0.07; camera VRU detector run interrupted), rider class at 20-30 m, far-kerb 30-40 m, driving check (SDEMO demo video), node arm silhouettes, speed (about 1 h per episode). Two demo attempts lost to PC shutdowns; Docker containers were gone after the second restart and nodeplace was recreated with carla_checks/wsl/recreate.sh (images and D: mounts intact).

### 2026-11-23 (entry moved verbatim from PROGRESS.md, 2026-11-29)

- 2026-11-23 baseline1 + baseline1b review (both queues clean: no restart, 22:55 and 01:21; FUSION_FIX.md problem 12, MEASURED): (1) junction crash reproduced in both camera runs through junctions (demo, diagnostic): both planning containers abort with unordered_map::at while driving straight on the x = 396 road; needs a backtrace. (2) S1E REF r3 "stuck" is a scenario defect: the walker stops 1.8 m past the ego lane centre (walk_s is a commanded distance, the CARLA walker covers about 7 % less) and stands in the ego lane; affects both arms. (3) The S1E repeats show the REF confirmation delay is systematic (final output 1.20-1.90 s after trigger vs NOCAM 0.95-1.05 s, 3 of 3), not chance as concluded in problem 11; it sits between CenterPoint and the tracker output. (4) Probe repeat within 0.07 (one target 0.12). (5) Camera VRU detector and roidet variant not adopted (mixed / worse). Baseline not yet accepted.

### 2026-11-23 (entry moved verbatim from PROGRESS.md, 2026-11-29)

- 2026-11-23 baseline1c (queue_supervisor, 17:44-21:48, no restart; MEASURED, summary `carla_checks/runs/baseline1c/baseline1c_summary.md`). A first daytime start (12:29) failed: Windows ran out of commit memory (44 GB = 28 GB RAM + 16 GB page file; WSL 14.2 GB, CARLA 5.6 GB, desktop apps about 13 GB), the WSL VM panicked and took the container down; camera runs need the desktop nearly empty. Results: (1) S1E fixed: pedestrian covers 12.03-12.07 m in all 6 runs, all arrived, no collision. (2) Final-output confirmation after the trigger at 10 Hz: REF 1.20 / 1.30 / 1.25 s vs NOCAM 0.95 / 0.90 / 1.10 s; CenterPoint alone similar in both arms (REF 0.45 / -0.25 / 0.40, NOCAM 0.65 / 0.60 / -0.10), so the REF delay (about 0.27 s mean, earlier 0.15-0.95 s) sits after CenterPoint; tracker trace (trk_tentative) still to analyse. (3) Walker 0-18 m found: REF 0.81 / 0.91 / 0.95 vs NOCAM 0.41 / 0.46 / 0.42; false objects per sample REF 0.82-0.90 vs NOCAM 0.97-0.98. (4) MRMs (REF 0/1/1, NOCAM 3/2/4 events) all follow an NDT score drop below the 2.3 threshold (1.67-1.78): at the stop behind the pedestrian (x about 214) in 5 of 6 runs, and a false one on the empty road at x about 334 in NOCAM r2 and r3; localization, not perception. (5) Junction crash reproduced (sim 75.5 s, x 396 / y -290; behavior and motion planning containers, `unordered_map::at`); both cores saved in `carla_autoware/results/raw/b2_diag_junction_REF1600/cores/` (390 + 711 MB); WSL also kept older crash dumps of the same process in `%LOCALAPPDATA%\Temp\wsl-crashes`. Next: gdb backtrace, tracker trace, NDT score along the S1E route.

### 2026-11-23 (entry moved verbatim from PROGRESS.md, 2026-11-29)

- 2026-11-23 junction crash located (gdb 15.1 installed in the container, backtraces of the two baseline1c cores, MEASURED): behavior planning dies in `StaticObstacleAvoidanceModule::createObjectData`, motion planning in `ObstacleSlowDownModule::filter_slow_down_obstacle_for_predicted_object`, both `unordered_map::at` on a predicted object. Likely cause (hypothesis, to verify with a run): YOLOX's stock `roi_label_remap.csv` maps UNKNOWN and HAZARD/DEBRIS to label 9 (HAZARD) and ANIMAL to 8; fused onto a cluster, such a label reaches planning, whose per-class parameter maps only hold labels 0-7. Supporting: the demo recorder died at the same time with an IndexError on a label >= 8 from a fusion stage; the junction route shows many small label-8/9 ROIs (98 in the first 45 s against 24 in a whole S1E run); only camera arms crash. Candidate fix for every camera arm: remap those YOLOX classes to UNKNOWN (0) in the study's camera_detector config. Backtrace script: `carla_autoware/results/raw/b2_diag_junction_REF1600/cores/bt.sh`.

### 2026-11-23 (entry moved verbatim from PROGRESS.md, 2026-11-29)

- 2026-11-23 handoff deck update (deck in `reports/`, git-ignored, now 62 slides; every video checked frame by frame against the run's event log). New finding (MEASURED, `carla_checks/coverage_by_phase.py`, table `carla_checks/runs/baseline1c/coverage_by_phase.md`, FUSION_FIX problem 13): the camera gain in pedestrian coverage comes from the standing phase, not the crossing. Walking: S1E REF 53/60 vs NOCAM 51/60 in the final output; standing ahead of the car: REF 33/33 vs NOCAM 0/38 (SFP 15/16 vs 2/14). CenterPoint misses the standing pedestrian in both arms (0 of 8-10 samples), roi_cluster_fusion labels its cluster PEDESTRIAN (7 of 8). New tool `carla_checks/render_bev_compare.py` (side-by-side bird's-eye video of two runs aligned on the trigger, with a live "pedestrian in the output" check); videos in `videos/3_autoware_driving/comparisons/` (git-ignored; regenerate with `python carla_checks/render_bev_compare.py b2_S1E_REFreal_r1 b2_S1E_NOCAM_r1 <out.mp4> --pre 1 --post 17` and `... b1_SFP_REFreal b1_SFP_NOCAM <out.mp4> --pre 1 --post 21`). The empty-road emergency stop at x ~ 335 occurs in 5 S-cell runs of both arms (b1_S10_NOCAM, b1_S1E_NOCAM_r3, b1_S1c_REFreal, b2_S1E_NOCAM_r2, r3). Deck additions: Autoware 0.52 camera-LiDAR fusion section (pipeline as run, projection and synchronisation, the five fusion methods and which a box-only node can use, roi_cluster / roi_pointcloud / roi_detected_object fusion, PointPainting and segmentation filter), C and Cb explained (two slides), how every number was measured, walking vs standing, emergency-stop map, junction-crash chain; S1c video replaced by the fusion view (the highlight's top view was too small to show the child); SFP video replaced by the bird's-eye comparison.
