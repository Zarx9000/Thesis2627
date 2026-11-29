# Design decisions of the placement study

Fixed on 18 Nov 2026 by automotive practice and the standards already used in the requirements (user decision: no separate supervisor gate; the ODD of town and intercity driving up to 50 km/h is confirmed). Each decision lists its basis.

| Decision | Choice | Basis |
|---|---|---|
| Baseline | Every result is reported next to the nuScenes 6-camera rig on the same Prius (LiDAR and radars unchanged), measured in the same run, with the difference. | Comparison is the purpose of the study; same inputs and scoring for both sides. |
| Detection criterion | Design to the 90 % single-frame criterion (main candidate C90); C (50 % criterion with confirmation over frames) is tested as the cost variant. | Safety-relevant perception is designed with margin; the stopping distance already includes 3 confirmation frames. Testing both shows the price of the margin. |
| Requirements | Scenario-based targets traceable to the Euro NCAP 2026 crash avoidance protocols (Frontal Collisions and Low Speed Collisions v1.1, every grid cell with ego speed <= 50 km/h) and ISO 17387 (zones, closing-speed classes, minimum target). Changed on 25 Nov 2026 (user decision); the 18 Nov version used AASHTO intersection sight distance (Case B1, B2, F), now removed. See `requirements.md`. | Requirement-based testing as in automotive verification practice; per-requirement pass / fail in every report. |
| Mount zones | Windscreen camera bay, under the mirror housings, bumper corners, front bumper centre, tailgate. Roof pods only as literature references. | These are the positions production cars use for forward ADAS cameras, surround-view cameras and corner sensors. |
| Camera hardware | Automotive sensors (AR0233AT class, 3.0 um pixels) with M12 automotive lenses (57 to 200 deg); housings from the Leopard drawings plus a 10 mm node board (ASSUMED). No stereo. | Datasheet-backed parts only; AEC-Q100 not claimed where no document states it. |
| Node compute | One 256 px detection per frame at 30 Hz per STM32N6-class node (23.84 ms SOURCED + 5 ms ASSUMED); 320 px at 26.8 Hz as a variant. | Largest input that fits the 33.3 ms frame budget. |
| Interfaces | At most 8 pods (one merged ROI output each). Multi-crop nodes (Cb, 10 to 15 Hz) tested as a variant. | Autoware ROI fusion inputs camera0..7 (warning above 8). |
| LiDAR and radar | nuScenes calibration exactly as in the CARLA baseline, identical in both setups. The front radar pose lies inside the Prius bumper shell (x 3.41 vs 3.66 m); noted, not changed. | Keeps the camera comparison fair. |
| Seam overlap | 20 % of the node HFOV within a fan. | MEASURED in the parent study (seam-crossing recall 1.02 at 20 % vs 0.84 at 0 %). |
| Candidates carried into the tests | REF (baseline), C90 (main), C (cost variant), Cb (rate variant). | Best geometric results; covers the open trade-offs. |
