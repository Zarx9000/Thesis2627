# Perception requirements: one setup for town and intercity driving up to 50 km/h

Phase 1.3 of the placement study (18 Nov 2026). Config `configs/requirements.yaml`, script `scripts/requirements.py`, outputs `results/requirement_points.csv` (target points in the ego frame for the layout checks), `results/requirement_envelope.csv`, `figures/requirement_envelope.png`.

## Approach

There is one sensor setup for all driving cases (user decision). No standard or paper gives a single "safe" side or rear range for an urban ODD, so each scenario that standards or test protocols define is turned into target points around the MEASURED body of the CARLA Prius. The requirement at each direction is the most demanding scenario there (an envelope), per object class. The earlier values of 20 m sides and 15 m rear (ASSUMED in the parent study) are replaced.

| Scenario | Parameters | Label |
|---|---|---|
| Object in the ego path | stopping distance at 20 to 50 km/h: 0.5 s latency, 6 m/s^2, 3 confirmation frames at 30 Hz -> 24.4 m at 50 km/h | ASSUMED (parent study constants) |
| Crossing pedestrian or cyclist | 5 km/h and 15 km/h, ego 20 to 60 km/h in the tests | SOURCED, Euro NCAP AEB VRU via [R3] (secondary) |
| Junction departure from a stop | critical gap 7.5 s (left turn, Case B1) and 6.5 s (right turn, B2), passenger car | SOURCED, AASHTO via TxDOT [R1] |
| Left turn across oncoming traffic | critical gap 5.5 s (Case F) | SOURCED, AASHTO via TxDOT [R2] |
| Speed of other traffic | 50 km/h (the ODD limit); 70 km/h as sensitivity | ASSUMED |
| Lane geometry | lane centres 2.0 and 5.5 m beyond the stop line, oncoming lane 3.5 m to the left | ASSUMED |
| Rear adjacent lane (closing vehicle) | ISO 17387:2026 Table 2 / Table 4: SAV 10 m/s at TTC 2.5 s, MAV 15 m/s at 3.0 s, FAV 20 m/s at 3.5 s; SAV used (ODD worst closing speed 8.3 m/s), so 25 m behind the rear bumper | SOURCED [R4]; class choice, reference line and lane offset ASSUMED (ISO Figure 11 not yet read) |
| Near field | standing person fully in view 2 m from the body | ASSUMED (parent study) |

## Result (DERIVED; px/deg for a sensor at the body centre, MEASURED node thresholds h50 / h90)

| Scenario | Class | Directions (from the body centre) | Max range | px/deg for 50 % / 90 % of plateau recall |
|---|---|---|---|---|
| Junction departure | vehicle | +-75 to 88 deg (both sides) | 104.5 m | 11.1 / 21.8 |
| Turn across path | vehicle | 2 to 57 deg left | 78.7 m | 8.4 / 16.5 |
| Crossing VRU | person | +-33 deg | 27.9 m | 9.7 / 16.5 |
| In-path stopping | person | +-7 deg | 26.7 m | 9.3 / 15.7 |
| In-path stopping | vehicle | +-7 deg | 26.7 m | 2.8 / 5.6 |
| Rear adjacent lane (ISO 17387 SAV) | vehicle | 173 to 180 deg | 27.5 m | 2.9 / 5.7 |

Sensitivity: with other traffic at 70 km/h the junction range becomes 145.8 m and the turn-across-path range 106.9 m; the rear range becomes 45 m (MAV) or 70 m (FAV) if faster closing traffic is in scope.

## What this means for the layouts

- **The sides, not the front, need the most pixels for vehicles.** Seeing crossing traffic 104 m away at a junction needs about 22 px/deg (90 % criterion) around +-80 to 90 deg. A 60 deg automotive module in 2x2 binning plus crop gives 17.0 px/deg (Phase 1.1), so the sides need native crops or the 50 % criterion with several frames.
- **The front needs a band of about +-35 deg for VRUs at 16.5 px/deg** plus a narrow band to 79 m for oncoming traffic.
- **The diagonals and the rear need little**: the ISO 17387 SAV rear range (25 m) needs only 5.7 px/deg for vehicles. This envelope is the "requirement-driven" pixel-density profile of Phase 2.5; it puts more pixels to the sides than nuScenes does.
- Caveats: the junction gaps are US design values (AASHTO) quoted by a state DOT, the Euro NCAP speeds come from a secondary source, and the time gaps assume a human-like manoeuvre time for the ego vehicle.
