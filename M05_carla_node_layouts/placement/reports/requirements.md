# Perception requirements: one setup for town and intercity driving up to 50 km/h

Phase 1.3 of the placement study, rebuilt on 25 Nov 2026 on European test protocols. Config
`configs/requirements.yaml`, script `scripts/requirements.py`, outputs `results/requirement_points.csv` (target
points in the ego frame for the layout checks), `results/requirement_points_t0.csv`,
`results/requirement_envelope.csv`, `results/requirement_envelope_t0.csv`, `figures/requirement_envelope.png`.

## What changed on 25 Nov 2026 and why

The first version (18 Nov) took its largest numbers from US road design: AASHTO intersection sight distance, quoted
by TxDOT (crossing traffic 104 m away at a junction, 21.8 px/deg; oncoming traffic 79 m away at a left turn). Its
only Euro NCAP input was two VRU speeds from a secondary source. User decision (25 Nov): use only the Euro NCAP 2026
crash avoidance protocols [E1, E2] and ISO 17387 [R4]. Use every Euro NCAP grid cell whose ego speed lies inside
the ODD (at most 50 km/h), with the target speeds Euro NCAP pairs with it. AASHTO is removed from the placement
study.

## Approach

There is one sensor setup for all driving cases. Each Euro NCAP test cell is turned into target points around the
MEASURED body of the CARLA Prius. The requirement in each direction is the most demanding cell there (an envelope),
per detection class. All geometry comes from the protocol tables and figures, read from the official PDFs:
lanes 1.75 m from the centre marking, the clothoid-arc-clothoid turning paths of E1 1.2.4, and the start distances
of the VRU targets.

**When must a target be seen?** Euro NCAP gives positions at the start of each test, not a detection distance. Two
rules are used:

- **Braking point (main envelope, used by the layout checks).** The ego drives at constant speed. The target must
  be seen when the ego is one stopping distance from the conflict point: 0.5 s latency, 6 m/s^2 braking and
  3 confirmation frames at 30 Hz (all ASSUMED, parent study), which is 24.4 m at 50 km/h. For a target ahead in the
  same direction, the gap is the stopping distance at the relative speed. For start-from-stop cells, it is the
  latest moment the ego, pulling away at 2.0 m/s^2 (ASSUMED), can still stop before the conflict point.
- **Protocol T0 (second, stricter curve).** The target is where the protocol starts it: steady-state start
  distance, TTC 4 s (E1 1.5.1), or 3.5 s TTC for crossing cars and motorcycles. For CCCscp the protocol calls this
  the moment the target "has arrived in the field of vision of the VUT" (E1 3.1.3.1).

| Family | Euro NCAP cells (ego <= 50 km/h) | Source |
|---|---|---|
| Car or motorcycle ahead | CCRs, CCRm, CCRb, CMRs, CMRb (impact -25 to 125 % / 10 to 90 % of the width) | E1 3.1.1 |
| Oncoming in own lane | CCFhos, CCFhol, ego 30 to 50 vs 50 km/h | E1 3.1.1.2 |
| Left turn across oncoming traffic | CCFtap, CMFtap: ego 10 to 25, target 30 / 45 / 60 / 80 km/h; T0 at 3.5 s (car) and 4.0 s (motorcycle); start-from-stop variants | E1 3.1.2, 1.2.1, 1.2.4; E2 3.1.3, 3.1.4 |
| Straight crossing at a junction | CCCscp, CMCscp from both sides: ego 20 / 30 with targets 20 to 80 km/h, ego 40 / 50 with targets 20 to 60 km/h (70 and 80 are N/A); start-from-stop variants (farside, 2.9 m to impact) | E1 3.1.3; E2 3.1.1, 3.1.2 |
| Pedestrian or cyclist ahead | CPLA 5 km/h; CBLA 15 km/h (FCW cell 20 km/h) | E1 3.2.1 |
| Pedestrian or cyclist crossing | CPNA 5 km/h right (start 4.0 m), CPFA 8 km/h left (6.0 m), CPNCO child 5 km/h right (4.0 m), CBNA 15 km/h right (17.0 m), CBNAO 10 km/h right (4.5 m), CBFA 20 km/h left (22.0 m) | E1 3.2.3, Fig. 3-22 to 3-27 |
| Pedestrian or cyclist at a turn | CPTA (crossing 9.5 m from the centre marking, start 9.5 / 6.0 m), CBTA (cycle paths 2.75 / 5.00 m), ego 10 to 25 km/h | E1 3.2.2 |
| Low speed | CBNAO from stop; reversing toward a walking (CPMRCm) or standing (CPMRCs) child; child ahead of a creeping car (CPMFC); cyclist passing an opening door (CBDA) | E2 3.2 |
| Rear adjacent lane, blind spot | ISO 17387 SAV class, motorcycle with rider, zones B to A and F to G (unchanged) | R4 |
| Near field | standing person fully in view 2 m from the body | ASSUMED (study requirement) |

Targets: car (GVT) 1.75 m and adult (EPTa) 1.75 m are the parent study's MEASURED priors; child (EPTc) 1.15 m,
cyclist (EBT) 1.75 m and motorcycle with rider (EMT) 1.4 m are ASSUMED. The protocols give only plan views of the
targets [E1 1.4.1]; their heights are in ISO 19206-2 to -5, which have not been read. Cyclists and riders are scored
with the MEASURED person recall curve, as before. The driver-door position for CBDA (x = 1.5 m) is ASSUMED.

Self-check (DERIVED): the turning paths reproduce the VUT start distances of E1 table 1.2.1 within 0.15 m (CCFtap)
and 0.45 m (CMFtap). They end on the target lane (x = +-1.75 m) at +-90.0 deg.

## Result (DERIVED; px/deg for a sensor at the body centre, MEASURED node thresholds h50 / h90)

Maximum per sector and class, braking point (main) and T0:

| Sector | Class | Braking point: h50 / h90 px/deg, range, driving cell | T0: h90 px/deg, range |
|---|---|---|---|
| Front +-30 deg | motorcycle | 15.6 / 26.6, 36 m, CMFtap and CMRs | 87.2, 118 m |
| | person | 14.2 / 24.1, 27 m, child CPNCO | 38.1, 43 m |
| | car | 5.5 / 10.7, 51 m, oncoming CCFhos/hol | 23.7, 113 m |
| Front diagonals (about +-45 deg) | motorcycle | 17.4 / 29.5, 40 m, crossing CMCscp | 61.7, 84 m (at +-67 deg) |
| | car | 4.2 / 8.3, 40 m, crossing CCCscp | 17.5, 84 m |
| Sides (+-60 to 120 deg) | person | 5.7 / 9.8, 11 m, reversing child CPMRCm (right) | 24.8, 42 m (left, CBFA) |
| Rear (150 to 210 deg) | motorcycle | 11.9 / 20.3, 27.5 m, ISO 17387 | unchanged |

Comparison with the 18 Nov (AASHTO) envelope, braking point, 90 % criterion:

| | 18 Nov | 25 Nov |
|---|---|---|
| Hardest direction | sides, +-75 to 88 deg: car at 104 m, 21.8 px/deg | front diagonals, about +-45 deg: motorcycle at 40 m, 29.5 px/deg |
| Front | 16.5 px/deg (VRU at 28 m) | 26.6 px/deg (motorcycle), 24.1 (child) |
| Rear | 20.3 px/deg | 20.3 px/deg (unchanged) |
| Left/right asymmetry | left-turn spike at +2.5 deg (AASHTO) | small: farside VRUs faster (CPFA 8, CBFA 20 km/h), reversing child on the right |

## What this means for the layouts

- **The crossing motorcycle sets the requirement, not the far car.** Without AASHTO, no car has to be seen beyond
  51 m at the braking point. A motorcycle with rider crossing at a junction (CMCscp) is the hardest target at
  29.5 px/deg. That number rests on two ASSUMED inputs: the person curve for a rider and a 1.4 m height.
- **The diagonals are no longer "little".** Crossing traffic at the braking point appears at about +-45 deg, not
  +-80 deg. The C-family layouts gave the diagonals only wide nodes. They lose there: crossing car 0.67 at h90 vs
  1.00 for the nuScenes ring (`results/check_summary.csv`).
- **The gap to the nuScenes reference shrinks.** Over all range-driven cells the nuScenes rig meets 84 % of the points
  at h90 (66 % on 18 Nov); C meets 89 % (94 %). Most Euro NCAP cells are short-range and in front, where every
  layout succeeds. The cells that separate layouts are CMCscp, CMFtap, CPNCO, ISO 17387 and the near field.
- **The T0 curve is much stricter** (87 px/deg for an oncoming motorcycle at 118 m). Euro NCAP starts its tests early
  for repeatability, not as a perception requirement. It is a bound, not the design target.
- Caveats: target heights and the cyclist/rider curve are ASSUMED; start-from-stop cells depend on the ASSUMED
  pull-away acceleration; the occluding parked cars of CPNCO, CBNA, CBNAO and CCCscp are not part of the requirement
  (occlusion is checked per layout); the preregistered CARLA tests S3 / S4 (`docs/PREREGISTRATION.md`) still use the
  AASHTO values and were not changed.

## References

[E1] Euro NCAP, "Crash Avoidance Frontal Collisions Protocol," Version 1.1, Oct. 2025. [Online]. Available:
https://cdn.euroncap.com/cars/assets/euro_ncap_protocol_crash_avoidance_frontal_collisions_v11_bc661b4bdc.pdf

[E2] Euro NCAP, "Crash Avoidance Low Speed Collisions Protocol," Version 1.1, Oct. 2025. [Online]. Available:
https://cdn.euroncap.com/cars/assets/euro_ncap_protocol_crash_avoidance_low_speed_collisions_v11_7cd824b0b5.pdf

[R4] Intelligent transport systems: Lane change decision aid systems (LCDAS): Performance requirements and test
procedures, ISO 17387:2026.

## Log entries

Moved here verbatim from [`../PROGRESS.md`](../PROGRESS.md) on 2026-11-29 to keep the log short.

- 2026-11-25, Phase 1.3 redone on European protocols (user decision: Euro NCAP 2026 + ISO 17387 only, AASHTO removed; every Euro NCAP grid cell with ego <= 50 km/h; main envelope = braking point, protocol T0 as second curve). Euro NCAP Crash Avoidance Frontal Collisions v1.1 and Low Speed Collisions v1.1 read from the official PDFs (tables, Fig. 3-5 to 3-27 dimensions, E1 1.2.4 turning paths). `configs/requirements.yaml` and `scripts/requirements.py` rewritten (32 scenario families incl. CCFtap/CMFtap with clothoid paths, CCCscp/CMCscp, CPNA/CPFA/CPNCO, CBNA/CBNAO/CBFA, CPTA/CBTA, start-from-stop, reverse child, dooring; per-point target height; new `results/requirement_points_t0.csv`, `requirement_envelope_t0.csv`). Self-check: turning paths reproduce E1 table 1.2.1 within 0.45 m. DERIVED, braking point, h90: crossing motorcycle (CMCscp) 29.5 px/deg at about +-45 deg / 40 m, front 26.6 (motorcycle) / 24.1 (child CPNCO), cars at most 10.7 px/deg (51 m, head-on), rear unchanged 20.3 (ISO 17387); T0 curve up to 87 px/deg. Reran placement_check / density_profiles / viewer_data: mean h90 REF 0.84 (was 0.66), C 0.89 (was 0.94), C90 0.88 (was 0.99); the C family loses crossing cars on the diagonals (0.67). New ASSUMED values: child 1.15 m, cyclist 1.75 m, launch acceleration 2.0 m/s^2, driver door x 1.5 m. Preregistered CARLA S3/S4 (AASHTO) unchanged. Write-up `reports/requirements.md`; update notes in `reports/proposals.md`, `reports/design_decisions.md`.
