# Node placement proposals on the CARLA Prius: design, geometric checks and 3D models

> **Update 25 Nov 2026: requirements rebuilt on Euro NCAP 2026 + ISO 17387 (`requirements.md`).** The tables below
> are the 18 Nov results against the AASHTO-based requirement (104 m junction) and are superseded for the
> requirement columns. Geometry, pods and nodes are unchanged. New checks (`results/check_summary.csv`, DERIVED,
> fraction of points met at h90, braking-point requirement):
>
> | Proposal | Nodes | Mean over range cells | Crossing car CCCscp | Crossing motorcycle CMCscp | Left turn, motorcycle CMFtap | Child from parked cars CPNCO | Reversing, child CPMRCm | Rear lane (ISO 17387) | Near field (h50) |
> |---|---|---|---|---|---|---|---|---|---|
> | REF nuScenes | 6 | 0.84 | 1.00 | 0.17 | 0.19 | 0.60 | 0.92 | 0.26 | 0.13 |
> | A nuScenes-position pods | 44 | 0.85 | 1.00 | 0.46 | 0.62 | 0.40 | 0.49 | 0.83 | 1.00 |
> | B body shell | 27 | 0.91 | 0.79 | 0.38 | 0.69 | 0.80 | 0.27 | 0.87 | 0.99 |
> | C mixed | 25 | 0.89 (+5) | 0.67 | 0.29 | 0.62 | 0.73 | 0.49 | 0.85 | 1.00 |
> | C90 native sides | 35 | 0.88 (+4) | 0.67 | 0.46 | 0.62 | 0.73 | 0.49 | 0.94 | 1.00 |
> | C320 | 23 | 0.90 (+6) | 0.71 | 0.33 | 0.62 | 0.80 | 0.49 | 0.84 | 1.00 |
>
> What changes: C90's native side crops were sized for the 104 m AASHTO junction, which no longer exists. The
> hardest cells are now a crossing motorcycle at about +-45 deg (40 m) and the left-turn motorcycle in front, and
> the C family has only wide nodes on the diagonals. The lead over the nuScenes ring drops from about +27 to +5
> points at h90. The equal-budget sweep (`results/density_summary.csv`) now favours the requirement-driven and
> front-weighted profiles at 28 nodes (0.93, +9 vs REF). A redesign of the proposals for the new envelope is a
> separate step.

Phases 2 to 4 of the placement study (18 Nov 2026). Code: `scripts/placement.py` (mount zones, pods, node optics), `scripts/proposals.py` (the proposals), `scripts/placement_check.py` (checks), `scripts/model_3d.py` (models and drawings). Outputs: `models_3d/<proposal>.glb`, `figures/layout_<proposal>.png`, `results/mounts_<proposal>.csv`, `results/check_*.csv`. CPU only, no simulation. **Review gate: nothing here has been tested in CARLA.**

## How the proposals are built

- **Body and mounts.** Mount zones are points on the MEASURED CARLA Prius mesh, found by ray casting: bumper centre and corners, under the mirror housings, fenders, B-pillars, roof, tailgate spoiler, and behind the windscreen top. Every pod is a rigid housing whose size follows from the SOURCED module drawings: Leopard AR0233AT modules, 30 x 30 mm face, 48 to 58 mm long including the FAKRA connector.
  - Modules sit side by side, rotated to their yaw, at the smallest spacing that keeps their footprints 2 mm apart (ASSUMED gap, separating-axis test). Rows hold at most 4 modules; the roof ring uses a radial layout.
  - Walls and window are 3 mm (ASSUMED).
- **Placing the housing.** An outside housing is moved out along the surface normal in 2 mm steps until no surface point of the car lies inside it. That needed 6 to 20 mm extra on curved bumper corners.
  - The windscreen pod sits in the bay between the roof console and the glass. Its front edge is 5 mm behind the glass at the housing top, at the highest position that touches no interior part.
- **Node optics.** Every node is a crop mode of a catalogue module (`reports/camera_catalogue.md`):

  | Tier | Module and mode | Covers | px/deg |
  |---|---|---|---|
  | tele | 60 deg module, 2x2 binning + crop | 15.0 deg | 17.0 |
  | tele2 | 60 deg module, native crop | 7.5 deg | 33.9 |
  | mid | 60 deg module, centre square | 31.1 deg | 8.0 |
  | wide_full | 120 deg module, whole image | 120.3 x 65.3 deg | 2.1 mean |

  Fans use a 20 % seam overlap (MEASURED in the parent study: seam-crossing objects keep a relative recall of 1.02 at 20 % overlap vs 0.84 at 0 %).
  - Near-field wide nodes get the pitch that centres a standing person 2 m away (DERIVED from mount height). A first version with a fixed -20 deg pitch cut off heads and covered only 20 % of the near-field ring.
- **Not modelled:**
  - the node processor is assumed to replace the module's serializer inside the same envelope;
  - a pod-level power and network board;
  - wiring, sealing, heating, cleaning.

## Results of the geometric checks (fraction of requirement points met; h50 / h90 = pixels for 50 / 90 % of plateau recall)

| Proposal | Pods | Nodes | Modules | Inferences/s | Junction 104 m h50 / h90 | Rear lane (motorcycle) h50 / h90 | Front VRU h90 | Near field 2 m | Blind spot |
|---|---|---|---|---|---|---|---|---|---|
| REF nuScenes rig (1280 px) | 6 | 6 cameras | 6 | central | 0.98 / 0.57 | 0.67 / 0.26 | 0.65 | 0.13 | 0.73 |
| A nuScenes-position pods | 6 | 44 | 44 | 1,320 | 1.00 / 0.78 | 1.00 / 0.82 | 1.00 | 1.00 | 1.00 |
| B body shell | 8 | 27 | 27 | 810 | 1.00 / 0.78 | 1.00 / 0.87 | 0.99 | 0.99 | 1.00 |
| **C mixed (requirement-driven)** | 6 | 24 | 24 | 720 | 1.00 / 0.78 | 1.00 / 0.85 | 1.00 | 0.96 | 1.00 |
| C90 native side / rear crops | 6 | 34 | 34 | 1,020 | 1.00 / 0.99 | 0.98 / 0.93 | 1.00 | 0.96 | 1.00 |
| Cb multi-crop (variant b) | 6 | 24 | 14 | 420 | 1.00 / 0.78 | 1.00 / 0.86 | 1.00 | 0.96 | 1.00 |
| L AV2 roof ring | 1 | 33 | 33 | 990 | 1.00 / 0.77 | 0.84 / 0.71 | 1.00 | 0.00 | 0.92 |
| L WoodScape-like | 4 | 10 | 10 | 300 | 0.19 / 0.09 | 0.06 / 0.00 | 0.99 | 0.82 | 0.63 |
| L Tesla-like | 6 | 16 | 16 | 480 | 0.73 / 0.37 | 0.16 / 0.00 | 0.96 | 0.46 | 1.00 |

Full table, including forward stopping and turn across path, in `results/check_summary.csv`; per pod in `results/check_pods.csv`.

Checks that pass for every proposal: no housing intersects the car surface, and no outside housing lies inside the body.

## Findings

1. **The nuScenes rig itself does not meet the requirements** under the parent study's detector at 1280 px.
   - **Rear:** at the 90 % criterion it reaches 26 % of the rear-lane points (motorcycle with rider, ISO 17387).
   - **Junction:** 57 % of the 104 m points.
   - **Near field and blind spot:** 13 % of the 2 m ring and 73 % of the blind spot, because the roof cameras look over the near field.
   - So the comparison in CARLA should not only ask whether nodes match nuScenes, but also which setup meets the ODD requirements.
2. **Many-node layouts can meet the 50 % criterion everywhere with 24 nodes in 6 pods (C).** The 90 % criterion at the 104 m junction range needs native crops at the sides (C90: 34 nodes, 0.99). This is the price of seeing crossing traffic at 50 km/h with a 7.5 s gap.
3. **Placement matters as much as pixel count.**
   - **Roof centre (Argoverse 2 style):** this single pod sees nothing within 2 m of the car, because the roof edge hides the ground. It needs 80 mm of height above the roof.
   - **Body-shell pods (B):** they see the near field but sit at 0.58 m, the dirt-exposed height of the parent study's H4 result.
   - **Mixed design (C):** it puts the forward tele fan behind the windscreen (protected, wiped, 1.33 m high). Side tele fans go at the front bumper corners, where they see along a crossroad from the stop line. Near-field wide nodes go under the mirrors and on the bumper corners.
4. **Literature layouts copied with real automotive modules fail where their original cameras had more pixels.**
   - The WoodScape-like set has 120 deg modules instead of 190 deg fisheyes and no side tele, so it misses junctions and the rear lane.
   - The Tesla-like set's side cameras (31 deg mid crops, 8 px/deg) are too coarse for 104 m crossing traffic and for a motorcycle behind.
5. **Multi-crop modules (variant b) cut the hardware from 24 to 14 modules for the same geometric coverage.** The tele nodes then run at 10 to 15 Hz instead of 30 Hz (420 instead of 720 inferences/s). Whether the lower rate is acceptable needs the tracker in the tests.
6. **Open engineering issues:**
   - **Mirror pods in C:** 2 modules side by side protrude 49 mm beyond the mirror width. Stacking them vertically would remove this.
   - **Bumper corners in B and C:** they sit at 0.58 m (dirt, parking damage).
   - **Windscreen wide node:** the bonnet fills 46 % of its image.
   - **nuScenes front radar:** its pose (x = 3.41 m) lies inside the Prius bumper shell (x = 3.66 m); the CARLA baseline uses the nuScenes calibration as is.

## Pixel-density distributions (Phase 2.5)

The proposals already span distinct profiles:
- **A:** nearly uniform 17 px/deg all round.
- **C:** requirement-driven: tele forward, sides and rear, wide on the diagonals.
- **L AV2:** uniform ring.
- **Tesla-like:** front-weighted.

`results/check_profiles.csv` has the px/deg per azimuth for each. A sweep at a strictly equal node budget is still to do.

## What the models contain

Each `.glb` holds the CARLA Prius mesh (window glass translucent), the pod housings, every module at true size (body plus lens barrel), one FOV frustum per node coloured by tier and drawn 2.5 m long, and the LiDAR and five radars at the nuScenes poses. The models open in any glTF viewer (Windows 3D Viewer, Blender, https://gltf-viewer.donmccurdy.com).

## Update 2026-11-18 (second pass): design fixes, density sweep, 320 px variant

All numbers below are geometric checks (fraction of requirement points met), measured in the same run against the baseline `REF_nuscenes`. "pts" = percentage points vs REF.

### Design fixes
- **Front near field:** the bonnet hides the ground 2 m ahead from the windscreen node; C missed those 7 points. Turning the corner wide nodes inward made it worse (0.94); a single wide node at the front bumper centre (7th pod) gives 1.00 for C, C90, Cb and C320.
- **Node board:** each module is now 10 mm deeper (ASSUMED) for the node processor, power and network PHY in place of the GMSL serializer. All housings still clear the body (0 conflicts).
- **Mirror pods:** stacking the two modules vertically does not remove the protrusion (now 52 mm beyond the mirror width with the node board). The mirror underside only exists beyond y = 0.95 m (MEASURED), and a horizontal 120 deg module is 68 mm long. A production surround-view camera avoids this with a downward 190 deg fisheye; with the 120 deg catalogue modules, a standing person's head at 2 m is out of view when pointing down. Kept, and flagged.
- **GPU ray casting:** `scripts/gpu_ray.py` gives identical results to the CPU path (max difference 0.0 on all proposals).

### Main candidates vs the baseline

| | REF nuScenes | C | C90 | Cb (multi-crop) | C320 (320 px crops) |
|---|---|---|---|---|---|
| Pods / nodes / modules | 6 / 6 cameras | 7 / 25 / 25 | 7 / 35 / 35 | 7 / 25 / 15 | 7 / 23 / 23 |
| Slowest node | central | 30 Hz | 30 Hz | 10 Hz | 26.8 Hz |
| Junction 104 m, 90 % | 0.57 | 0.78 (+21 pts) | 0.99 (+42) | 0.78 (+21) | 0.78 (+21) |
| Rear lane (motorcycle), 90 % | 0.26 | 0.85 (+59) | 0.94 (+68) | 0.86 (+60) | 0.84 (+58) |
| Crossing pedestrian / cyclist, 90 % | 0.65 | 1.00 (+35) | 1.00 (+35) | 1.00 (+35) | 1.00 (+35) |
| Turn across path, 90 % | 0.74 | 1.00 (+26) | 1.00 (+26) | 1.00 (+26) | 1.00 (+26) |
| Person fully seen at 2 m | 0.13 | 1.00 (+87) | 1.00 (+87) | 1.00 (+87) | 1.00 (+87) |
| Blind spot | 0.73 | 1.00 (+27) | 1.00 (+27) | 1.00 (+27) | 1.00 (+27) |

The 320 px variant saves 2 nodes (one each in the forward and rear fans) for the same coverage at 26.8 Hz; the pixel thresholds it uses were measured on 256 px tiles.

### Pixel-density sweep at equal budget (`scripts/density_profiles.py`, `results/density_summary.csv`)

Same 7 pod positions and near-field nodes as C; range nodes spread over 8 sectors of 45 deg by profile; equal node count (= equal inferences per second, all at 30 Hz). Mean over the six range requirements:

| Profile | 18 range nodes: 50 % / 90 % (vs REF) | 28 range nodes: 50 % / 90 % (vs REF) |
|---|---|---|
| REF nuScenes rig | 0.94 / 0.66 | |
| uniform | 0.90 / 0.78 (+12) | 0.93 / 0.64 (-2) |
| front-weighted | 0.90 / 0.78 (+12) | 0.92 / 0.81 (+16) |
| side-weighted | 0.88 / 0.56 (-10) | 0.95 / 0.87 (+21) |
| rear-weighted | 0.89 / 0.57 (-8) | 0.94 / 0.87 (+21) |
| nuScenes-like | 0.90 / 0.78 (+12) | 0.94 / 0.85 (+19) |
| requirement-driven | 0.92 / 0.63 (-2) | **0.99 / 0.93 (+27)** |
| C (hand-shaped sectors, 18 range nodes) | **1.00 / 0.94 (+28)** | |

Findings:
1. At the larger budget the requirement-driven distribution wins clearly; the uniform one is the worst and does not even beat the nuScenes rig at the 90 % criterion.
2. At the small budget no fixed 45 deg grid works: a tele fan over a whole 45 deg sector costs 4 nodes, so the budget runs out before the side and rear sectors get one. C reaches the best result with the same 18 range nodes because its sectors follow the requirement geometry (72 deg forward, 36 deg per side where crossing traffic appears, 44 deg rear) and the diagonals get only wide nodes. **Sector shape matters as much as the density split.**

## Log entries

Moved here verbatim from [`../PROGRESS.md`](../PROGRESS.md) on 2026-11-29 to keep the log short.

- 2026-11-18, Phases 2 to 4 (first pass, autonomous session): `scripts/placement.py` (21 mount zones on the mesh, pods from the Leopard drawings, crop tiers, near-field pitch DERIVED from mount height), `scripts/proposals.py` (REF nuScenes, A nuScenes-position pods, B body shell, C mixed, C90, Cb multi-crop, L AV2, L WoodScape, L Tesla), `scripts/placement_check.py` (housing / surface intersection, protrusion, self-occlusion, seam overlap, requirement coverage with line of sight past the own car, px/deg profiles), `scripts/model_3d.py` (`models_3d/*.glb`, `figures/layout_*.png`, `results/mounts_*.csv`); write-up `reports/proposals.md`. Key results (geometric, not tested): nuScenes rig meets 26 % of the rear-lane points and 57 % of the junction points at h90, 13 % of the near field; C (24 nodes, 6 pods) meets all h50 requirements except 4 % of the near field; C90 (34 nodes) reaches 0.99 at the 104 m junction (h90); roof-centre ring sees nothing within 2 m. Bugs found and fixed on the way: windscreen pod first placed behind the roof console (rays to the console, not the glass); near-field check first ignored the feet (roof layouts scored 1.0); near-field pitch -20 deg cut off heads. Open: equal-budget density sweep, interactive viewer, mirror pod protrusion 49 mm.
