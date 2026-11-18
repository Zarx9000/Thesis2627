# Node placement proposals on the CARLA Prius: design, geometric checks and 3D models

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
