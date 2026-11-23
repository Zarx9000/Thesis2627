# Multi-camera layouts in the literature: precedents for many low-resolution nodes

Phase 0 of the node placement study (18 Nov 2026). Values are SOURCED from the references (local keys L1 to L17, listed in `configs/literature_rigs.yaml`) or DERIVED by `scripts/literature_rigs.py` from those values. Sources were read directly (PDF text or official pages); where only a press article was reachable this is said.

## 1. What published rigs look like

| Rig | Cameras | HFOV per camera | Resolution | Mounting | Horizontal pixels, in 256 px nodes (DERIVED) |
|---|---|---|---|---|---|
| nuScenes [L1] | 6 | 5 x 64.6 deg, 1 x 89.3 deg (rear) | 1600x900 | roof, spread over 1.67 m (DERIVED) | 37.5 |
| Argoverse 2 [L2], [L3] | 7 ring (+2 stereo) | 47.2 deg front (portrait), 6 x 62.6 deg (DERIVED from fx) | 2048x1550 | one roof housing, all centres within 0.55 m (DERIVED) | 54.1 |
| Waymo Open [L4] | 5 (front and sides only) | 50.4 deg | 1920x1280 / 1920x1040 (after crop and downsampling) | not published | 37.5 |
| WoodScape [L5], [L6] | 4 fisheye | 190 deg | 1 MPx (1280x966 per [L6]) | front, rear, both wing mirrors | 20.0 |
| Tesla HW2 [L7] (press source) | 8 | forward trifocal 35 / 50 / 150 deg (250 / 150 / 60 m); others not published | not published | windscreen top, front fender badges, B-pillars, rear | n/a |
| Mobileye Drive [L8] | 13 | front options 100 deg / 1.7 MP and 120 deg / 8 MP; others not published | 9 x 8 MP + 4 x 3 MP | not published | n/a |
| Waymo 6th gen [L9] | 13 | not published | not published | "overlapping fields of view, all around the vehicle" | n/a |

Horizontal pixel density (DERIVED, mean over the image width): nuScenes 24.8 px/deg (17.9 rear), Argoverse 2 32.7 to 32.8 px/deg all round, Waymo 38.1 px/deg, WoodScape 6.7 px/deg (mean only; a fisheye is far from uniform). Overlap between neighbouring cameras: 15 % of the azimuth is seen twice in nuScenes, 18 % in Argoverse 2 (DERIVED). Figure: `figures/layout_literature_pxdeg.png` (in this folder).

## 2. Findings that bear on the node layout

1. **Two mounting philosophies coexist.** A single roof housing with all cameras near one point (Argoverse 2: 0.55 m spread, heights 1.43 to 1.45 m) versus cameras distributed over the body (Tesla: windscreen, fenders, B-pillars, rear; WoodScape: front, rear, mirrors). The node pods in this study sit between the two: several housings, each a fan of nodes sharing one origin like the Argoverse ring.
2. **Production rigs put more pixels forward.** Tesla's trifocal windscreen cluster (35 / 50 / 150 deg) and Mobileye's narrow-plus-wide front camera concentrate resolution in the driving direction; nuScenes is nearly uniform except a wider rear camera; Argoverse 2 is uniform with a narrower front camera. This is the motivation for the pixel-density profiles in Phase 2.5. FOVEA [L17] shows the same idea inside one image: non-uniform magnification helps small objects at a fixed input size.
3. **Equivalent node counts are large.** Carrying the horizontal pixels of nuScenes in 256 px nodes needs 37.5 nodes, Argoverse 2 54.1 (DERIVED). This matches the earlier MEASURED requirement-driven counts (18 to 55 nodes, `../analytic/r1_requirement_layout.py`) and shows that a node layout at nuScenes-level density is a 30 to 60 node design, not a 10-node one.
4. **Height and downward pitch help camera perception** in the one study that learned rig poses (DISeR [L10], CARLA, BEV segmentation, up to 6 cameras in a roof box): the learned rigs used the maximum height (+0.5 m above the roof), pitch -20 deg, yaws spread around the car and FOVs of 85 to 120 deg, and beat the nuScenes rig in that setting. Caveat: roof box only, BEV segmentation of vehicles, at most 6 cameras.
5. **Maximum coverage is not the right objective on its own.** For multi-view pedestrian detection, many configurations reach maximum ground coverage, and the best ones also reduce occlusion and make views collaborate [L11]. For the nodes this argues for scoring overlap and occlusion, not coverage alone.
6. **Placement metrics from pixels on target exist.** Perception entropy [L13] maps pixels (or LiDAR points) on target per voxel to AP with AP ~ a ln(m) + b and sums over voxels; Place3D [L14] uses a semantic-occupancy surrogate; [L15] solves an ILP over coverage and cost per vehicle side. The MEASURED recall-vs-pixels curves of this study play the same role as [L13]'s fitted curve.
7. **A detector trained on one rig does not transfer to another** (UniDrive [L12], CARLA, BEVFusion-C: 63.9 mAP on the training rig of 5 x 70 + 110 deg, 4.9 mAP on 4 x 95 deg). Consequence for the later CARLA tests: per-node 2D detectors are rig-independent, but any learned fusion or BEV model must be trained per layout, or the comparison must use geometric fusion (as Autoware's ROI fusion does).
8. **Many low-resolution eyes are an established idea for motion and collision cues** (CurvACE compound eye [L16]), not for recognition. No published automotive rig with more than 13 low-resolution cameras was found in this search.

## 3. Layouts carried into the proposals (adapted to catalogue modules and the Prius)

- **Ref**: nuScenes rig itself (baseline of the comparison).
- **L-AV2**: one or two roof pods with a full ring (Argoverse 2 style), node lenses chosen to reach the required px/deg.
- **L-WS**: four near-field pods at front, rear and mirrors (WoodScape positions) plus forward tele nodes.
- **L-TSL**: windscreen forward cluster with several lens tiers (Tesla style), fender and B-pillar side pods, rear pod.
- **L-DISeR**: roof pods raised and pitched down, following the learned behaviours of [L10] (tested as a variant, not as a copy).

Not possible from published data: exact Mobileye and Waymo 6th-gen layouts (poses and FOVs not published).
