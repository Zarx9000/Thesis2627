# Monte Carlo street scenes: node layouts against the nuScenes rig

Step 3 of the placement study (18 Nov 2026). Script `scripts/mc_sim.py`, log `results/mc_run_urban.log`, table `results/mc_summary.csv`. 40 random urban scenes (seed 1, the parent study's scene generator: parked cars and vans along both kerbs, traffic), 1 m grid, standing pedestrian and car in every cell, single frame, sensors fused as independent looks. GPU ray casting for the own-body line of sight, 171 s in total, 1.56 GB peak GPU memory (MEASURED).

## Checks before any result
- Camera model of this study vs the parent `sensor_p` for the nuScenes cameras (pitch 0, pinhole VFOV, no own-body test): max difference 0.0.
- Parent `nuscenes_rig` row reproduced: near-field mean P 0.768 vs 0.767 (pedestrian), 0.824 vs 0.824 (car); forward range 67.08 m vs 67.08 m and 116.08 m vs 116.08 m.

## What differs from the parent simulator
Every node has its own pitch and its catalogue crop (HFOV, VFOV, focal length), and the line of sight past the own CARLA Prius body is tested on the mesh (window glass transparent) for all layouts including the baseline.

## Results (difference vs REF in percentage points, paired bootstrap 95 % interval over the 40 scenes)

Cameras only (the part that differs between the setups):

| Metric | REF nuScenes | C90 | C | Cb |
|---|---|---|---|---|
| Pedestrian forward range in the ego lane, P >= 0.9, free field | 18 m | 39 m (+21 m) | 39 m (+21 m) | 39 m (+21 m) |
| Car forward range, P >= 0.9 | 57 m | 116 m (+59 m) | 116 m | 116 m |
| Pedestrian, ego lane 0 to 60 m, mean P | 0.53 | 0.66 (+13 [+10, +16]) | 0.66 (+13) | 0.66 (+13) |
| Pedestrian, near field (<= 30 m) with P >= 0.9 | 0.26 | 0.29 (+3 [+1, +5]) | 0.29 (+4 [+2, +6]) | 0.29 (+4) |
| Same, 2 random node / camera failures | 0.17 | 0.28 (+10 [+8, +12]) | 0.28 (+10) | 0.28 (+10) |
| Same, worst single failure | 0.18 | 0.27 (+9 [+7, +11]) | 0.27 (+9) | 0.27 (+9) |
| Same, worst whole pod lost | 0.18 | 0.19 (+1 [0, +3]) | 0.20 (+2 [0, +4]) | 0.19 (+2) |
| Same, dirt on all sensors below 1 m | 0.26 | 0.18 (-8 [-10, -6]) | 0.18 (-8) | 0.18 (-8) |
| Pedestrian, near field, mean P | 0.43 | 0.33 (-10 [-12, -8]) | 0.33 (-10) | 0.33 (-10) |
| Car, near field with P >= 0.9 | 0.49 | 0.40 (-9 [-11, -7]) | 0.40 (-9) | 0.40 (-9) |

With the nuScenes LiDAR and five radars added (identical in all setups), all near-field differences shrink to within -2 to +2 points, because the LiDAR dominates the near field; the exception is dirt below 1 m: -22 points [-25, -19] for every node layout.

## Reading
1. **Range is where the nodes win**: the forward pedestrian range doubles (18 -> 39 m) and the car range doubles (57 -> 116 m), and the ego-lane detection probability rises by 13 points. Redundancy wins too: after one or two failures the node layouts keep 9 to 10 points more of the near field.
2. **The near-field diagonals are where they lose**: within 30 m the node layouts give lower mean P (-10 points). These cells lie mostly on the diagonals and the sides at 10 to 30 m, which the requirement envelope gives only wide nodes (2.1 px/deg); the nuScenes rig has 17.7 px/deg everywhere. This is the price of the requirement-driven profile measured with a generic metric, and it is not a requirement failure (the requirement points are all met at 50 %).
3. **Dirt is the main weakness**: the bumper-corner pods (0.58 m), the front bumper node (0.55 m) and the mirror pods (0.98 m) are below the parent study's 1 m dirt height (ASSUMED 70 % loss). The roof-mounted rig loses nothing. Lens cleaning or heated washers (standard on production corner cameras) or moving the side fans up, for example into the A-pillar or headlamp area, are the engineering answers; a variant with the side fans above 1 m is the obvious next design check.
4. **C, C90 and Cb are the same here**: their differences lie at 104 m to the sides and at the 90 % single-frame level behind, outside this grid (+-40 m) and statistic. Cb's lower node rate is not represented in a single-frame simulation.
