# The ego car: CARLA Toyota Prius mesh

Phase 1.2 of the placement study (18 Nov 2026). Script `scripts/car_model.py`, outputs `results/car_dimensions.csv`, `results/car_profile_side.csv`, `figures/car_views.png`; mesh files in `data/carla_prius/` (git-ignored, regenerated from the CARLA install).

## Source and extraction

- Mesh: `SK_Toyota_Prius`, the skeletal mesh of the `vehicle.toyota.prius` actor in the installed CARLA 0.9.16 (`CarlaUE4/Content/Carla/Static/Car/4Wheeled/Toyota_Prius/`). Exported with UE Viewer (`umodel_64.exe -game=ue4.26 -export -gltf -png`), 28,767 vertices, 26,789 triangles, 22 material slots, not watertight (separate panels, interior included).
- Licence: the CARLA package states the MIT licence for CARLA; the assets are used here only to measure geometry and to draw the car in the study's own figures and models.
- Frames: the glTF export is in metres with x forward, y up, z right (MEASURED: left wheels have z < 0). The study uses the nuScenes ego frame: x forward, y left, z up, origin at the rear-axle centre on the ground. The ground is the lowest mesh vertex (tyre contact). Ego origin in the actor frame: (-1.399, 0, -0.038) m.
- Parts: every triangle keeps its CARLA material name. `GlassInstance` is the window glass (windscreen, side and rear windows), `Glass` the lamp lenses, `MI_BodyWStaticMesh2` the painted body. Cameras may sit behind window glass, not behind body panels.

## Dimensions (MEASURED on the mesh) vs the real car

| Quantity | CARLA mesh | Published, Prius XW30 (SOURCED, secondary) | Difference |
|---|---|---|---|
| Length | 4.514 m | 4.460 to 4.480 m | +0.044 m |
| Width without mirrors (z 0.5 to 0.8 m) | 1.890 m | 1.745 m | +0.145 m |
| Width with mirrors | 2.007 m | n/a | |
| Height | 1.525 m | 1.490 m | +0.035 m |
| Wheelbase | 2.819 m | 2.700 m | +0.119 m |
| Track front / rear | 1.629 / 1.530 m | n/a | |
| Wheel centre height | 0.372 m | | |
| Front / rear overhang | 0.839 / 0.856 m | | |
| Windscreen | x 1.73 to 2.77 m, z 1.05 to 1.46 m, 21 deg from horizontal | | |
| Roof peak | z 1.525 m at x 1.11 m | | |
| Ground clearance between the axles | 0.255 m | | |

The CARLA Prius looks like the 3rd-generation XW30 but is not to scale: about 1 % longer, 8 % wider and 4 % longer in wheelbase than the published figures. CARLA does not document which generation the model represents, and the published values come from secondary sources that differ by up to 20 mm in length. **All layouts use the CARLA mesh dimensions**, because the tests run in CARLA. Positions given relative to body features (bumper, windscreen, roof edge) carry over to a real Prius; absolute coordinates would shift by up to about 0.1 m.

Self-checks: the wheel bones are symmetric in y to 0.8 mm; the lowest point lies under the front axle (x = 2.79 m, wheelbase 2.82 m); the ground is at ego z = 0.000.
