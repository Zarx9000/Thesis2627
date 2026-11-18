# Placement study: progress

## Decisions (2026-11-18)

- Evaluate all mount zones on the body; node counts requirement-driven; at most 8 pods, each publishing one merged ROI output.
- Only purchasable camera modules and lenses, specs from datasheets or vendor pages.
- Ego car: CARLA Toyota Prius; geometry extracted from the installed CARLA content.
- Separate from `CARLA_Autoware_Baseline/`; everything of this study in this folder.
- Literature layouts and pixel-density profiles (more pixels forward vs sides, etc.) become proposals too.
- Dimensioned 3D models of all proposals before any test; review gate.

## Log

- 2026-11-18, Phase 0 done: `configs/literature_rigs.yaml` (SOURCED values only, refs L1 to L17), `scripts/literature_rigs.py` (DERIVED HFOV, yaw, px/deg; `results/literature_*.csv`, `figures/layout_literature_pxdeg.png`), write-up `reports/camera_layouts_literature.md`. Key points: nuScenes horizontal pixels = 37.5 nodes of 256 px, Argoverse 2 = 54.1 (one roof housing, 0.55 m spread); production rigs put more pixels forward (Tesla trifocal 35/50/150 deg, press source); DISeR learned rigs use max height and -20 deg pitch; UniDrive: learned BEV models do not transfer between rigs.
- 2026-11-18: study moved into its own folder `placement_study/` (user request).
- 2026-11-18, Phase 1.1 in progress: camera catalogue. Sources found so far: ST B-CAMS-IMX (IMX335, M12 lens 1/2.8", EFL 3.24 mm, F2.7, 87 deg view angle, direction of the angle not stated in the snippet), Commonlands M12 lenses with HFOV on IMX335 (2.5 mm 119 deg, 4.4 mm 61 deg, 9.1 mm 32 deg, 16 mm 18 deg), Leopard Imaging LI-AR0233-GMSL3-130H (AR0233AT 2048x1280, 3.0 um, M12, 2.9 mm, 130 deg H, -42 % f-tan distortion, 61 mA at 12 V). st.com, mouser.com and arducam.com block automated downloads; their PDFs still to be obtained (manual download or browser).
- 2026-11-18, Phase 1.1 done (camera catalogue): user supplied ST and Leopard PDFs and asked for automotive components only, no stereo. `configs/camera_catalogue.yaml` (8 automotive Leopard modules with AR0233AT / IMX390 / AR0231AT, housing drawings read from the PDFs; 3 ST kits marked lab-only; AEC-Q100 not claimed where no document states it), `scripts/camera_catalogue.py` -> `results/catalogue_modes.csv`, write-up `reports/camera_catalogue.md`. Findings (DERIVED): no public automotive module narrower than 57 deg, so narrow views come from sensor crops; 60 deg module gives 8.0 px/deg over 31 deg (square crop) or 17.0 px/deg over 15 deg (2x binning + crop); one 256 px inference per frame at 30 Hz, so covering a 60 deg lens at 17 px/deg costs 4 inferences (8.7 Hz); stated HFOV exceeds the rectilinear value from EFL by 14 % (barrel distortion).
- 2026-11-18, Phase 1.2 done (car model): user installed UE Viewer in `data/tools/umodel/`; `SK_Toyota_Prius` (the vehicle.toyota.prius actor mesh) exported to glTF with materials; `scripts/car_model.py` converts it to the ego frame (rear-axle centre on the ground), keeps a material per triangle (`GlassInstance` = window glass), measures dimensions by ray casting (`results/car_dimensions.csv`, `figures/car_views.png`, write-up `reports/car_model.md`). MEASURED: length 4.514 m, width 1.890 m (2.007 m with mirrors), height 1.525 m, wheelbase 2.819 m, windscreen z 1.05 to 1.46 m at 21 deg. The CARLA mesh is 8 % wider and 4 % longer in wheelbase than the published Prius XW30 (secondary sources); layouts use the mesh. trimesh, pygltflib, rtree added to the venv.
