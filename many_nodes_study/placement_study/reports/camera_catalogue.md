# Camera catalogue for the node layouts

Phase 1.1 of the placement study (18 Nov 2026). Inputs in `configs/camera_catalogue.yaml` (SOURCED, refs C1 to C9), derivations in `scripts/camera_catalogue.py` (DERIVED), output `results/catalogue_modes.csv`. No stereo cameras: the nodes run 2D YOLO-style detection.

## What is used and how far it can be trusted

- **Vehicle layouts use only automotive modules** whose datasheets we hold: Leopard Imaging modules with onsemi AR0233AT, AR0231AT and Sony IMX390 sensors (3.0 um pixels, M12 lenses, IP67 / IP69K, FAKRA, -40 to 85 C where stated). They are sold for ADAS, but these are supplier evaluation-class modules, not the tier-1 production cameras of an OEM, whose datasheets are not public.
- **AEC-Q100 is not claimed** for AR0233AT, IMX390 or AR0231AT: none of our documents states it. AR0144AT is AEC-Q100 per a distributor listing only, and its datasheet targets in-cabin use.
- **Housing envelope** (SOURCED drawings): 30 x 30 mm face, body 20.1 to 26.8 mm deep, lens barrel 22 mm at the base and 13 to 17.5 mm at the front, 48 to 58 mm total length including a 9.92 mm FAKRA connector. These modules carry a GMSL serializer; a node puts its processor there instead, and the extra board depth is an ASSUMED item of the housing model.
- **ST development kits** (B-CAMS-IMX with IMX335, CAM-66GY, CAM-55G1) are listed as lab-only for bench prototypes.
- **Gap:** no public automotive module narrower than 57 deg HFOV. Narrow views are made by cropping the sensor of a 57 to 61 deg module, not by an invented lens.

## Node operating modes (DERIVED)

A node input is at most 256x256 px. From one module the input can be the whole image downscaled (`full`), the centre square downscaled (`square`), a 256 px crop after 2x2 binning (`bin2`), or a native 256 px crop (`native`). Pedestrian range uses the MEASURED node recall curve (h50 34.8 px, h90 59.1 px).

| Module (HFOV) | Mode | Angle covered | Centre px/deg | Pedestrian range h50 / h90 | 256 px inferences to cover the lens |
|---|---|---|---|---|---|
| AR0233 060H (59.8 deg) | full (256x144) | 59.8 x 34.0 | 4.5 | 13.0 / 7.7 m | 1 |
| | square | 31.1 | 8.0 | 23.2 / 13.6 m | 2 |
| | bin2 | 15.0 | 17.0 | 48.9 / 28.8 m | 4 |
| | native | 7.5 | 33.9 | 97.7 / 57.5 m | 8 |
| AR0233 120H (120.3 deg) | full | 120.3 x 65.3 | 2.3 | 6.5 / 3.8 m | 1 |
| | square | 58.1 | 4.0 | 11.6 / 6.8 m | 3 |
| | bin2 | 29.5 | 8.5 | 24.4 / 14.4 m | 5 |
| IMX390 060H (60.6 deg) | square | 33.8 | 7.3 | 21.2 / 12.5 m | 2 |
| | bin2 | 14.6 | 17.5 | 50.3 / 29.6 m | 5 |

Full table, including IMX390 120H / 200H and AR0231 057H / 176H, in `results/catalogue_modes.csv`.

## Consequences for the layouts

1. **Pixels per degree come from crop mode, not only from the lens.** With a 60 deg automotive module, one 256 px inference covers 31 deg at 8.0 px/deg (square) or 15 deg at 17.0 px/deg (bin2). The parent study's need for a pedestrian at the 24.4 m stopping distance at 50 km/h is 8.5 / 14.4 px/deg (50 / 90 % of plateau recall, DERIVED from ASSUMED speed and latency). Only bin2 and native meet the 90 % value from these lenses.
2. **Compute sets how much of the lens a node can use.** One inference takes 28.8 ms (23.84 SOURCED + 5 ASSUMED), so a node can run one input per frame at 30 Hz. Covering a 60 deg lens at 17 px/deg takes 4 inferences, about 8.7 Hz on one STM32N6-class processor. So a narrow view is either one node per crop (several sensors behind one lens direction, i.e. more modules) or a slower node. This trade-off enters the pod design.
3. **Lens distortion matters.** Every wide module states a larger HFOV than the rectilinear value from its EFL (59.8 vs 52.6 deg; 120.3 vs 89.3 deg), so px/deg falls towards the image edges. Layout calculations use the centre value for crops near the axis and the stated HFOV for coverage. The edge loss is recorded per module (`edge_compression`, 1.14 for the 060H lenses).
4. **Near field:** a `full` 120 deg view sees a whole standing pedestrian from 1.4 m, but at 2.3 px/deg recognition reaches only 6.5 m (h50). Near-field and range tasks need different modes or modules, as in the earlier lens-tier chain.
