# CARLA_Sims

Early stand-alone experiment: `carla_six_camera_baseline.py` spawns an ego vehicle in a running CARLA server, attaches
six RGB cameras in a nuScenes-like ring, runs CARLA in synchronous mode and shows a 3x2 camera mosaic, optionally
saving the images with a CSV manifest. Written for CARLA 0.9.15; the camera poses are approximations, not the
nuScenes calibration (see the script's docstring).

Superseded by the CARLA + Autoware harness (`../CARLA_Autoware_Baseline/`), which uses the real nuScenes extrinsics,
and by the Node Placement Study (`../Node_Placement_Study/`). Options: `python carla_six_camera_baseline.py --help`.
