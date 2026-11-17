# Progress

Plan: phases 0 to 6 (feasibility, CARLA, stock Autoware with GT, slow-motion tuning,
nuScenes sensor kit, full perception fit, scenario harness, results).

## 2026-11-17

### Phase 0: feasibility (done)
- Image `universe-devel-cuda-jazzy` (Autoware 0.52.0, Python 3.12.3) already contains
  `autoware_carla_interface`, `carla_sensor_kit_description/launch` (MEASURED: `ros2 pkg prefix`).
- The 0.52 bridge has no radar, no ground-truth objects, no traffic-light publishing.
  Its tick loop sleeps to `max_real_delta_seconds` per 0.05 s step, so slow motion =
  raising that value. It does not wait for Autoware.
- Upstream `carla_sensor_kit` stores CARLA (y right) coordinates in the file that also
  feeds the URDF, so its TF is mirrored left/right. Our kit stores ROS coordinates and
  the bridge extension converts.
- CARLA 0.9.16 ships a cp312 wheel (MEASURED: pip download), matching the Jazzy image.

### Phase 1: CARLA (done)
- CARLA 0.9.16 Windows zip 7,812,252,810 B, unpacked 18.1 GB at `D:\Sim\CARLA_0.9.16` (MEASURED).
- Container -> Windows server via `host.docker.internal:2000` works.
- Sync mode exact: 200 ticks at 0.05 s = 10.000 s sim (MEASURED).
- VRAM (MEASURED, nvidia-smi, whole GPU): idle Town10HD Low quality 5.86 GB;
  Town01 2.43 GB.
- Empty Town01: 6.9 ms/tick, max real-time factor 7.3 (MEASURED).
- nuScenes suite on Town01 (6 cams + 32-beam LiDAR 20 Hz + 5 radars 13 Hz, autopilot ego,
  no traffic), all rates correct in sim time (MEASURED, `tools/sensor_load_test.py`):
  - cameras 1600x900: 530 ms/tick, max RTF 0.09
  - cameras 800x450: 151 ms/tick, max RTF 0.33
- One CARLA crash: assertion `session == _session.load()` in LibCarla
  `streaming/detail/MultiStreamState.h` after a client disconnect; did not reproduce on
  restart. Restart with `tools/start_carla.ps1 -Restart`.

### nuScenes extrinsics (done)
- `tools/nuscenes_extrinsics.py` -> `nuscenes_sensor_kit_description/config/sensor_kit_calibration.yaml`
  from scene-0061 (n015, singapore-onenorth). Camera hFOV from intrinsics: 64.3 to 65.0 deg,
  CAM_BACK 89.3 deg (SOURCED [nuScenes]).

### Next
- Phase 2: bridge extension package (ROS->CARLA calibration, radar, GT objects, GT traffic
  lights, optional lockstep), Town01 traffic-light regulatory elements, first GT drive.
