# Troubleshooting

Problems met while building this, with the cause and the fix. Logs of a run are in
`results/raw/<id>/` (or `results/demo/<name>/`): `stack.log` first, then `bridge.log`,
`autoware.log`, `runner.log`.

## CARLA

| Symptom | Cause | Fix |
|---|---|---|
| Dialog "Assertion failed ... MultiStreamState.h ... session == _session.load()" | CARLA streaming race when a client disconnects | Restart CARLA (`scripts\start_carla.ps1 -Restart`). The matrix does this before every run |
| Dialog "Fatal error!", crash report with `EXCEPTION_ACCESS_VIOLATION` | world reloaded in a server that still had sensors of a killed client | same; the bridge no longer reloads worlds, a fresh server is used per run |
| Bridge log: `time-out ... waiting for the simulator` | CARLA not started, still loading, or crashed | `scripts\start_carla.ps1`; check the CARLA process and allow it through the Windows firewall |
| Idle CARLA takes ~5.9 GB VRAM | default map Town10HD is heavy | normal; it drops to ~2.4 GB once the bridge loads Town01 |

## Autoware never drives

| Symptom (`runner.log` / `summary.json`) | Cause | Fix |
|---|---|---|
| `autonomous_unavailable`, `autoware.log` shows `node is duplicated` | orphaned process from an earlier, killed run | `run_one.sh`/`demo.sh` clean up first; by hand: `scripts/container.sh exec bash tools/stop_stack.sh` |
| `localization_failed` | pose initialisation rejected while the car still moves after spawn | the runner waits until the ego is still and retries; check `/sensing/gnss/pose_with_covariance` is published |
| Engaged but stands still for ~35 s sim | PID controller waits for steering convergence (`enable_keep_stopped_until_steer_convergence`); at standstill the MPC steering command jitters (median 0.051 rad/s vs threshold 0.01 rad/s, MEASURED) | expected with stock settings; open decision in PROGRESS.md |
| Drives at most 15 km/h | stock `max_vel` 4.17 m/s; the velocity-limit topic can only lower it | expected; open decision in PROGRESS.md |
| Short MRM emergency stops (`events.jsonl`, type `mrm`) | localisation `scan_matching_status` warnings (NDT on the 32-beam LiDAR), e.g. in junction turns | real behaviour of the stack, counted as an event |

## Container and ROS

| Symptom | Cause | Fix |
|---|---|---|
| Every node dies at start-up with DDS errors | CycloneDDS asked for a socket buffer above the Docker VM cap | keep `docker/cyclonedds.xml` at `min="8MB"` |
| WSL fails to start, disk read-only | C: drive full (the WSL disk lives on C:) | free space on C:, `wsl --shutdown`; keep data on D: |
| WSL swapping, very slow full mode | 6 YOLOX as separate processes, or WSL memory too low | use `camera_detector.launch.py` (one process); `.wslconfig` memory=12GB |
| `ros2 topic echo` shows nothing | different `ROS_DOMAIN_ID` | use `scripts/container.sh shell`, which has the right environment |
| Editing a `tools/*.sh` script breaks a running run | bash reads scripts while executing them | never edit scripts while a run uses them |
| `pkill -f <pattern>` kills your own `docker exec` shell | the pattern is in the shell's own command line | use `tools/stop_stack.sh`, or put the pattern in a script file |

## Perception

| Symptom | Cause | Fix |
|---|---|---|
| Dozens of radar "objects" while driving, almost none when standing | radar velocity sign (CARLA reports speed towards the sensor) | fixed: `radar_velocity_sign` default -1; covered by `tests/` |
| Left and right cameras swapped in TF | upstream CARLA sensor kit mixes CARLA and ROS conventions | our kit stores ROS coordinates; covered by `tests/` |
| YOLOX engine built 6 times at once, out of GPU memory | engine missing at first full start | `scripts/container.sh engines` before the first full run |
| `lidar_centerpoint: Could not find a connection between base_link and map` at start | localisation not initialised yet | harmless during start-up |
