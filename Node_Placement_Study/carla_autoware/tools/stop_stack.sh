#!/usr/bin/env bash
# Stop bridge + Autoware inside the container. The bridge gets SIGINT first so it destroys
# its CARLA actors and switches CARLA back to asynchronous mode.
pkill -INT -f "lib/nusc_carla_bridge/nusc_carla_bridge" 2>/dev/null
for i in $(seq 1 20); do pgrep -f "lib/nusc_carla_bridge/nusc_carla_bridge" >/dev/null || break; sleep 1; done
pkill -INT -f "ros2 launch" 2>/dev/null; sleep 5
# node-placement copy: also our own ROS tools (a leftover recorder made duplicated_node_checker block autonomous mode)
pkill -INT -f "perception_eval_recorder.py|demo_recorder.py|node_roi_emulator.py|tier3_motion_probe.py" 2>/dev/null; sleep 2
pkill -KILL -f "/opt/ros/|/opt/autoware/|ros2 launch|lib/nusc_carla_bridge|tools/stack.sh|run_scenario.py|perception_eval_recorder.py|demo_recorder.py|node_roi_emulator.py|tier3_motion_probe.py" 2>/dev/null
sleep 1
echo "remaining ROS processes: $(pgrep -f '/opt/ros/|/opt/autoware/' | wc -l)"
