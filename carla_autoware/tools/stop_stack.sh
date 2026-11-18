#!/usr/bin/env bash
# Stop bridge + Autoware inside the container. The bridge gets SIGINT first so it destroys
# its CARLA actors and switches CARLA back to asynchronous mode.
pkill -INT -f "lib/nusc_carla_bridge/nusc_carla_bridge" 2>/dev/null
for i in $(seq 1 20); do pgrep -f "lib/nusc_carla_bridge/nusc_carla_bridge" >/dev/null || break; sleep 1; done
pkill -INT -f "ros2 launch" 2>/dev/null; sleep 5
pkill -KILL -f "/opt/ros/|/opt/autoware/|ros2 launch|lib/nusc_carla_bridge|tools/stack.sh|run_scenario.py" 2>/dev/null
sleep 1
echo "remaining ROS processes: $(pgrep -f '/opt/ros/|/opt/autoware/' | wc -l)"
