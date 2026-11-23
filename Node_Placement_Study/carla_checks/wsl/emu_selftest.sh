#!/usr/bin/env bash
# emu_selftest.sh -- run tier3_emu_selftest.py in the nodeplace container for one node layout (CARLA must be running).
# Usage (WSL): carla_checks/wsl/emu_selftest.sh [layout name, default C90_mixed_native_sides]
L=${1:-C90_mixed_native_sides}
docker exec -u aw nodeplace bash -c "source /opt/autoware/setup.bash; export PYTHONPATH=\$PYTHONPATH:/home/aw/carla_pythonapi; python3 /home/aw/carla_checks/tier3_emu_selftest.py --layout /home/aw/placement/layouts/$L.yaml 2>&1 | grep -v '^\[INFO\].*cameras in' | tail -15"
