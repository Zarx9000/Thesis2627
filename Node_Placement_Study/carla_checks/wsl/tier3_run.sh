#!/usr/bin/env bash
# One Tier 3 closed-loop Autoware run in the nodeplace container.
# Env: EPISODE (route EP), RUNNER_EXTRA, WEATHER (default ClearNoon), VMAX (default 8.33 m/s)
# Usage: tier3_run.sh <run_id> <layout name> <mode emu|full|gt> <mapping> <pacing> <vehicles> <walkers> <seed> [route A|B]
ID=$1; LAYOUT=$2; MODE=$3; MAPPING=$4; DT=$5; NV=$6; NW=$7; SEED=$8; ROUTE=${9:-A}
cd "$(dirname "$0")/../../carla_autoware" || exit 1
rm -rf "results/raw/$ID"
# HOST_STACK_WIN: this stack as a Windows path, so run_one.sh can tell the Windows CARLA server where to write its log
scripts/container.sh exec "HOST_STACK_WIN=$(wslpath -m "$PWD") CORES=${CORES:-0} MONITOR_SCALE=${MONITOR_SCALE:-1} LOCKSTEP=${LOCKSTEP:-false} AUTOWARE_EXTRA=\"$AUTOWARE_EXTRA\" VIDEO=${VIDEO:-0} NODE_ORACLE=$NODE_ORACLE EPISODE=\"$EPISODE\" RUNNER_EXTRA=\"$RUNNER_EXTRA\" NODE_LAYOUT=/home/aw/placement/layouts/$LAYOUT.yaml NODE_SEED=$SEED tools/run_one.sh $ID $ROUTE $MODE $MAPPING $DT $NV $NW $SEED ${WEATHER:-ClearNoon} ${LOCKSTEP:-false} ${VMAX:-8.33}"
