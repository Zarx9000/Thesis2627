# paths.sh -- sourced by the Git Bash queue and episode scripts in carla_checks/.
# Defines the study folder in the three forms the tools need, derived from this file's location, so the repository
# can be cloned anywhere (on a path without spaces):
#   ROOT      Git Bash form   /d/Uni/Thesis/M05_carla_node_layouts   (bash, file tests)
#   ROOT_WIN  Windows form    D:/Uni/Thesis/M05_carla_node_layouts   (powershell.exe -File, Windows Python arguments)
#   ROOT_WSL  WSL form        /mnt/d/Uni/Thesis/M05_carla_node_layouts (wsl.exe -e bash ...)
#   PY        Python of the many-nodes study venv (override with PY=... in the environment)
# Usage: source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT_WIN=$(cygpath -m "$ROOT")
ROOT_WSL=/mnt$(cygpath -u "$ROOT")
PY=${PY:-$(cygpath -m "$ROOT/../M03_offline_analysis/.venv/Scripts/python.exe")}
