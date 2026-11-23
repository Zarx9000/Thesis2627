# paths.sh -- sourced by the Git Bash queue and episode scripts in carla_checks/.
# Defines the study folder in the three forms the tools need, derived from this file's location, so the repository
# can be cloned anywhere (on a path without spaces):
#   ROOT      Git Bash form   /d/Uni/Thesis/Node_Placement_Study   (bash, file tests)
#   ROOT_WIN  Windows form    D:/Uni/Thesis/Node_Placement_Study   (powershell.exe -File, Windows Python arguments)
#   ROOT_WSL  WSL form        /mnt/d/Uni/Thesis/Node_Placement_Study (wsl.exe -e bash ...)
#   PY        Python of the many-nodes study venv (override with PY=... in the environment)
# Usage: source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT_WIN=$(cygpath -m "$ROOT")
ROOT_WSL=/mnt$(cygpath -u "$ROOT")
PY=${PY:-$(cygpath -m "$ROOT/../many_nodes_study/.venv/Scripts/python.exe")}
