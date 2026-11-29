# paths.ps1 -- dot-sourced by the PowerShell queue scripts in carla_checks/.
# Defines the study folder in the forms the tools need, derived from this file's location, so the repository can be
# cloned anywhere (on a path without spaces):
#   $StudyRoot   Windows form   D:\Uni\Thesis\M05_carla_node_layouts
#   $StudyBash   Git Bash form  /d/Uni/Thesis/M05_carla_node_layouts
#   $StudyWsl    WSL form       /mnt/d/Uni/Thesis/M05_carla_node_layouts
#   $Runs        run outputs    D:\Uni\Thesis\M05_carla_node_layouts\carla_checks\runs
#   $GitBash     Git Bash executable
# Usage: . (Join-Path $PSScriptRoot "paths.ps1")

function ConvertTo-BashPath([string]$WindowsPath) {
    # D:\a\b -> /d/a/b
    $p = $WindowsPath -replace '\\', '/'
    return "/" + $p.Substring(0, 1).ToLower() + $p.Substring(2)
}

function Resolve-QueuePath([string]$Queue) {
    # Queue script as Git Bash path. Accepts a name in carla_checks/ ("baseline_night.sh"), a Windows path
    # ("D:\...\baseline_night.sh") or a Git Bash path ("/d/.../baseline_night.sh").
    if ($Queue -notmatch '[\\/]') { return "$StudyBash/carla_checks/$Queue" }
    if ($Queue -match '^[A-Za-z]:') { return ConvertTo-BashPath $Queue }
    return $Queue
}

$StudyRoot = Split-Path -Parent $PSScriptRoot
$StudyBash = ConvertTo-BashPath $StudyRoot
$StudyWsl = "/mnt" + $StudyBash
$Runs = Join-Path $StudyRoot "carla_checks\runs"
$GitBash = "C:\Program Files\Git\bin\bash.exe"
