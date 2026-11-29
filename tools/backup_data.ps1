# backup_data.ps1 -- copy the data that is not in git (DATA.md section 1) to a backup folder, e.g. on an external drive.
#
# Usage (repo root, PowerShell):
#   powershell -ExecutionPolicy Bypass -File tools\backup_data.ps1 -Target E:\Thesis2627_data
#   powershell -ExecutionPolicy Bypass -File tools\backup_data.ps1 -Target E:\Thesis2627_data -IncludeDatasets
#   powershell -ExecutionPolicy Bypass -File tools\backup_data.ps1 -Target E:\Thesis2627_data -WhatIf
#
# Additive: files are copied when new or changed; nothing is ever deleted at the target, so re-running it updates the
# backup. Folder structure mirrors the repository. Skips videos/ (hard links into the run folders, rebuilt with
# make_video_index.py), Python caches and ROS build folders. A log per folder goes to <Target>\_logs\.
# Section 1 is about 72 GB (MEASURED 2026-11-23); the first run takes a while on USB drives.
param(
    [Parameter(Mandatory = $true)][string]$Target,
    [switch]$IncludeDatasets,      # also copy the downloadable datasets of DATA.md section 2 (about 11 GB)
    [switch]$WhatIf                # list what would be copied, copy nothing
)

$repo = Split-Path -Parent $PSScriptRoot

# DATA.md section 1: produced by our own runs, irreplaceable
$folders = @(
    "M05_carla_node_layouts\carla_checks\runs",
    "M05_carla_node_layouts\carla_autoware\results\raw",
    "M04_carla_autoware_baseline\results",
    "M03_offline_analysis\data",
    "M05_carla_node_layouts\placement\data"
)
# DATA.md section 2: downloadable or regenerable
if ($IncludeDatasets) {
    $folders += @(
        "M02_autoware_nuscenes_replay\data",
        "M01_cv_kitti_playground\data",
        "M01_cv_kitti_playground\smart_sensor_thesis\weights"
    )
}

if (-not $WhatIf) { New-Item -ItemType Directory -Force (Join-Path $Target "_logs") | Out-Null }
$failed = 0
foreach ($rel in $folders) {
    $src = Join-Path $repo $rel
    if (-not (Test-Path $src)) { Write-Host "skip (not present): $rel"; continue }
    $dst = Join-Path $Target $rel
    $log = Join-Path $Target ("_logs\" + ($rel -replace '[\\/]', '_') + ".log")
    # /E subfolders, /XO keep a newer target file, /XJ skip junctions, /R /W short retries, /MT parallel copy
    $opts = @("/E", "/XO", "/XJ", "/R:1", "/W:1", "/MT:16", "/NP", "/NFL", "/NDL", "/XD", "__pycache__", "build", "install")
    if ($WhatIf) { $opts += "/L" } else { $opts += "/LOG:$log" }
    Write-Host $(if ($WhatIf) { "would copy $rel (dry run)" } else { "copying $rel" })
    & robocopy $src $dst @opts | Out-Null
    # robocopy exit codes 0-7 are success (8 and above: some files failed)
    if ($LASTEXITCODE -ge 8) { $failed++; Write-Host "  FAILED for some files (exit $LASTEXITCODE), see $log" }
}
if ($failed) { Write-Host "Done with errors in $failed folder(s)."; exit 1 }
Write-Host $(if ($WhatIf) { "Dry run done, nothing copied." } else { "Done. Backup at $Target" })
