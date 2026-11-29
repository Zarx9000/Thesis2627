# carla_health.ps1 -- exit 0 when CARLA runs normally, 1 when it is gone or frozen behind the MSVC assertion dialog
# ("Microsoft Visual C++ Runtime Library", MultiStreamState session assertion: the server stops until someone clicks).
$p = Get-Process CarlaUE4* -ErrorAction SilentlyContinue
if (-not $p) { exit 1 }
if ($p | Where-Object { $_.MainWindowTitle -like "*Visual C++ Runtime*" }) { exit 1 }
exit 0
