# Start the CARLA 0.9.16 server on Windows (Low quality, no sound) and wait until it accepts
# clients on port 2000. The install folder comes from CARLA_ROOT_WIN in ..\.env.
#
# Usage: scripts\start_carla.ps1 [-Restart] [-Windowed] [-Quality Low|Epic]
#   -Restart   kill a running CARLA first (a fresh server per run avoids known CARLA crashes)
#   -Windowed  1280x720 window instead of off-screen (to watch live; costs extra GPU memory)
#   -Quality   CARLA render quality (default Low as in the original baseline; Epic for the rendering-artifact checks)
param([switch]$Restart, [switch]$Windowed, [ValidateSet('Low', 'Epic')][string]$Quality = 'Low')

$root = Split-Path $PSScriptRoot -Parent
$envFile = Join-Path $root ".env"
if (-not (Test-Path $envFile)) { $envFile = Join-Path $root ".env.example" }
$cfg = @{}
Get-Content $envFile | Where-Object { $_ -match '^[A-Z_]+=' } | ForEach-Object {
  $k, $v = $_ -split '=', 2; $cfg[$k] = $v.Trim()
}
$exe = Join-Path $cfg["CARLA_ROOT_WIN"] "CarlaUE4.exe"
if (-not (Test-Path $exe)) { "CarlaUE4.exe not found at $exe (set CARLA_ROOT_WIN in .env)"; exit 1 }

if ($Restart) { Get-Process CarlaUE4* -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep 3 }
if (Get-Process CarlaUE4-Win64-Shipping -ErrorAction SilentlyContinue) { "CARLA already running"; exit 0 }

$carlaArgs = @("-quality-level=$Quality", "-carla-rpc-port=2000", "-nosound")
if ($Windowed) { $carlaArgs += @("-windowed", "-ResX=1280", "-ResY=720") } else { $carlaArgs += "-RenderOffScreen" }
Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe) -ArgumentList $carlaArgs

for ($i = 0; $i -lt 60; $i++) {
  if ((New-Object Net.Sockets.TcpClient).ConnectAsync("127.0.0.1", 2000).Wait(1000)) {
    "CARLA listening on port 2000 after $($i * 2) s"; exit 0
  }
  Start-Sleep 2
}
"CARLA did not open port 2000 within 120 s"; exit 1
