# Start the CARLA 0.9.16 server on Windows: Low quality, no window, no sound.
# Usage (PowerShell): D:\Uni\Thesis\CARLA_Autoware_Baseline\tools\start_carla.ps1 [-Restart]
param([switch]$Restart)
$exe = "D:\Sim\CARLA_0.9.16\CarlaUE4.exe"
if ($Restart) { Get-Process CarlaUE4* -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep 3 }
if (Get-Process CarlaUE4-Win64-Shipping -ErrorAction SilentlyContinue) { "CARLA already running"; exit 0 }
Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe) `
  -ArgumentList "-quality-level=Low", "-RenderOffScreen", "-carla-rpc-port=2000", "-nosound"
for ($i = 0; $i -lt 60; $i++) {
  if ((New-Object Net.Sockets.TcpClient).ConnectAsync("127.0.0.1", 2000).Wait(1000)) { "CARLA listening on 2000 after $($i*2) s"; exit 0 }
  Start-Sleep 2
}
"CARLA did not open port 2000 within 120 s"; exit 1
