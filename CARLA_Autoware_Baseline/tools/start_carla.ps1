# Start the CARLA 0.9.16 server on Windows: Low quality, no sound, off-screen by default.
# Usage (PowerShell): D:\Uni\Thesis\CARLA_Autoware_Baseline\tools\start_carla.ps1 [-Restart] [-Windowed]
# -Windowed: 1280x720 window for watching live (with the bridge's spectator:=chase it follows
#            the ego). Costs extra GPU, demo only.
param([switch]$Restart, [switch]$Windowed)
$exe = "D:\Sim\CARLA_0.9.16\CarlaUE4.exe"
if ($Restart) { Get-Process CarlaUE4* -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep 3 }
if (Get-Process CarlaUE4-Win64-Shipping -ErrorAction SilentlyContinue) { "CARLA already running"; exit 0 }
$carlaArgs = @("-quality-level=Low", "-carla-rpc-port=2000", "-nosound")
if ($Windowed) { $carlaArgs += @("-windowed", "-ResX=1280", "-ResY=720") } else { $carlaArgs += "-RenderOffScreen" }
Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe) -ArgumentList $carlaArgs
for ($i = 0; $i -lt 60; $i++) {
  if ((New-Object Net.Sockets.TcpClient).ConnectAsync("127.0.0.1", 2000).Wait(1000)) { "CARLA listening on 2000 after $($i*2) s"; exit 0 }
  Start-Sleep 2
}
"CARLA did not open port 2000 within 120 s"; exit 1
