# Setup on a new PC

Everything runs on one Windows PC: **CARLA natively on Windows**, **Autoware in a Docker
container under WSL2**. They talk over `host.docker.internal:2000`. Expect about two hours,
most of it downloads and one TensorRT build.

## 1. Prerequisites

| Need | Tested with | Notes |
|---|---|---|
| Windows 10/11 64-bit | Windows 11 Home | |
| NVIDIA GPU, 6 GB+ | RTX 3060 Laptop 6 GB, driver 595.97 | Full perception peaked at 4.48 GB VRAM (MEASURED) |
| RAM | 28 GB | WSL limited to 12 GB; the full stack used 10.2 GB of it (MEASURED) |
| WSL2 + Ubuntu | Ubuntu (WSL2) | `wsl --install -d Ubuntu` |
| Docker Desktop, WSL2 backend | Docker Desktop with WSL integration for Ubuntu | GPU support is built in; check with step 3 |
| Free disk | ~60 GB on a data drive | base image 28 GB, CARLA 18.1 GB (+7.8 GB zip during install), assets 0.3 GB |
| git | | |

**Keep big things off a full C: drive.** Move Docker Desktop's disk image to a data drive
(Docker Desktop, Settings, Resources, Advanced, Disk image location) and do not download
datasets inside the WSL home folder: a full C: drive made WSL's disk read-only on the
development PC.

**WSL memory.** Create or edit `C:\Users\<you>\.wslconfig`:
```ini
[wsl2]
memory=12GB
swap=8GB
swapFile=D:\\wsl-swap.vhdx
```
then run `wsl --shutdown` once. 12 GB was enough; less will swap with full perception.

## 2. Get the code

Clone the thesis repository anywhere on a data drive. In WSL the folder is under
`/mnt/<drive>/...`, for example:
```bash
cd /mnt/d/Uni/Thesis/M04_carla_autoware_baseline
cp .env.example .env
```
Edit `.env` if your CARLA folder differs (step 4). Both the Windows path
(`CARLA_ROOT_WIN`) and the same folder as WSL sees it (`CARLA_ROOT_WSL`) are needed.

## 3. Check the GPU inside Docker

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```
You should see your GPU. If not, fix Docker Desktop's WSL integration before going on.

## 4. Install CARLA 0.9.16 (Windows)

1. Download `https://downloads.carlasim.com/Windows/CARLA_0.9.16.zip` (7,812,252,810 bytes).
2. Unzip into the folder from `.env` (default `D:\Sim\CARLA_0.9.16`). The zip has no top-level
   folder, so create `CARLA_0.9.16` first and unzip into it. `CarlaUE4.exe` must end up directly
   in that folder.
3. Delete the zip. Additional maps are not needed (Town01 is in the base package).
4. Test from PowerShell in the project folder:
   ```powershell
   scripts\start_carla.ps1
   ```
   Expected: `CARLA listening on port 2000 after ... s`. Windows may ask to allow network
   access for CarlaUE4: allow private networks.

## 5. Build and start the container (WSL)

```bash
scripts/container.sh build     # first time: pulls the Autoware base image (~28 GB)
scripts/container.sh up
scripts/container.sh assets    # point cloud map + CenterPoint + YOLOX, SHA-256 verified
scripts/container.sh ws        # colcon build of the 3 project packages (~20 s)
scripts/container.sh test      # expect: 8 passed
```

The base image is pinned by digest in `docker/Dockerfile` (Autoware 0.52.0). Do not switch to
the moving tag without re-testing: the bridge patches internals of that exact version.

## 6. Build the YOLOX engine once

Stop CARLA first (it holds GPU memory), then:
```bash
scripts/container.sh engines   # ~8 min 10 s on the RTX 3060 Laptop (MEASURED)
```
TensorRT engines are tied to the GPU model and TensorRT version: build them on each PC, never
copy them. CenterPoint builds its own engine automatically on the first full-perception start.

## 7. Check everything

Start CARLA (`scripts\start_carla.ps1`), then:
```bash
scripts/container.sh status
scripts/container.sh exec python3 tools/offline/carla_smoke.py Town01 200
```
`status` should show the container running, CARLA reachable, workspace built, engine present.
The smoke test loads Town01 and must report `sim 10.000 s` for 200 ticks (sync mode works).

## 8. First drive

```bash
scripts/container.sh exec tools/demo.sh firstdemo full
```
About one hour on the development laptop (0.124x real time, MEASURED). The video ends up in
`results/demo/firstdemo/firstdemo.mp4`. To watch live as well, start CARLA with
`scripts\start_carla.ps1 -Restart -Windowed` before the demo. Next steps: [RUNNING.md](RUNNING.md).
