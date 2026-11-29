"""
carla_camera.py -- Phase 2: a CARLA RGB camera on an autopilot car as the frame source.

Not tested yet (CARLA is not installed on this laptop). Needs a running CARLA server
and the matching `carla` Python package.

Only the source changes: the smart sensor node, the representations, the central unit
and the metrics stay exactly the same, so Student 2 can reuse all of it.
The simulation runs in synchronous mode: every frame request ticks the world once.
"""

import queue

import numpy as np

from sensors.base import Camera, Frame, FrameSource


class CarlaCameraSource(FrameSource):
    is_video = True
    gt_kinds = ()

    def __init__(self, host="localhost", port=2000, width=1242, height=375, fov_deg=81.0,
                 fps=10.0, cam_height=1.65, max_frames=None):
        super().__init__(max_frames)
        import carla

        self.fps = float(fps)
        self.name = "carla"
        self._n = int(max_frames or 10**9)
        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / self.fps
        self.world.apply_settings(settings)

        bp = self.world.get_blueprint_library()
        spawn = self.world.get_map().get_spawn_points()[0]
        self.vehicle = self.world.spawn_actor(bp.filter("vehicle.*")[0], spawn)
        self.vehicle.set_autopilot(True)
        cam_bp = bp.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(width))
        cam_bp.set_attribute("image_size_y", str(height))
        cam_bp.set_attribute("fov", str(fov_deg))
        mount = carla.Transform(carla.Location(x=1.5, z=cam_height))
        self.sensor = self.world.spawn_actor(cam_bp, mount, attach_to=self.vehicle)
        self.images = queue.Queue()
        self.sensor.listen(self.images.put)
        self._camera = Camera.from_fov((height, width), fov_deg, cam_height)
        self._i = -1

    @property
    def camera(self):
        return self._camera

    def _load(self, i):
        # a simulator cannot rewind: requests always return the next tick
        self.world.tick()
        img = self.images.get(timeout=5.0)
        bgra = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)
        self._i += 1
        return Frame(self._i, self._i / self.fps, bgra[:, :, 2::-1].copy(), self._camera,
                     name=f"carla_{img.frame}")

    def close(self):
        self.sensor.destroy()
        self.vehicle.destroy()
        settings = self.world.get_settings()
        settings.synchronous_mode = False
        self.world.apply_settings(settings)
