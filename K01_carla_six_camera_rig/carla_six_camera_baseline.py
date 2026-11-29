"""
Six-camera nuScenes-style RGB rig for CARLA 0.9.15.

What it does:
  * Connects to a running CARLA server.
  * Spawns an ego vehicle and attaches six RGB cameras.
  * Runs CARLA in synchronous mode at a fixed frame rate.
  * Collects one image from every camera for each simulation frame.
  * Displays a 3x2 camera mosaic (optional).
  * Saves individual camera images and a CSV manifest (optional).

Coordinate convention:
  CARLA vehicle coordinates: +X forward, +Y right, +Z up.
  CARLA yaw: positive yaw turns toward the vehicle's right.
  The camera poses below are starting approximations, not exact nuScenes
  calibration. Replace them with nuScenes extrinsics if exact replication
  is required.
"""

import argparse
import csv
import queue
import time
from pathlib import Path

import carla
import cv2
import numpy as np


# Camera order is also the display order: front row, then rear row.
# Positions are relative to the vehicle's reference point, in metres.
# Yaw values follow CARLA's coordinate convention described above.
CAMERA_RIG = [
    {
        "name": "front_left",
        "x": 1.35, "y": -0.45, "z": 2.20,
        "pitch": -5.0, "yaw": -55.0, "roll": 0.0,
        "fov_group": "front",
    },
    {
        "name": "front_center",
        "x": 1.55, "y": 0.00, "z": 2.20,
        "pitch": -5.0, "yaw": 0.0, "roll": 0.0,
        "fov_group": "front",
    },
    {
        "name": "front_right",
        "x": 1.35, "y": 0.45, "z": 2.20,
        "pitch": -5.0, "yaw": 55.0, "roll": 0.0,
        "fov_group": "front",
    },
    {
        "name": "back_left",
        "x": -1.35, "y": -0.45, "z": 2.20,
        "pitch": -5.0, "yaw": -110.0, "roll": 0.0,
        "fov_group": "front",
    },
    {
        "name": "back_center",
        "x": -1.55, "y": 0.00, "z": 2.20,
        "pitch": -5.0, "yaw": 180.0, "roll": 0.0,
        "fov_group": "rear",
    },
    {
        "name": "back_right",
        "x": -1.35, "y": 0.45, "z": 2.20,
        "pitch": -5.0, "yaw": 110.0, "roll": 0.0,
        "fov_group": "front",
    },
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Spawn and record a synchronized six-camera CARLA rig."
    )
    parser.add_argument("--host", default="127.0.0.1",
                        help="CARLA server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=2000,
                        help="CARLA server port (default: 2000)")
    parser.add_argument("--fps", type=float, default=12.0,
                        help="Simulation/camera capture rate (default: 12)")
    parser.add_argument("--width", type=int, default=1600,
                        help="Image width (default: 1600)")
    parser.add_argument("--height", type=int, default=900,
                        help="Image height (default: 900)")
    parser.add_argument("--front-fov", type=float, default=70.0,
                        help="Starting horizontal FOV for front cameras")
    parser.add_argument("--rear-fov", type=float, default=110.0,
                        help="Starting horizontal FOV for rear cameras")
    parser.add_argument("--output-dir", default="carla_six_camera_output",
                        help="Directory for images and manifest")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop after this many frames; 0 means run until Q/Ctrl+C")
    parser.add_argument("--autopilot", action="store_true",
                        help="Enable vehicle autopilot (otherwise vehicle stays still)")
    parser.add_argument("--no-display", action="store_true",
                        help="Do not open the OpenCV display window")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not save images or the CSV manifest")
    return parser.parse_args()


def put_latest(image_queue, image):
    """Keep the queue bounded so a slow consumer cannot accumulate old frames."""
    try:
        image_queue.put_nowait(image)
    except queue.Full:
        try:
            image_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            image_queue.put_nowait(image)
        except queue.Full:
            pass


def get_image_for_frame(image_queue, expected_frame, timeout_seconds=3.0):
    """Wait for the image belonging to the requested synchronous world frame."""
    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:
        remaining = max(0.01, deadline - time.monotonic())
        try:
            image = image_queue.get(timeout=remaining)
        except queue.Empty:
            break

        if image.frame == expected_frame:
            return image

        # Older frames are discarded. A newer frame means we missed the
        # requested one, which is treated as an error rather than silently
        # pairing images from different simulation frames.

    raise TimeoutError(
        f"Did not receive camera image for CARLA frame {expected_frame}. "
        "Check that the simulator is running and that the machine can keep up."
    )


def make_camera(world, vehicle, camera_spec, args, image_queue):
    blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
    blueprint.set_attribute("image_size_x", str(args.width))
    blueprint.set_attribute("image_size_y", str(args.height))
    blueprint.set_attribute("sensor_tick", "0.0")  # capture every world tick

    fov = args.front_fov if camera_spec["fov_group"] == "front" else args.rear_fov
    blueprint.set_attribute("fov", str(fov))

    transform = carla.Transform(
        carla.Location(
            x=camera_spec["x"],
            y=camera_spec["y"],
            z=camera_spec["z"],
        ),
        carla.Rotation(
            pitch=camera_spec["pitch"],
            yaw=camera_spec["yaw"],
            roll=camera_spec["roll"],
        ),
    )

    sensor = world.spawn_actor(
        blueprint,
        transform,
        attach_to=vehicle,
        attachment_type=carla.AttachmentType.Rigid,
    )
    sensor.listen(lambda image, q=image_queue: put_latest(q, image))
    return sensor


def image_to_bgr(image):
    """Convert CARLA's BGRA byte buffer to an OpenCV BGR image."""
    bgra = np.frombuffer(image.raw_data, dtype=np.uint8)
    bgra = bgra.reshape((image.height, image.width, 4))
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)


def make_mosaic(images_by_name, display_width=640):
    """Create a 3-column x 2-row preview in front-left/centre/right order."""
    names = [
        ["front_left", "front_center", "front_right"],
        ["back_left", "back_center", "back_right"],
    ]
    tiles = []
    for row in names:
        row_tiles = []
        for name in row:
            image = images_by_name[name]
            scale = display_width / image.shape[1]
            display_height = int(image.shape[0] * scale)
            tile = cv2.resize(image, (display_width, display_height))
            cv2.putText(
                tile, name, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2,
                cv2.LINE_AA,
            )
            row_tiles.append(tile)
        tiles.append(np.hstack(row_tiles))
    return np.vstack(tiles)


def main():
    args = parse_args()

    if args.fps <= 0:
        raise ValueError("--fps must be greater than zero")
    if args.width <= 0 or args.height <= 0:
        raise ValueError("--width and --height must be greater than zero")

    output_dir = Path(args.output_dir)
    if not args.no_save:
        for camera in CAMERA_RIG:
            (output_dir / camera["name"]).mkdir(parents=True, exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()

    original_settings = world.get_settings()
    sensors = []
    vehicle = None
    manifest_file = None
    manifest_writer = None

    try:
        # Fixed-step synchronous simulation makes the capture rate repeatable.
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / args.fps
        world.apply_settings(settings)

        blueprint_library = world.get_blueprint_library()
        vehicle_blueprints = blueprint_library.filter("vehicle.*")
        preferred = blueprint_library.find("vehicle.tesla.model3")

        spawn_points = world.get_map().get_spawn_points()
        if not spawn_points:
            raise RuntimeError("The current CARLA map has no vehicle spawn points.")

        # Try the preferred model first, then other vehicle blueprints/spawn points.
        candidate_blueprints = [preferred] + [
            bp for bp in vehicle_blueprints if bp.id != preferred.id
        ]

        for spawn_point in spawn_points:
            for vehicle_bp in candidate_blueprints:
                vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
                if vehicle is not None:
                    break
            if vehicle is not None:
                break

        if vehicle is None:
            raise RuntimeError(
                "Could not spawn a vehicle. Try another map or remove nearby actors."
            )

        vehicle.set_autopilot(args.autopilot)
        print(f"Spawned vehicle: {vehicle.type_id}")
        print(f"Camera resolution: {args.width}x{args.height} at {args.fps:g} FPS")
        print("Press Q in the camera window to stop. Ctrl+C also stops the script.")

        # Place the spectator behind and above the ego vehicle.
        spectator = world.get_spectator()
        vehicle_transform = vehicle.get_transform()
        # Transform the offset from vehicle-local coordinates into world coordinates.
        # CARLA Transform objects do not support multiplication with each other.
        spectator_location = vehicle_transform.transform(
            carla.Location(x=-8.0, z=5.0)
        )
        spectator_rotation = carla.Rotation(
            pitch=vehicle_transform.rotation.pitch - 15.0,
            yaw=vehicle_transform.rotation.yaw,
            roll=vehicle_transform.rotation.roll,
        )
        spectator.set_transform(
            carla.Transform(spectator_location, spectator_rotation)
        )

        image_queues = {}
        for camera_spec in CAMERA_RIG:
            image_queue = queue.Queue(maxsize=12)
            image_queues[camera_spec["name"]] = image_queue
            sensor = make_camera(
                world, vehicle, camera_spec, args, image_queue
            )
            sensors.append(sensor)
            print(f"Attached camera: {camera_spec['name']}")

        if not args.no_save:
            manifest_file = (output_dir / "manifest.csv").open(
                "w", newline="", encoding="utf-8"
            )
            manifest_writer = csv.writer(manifest_file)
            manifest_writer.writerow(
                ["carla_frame", "simulation_timestamp_s", "camera", "image_path"]
            )

        frame_count = 0
        while True:
            expected_frame = world.tick()

            # Retrieve all six images for exactly this simulation frame.
            camera_images = {}
            for camera_spec in CAMERA_RIG:
                name = camera_spec["name"]
                camera_images[name] = get_image_for_frame(
                    image_queues[name], expected_frame
                )

            bgr_images = {
                name: image_to_bgr(image)
                for name, image in camera_images.items()
            }

            # All six camera images should share the same simulation frame.
            timestamps = [img.timestamp for img in camera_images.values()]
            if max(timestamps) - min(timestamps) > 1e-6:
                raise RuntimeError(
                    f"Camera timestamps are not synchronized at frame {expected_frame}"
                )

            timestamp = camera_images["front_center"].timestamp

            if not args.no_save:
                for name, image in camera_images.items():
                    image_path = output_dir / name / f"frame_{expected_frame:08d}.png"
                    image.save_to_disk(str(image_path))
                    manifest_writer.writerow(
                        [expected_frame, f"{timestamp:.6f}", name, str(image_path)]
                    )
                manifest_file.flush()

            if not args.no_display:
                mosaic = make_mosaic(bgr_images)
                cv2.imshow("CARLA six-camera rig (Q to quit)", mosaic)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1
            if frame_count % 30 == 0:
                print(
                    f"Captured {frame_count} synchronized frames "
                    f"(latest CARLA frame: {expected_frame})"
                )

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        # Stop listeners before destroying actors.
        for sensor in sensors:
            try:
                sensor.stop()
            except Exception:
                pass
        for sensor in sensors:
            try:
                sensor.destroy()
            except Exception:
                pass
        if vehicle is not None:
            try:
                vehicle.destroy()
            except Exception:
                pass
        if manifest_file is not None:
            manifest_file.close()
        if not args.no_display:
            cv2.destroyAllWindows()

        # Restore the settings that were active before this script started.
        world.apply_settings(original_settings)
        print("Cleaned up sensors/vehicle and restored CARLA world settings.")


if __name__ == "__main__":
    main()
