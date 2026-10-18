r"""
pipelines.py -- Where each representation cuts the perception chain.

This is the "scope of the hand-off": for every mode, which stages run on the smart
sensor node, what crosses the link, and which stages the central unit still has to run
to end up with the two products it needs (an object list and an occupancy grid).

    camera -> [SegFormer encoder] -> [SegFormer head] -> [mask -> grid] -> occupancy
          \-> [YOLO11n detector + NMS] -----------------------------------> objects
          \-> (event pixels, inside the sensor) ---------------------------> events

Moving the cut to the right puts more compute on the node and fewer bytes on the link,
but also fixes more decisions on the node (what the central unit can still recover).
"""

from representations import REPS

# Static description (used for the overview figure; live runs use measured stages instead)
CUTS = {
    "RGB": dict(
        node=["capture"],
        link="raw RGB pixels",
        central=["YOLO11n + NMS", "SegFormer encoder", "SegFormer head", "mask -> grid"],
        products={"objects": True, "occupancy": True},
        note="Centralised baseline: the central unit does all perception.",
    ),
    "EVENT": dict(
        node=["event pixels (in sensor)"],
        link="events (x, y, t, p)",
        central=["event-based\ndetector\n(not in this sim)"],
        products={"objects": False, "occupancy": False},
        note="Sensor-native sparse data; needs event-specific networks on the central unit.",
    ),
    "OBJECTS": dict(
        node=["capture", "YOLO11n", "NMS"],
        link="object list",
        central=[],
        products={"objects": True, "occupancy": False},
        note="Node sends the answer for objects; no free-space information.",
    ),
    "OCCUPANCY": dict(
        node=["capture", "SegFormer encoder", "SegFormer head", "mask -> grid"],
        link="occupancy grid",
        central=[],
        products={"objects": False, "occupancy": True},
        note="Node sends the answer for free space; no object identities.",
    ),
    "MASK": dict(
        node=["capture", "SegFormer encoder", "SegFormer head", "downsample"],
        link="class mask (1/4 res)",
        central=["mask -> grid"],
        products={"objects": False, "occupancy": True},
        note="Node does all the learned work; central keeps the geometry (calibration).",
    ),
    "FEATURES": dict(
        node=["capture", "SegFormer encoder", "int8 quantise"],
        link="encoder feature maps",
        central=["SegFormer head", "mask -> grid"],
        products={"objects": False, "occupancy": True},
        note="Split computing: features are often bigger than the image itself.",
    ),
}

# The reference architecture of the thesis plan: the node sends both R2 and R3
BUNDLES = {"R2+R3": ("OBJECTS", "OCCUPANCY")}


def ordered_modes(modes=None):
    """Modes in code order R0..R5."""
    modes = modes or list(REPS)
    return sorted(modes, key=lambda m: REPS[m].code)
