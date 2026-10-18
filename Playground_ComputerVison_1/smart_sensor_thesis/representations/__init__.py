"""
representations -- What the smart sensor node can send to the central unit.

Ordered by code. R0..R3 are the representations of the thesis plan; R4 and R5 are
two extra cut points in the segmentation chain, added to show the whole range from
"send everything" to "send the answer".

    code  mode        what crosses the link                       ROS 2 topic
    R0    RGB         camera pixels                               /camera/rgb
    R1    EVENT       per-pixel brightness changes (x, y, t, p)   /sensor/events
    R2    OBJECTS     detected objects: class, box, confidence    /sensor/objects
    R3    OCCUPANCY   top-down grid: free / occupied / unknown    /sensor/occupancy
    R4    MASK        per-pixel class map (reduced resolution)    /sensor/mask
    R5    FEATURES    SegFormer encoder feature maps (int8)       /sensor/features
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RepInfo:
    code: str
    mode: str
    label: str
    topic: str
    color: str


REPS = {
    "RGB":       RepInfo("R0", "RGB",       "raw RGB",        "/camera/rgb",       "#6b7280"),
    "EVENT":     RepInfo("R1", "EVENT",     "event stream",   "/sensor/events",    "#8b5cf6"),
    "OBJECTS":   RepInfo("R2", "OBJECTS",   "object list",    "/sensor/objects",   "#2563eb"),
    "OCCUPANCY": RepInfo("R3", "OCCUPANCY", "occupancy grid", "/sensor/occupancy", "#059669"),
    "MASK":      RepInfo("R4", "MASK",      "class mask",     "/sensor/mask",      "#d97706"),
    "FEATURES":  RepInfo("R5", "FEATURES",  "feature maps",   "/sensor/features",  "#dc2626"),
}
MODES = tuple(REPS)
TOPIC_TO_MODE = {r.topic: m for m, r in REPS.items()}
