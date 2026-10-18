"""Object classes: Autoware labels, nuScenes categories and their mapping.

Autoware's label set is defined in autoware_perception_msgs/msg/ObjectClassification
(UNKNOWN=0, CAR=1, TRUCK=2, BUS=3, TRAILER=4, MOTORCYCLE=5, BICYCLE=6, PEDESTRIAN=7, ...).
Every perception output in Autoware uses these integers, so all our nodes do too.
"""

UNKNOWN, CAR, TRUCK, BUS, TRAILER, MOTORCYCLE, BICYCLE, PEDESTRIAN, ANIMAL = range(9)

NAMES = {
    UNKNOWN: 'unknown', CAR: 'car', TRUCK: 'truck', BUS: 'bus', TRAILER: 'trailer',
    MOTORCYCLE: 'motorcycle', BICYCLE: 'bicycle', PEDESTRIAN: 'pedestrian', ANIMAL: 'animal',
}

# nuScenes category name prefix -> Autoware label. First matching prefix wins.
# movable_object.* (barriers, cones) and static_object.* are mapped to None (skipped) by
# default: the 2D detector we use is not trained on them, so counting them as ground
# truth would only measure "this detector does not know cones".
_NUSC_PREFIX = [
    ('vehicle.car', CAR),
    ('vehicle.emergency', CAR),
    ('vehicle.truck', TRUCK),
    ('vehicle.construction', TRUCK),
    ('vehicle.bus', BUS),
    ('vehicle.trailer', TRAILER),
    ('vehicle.motorcycle', MOTORCYCLE),
    ('vehicle.bicycle', BICYCLE),
    ('human.pedestrian', PEDESTRIAN),
    ('animal', ANIMAL),
    ('movable_object', None),
    ('static_object', None),
]


def nuscenes_to_autoware(category_name, include_static=False):
    for prefix, label in _NUSC_PREFIX:
        if category_name.startswith(prefix):
            if label is None and include_static:
                return UNKNOWN
            return label
    return UNKNOWN if include_static else None
