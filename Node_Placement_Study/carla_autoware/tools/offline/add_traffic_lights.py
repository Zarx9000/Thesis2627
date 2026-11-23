#!/usr/bin/env python3
"""Add traffic-light regulatory elements to the CARLA Town01 Lanelet2 map.

The y-inverted CARLA Lanelet2 maps have no traffic lights or stop lines (checked: zero
regulatory elements in Town01.osm), so Autoware would ignore every red light. This tool
asks CARLA for each traffic light's stop waypoints (one per controlled lane), finds the
lanelet that contains each waypoint and adds, per CARLA light:
  * one stop line per controlled lane (across the lane, at CARLA's stop waypoint),
  * one traffic-light linestring (the light head, at the actor's position),
  * one regulatory element (type traffic_light) referenced by the controlled lanelets.
It writes the CARLA-light -> regulatory-element id map used by the bridge to publish
ground-truth light states as Autoware TrafficLightGroup messages.

The original map is kept as lanelet2_map.osm.orig (SHA-256 5e3c0873...a8afa2, as downloaded
from carla-simulator/autoware-contents). The edit is done on the XML directly so nothing else
in the map changes. The edited map and the id map are in git; re-run only for another town
(put the downloaded .osm in maps/<Town>/lanelet2_map.osm first).

Usage (CARLA running; the tool loads the town):
  scripts/container.sh exec python3 tools/offline/add_traffic_lights.py maps/Town01 Town01
"""
import json
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import carla
import numpy as np

STOP_LINE_HALF_WIDTH_MARGIN = 0.2  # m, stop line slightly narrower than the lane
LIGHT_HEIGHT = 0.8                  # m, height attribute of the light linestring (ASSUMED)


def load(map_dir):
    osm = Path(map_dir) / "lanelet2_map.osm"
    orig = osm.with_suffix(".osm.orig")
    if not orig.exists():
        if 'v="traffic_light"' in osm.read_text(encoding="utf-8"):
            sys.exit(f"{osm} already has traffic lights and there is no {orig.name} to start from; "
                     "put the original downloaded map there first")
        shutil.copy(osm, orig)
    tree = ET.parse(orig)
    return osm, tree


def main():
    map_dir = sys.argv[1]
    town = sys.argv[2] if len(sys.argv) > 2 else Path(map_dir).name
    osm, tree = load(map_dir)
    root = tree.getroot()

    nodes = {}
    for n in root.findall("node"):
        tags = {t.get("k"): t.get("v") for t in n.findall("tag")}
        nodes[n.get("id")] = (float(tags["local_x"]), float(tags["local_y"]),
                              float(tags.get("ele", 0.0)), float(n.get("lat")), float(n.get("lon")))
    ways = {w.get("id"): [nd.get("ref") for nd in w.findall("nd")] for w in root.findall("way")}
    lanelets = {}
    for r in root.findall("relation"):
        tags = {t.get("k"): t.get("v") for t in r.findall("tag")}
        if tags.get("type") != "lanelet":
            continue
        mem = {m.get("role"): m.get("ref") for m in r.findall("member") if m.get("type") == "way"}
        left = np.array([nodes[i][:2] for i in ways[mem["left"]]])
        right = np.array([nodes[i][:2] for i in ways[mem["right"]]])
        lanelets[r.get("id")] = dict(rel=r, left=left, right=right,
                                     poly=np.vstack([left, right[::-1]]))
    print(f"map: {len(nodes)} nodes, {len(ways)} ways, {len(lanelets)} lanelets")

    # lat/lon of new nodes: linear fit from existing nodes (map uses a local projection)
    arr = np.array(list(nodes.values()))
    A = np.c_[arr[:, 0], arr[:, 1], np.ones(len(arr))]
    lat_coef = np.linalg.lstsq(A, arr[:, 3], rcond=None)[0]
    lon_coef = np.linalg.lstsq(A, arr[:, 4], rcond=None)[0]
    next_id = [max(int(e.get("id")) for e in root if e.get("id")) + 1]

    def new_id():
        next_id[0] += 1
        return str(next_id[0])

    def add_node(x, y, z):
        i = new_id()
        lat, lon = np.dot([x, y, 1], lat_coef), np.dot([x, y, 1], lon_coef)
        n = ET.SubElement(root, "node", id=i, visible="true", version="1",
                          lat=f"{lat:.10f}", lon=f"{lon:.10f}")
        for k, v in (("ele", f"{z:.6f}"), ("local_x", f"{x:.6f}"), ("local_y", f"{y:.6f}")):
            ET.SubElement(n, "tag", k=k, v=v)
        return i

    def add_way(node_ids, tags):
        i = new_id()
        w = ET.SubElement(root, "way", id=i, visible="true", version="1")
        for nid in node_ids:
            ET.SubElement(w, "nd", ref=nid)
        for k, v in tags.items():
            ET.SubElement(w, "tag", k=k, v=v)
        return i

    def inside(poly, p):
        x, y = p
        c = False
        for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
                c = not c
        return c

    def lanelet_heading(ll, p):
        line = ll["left"]  # direction of the left bound = driving direction
        k = int(np.argmin(np.linalg.norm(line - p, axis=1)))
        a, b = line[max(0, k - 1)], line[min(len(line) - 1, k + 1)]
        return math.atan2(b[1] - a[1], b[0] - a[0])

    client = carla.Client(os.environ.get("CARLA_HOST", "localhost"), 2000)
    client.set_timeout(60.0)
    world = client.get_world()
    if not world.get_map().name.endswith(town):
        world = client.load_world(town)
    lights = world.get_actors().filter("traffic.traffic_light")
    print(f"CARLA {town}: {len(lights)} traffic lights")

    id_map, unmatched = {}, 0
    for tl in lights:
        key = tl.get_opendrive_id()
        loc = tl.get_transform().location
        head = (loc.x, -loc.y, loc.z + 3.0)  # ROS map frame; head is ~3 m above the pole base (ASSUMED)
        controlled = []
        for wp in tl.get_stop_waypoints():
            p = np.array([wp.transform.location.x, -wp.transform.location.y])
            yaw = -math.radians(wp.transform.rotation.yaw)
            cands = [lid for lid, ll in lanelets.items() if inside(ll["poly"], p)]
            cands = [lid for lid in cands
                     if abs(math.remainder(lanelet_heading(lanelets[lid], p) - yaw, 2 * math.pi)) < math.radians(30)]
            if not cands:
                unmatched += 1
                continue
            half = wp.lane_width / 2 - STOP_LINE_HALF_WIDTH_MARGIN
            nx, ny = -math.sin(yaw), math.cos(yaw)  # left normal
            z = wp.transform.location.z
            a = add_node(p[0] + nx * half, p[1] + ny * half, z)
            b = add_node(p[0] - nx * half, p[1] - ny * half, z)
            stop = add_way([b, a], {"type": "stop_line"})
            controlled.append((cands, stop))
        if not controlled:
            continue
        # light head linestring: 1 m wide, across the first controlled lane's direction
        yaw0 = -math.radians(tl.get_stop_waypoints()[0].transform.rotation.yaw)
        nx, ny = -math.sin(yaw0), math.cos(yaw0)
        l1 = add_node(head[0] + nx * 0.5, head[1] + ny * 0.5, head[2])
        l2 = add_node(head[0] - nx * 0.5, head[1] - ny * 0.5, head[2])
        light = add_way([l1, l2], {"type": "traffic_light", "subtype": "red_yellow_green",
                                    "height": f"{LIGHT_HEIGHT}"})
        reg = new_id()
        r = ET.SubElement(root, "relation", id=reg, visible="true", version="1")
        ET.SubElement(r, "member", type="way", ref=light, role="refers")
        for _, stop in controlled:
            ET.SubElement(r, "member", type="way", ref=stop, role="ref_line")
        ET.SubElement(r, "tag", k="type", v="regulatory_element")
        ET.SubElement(r, "tag", k="subtype", v="traffic_light")
        for cands, _ in controlled:
            for lid in cands:
                ET.SubElement(lanelets[lid]["rel"], "member", type="relation", ref=reg,
                              role="regulatory_element")
        id_map[key] = {"reg_elem_id": int(reg),
                       "lanelets": sorted({int(l) for c, _ in controlled for l in c}),
                       "carla_location": [round(loc.x, 2), round(loc.y, 2), round(loc.z, 2)]}

    # Autoware's map loader needs all <node> before <way> before <relation>
    order = {"bounds": 0, "node": 1, "way": 2, "relation": 3}
    root[:] = sorted(list(root), key=lambda e: order.get(e.tag, 4))
    ET.indent(tree, space="  ")
    tree.write(osm, encoding="UTF-8", xml_declaration=True)
    (Path(map_dir) / "traffic_light_id_map.json").write_text(json.dumps(id_map, indent=1))
    print(f"added {len(id_map)} traffic-light regulatory elements, "
          f"{sum(len(v['lanelets']) for v in id_map.values())} lanelet links, "
          f"{unmatched} stop waypoints without a matching lanelet")


if __name__ == "__main__":
    main()
