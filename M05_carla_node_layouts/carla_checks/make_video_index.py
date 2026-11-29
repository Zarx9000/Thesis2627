#!/usr/bin/env python3
"""
make_video_index.py -- collect every video of the study in one place: M05_carla_node_layouts/videos/.

Videos stay next to their data; videos/ gets hard links (same file, no extra disk space; deleting a link does not
delete the original) with readable names, sorted by test type, plus videos/INDEX.md describing each one.
Re-run after every night: existing links are kept, new videos are added.

    python carla_checks/make_video_index.py
"""
import glob
import os
import re

from paths import STUDY as ROOT  # noqa: E402
OUT = f"{ROOT}/videos"
SCEN = {"S1": "pedestrian steps out behind a parked van", "S2": "cyclist crossing", "S3": "car crossing at a junction",
        "S10": "stationary car ahead", "SFP": "pedestrian crossing from the far side", "SPROBE": "detection-range probe"}
ARM = {"GT": "ground-truth objects", "NOCAM": "LiDAR + radar, no cameras", "ORACLE": "perfect camera boxes",
       "REFreal": "REF, 6 real cameras (YOLOX)", "C90emu": "C90 nodes (emulated boxes)", "C90emu2": "C90 nodes (emulated boxes)",
       "C90emu_rec": "C90 nodes (emulated boxes)", "NOCAM_phys": "LiDAR + radar, no cameras", "NOCAM_phys2": "LiDAR + radar, no cameras"}
KIND = {"video_full.mp4": "full", "video_highlight.mp4": "highlight", "video_aeb.mp4": "top view, all setups"}


def cell_text(cell):
    m = re.match(r"(S\d+|SFP)_(.*)", cell)
    if not m:
        return cell
    sc, rest = m.groups()
    p = dict(re.findall(r"(v_kmh|child|farside|extra_m|van|from_left|corner_van)([^_]+(?:\.\d+)?)", rest.replace("v_kmh", "v_kmh")))
    bits = [SCEN.get(sc, sc) if "extra_m" not in p else "pedestrian crossing from the near side, no van, longer walk (S1E)"]
    if "v_kmh" in p:
        bits.append(f"{p['v_kmh']} km/h")
    if p.get("child") == "True":
        bits.append("child")
    if p.get("farside") == "True":
        bits.append("from the far side")
    return sc + ": " + ", ".join(bits)


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        try:
            os.link(src, dst)
        except OSError:
            import shutil
            shutil.copy2(src, dst)


def g(pattern, **kw):
    return sorted(f.replace("\\", "/") for f in glob.glob(pattern, **kw))


def main():
    rows = {}
    # 1. Tier 1 open-loop perception (side-by-side of all setups), per night
    for f in g(f"{ROOT}/carla_checks/runs/night*/S*_s*/video_*.mp4"):
        night, ep = f.split("/")[-3], os.path.basename(os.path.dirname(f))
        cell, seed = ep.rsplit("_s", 1)
        kind = KIND.get(os.path.basename(f), os.path.basename(f))
        dst = f"{OUT}/1_open_loop_perception/{night}/{ep}_{kind.split(',')[0]}.mp4"
        link(f, dst)
        rows.setdefault("1_open_loop_perception", []).append((dst, f"{cell_text(cell)}, seed {seed}; {kind}; REF and the node setups side by side, camera views with detections", f))
    # 2. Tier 2 braking (top view of all setups per cell), per night
    for f in g(f"{ROOT}/carla_checks/runs/night*/aeb/*/video_aeb.mp4"):
        night, ep = f.split("/")[-4], os.path.basename(os.path.dirname(f))
        cell, seed = ep.rsplit("_s", 1)
        dst = f"{OUT}/2_braking_aeb/{night}/{ep}.mp4"
        link(f, dst)
        rows.setdefault("2_braking_aeb", []).append((dst, f"{cell_text(cell)}, seed {seed}; top view, all setups braking", f))
    # 3. Autoware driving episodes (passenger / chase / camera inputs / top view; multi-view replays), all runs
    for f in g(f"{ROOT}/carla_autoware/results/raw/**/video_*.mp4", recursive=True):
        rid = os.path.basename(os.path.dirname(f))
        m = re.match(r"(?:sm\d*|n\dp?|n\d)_(S\d+E?|SFP|S1c|SPROBE|S1E)_(.+)", rid)
        sc, arm = (m.groups() if m else (rid, ""))
        sc_t = {"S1c": "S1 child", "S1E": "S1E"}.get(sc, sc)
        name = os.path.basename(f)
        kind = ("multi-view replay (" + name[len("video_multiview_"):-4] + " cameras)") if name.startswith("video_multiview_") else KIND.get(name, name)
        sub = "test_runs_2026-11-19" if "/archive/" in f else "nights"
        dst = f"{OUT}/3_autoware_driving/{sub}/{rid}_{name.replace('video_', '')}"
        link(f, dst)
        desc = f"{SCEN.get(re.sub(r'[cE]$', '', sc_t.split()[0]), sc_t)} ({sc_t}); Autoware with {ARM.get(arm, arm)}; {kind}"
        rows.setdefault("3_autoware_driving", []).append((dst, desc, f))
    # 4. earlier pilot / development / rehearsal videos (archive)
    for f in g(f"{ROOT}/carla_checks/runs/archive/**/*.mp4", recursive=True):
        parts = f.split("/")
        ep = os.path.basename(os.path.dirname(f))
        tag = parts[parts.index("archive") + 1]
        dst = f"{OUT}/4_pilot_and_tests/{tag}/{ep}_{os.path.basename(f).replace('video_', '')}"
        link(f, dst)
        rows.setdefault("4_pilot_and_tests", []).append((dst, f"{tag}: {cell_text(ep.rsplit('_s', 1)[0])}; {KIND.get(os.path.basename(f), os.path.basename(f))}", f))
    L = ["# Videos of the CARLA tests", "",
         "All videos of the study, sorted by test type. These are hard links to the files next to their data (no extra",
         "disk space). Regenerate with `python carla_checks/make_video_index.py`.", "",
         "| Folder | What it shows |", "|---|---|",
         "| `1_open_loop_perception/` | Tier 1: the same scripted scenario for every camera setup side by side, with detections |",
         "| `2_braking_aeb/` | Tier 2: top view of all setups braking (shared emergency-brake rule) |",
         "| `3_autoware_driving/` | Tier 3: Autoware driving (passenger, chase, camera inputs, top view, dashboard) and multi-view replays |",
         "| `4_pilot_and_tests/` | earlier pilot, development and rehearsal videos |", ""]
    for sec in ("1_open_loop_perception", "2_braking_aeb", "3_autoware_driving", "4_pilot_and_tests"):
        L += [f"## {sec}", "", "| Video | Content |", "|---|---|"]
        for dst, desc, src in rows.get(sec, []):
            L.append(f"| `{os.path.relpath(dst, OUT).replace(os.sep, '/')}` | {desc} |")
        L.append("")
    open(f"{OUT}/INDEX.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"{sum(len(v) for v in rows.values())} videos indexed in {OUT}/INDEX.md")


if __name__ == "__main__":
    main()
