#!/usr/bin/env python3
"""
render_episode_video.py -- driving video of one Tier 3 run (route or scenario episode), linked to its exact setup.
Runs inside the container (OpenCV); builds on carla_autoware/tools/render_demo.py (same panels) and adds:
    header        run id, mode / arm, episode and parameters, layout SHA-256 (short), git commit, seed, weather
    top view      CARLA ground-truth actors (thin white, scenario target yellow) under Autoware's tracked objects,
                  so missed / misclassified objects are visible
    camera strip  the 6 REF cameras with their ROIs (full mode), or for emulated / no-camera arms the per-pod ROI
                  counts (no images exist in the loop)
    timeline      under the dashboard: episode trigger, first Autoware object on the target, collisions, MRMs
Inputs: <run_dir>/frames/{passenger,chase} and rec/ (VIDEO=1 in run_one.sh), perception_eval.jsonl, events.jsonl,
config.json, episode.json (if any). Output: <run_dir>/video_full.mp4 and, for episodes, video_highlight.mp4
(6 s before the trigger to 8 s after the last event).

    python3 /home/aw/carla_checks/render_episode_video.py /home/aw/baseline/results/raw/<run_id>
"""
import bisect
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/aw/baseline/tools")
import render_demo as RD  # noqa: E402

W, H = RD.W, RD.H


def load_jsonl(p):
    out = []
    if p.exists():
        for line in open(p):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def layout_sha(cfg):
    name = cfg.get("layout") or "REF_nuscenes"
    p = Path(f"/home/aw/placement/layouts/{name}.yaml")
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else "n/a"


def git_commit(d):
    f = d / "git_commit.txt"                         # written by carla_checks/t3_episode.sh (no git in the container)
    if f.exists():
        return f.read_text().strip()
    try:
        return subprocess.check_output(["git", "-C", "/home/aw/baseline/..", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "n/a"


def gt_overlay(img, rec, target_ids, w=640, h=360):
    """CARLA actors into the top view (base_link: rear axle, x fwd, y left; 6 px/m as render_demo.top_view)."""
    if not rec:
        return
    S, ox, oy = 6.0, w // 2, h - 60
    ex, ey, _, eyaw = rec["ego_carla"]
    c, s = math.cos(math.radians(eyaw)), math.sin(math.radians(eyaw))
    for g in rec["gt"]:
        aid, kind, tid, x, y, z, yaw, lx, ly = g[:9]
        dx, dy = x - ex, y - ey
        fx = dx * c + dy * s + 1.399                 # CARLA centre -> rear axle (MEASURED ego origin)
        fy = -(-dx * s + dy * c)                     # CARLA y right -> base_link y left
        a = -math.radians(yaw - eyaw)
        ca, sa = math.cos(a), math.sin(a)
        pts = []
        for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            qx, qy = fx + ca * sx * lx - sa * sy * ly, fy + sa * sx * lx + ca * sy * ly
            pts.append((int(ox - qy * S), int(oy - qx * S)))
        col = (0, 230, 255) if aid in target_ids else (235, 235, 235)
        cv2.polylines(img, [np.array(pts, np.int32)], True, col, 1)
    RD.label(img, "thin: CARLA ground truth (yellow = scenario target)", (8, h - 12), 0.42)


def main():
    d = Path(sys.argv[1])
    cfg = json.load(open(d / "config.json")) if (d / "config.json").exists() else {}
    ep = json.load(open(d / "episode.json")) if (d / "episode.json").exists() else None
    summ = json.load(open(d / "summary.json")) if (d / "summary.json").exists() else {}
    rec = d / "rec"
    passenger, chase = RD.Files(d / "frames" / "passenger", "jpg"), RD.Files(d / "frames" / "chase", "jpg")
    if not passenger.ts:
        print("no passenger frames (run without VIDEO=1?)")
        return 1
    cams = {i: RD.Files(rec / "cams" / f"camera{i}", "jpg") for i in range(6)}
    lidar = RD.Files(rec / "lidar", "npy")
    rois = {}
    for r in load_jsonl(rec / "rois.jsonl"):
        rois.setdefault(r["cam"], []).append(r)
    roi_ts = {cam: [r["t"] for r in v] for cam, v in rois.items()}
    caminfo = RD.Stream(rec / "caminfo.jsonl")
    St = {k: RD.Stream(rec / f"{k}.jsonl") for k in ("radar", "objects", "trajectory", "ego", "control", "actuation", "lights", "mode", "factors")}
    pe = load_jsonl(d / "perception_eval.jsonl")
    pe_ts = [r["t"] for r in pe]
    events = load_jsonl(d / "events.jsonl")
    # scenario target actor ids: CARLA role_name episode_target is not in the record, so take the walker / vehicle
    # whose type matches the episode's target blueprint and that is closest to the conflict point at the trigger
    target_ids = set()
    trig = [e for e in events if e.get("type") == "episode_trigger"]
    if ep and pe:
        bp = next((a["bp"] for a in ep["actors"] if a["id"] in ep.get("targets", [])), None)
        cands = {}
        for r in pe:
            for g in r["gt"]:
                if g[2] == bp:
                    cands[g[0]] = g
        if len(cands) == 1:
            target_ids = set(cands)
        elif cands and ep.get("conflict"):
            cx, cy = ep["conflict"]
            target_ids = {min(cands.values(), key=lambda g: math.hypot(g[3] - cx, g[4] - cy))[0]}
    marks = [(e["sim_time"], "TRIGGER " + e.get("actor", "")) for e in trig]
    marks += [(e["sim_time"], "COLLISION " + e.get("other_type", "")) for e in events if e.get("type") == "collision"]
    marks += [(e["sim_time"], "MRM") for e in events if e.get("type") == "mrm"]
    marks.sort()
    hdr = (f"{cfg.get('id', d.name)} | mode {cfg.get('mode')} | layout {cfg.get('layout', 'REF_nuscenes')} sha {layout_sha(cfg)} | "
           f"{('episode ' + ep['id'] + ' ' + json.dumps(ep['params'])) if ep else 'route ' + str(cfg.get('route'))} | "
           f"seed {cfg.get('seed')} | {cfg.get('weather')} | commit {git_commit(d)}")
    outcome = f"outcome {summ.get('outcome')}  infractions {json.dumps(summ.get('infractions', {}))}"
    t_all = passenger.ts
    t_lo, t_hi = t_all[0], t_all[-1]
    clips = [("video_full.mp4", t_lo, t_hi)]
    # highlight: 6 s before the episode trigger to 15 s after it (or 5 s after the last collision); routes and
    # episodes without a trigger: around the collisions only (MRMs are marked but do not set the window)
    key = [tm for tm, txt in marks if txt.startswith("TRIGGER")] or [tm for tm, txt in marks if txt.startswith("COLLISION")]
    if key:
        coll = [tm for tm, txt in marks if txt.startswith("COLLISION")]
        end = max([key[0] + 15.0] + [c + 5.0 for c in coll])
        clips.append(("video_highlight.mp4", max(t_lo, key[0] - 6.0), min(t_hi, end)))
    for name, a, b in clips:
        raw = d / ("raw_" + name)
        vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
        n = 0
        for t, f in zip(passenger.ts, passenger.files):
            if t < a or t > b:
                continue
            frame = np.zeros((H, W, 3), np.uint8)
            frame[0:720, 0:1280] = cv2.resize(cv2.imread(str(f)), (1280, 720))
            parts, lines, cur = hdr.split(" | "), [], ""
            for prt in parts:                            # wrap the header at field boundaries
                if cur and len(cur) + len(prt) + 3 > 120:
                    lines.append(cur)
                    cur = prt
                else:
                    cur = prt if not cur else cur + " | " + prt
            lines.append(cur)
            for li, txt in enumerate(lines + [outcome]):
                RD.label(frame, txt, (12, 28 + 26 * li), 0.5)
            cf = chase.at(t)
            if cf is not None:
                frame[0:360, 1280:1920] = cv2.resize(cv2.imread(str(cf)), (640, 360))
            RD.label(frame, "CHASE VIEW", (1290, 28), 0.6)
            ego = St["ego"].at(t, 0.5)
            tv = RD.top_view(t, ego, lidar.at(t, 0.3), St["radar"].at(t, 0.3), St["objects"].at(t, 0.5), St["trajectory"].at(t, 0.5), 640, 360)
            i = bisect.bisect_right(pe_ts, t) - 1
            gt_overlay(tv, pe[i] if i >= 0 and t - pe_ts[i] < 0.6 else None, target_ids)
            frame[360:720, 1280:1920] = tv
            info = caminfo.at(t, 5.0)
            sx = 320 / info["w"] if info else 0.4
            sy = 180 / info["h"] if info else 0.4
            have_imgs = any(cams[c].ts for c in cams)
            for k, ci in enumerate(RD.CAM_ORDER):
                x0 = k * 320
                cimg = cams[ci].at(t, 0.3) if have_imgs else None
                tile = cv2.imread(str(cimg)) if cimg is not None else np.full((180, 320, 3), 30, np.uint8)
                nbox = 0
                if ci in rois:
                    j = bisect.bisect_right(roi_ts[ci], t) - 1
                    if j >= 0 and t - roi_ts[ci][j] < 0.3:
                        for bx, by, bw, bh, lab, p in rois[ci][j]["boxes"]:
                            nbox += 1
                            col = RD.COLORS.get(lab, (180, 180, 180))
                            cv2.rectangle(tile, (int(bx * sx), int(by * sy)), (int((bx + bw) * sx), int((by + bh) * sy)), col, 1)
                RD.label(tile, RD.CAM_NAME[ci] if have_imgs else f"camera{ci}: {nbox} ROIs", (6, 18), 0.42)
                frame[720:900, x0:x0 + 320] = tile
            RD.label(frame, "camera input to Autoware (images + 2D boxes)" if have_imgs else
                     f"no camera images in the loop (mode {cfg.get('mode')}): ROI counts per camera input", (12, 892), 0.45)
            dash = RD.dashboard(t, ego, St["control"].at(t, 0.5), St["actuation"].at(t, 0.5), St["lights"].at(t, 1.0),
                                St["factors"].at(t, 1.0), St["mode"].at(t, 1e9))
            # timeline of events over the clip
            x_of = lambda tt: int(1300 + (tt - a) / max(b - a, 1e-6) * 600)
            cv2.line(dash, (1300, 120), (1900, 120), (120, 120, 120), 1)
            for tm, txt in marks:
                if a <= tm <= b:
                    col = (60, 60, 255) if txt.startswith("COLLISION") else (0, 200, 255) if txt == "MRM" else (120, 255, 120)
                    cv2.line(dash, (x_of(tm), 105), (x_of(tm), 135), col, 2)
                    RD.label(dash, txt[:18], (x_of(tm) - 20, 160), 0.4, col, bg=False)
            cv2.line(dash, (x_of(t), 100), (x_of(t), 140), (255, 255, 255), 2)
            frame[900:1080, 0:1920] = dash
            vw.write(frame)
            n += 1
        vw.release()
        out = d / name
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                        "-pix_fmt", "yuv420p", str(out)], check=False)
        raw.unlink(missing_ok=True)
        print(f"{out}: {n} frames ({n / 10:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
