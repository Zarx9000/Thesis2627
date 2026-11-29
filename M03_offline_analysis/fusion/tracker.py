#!/usr/bin/env python3
"""
tracker.py -- Simplified Autoware multi_object_tracker [13]: gives every architecture a velocity.

Per track a constant-velocity Kalman filter in the GLOBAL frame, state (x, y, vx, vy).
    predict   white-acceleration process noise, sigma_a = 2 m/s^2 (ASSUMED)
    associate Hungarian on Mahalanobis distance of the position innovation, gate chi2(2 dof, 99 %) = 9.21;
              named classes must agree, UNKNOWN associates with anything
    update    position with the detection's covariance (radial / tangential sigma, see central.cov);
              if the detection carries a radar velocity, its radial component is a second measurement
              (sigma 0.5 m/s, ASSUMED)
    manage    a track is confirmed after 2 hits; deleted after 0.5 s without a hit (ASSUMED, in the spirit
              of Autoware's tracker parameters); class = majority vote of named detections; size from the
              latest named detection
Output: confirmed tracks, with velocity, as object dicts (same keys as the detectors).

Scored at the keyframe steps with evaluate.py (mAP, ATE, AVE). ID switches are not counted.

    python M03_offline_analysis/fusion/tracker.py --selftest     GT interpolated to 12 Hz as detections
"""

import argparse
import math
import os
import sys
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import central as CE                                          # noqa: E402

SIGMA_A = 2.0
SIGMA_VR = 0.5
CHI2 = 9.21
MAX_AGE = 0.5
CONFIRM = 2


class Track:
    _next = 0

    def __init__(self, z, R, det, t):
        self.id = Track._next
        Track._next += 1
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([R[0, 0], R[1, 1], 4.0 ** 2, 4.0 ** 2])
        self.hits, self.last, self.votes = 1, t, Counter()
        self.scores = [det["score"]]
        self.det = det
        self._vote(det)
        if np.isfinite(det.get("vx_g", np.nan)):
            self.x[2:] = det["vx_g"], det["vy_g"]
            self.P[2, 2] = self.P[3, 3] = 1.5 ** 2

    def _vote(self, det):
        if det["group"] != "unknown":
            self.votes[det["group"]] += 1

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = SIGMA_A ** 2
        Q = q * np.array([[dt ** 4 / 4, 0, dt ** 3 / 2, 0], [0, dt ** 4 / 4, 0, dt ** 3 / 2],
                          [dt ** 3 / 2, 0, dt ** 2, 0], [0, dt ** 3 / 2, 0, dt ** 2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z, R, det, t):
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        zz, RR = np.asarray(z, float), R
        if np.isfinite(det.get("vx_g", np.nan)):                     # radar radial velocity
            u = np.array([det["ux_g"], det["uy_g"]])
            H = np.vstack([H, [0, 0, u[0], u[1]]])
            zz = np.append(zz, det["vx_g"] * u[0] + det["vy_g"] * u[1])
            RR = np.block([[R, np.zeros((2, 1))], [np.zeros((1, 2)), np.array([[SIGMA_VR ** 2]])]])
        S = H @ self.P @ H.T + RR
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (zz - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.hits += 1
        self.last = t
        self.scores = (self.scores + [det["score"]])[-5:]
        self.det = det
        self._vote(det)

    @property
    def group(self):
        return self.votes.most_common(1)[0][0] if self.votes else "unknown"


class Tracker:
    def __init__(self):
        self.tracks, self.t = [], None

    def step(self, t, dets_global):
        """dets_global: object dicts with x, y (global), cov (2x2 global), group, score, optional vx_g/vy_g."""
        dt = 0.0 if self.t is None else t - self.t
        self.t = t
        for tr in self.tracks:
            tr.predict(dt)
        cost = np.full((len(self.tracks), len(dets_global)), 1e6)
        if self.tracks and dets_global:
            # vectorised Mahalanobis distance over all (track, detection) pairs, closed-form 2x2 inverse
            tx = np.array([tr.x[:2] for tr in self.tracks])
            tp = np.array([tr.P[:2, :2] for tr in self.tracks])
            dx = np.array([[d["x"], d["y"]] for d in dets_global])
            dc = np.array([d["cov"] for d in dets_global])
            v = dx[None] - tx[:, None]                                        # T x D x 2
            S = tp[:, None] + dc[None]                                        # T x D x 2 x 2
            a, b, c, e = S[..., 0, 0], S[..., 0, 1], S[..., 1, 0], S[..., 1, 1]
            det = a * e - b * c
            m = (e * v[..., 0] ** 2 - (b + c) * v[..., 0] * v[..., 1] + a * v[..., 1] ** 2) / det
            tg = np.array([tr.group for tr in self.tracks])
            dg = np.array([d["group"] for d in dets_global])
            clash = (tg[:, None] != "unknown") & (dg[None] != "unknown") & (tg[:, None] != dg[None])
            ok = (m <= CHI2) & ~clash & ((v ** 2).sum(-1) <= 100)
            cost[ok] = m[ok]
        used_t, used_d = set(), set()
        if cost.size:
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e6:
                    d = dets_global[j]
                    self.tracks[i].update((d["x"], d["y"]), d["cov"], d, t)
                    used_t.add(i)
                    used_d.add(j)
        for j, d in enumerate(dets_global):
            if j not in used_d:
                self.tracks.append(Track((d["x"], d["y"]), d["cov"], d, t))
        self.tracks = [tr for tr in self.tracks if t - tr.last <= MAX_AGE]

    def output(self, t_out, T_ref_global):
        """Confirmed tracks predicted to t_out, as object dicts in the reference frame T_ref_global."""
        out = []
        R = T_ref_global[:2, :2]
        for tr in self.tracks:
            if tr.hits < CONFIRM:
                continue
            dt = t_out - self.t
            p = tr.x[:2] + tr.x[2:] * dt
            q = T_ref_global @ np.array([p[0], p[1], 0.0, 1.0])
            v = R @ tr.x[2:]
            d = tr.det
            out.append(dict(x=q[0], y=q[1], z=d.get("z", 0.8), l=d["l"], w=d["w"], h=d["h"], yaw=d.get("yaw_ref", 0.0),
                            group=tr.group, score=float(np.mean(tr.scores)) * min(1.0, tr.hits / 3), vx=v[0], vy=v[1],
                            sigma_r=0.5, sigma_t=0.5, src="track", track_id=tr.id))
        return out


def to_global(objs, T_global_ref):
    """Detections in a step's reference frame -> global frame with covariance (and radar velocity if any)."""
    out = []
    R = T_global_ref[:2, :2]
    for o in objs:
        p = T_global_ref @ np.array([o["x"], o["y"], 0.0, 1.0])
        d = dict(o, x=p[0], y=p[1], cov=R @ CE.cov(o) @ R.T, yaw_ref=o.get("yaw", 0.0))
        if np.isfinite(o.get("vx", np.nan)):
            v = R @ np.array([o["vx"], o["vy"]])
            r = math.hypot(o["x"], o["y"])
            u = R @ (np.array([o["x"], o["y"]]) / max(r, 1e-6))
            d.update(vx_g=v[0], vy_g=v[1], ux_g=u[0], uy_g=u[1])
        else:
            d.update(vx_g=np.nan, vy_g=np.nan)
        out.append(d)
    return out


def run(steps, keyframes, dets_per_step):
    """Track over all steps of all scenes (a new tracker per scene); return the tracked objects at every keyframe
    (list aligned with keyframes). dets_per_step: list of object lists in each step's reference frame."""
    kf_index = {f.sample: k for k, f in enumerate(keyframes)}
    out = [[] for _ in keyframes]
    tracker, scene = None, None
    for st, dets in zip(steps, dets_per_step):
        if st.scene != scene:
            tracker, scene = Tracker(), st.scene
        tracker.step(st.t_ref, to_global(dets, st.T_global_ref))
        if st.sample in kf_index:
            k = kf_index[st.sample]
            kf = keyframes[k]
            out[k] = tracker.output(kf.t_ref, np.linalg.inv(kf.T_global_ref))
    return out


def gt_interpolated(steps, keyframes, hold=True):
    """GT boxes moved to every step time by linear interpolation between keyframes (self-test input).
    hold: objects seen in only one of the two keyframes are held at that position during the nearer half
    of the gap (needed for recall; their position jump spoils velocity, so velocity is tested without)."""
    import data as D
    by_scene = {}
    for f in keyframes:
        by_scene.setdefault(f.scene, []).append(f)
    for v in by_scene.values():
        v.sort(key=lambda f: f.t_ref)                         # frames() is sorted by token, not by time
    out = []
    for st in steps:
        kfs = by_scene[st.scene]
        times = np.array([f.t_ref for f in kfs])
        j = int(np.searchsorted(times, st.t_ref))
        a, b = kfs[max(j - 1, 0)], kfs[min(j, len(kfs) - 1)]
        w = 0.0 if b is a else (st.t_ref - a.t_ref) / (b.t_ref - a.t_ref)
        ga = {g["instance"]: g for g in D.eval_gt(a)[0]}
        gb = {g["instance"]: g for g in D.eval_gt(b)[0]}
        T_ref_global = np.linalg.inv(st.T_global_ref)
        objs = []
        for inst in set(ga) | set(gb):
            g = ga.get(inst) or gb[inst]
            if inst in ga and inst in gb:
                pa = a.T_global_ref @ np.array([g["x"], g["y"], 0, 1.0])
                pb = b.T_global_ref @ np.array([gb[inst]["x"], gb[inst]["y"], 0, 1.0])
                p = T_ref_global @ ((1 - w) * pa + w * pb)
            elif hold and ((inst in ga and w < 0.5) or (inst in gb and w >= 0.5)):   # seen in one keyframe only: hold it
                f = a if inst in ga else b                                 # during the nearer half of the gap
                p = T_ref_global @ (f.T_global_ref @ np.array([g["x"], g["y"], 0, 1.0]))
            else:
                continue
            objs.append(dict(x=p[0], y=p[1], z=1.0, l=g["l"], w=g["w"], h=g["h"], yaw=0.0, group=g["group"], score=1.0,
                             vx=np.nan, vy=np.nan, sigma_r=0.1, sigma_t=0.1, src="gt"))
        out.append(objs)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    import data as D
    import evaluate as EV
    steps, keyframes = D.steps(), D.frames()
    if a.selftest:
        s, _, _ = EV.evaluate(keyframes, run(steps, keyframes, gt_interpolated(steps, keyframes, hold=True)))
        v, _, _ = EV.evaluate(keyframes, run(steps, keyframes, gt_interpolated(steps, keyframes, hold=False)))
        print(f"tracker on interpolated GT (held at gaps): recall {s['recall']:.3f}, precision {s['precision']:.3f}, "
              f"mAP {s['mAP']:.3f}, ATE {s['ATE_vehicle']:.3f} m")
        print(f"tracker on continuously interpolated GT: AVE vehicle {v['AVE_vehicle']:.3f} / pedestrian "
              f"{v['AVE_pedestrian']:.3f} m/s (reference: nuScenes velocity from neighbouring annotations)")
        ok = s["recall"] > 0.95 and v["AVE_vehicle"] < 0.2
        print("SELFTEST", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
