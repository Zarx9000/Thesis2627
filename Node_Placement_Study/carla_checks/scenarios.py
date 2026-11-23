"""
scenarios.py -- Deterministic scenario definitions on the Town01 lane geometry (pre-registered catalogue).

Every scenario returns a dict:
    ego:     path (list of carla.Transform at 0.5 m spacing) and a speed profile v(t), or a fixed transform
    actors:  scripted actors: blueprint, kind (walker | vehicle | static), path + speed + start time, or a
             fixed transform (parked vehicles used as occluders)
    duration_s, requirement_m (distance the target must be confirmed at), target ids (actors scored)
Vehicles and the ego move kinematically (set_transform on a precomputed path); walkers walk with
carla.WalkerControl at the scripted speed (animated legs). Seed effects follow PREREGISTRATION.md:
start time +-0.3 s, start offset +-1 m (S1: +-0.3 m, to stay inside the gap between parked vehicles), blueprint from a fixed list.

Parameters SOURCED in placement/configs/requirements.yaml: pedestrian 5 km/h, cyclist 15 km/h (Euro NCAP),
AASHTO B1 gap 7.5 s, stopping distance from the ASSUMED latency 0.5 s and deceleration 6 m/s^2 with 3
confirmation frames at 30 Hz.
"""
import math

import numpy as np

# A14 (user decision 2026-11-20): walker.pedestrian.0005 left out for now: never detected by CenterPoint (tiny or
# full) at any range 5-40 m in the SPROBE runs although its LiDAR returns match its silhouette (MEASURED); visual
# inspection of all walker models pending (carla_checks/walker_gallery.py)
WALKERS_ADULT = ["walker.pedestrian.0001", "walker.pedestrian.0002", "walker.pedestrian.0015"]
WALKERS_CHILD = ["walker.pedestrian.0009", "walker.pedestrian.0010", "walker.pedestrian.0011", "walker.pedestrian.0012"]
VANS = ["vehicle.ford.ambulance", "vehicle.mercedes.sprinter", "vehicle.volkswagen.t2"]
CARS = ["vehicle.audi.a2", "vehicle.toyota.prius", "vehicle.citroen.c3", "vehicle.nissan.micra"]
EGO_FRONT_FROM_ORIGIN = 2.257          # MEASURED: front bumper x 3.658 in the ego frame, ego origin 1.399 m ahead of the rear axle
PARK_OUT = 0.5                         # ASSUMED: parked vehicles centred 0.5 m outside the lane edge (two wheels on the kerb;
                                       # Town01 has 4.0 m lanes and a 0.3 m shoulder, MEASURED, and no parking lane)


def stopping(v, latency=0.5, decel=6.0, confirm=3, fps=30.0):
    return v * latency + v * v / (2 * decel) + v * confirm / fps


def lane_path(start_wp, length, step=0.5, prefer="straight"):
    """Waypoint chain along the lane from start_wp, choosing the straightest continuation at junctions."""
    out, wp = [start_wp], start_wp
    while (len(out) - 1) * step < length:
        nxt = wp.next(step)
        if not nxt:
            break
        if len(nxt) > 1:                                      # judge branches by their heading 8 m further on
            h0 = wp.transform.rotation.yaw

            def ahead(w):
                f = w.next(8.0)
                return (f[0] if f else w).transform.rotation.yaw
            nxt = sorted(nxt, key=lambda w: abs((ahead(w) - h0 + 180) % 360 - 180))
        wp = nxt[0]
        out.append(wp)
    return [w.transform for w in out]


def interp(path, s, step=0.5):
    """Transform at arc length s (m) along a 0.5 m path (linear between samples, yaw by shortest angle)."""
    import carla
    i = max(0.0, min(s / step, len(path) - 1.000001))
    k = int(i)
    f = i - k
    a, b = path[k], path[min(k + 1, len(path) - 1)]
    yaw = a.rotation.yaw + ((b.rotation.yaw - a.rotation.yaw + 180) % 360 - 180) * f
    return carla.Transform(carla.Location(a.location.x + (b.location.x - a.location.x) * f,
                                          a.location.y + (b.location.y - a.location.y) * f,
                                          a.location.z + (b.location.z - a.location.z) * f), carla.Rotation(yaw=yaw))


def offset(tf, right=0.0, fwd=0.0, up=0.0, yaw=0.0):
    import carla
    r, f = tf.get_right_vector(), tf.get_forward_vector()
    loc = carla.Location(tf.location.x + r.x * right + f.x * fwd, tf.location.y + r.y * right + f.y * fwd, tf.location.z + up)
    return carla.Transform(loc, carla.Rotation(yaw=tf.rotation.yaw + yaw))


def straight_start(cmap, min_len):
    """First spawn point whose lane runs straight (no junction) for at least min_len metres."""
    for sp in cmap.get_spawn_points():
        wp = cmap.get_waypoint(sp.location)
        ok, w, d = True, wp, 0.0
        while d < min_len:
            n = w.next(2.0)
            if not n or n[0].is_junction or abs((n[0].transform.rotation.yaw - wp.transform.rotation.yaw + 180) % 360 - 180) > 3:
                ok = False
                break
            w, d = n[0], d + 2.0
        if ok:
            return wp
    raise RuntimeError("no straight stretch found")


def s0_empty(cmap, seed=0, v_kmh=30.0, length=250.0):
    """Empty-road drive for the artifact checks (no actors)."""
    wp = cmap.get_waypoint(cmap.get_spawn_points()[88].location)
    path = lane_path(wp, length)
    v = v_kmh / 3.6
    return dict(id="S0", params=dict(v_kmh=v_kmh), ego=dict(path=path, v=v, t0=0.0), actors=[], duration_s=min(length / v - 1, 20.0),
                requirement_m=None, targets=[])


def s1_occluded_pedestrian(cmap, seed=0, v_kmh=50.0, child=False, step_out_m=None, extra_m=0.0, van=True):
    """Pedestrian steps out from behind a parked van at the right kerb (Euro NCAP CPNC-50 style: without braking
    the pedestrian would reach the ego centreline when the ego front reaches the conflict point).
    extra_m > 0 (cell S1E, amendment A12): the pedestrian starts extra_m further from the road, behind the parked-car
    line, so it walks longer (about 1.8 s more for 2.5 m) and can be seen earlier through the gap; same timing rule,
    so earlier detection can prevent the collision (S1 itself is unavoidable for Autoware at 30 km/h, smoke tests).
    van=False: no occluding van (Euro NCAP CPNA-like nearside crossing). With the van the extra walk does not make the
    pedestrian visible earlier (Tier 1 smoke: first visibility 14.68 s vs 14.34 s, confirmation at 7.9 vs 8.1 m), so
    the avoidable cell S1E is extra_m=2.5 with van=False."""
    rng = np.random.default_rng(seed)
    v = v_kmh / 3.6
    v_ped = 5.0 / 3.6                                         # SOURCED, Euro NCAP
    t_walk_guess = 5.0 / v_ped
    lead = 40.0 + v * (t_walk_guess + 3.0)                    # ego start distance before the conflict point
    start = straight_start(cmap, lead + 40.0)
    half = start.lane_width / 2
    park = half + PARK_OUT
    lateral = park + float(extra_m)                            # in the gap between two parked vehicles, in line with them (+ extra_m behind it)
    t_walk = lateral / v_ped                                   # (Euro NCAP CPNC: VRU emerging from between parked cars)
    path = lane_path(start, lead + 40.0)
    s_conf = lead + EGO_FRONT_FROM_ORIGIN
    conf = interp(path, s_conf)
    t_start = lead / v - t_walk + rng.uniform(-0.3, 0.3)     # ego front reaches the conflict point at t = lead / v
    ped_start = offset(conf, right=lateral, fwd=rng.uniform(-0.3, 0.3), up=1.0, yaw=-90.0)
    van_tf = offset(conf, right=park, fwd=-4.25, up=0.3)       # van spans about -7 .. -1.5 m (hides the VRU from the approaching ego)
    parked = [offset(conf, right=park, fwd=dx, up=0.3) for dx in (-13.5, 3.6, 9.5)]   # gap -1.5 .. +1.35 m for the VRU
    bp = rng.choice(WALKERS_CHILD if child else WALKERS_ADULT)
    actors = [dict(id="target", kind="walker", bp=str(bp), tf=ped_start, speed=v_ped, t0=float(t_start),
                   direction=(-conf.get_right_vector().x, -conf.get_right_vector().y),
                   walk_s=lateral + 3 * half + 1.0)]                  # across both lanes to 1 m past the far edge (was
                   # lateral + 3.0: the pedestrian stopped inside the ego lane and stood there; FUSION_FIX problem 12)
    van_bp = str(rng.choice(VANS))                             # drawn in every case so the random sequence stays the same
    if van:
        actors.append(dict(id="van", kind="static", bp=van_bp, tf=van_tf))
    actors += [dict(id=f"parked{i}", kind="static", bp=str(rng.choice(CARS)), tf=t) for i, t in enumerate(parked)]
    params = dict(v_kmh=v_kmh, child=child, seed=seed)
    if extra_m:
        params["extra_m"] = float(extra_m)                     # only when set, so plain S1 episodes stay byte-identical
    if not van:
        params["van"] = False
    return dict(id="S1", params=params, ego=dict(path=path, v=v, t0=0.0), actors=actors,
                duration_s=lead / v + 1.0, requirement_m=stopping(v), targets=["target"],
                conflict=(conf.location.x, conf.location.y))


def t_junction_stem(cmap, which=0):
    """A T-junction and its stem entry (the minor road meeting the through road), ordered by junction id."""
    import carla
    js = {}
    for wp in cmap.generate_waypoints(4.0):
        if wp.is_junction:
            js[wp.get_junction().id] = wp.get_junction()
    found = []
    for jid in sorted(js):
        j = js[jid]
        entries = {}
        for a, b in j.get_waypoints(carla.LaneType.Driving):
            prev = a.previous(1.0)
            if prev and not prev[0].is_junction:
                entries.setdefault(prev[0].road_id, prev[0])
        if len(entries) != 3:
            continue
        yaw = {r: w.transform.rotation.yaw for r, w in entries.items()}
        for r, w in entries.items():
            others = [o for o in entries if o != r]
            d = abs((yaw[others[0]] - yaw[others[1]] + 180) % 360 - 180)
            perp = abs(abs((yaw[r] - yaw[others[0]] + 180) % 360 - 180) - 90)
            if abs(d - 180) < 15 and perp < 15:
                found.append((jid, w, [entries[o] for o in others]))
    return found[which % len(found)]


def s3_junction(cmap, seed=0, from_left=True, corner_van=True, v_kmh=50.0, gap_s=7.5):
    """Ego waits at the stop line of a T-junction stem; a car crosses on the through road at 50 km/h, starting
    beyond gap * v (AASHTO B1: 7.5 s x 50 km/h = 104.2 m)."""
    rng = np.random.default_rng(seed)
    jid, stem, through = t_junction_stem(cmap, which=seed // 1000)
    ego_tf = stem.transform
    v = v_kmh / 3.6
    req = gap_s * v
    # through-road entry whose traffic comes from the ego's left / right
    right = ego_tf.get_right_vector()
    side = []
    for e in through:
        rel = (e.transform.location.x - ego_tf.location.x) * right.x + (e.transform.location.y - ego_tf.location.y) * right.y
        side.append((rel, e))
    side.sort(key=lambda t: t[0])                            # most negative = to the ego's left
    entry = side[0][1] if from_left else side[-1][1]
    back = 112.0 + rng.uniform(-1, 1)
    w = entry
    pts = [w]
    dist = 0.0
    while dist < back:
        p = w.previous(0.5)
        if not p:
            break
        w = p[0]
        pts.append(w)
        dist += 0.5
    approach = [x.transform for x in reversed(pts)]
    beyond = lane_path(entry, 60.0)
    path = approach + beyond[1:]
    actors = [dict(id="target", kind="vehicle", bp=str(rng.choice(CARS)), path=path, speed=v, t0=float(rng.uniform(0, 0.3)))]
    if corner_van:
        # parked van on the through road's kerb, 12 m from the junction on the approach side
        corner = interp(approach, max(0.0, len(approach) * 0.5 - 12.0))
        actors.append(dict(id="van", kind="static", bp=str(rng.choice(VANS)), tf=offset(corner, right=entry.lane_width / 2 + PARK_OUT, up=0.3)))
    return dict(id="S3", params=dict(from_left=from_left, corner_van=corner_van, v_kmh=v_kmh, seed=seed, junction=jid),
                ego=dict(tf=ego_tf), actors=actors, duration_s=(back + 30.0) / v, requirement_m=req, targets=["target"])


def s10_lead_vehicle(cmap, seed=0, v_kmh=50.0, braking=False):
    """Stationary vehicle in the ego lane (pre-registered S10, stationary cell): the AEB must stop before it."""
    rng = np.random.default_rng(seed)
    v = v_kmh / 3.6
    gap = 110.0 + rng.uniform(-1, 1)
    start = straight_start(cmap, gap + 40.0)
    path = lane_path(start, gap + 40.0)
    car_tf = interp(path, gap)
    actors = [dict(id="target", kind="static", bp=str(rng.choice(CARS)), tf=car_tf)]
    return dict(id="S10", params=dict(v_kmh=v_kmh, braking=braking, seed=seed), ego=dict(path=path, v=v, t0=0.0), actors=actors,
                duration_s=(gap + 10.0) / v, requirement_m=stopping(v), targets=["target"])


CYCLES = ["vehicle.bh.crossbike", "vehicle.diamondback.century", "vehicle.gazelle.omafiets"]
MOTORCYCLES = ["vehicle.harley-davidson.low_rider", "vehicle.kawasaki.ninja", "vehicle.yamaha.yzf", "vehicle.vespa.zx125"]


def s2_cyclist(cmap, seed=0, v_kmh=50.0, farside=False):
    """Cyclist crossing the ego lane unobstructed (Euro NCAP CBNA nearside from the right kerb, CBFA farside from the
    left, cyclist 15 km/h SOURCED): without braking the cyclist reaches the ego centreline when the ego front reaches
    the conflict point. The bicycle moves kinematically on a straight crossing path."""
    rng = np.random.default_rng(seed)
    v, v_c = v_kmh / 3.6, 15.0 / 3.6
    lead = 40.0 + v * 6.0
    start = straight_start(cmap, lead + 40.0)
    half = start.lane_width / 2
    # ASSUMED start offsets from the ego lane centreline: 8 m nearside, 11 m farside (1.9 / 2.6 s of crossing at
    # 15 km/h, so detection time decides the outcome; the first version started 3.5 m out, 0.84 s before the conflict,
    # which no perception could avoid at 50 km/h, MEASURED smoke 2026-11-19)
    lateral = 11.0 if farside else 8.0
    path = lane_path(start, lead + 40.0)
    conf = interp(path, lead + EGO_FRONT_FROM_ORIGIN)
    t_cross = lateral / v_c
    t0 = lead / v - t_cross + rng.uniform(-0.3, 0.3)
    side = -1.0 if farside else 1.0                          # right of the ego = +
    a = offset(conf, right=side * lateral, up=0.3, yaw=-90.0 * side)
    b = offset(conf, right=-side * (half + 4.0), up=0.3, yaw=-90.0 * side)
    n = int(math.hypot(b.location.x - a.location.x, b.location.y - a.location.y) / 0.5)
    import carla
    cpath = [carla.Transform(carla.Location(a.location.x + (b.location.x - a.location.x) * k / n, a.location.y + (b.location.y - a.location.y) * k / n,
                                            a.location.z), a.rotation) for k in range(n + 1)]
    actors = [dict(id="target", kind="vehicle", bp=str(rng.choice(CYCLES)), path=cpath, speed=v_c, t0=float(t0),
                   t_conflict=float(t_cross), t_front=float(lead / v))]
    return dict(id="S2", params=dict(v_kmh=v_kmh, farside=farside, seed=seed), ego=dict(path=path, v=v, t0=0.0), actors=actors,
                duration_s=lead / v + 2.0, requirement_m=stopping(v), targets=["target"], conflict=(conf.location.x, conf.location.y))


def sfp_far_pedestrian(cmap, seed=0, v_kmh=50.0, lateral_m=9.0, child=False):
    """WP0 cell: pedestrian crossing from the far side, unobstructed, starting lateral_m from the ego centreline
    (ASSUMED 9 m: opposite lane plus pavement), so it is in view from long range (about v * lateral / 1.39 m s^-1,
    90 m at 50 km/h) while LiDAR returns are sparse. Without braking it reaches the ego path when the ego front arrives."""
    rng = np.random.default_rng(seed)
    v, v_p = v_kmh / 3.6, 5.0 / 3.6
    t_walk = lateral_m / v_p
    lead = 40.0 + v * (t_walk + 2.0)
    start = straight_start(cmap, lead + 40.0)
    path = lane_path(start, lead + 40.0)
    conf = interp(path, lead + EGO_FRONT_FROM_ORIGIN)
    t0 = lead / v - t_walk + rng.uniform(-0.3, 0.3)
    ped = offset(conf, right=-lateral_m, fwd=rng.uniform(-0.3, 0.3), up=1.0, yaw=90.0)
    r = conf.get_right_vector()
    actors = [dict(id="target", kind="walker", bp=str(rng.choice(WALKERS_CHILD if child else WALKERS_ADULT)), tf=ped, speed=v_p,
                   t0=float(t0), direction=(r.x, r.y), walk_s=lateral_m + 4.0, t_front=float(lead / v))]
    return dict(id="SFP", params=dict(v_kmh=v_kmh, lateral_m=lateral_m, child=child, seed=seed), ego=dict(path=path, v=v, t0=0.0),
                actors=actors, duration_s=lead / v + 2.0, requirement_m=stopping(v), targets=["target"],
                conflict=(conf.location.x, conf.location.y))


def sprobe(cmap, seed=0, v_kmh=30.0):
    """Detection-range probe (A13): the ego stands at the start of a straight; standing pedestrians on both kerbs and
    parked cars in the opposite lane at 5 to 60 m, staggered so nearer ones do not hide farther ones. Nothing moves;
    the runner observes without engaging (run_scenario.py --observe-s)."""
    rng = np.random.default_rng(seed)
    start = straight_start(cmap, 90.0)
    path = lane_path(start, 90.0)
    half = start.lane_width / 2
    actors = []
    for k, r in enumerate((5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0)):
        base = interp(path, r + EGO_FRONT_FROM_ORIGIN)
        actors.append(dict(id=f"ped_r{int(r)}_right", kind="walker", bp=str(rng.choice(WALKERS_ADULT)),
                           tf=offset(base, right=half + 1.5 + 0.4 * (k % 2), up=1.0), speed=0.0, direction=(0.0, 0.0), walk_s=0.0))
        actors.append(dict(id=f"ped_r{int(r)}_left", kind="walker", bp=str(rng.choice(WALKERS_ADULT)),
                           tf=offset(interp(path, r + 1.5 + EGO_FRONT_FROM_ORIGIN), right=-(half + start.lane_width + 1.5), up=1.0),
                           speed=0.0, direction=(0.0, 0.0), walk_s=0.0))
        actors.append(dict(id=f"car_r{int(r)}", kind="static", bp=str(rng.choice(CARS)),
                           tf=offset(interp(path, r + 3.0 + EGO_FRONT_FROM_ORIGIN), right=-start.lane_width, up=0.3)))
    # A14: standing riders (CARLA two-wheelers carry a rider): bicycles on the right road edge 5 m behind the
    # pedestrians of the same range, motorcycles in the (free) ego lane just left of its centre 8 m behind (on the
    # left road edge they stood directly behind the parked car of the same range and were hidden, MEASURED 1-6 points);
    # lateral positions staggered (-1.4, +0.3, -1.1, -0.5 m) so that no motorcycle hides the next one from the roof
    # LiDAR (bearings 1.4 deg or more apart); drawn after the A13 actors so those stay unchanged
    for r, lat in ((10.0, -1.4), (20.0, 0.3), (30.0, -1.1), (40.0, -0.5)):
        actors.append(dict(id=f"bic_r{int(r)}", kind="static", bp=str(rng.choice(CYCLES)),
                           tf=offset(interp(path, r + 5.0 + EGO_FRONT_FROM_ORIGIN), right=half - 0.6, up=0.3)))
        actors.append(dict(id=f"mot_r{int(r)}", kind="static", bp=str(rng.choice(MOTORCYCLES)),
                           tf=offset(interp(path, r + 8.0 + EGO_FRONT_FROM_ORIGIN), right=lat, up=0.3)))
    return dict(id="SPROBE", params=dict(seed=seed), ego=dict(path=path, v=v_kmh / 3.6, t0=0.0), actors=actors,
                duration_s=60.0, requirement_m=None, targets=[a["id"] for a in actors], conflict=None, runup_m=0.0)


def sdemo(cmap, seed=0, v_kmh=30.0, runup_m=0.0):
    """Demonstration drive (A15, 2026-11-20; not a test cell): the ego drives about 200 m on a straight past every
    entity type the fusion must handle: standing adults and a child on both kerbs, a parked car and van (two wheels
    on the kerb), oncoming car, motorcycle and cyclist in the opposite lane, and an adult crossing from the right kerb
    that Autoware has to yield to (timed like SFP so it meets the ego). Used for the REF fusion video."""
    import carla
    rng = np.random.default_rng(seed)
    v = v_kmh / 3.6
    L = 200.0
    start = straight_start(cmap, L + 60.0)
    path = lane_path(start, L + 60.0)
    lw = start.lane_width
    half = lw / 2

    def opp(s_from, s_to, right):
        """Path in the opposite lane, driving towards the ego (from arc length s_from down to s_to)."""
        out, s = [], s_from
        while s >= s_to:
            out.append(offset(interp(path, s), right=right, up=0.3, yaw=180.0))
            s -= 0.5
        return out

    actors = []
    for k, (s, side, kind) in enumerate([(25, 1, "adult"), (45, -1, "child"), (75, 1, "adult"), (110, -1, "adult"), (165, 1, "child")]):
        bp = str(rng.choice(WALKERS_CHILD if kind == "child" else WALKERS_ADULT))
        r = (half + 1.5) if side > 0 else -(half + lw + 1.5)
        actors.append(dict(id=f"stand_{k}", kind="walker", bp=bp, tf=offset(interp(path, s), right=r, up=1.0, yaw=-90.0 * side),
                           speed=0.0, direction=(0.0, 0.0), walk_s=0.0))
    actors.append(dict(id="parked_car", kind="static", bp=str(rng.choice(CARS)), tf=offset(interp(path, 55.0), right=half + PARK_OUT, up=0.3)))
    actors.append(dict(id="parked_van", kind="static", bp=str(rng.choice(VANS)), tf=offset(interp(path, 95.0), right=half + PARK_OUT, up=0.3)))
    actors.append(dict(id="oncoming_car", kind="vehicle", bp=str(rng.choice(CARS)), path=opp(200.0, 0.0, -lw), speed=25 / 3.6, t0=0.0))
    actors.append(dict(id="oncoming_motorcycle", kind="vehicle", bp=str(rng.choice(MOTORCYCLES)), path=opp(255.0, 0.0, -lw + 0.5), speed=30 / 3.6, t0=4.0))
    actors.append(dict(id="oncoming_cyclist", kind="vehicle", bp=str(rng.choice(CYCLES)), path=opp(255.0, 0.0, -(lw + half - 0.8)), speed=15 / 3.6, t0=0.0))
    # crossing adult (SFP timing from the right kerb): reaches the ego path when the ego front would arrive at 40 m
    # 40 m: open pavement; from about 75 m on the road runs between guard rails that a CARLA walker cannot cross
    # (demo5_REF1600: the crossing pedestrian at 140 m stayed behind the rail, 2026-11-22)
    lead, v_p, lateral = 40.0, 5.0 / 3.6, half + 2.0
    conf = interp(path, lead + EGO_FRONT_FROM_ORIGIN)
    r = conf.get_right_vector()
    t_walk = lateral / v_p
    actors.append(dict(id="target", kind="walker", bp=str(rng.choice(WALKERS_ADULT)), tf=offset(conf, right=lateral, up=1.0, yaw=-90.0),
                       speed=v_p, t0=float(lead / v - t_walk), direction=(-r.x, -r.y), walk_s=lateral + half + 4.0, t_front=float(lead / v)))
    return dict(id="SDEMO", params=dict(v_kmh=v_kmh, seed=seed, runup_m=float(runup_m)), ego=dict(path=path, v=v, t0=0.0), actors=actors,
                duration_s=L / v + 15.0, requirement_m=None, targets=["target"], conflict=(conf.location.x, conf.location.y),
                runup_m=float(runup_m))   # default no run-up: the 120 m run-up turned through a signalised junction where Autoware's
                               # traffic-light module crashed (regulatory element 3694, std::out_of_range), 2026-11-22


REGISTRY = {"S0": s0_empty, "S1": s1_occluded_pedestrian, "S2": s2_cyclist, "S3": s3_junction, "S10": s10_lead_vehicle,
            "SFP": sfp_far_pedestrian, "SPROBE": sprobe, "SDEMO": sdemo}
