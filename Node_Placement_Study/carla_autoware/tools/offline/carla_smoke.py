#!/usr/bin/env python3
"""Phase 1 smoke test: load a map, enable synchronous mode with a fixed step and check
that simulated time advances exactly one step per tick. Prints wall time per tick.

Usage: scripts/container.sh exec python3 tools/offline/carla_smoke.py [map=Town01] [n_ticks=100]
"""
import os
import sys
import time

import carla

host = os.environ.get("CARLA_HOST", "localhost")
town = sys.argv[1] if len(sys.argv) > 1 else "Town01"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100

client = carla.Client(host, 2000)
client.set_timeout(60.0)
print("server", client.get_server_version(), "client", client.get_client_version())
world = client.get_world()
if not world.get_map().name.endswith(town):
    t = time.time()
    world = client.load_world(town)
    print(f"loaded {town} in {time.time() - t:.1f} s")
s = world.get_settings()
s.synchronous_mode = True
s.fixed_delta_seconds = 0.05
world.apply_settings(s)
world.tick()
t0_sim = world.get_snapshot().timestamp.elapsed_seconds
t0 = time.time()
for _ in range(n):
    world.tick()
t1_sim = world.get_snapshot().timestamp.elapsed_seconds
wall = time.time() - t0
print(f"{n} ticks: sim {t1_sim - t0_sim:.3f} s, wall {wall:.3f} s, "
      f"{1000 * wall / n:.1f} ms/tick, max real-time factor {(t1_sim - t0_sim) / wall:.2f}")
s.synchronous_mode = False
s.fixed_delta_seconds = None
world.apply_settings(s)
