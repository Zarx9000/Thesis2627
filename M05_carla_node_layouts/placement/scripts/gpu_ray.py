"""
gpu_ray.py -- Batched ray / triangle intersection on the GPU (torch, Moller-Trumbore), drop-in for the CPU
trimesh path in placement.Car.first_hit. Same semantics: nearest hit with t > 1e-6, optional skipping of
window-glass triangles, optional maximum distance.

Memory: one chunk of B rays against T triangles holds about 8 float32 tensors of B x T x 3, so
B = 256 rays x 26,789 triangles is about 0.66 GB (ESTIMATE); the chunk size adapts to the free memory.
Enable / disable with the environment variable PS_GPU (default: on when CUDA is available).
"""
import os

import numpy as np

try:
    import torch
except ImportError:                                           # CPU-only environments keep working
    torch = None


def available():
    return torch is not None and torch.cuda.is_available() and os.environ.get("PS_GPU", "1") != "0"


class GpuRays:
    def __init__(self, vertices, faces, glass_mask):
        dev = torch.device("cuda")
        v = torch.as_tensor(np.asarray(vertices, np.float32), device=dev)
        f = torch.as_tensor(np.asarray(faces, np.int64), device=dev)
        self.v0 = v[f[:, 0]]
        self.e1 = v[f[:, 1]] - self.v0
        self.e2 = v[f[:, 2]] - self.v0
        self.glass = torch.as_tensor(np.asarray(glass_mask, bool), device=dev)
        self.dev = dev
        T = len(f)
        free = torch.cuda.mem_get_info()[0]
        self.B = int(max(16, min(1024, free * 0.4 / (T * 3 * 4 * 8))))

    @torch.no_grad()
    def cast(self, origins, dirs, skip_glass=False, max_dist=np.inf):
        O = torch.as_tensor(np.asarray(origins, np.float32), device=self.dev)
        D = torch.as_tensor(np.asarray(dirs, np.float32), device=self.dev)
        D = D / torch.linalg.norm(D, dim=1, keepdim=True)
        N = len(O)
        dist = torch.full((N,), float("inf"), device=self.dev)
        tri = torch.full((N,), -1, dtype=torch.long, device=self.dev)
        v0, e1, e2 = self.v0[None], self.e1[None], self.e2[None]
        for s in range(0, N, self.B):
            o = O[s:s + self.B, None, :]
            d = D[s:s + self.B, None, :]
            p = torch.cross(d.expand(-1, e2.shape[1], -1), e2.expand(len(o), -1, -1), dim=2)
            det = (e1 * p).sum(-1)
            ok = det.abs() > 1e-10
            inv = 1.0 / torch.where(ok, det, torch.ones_like(det))
            tv = o - v0
            u = (tv * p).sum(-1) * inv
            q = torch.cross(tv, e1.expand(len(o), -1, -1), dim=2)
            vv = (d * q).sum(-1) * inv
            t = (e2 * q).sum(-1) * inv
            ok &= (u >= 0) & (vv >= 0) & (u + vv <= 1) & (t > 1e-6) & (t <= max_dist)
            if skip_glass:
                ok &= ~self.glass[None]
            t = torch.where(ok, t, torch.full_like(t, float("inf")))
            tm, ti = t.min(dim=1)
            dist[s:s + self.B] = tm
            tri[s:s + self.B] = torch.where(torch.isfinite(tm), ti, torch.full_like(ti, -1))
        d = dist.cpu().numpy().astype(float)
        d[~np.isfinite(d)] = np.nan
        return d, tri.cpu().numpy()
