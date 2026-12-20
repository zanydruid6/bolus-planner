"""Ray tracing: radiological depth through CT and exact path length through a closed mesh."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import meshutil as mu


def rad_depth_points(red, origin_xyz, spacing_xyz, src, pts, ds: float = 1.0, max_samples: float = 3e6):
    """Radiological depth (mm of unit-density water) along the straight line source -> point.

    red: (nz,ny,nx) relative electron density. Midpoint rule with trilinear sampling, restricted
    to the part of the ray inside the volume box."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    src = np.asarray(src, float)
    origin_xyz = np.asarray(origin_xyz, float)
    spacing_xyz = np.asarray(spacing_xyz, float)
    n = len(pts)
    if n == 0:
        return np.zeros(0)
    d = pts - src
    L = np.linalg.norm(d, axis=1)
    L_safe = np.where(L == 0, 1.0, L)
    dirn = d / L_safe[:, None]
    dirn = np.where(np.abs(dirn) < 1e-12, 1e-12, dirn)
    shape_xyz = np.array([red.shape[2], red.shape[1], red.shape[0]], float)
    lo = origin_xyz - 0.5 * spacing_xyz
    hi = lo + shape_xyz * spacing_xyz
    t1 = (lo - src) / dirn
    t2 = (hi - src) / dirn
    tnear = np.minimum(t1, t2).max(1)
    tfar = np.maximum(t1, t2).min(1)
    t0 = np.clip(tnear, 0.0, L)
    t1c = np.clip(tfar, 0.0, L)
    path = np.maximum(t1c - t0, 0.0)
    out = np.zeros(n)
    active = path > 1e-9
    if not active.any():
        return out
    N = int(max(1, np.ceil(path[active].max() / ds)))
    idx_all = np.nonzero(active)[0]
    chunk = max(1, int(max_samples // N))
    s_frac = (np.arange(N) + 0.5)[None, :]
    for c in range(0, len(idx_all), chunk):
        ii = idx_all[c:c + chunk]
        step = path[ii] / N
        s = t0[ii][:, None] + s_frac * step[:, None]                   # (M,N)
        pos = src + dirn[ii][:, None, :] * s[..., None]                # (M,N,3)
        kji = ((pos - origin_xyz) / spacing_xyz)[..., ::-1].reshape(-1, 3).T
        vals = ndi.map_coordinates(red, kji, order=1, mode="constant", cval=0.0)
        out[ii] = vals.reshape(len(ii), N).sum(1) * step
    return out


class MeshTracer:
    """Exact ray / closed-triangle-mesh intersections for rays from one common point `src`.

    Triangles are binned in the (magnified) beam's-eye view so a query ray only tests the few
    triangles overlapping its pixel. Works for a closed, outward-oriented mesh."""

    def __init__(self, verts, faces, src, axis, u, v, sad: float, pitch: float = 2.0):
        self.verts = np.asarray(verts, float)
        self.faces = np.asarray(faces, np.int64)
        self.src, self.axis, self.u, self.v = (np.asarray(x, float) for x in (src, axis, u, v))
        self.sad, self.pitch = float(sad), float(pitch)
        self.fn = mu.face_normals(self.verts, self.faces)
        pu, pv, z = self._proj(self.verts)
        f = self.faces
        valid = (z[f] > 1e-3).all(1)
        fu, fv = pu[f], pv[f]
        self.iu0 = np.floor(fu.min(1) / pitch).astype(np.int64)
        iu1 = np.floor(fu.max(1) / pitch).astype(np.int64)
        self.iv0 = np.floor(fv.min(1) / pitch).astype(np.int64)
        iv1 = np.floor(fv.max(1) / pitch).astype(np.int64)
        self.umin = int(self.iu0[valid].min()) if valid.any() else 0
        self.vmin = int(self.iv0[valid].min()) if valid.any() else 0
        nu = int(iu1[valid].max() - self.umin + 1) if valid.any() else 1
        nv = int(iv1[valid].max() - self.vmin + 1) if valid.any() else 1
        self.nu, self.nv = nu, nv
        wu = np.where(valid, iu1 - self.iu0 + 1, 0)
        wv = np.where(valid, iv1 - self.iv0 + 1, 0)
        cnt = wu * wv
        tri = np.repeat(np.arange(len(f)), cnt)
        local = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        wu_r = wu[tri]
        bu = self.iu0[tri] - self.umin + (local % wu_r)
        bv = self.iv0[tri] - self.vmin + (local // wu_r)
        bins = bv * nu + bu
        order = np.argsort(bins, kind="stable")
        self.tri_sorted = tri[order]
        counts = np.bincount(bins, minlength=nu * nv)
        self.indptr = np.concatenate([[0], np.cumsum(counts)])

    def _proj(self, pts):
        r = pts - self.src
        z = r @ self.axis
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        mag = self.sad / zs
        return (r @ self.u) * mag, (r @ self.v) * mag, z

    def crossings(self, pts, chunk: int = 200000):
        """For rays src -> pts return arrays (ray_index, t, sign, L) of all mesh crossings with
        0 < t (distance from src). sign=+1 entering the solid, -1 leaving. L = |pts - src|."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        d = pts - self.src
        L = np.linalg.norm(d, axis=1)
        out_r, out_t, out_s = [], [], []
        for c0 in range(0, len(pts), chunk):
            sl = slice(c0, c0 + chunk)
            P = pts[sl]
            dd = d[sl]
            LL = np.where(L[sl] == 0, 1.0, L[sl])
            dirn = dd / LL[:, None]
            pu, pv, z = self._proj(P)
            bu = np.floor(pu / self.pitch).astype(np.int64) - self.umin
            bv = np.floor(pv / self.pitch).astype(np.int64) - self.vmin
            ok = (bu >= 0) & (bu < self.nu) & (bv >= 0) & (bv < self.nv) & (z > 0)
            b = np.where(ok, bv * self.nu + bu, 0)
            cnt = np.where(ok, self.indptr[b + 1] - self.indptr[b], 0)
            ray = np.repeat(np.arange(len(P)), cnt)
            if len(ray) == 0:
                continue
            off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            tri = self.tri_sorted[np.repeat(self.indptr[b], cnt) + off]
            fa = self.faces[tri]
            v0 = self.verts[fa[:, 0]]
            e1 = self.verts[fa[:, 1]] - v0
            e2 = self.verts[fa[:, 2]] - v0
            D = dirn[ray]
            pvec = np.cross(D, e2)
            det = np.einsum("ij,ij->i", e1, pvec)
            good = np.abs(det) > 1e-12
            inv = np.where(good, 1.0 / np.where(good, det, 1.0), 0.0)
            tvec = self.src - v0
            uu = np.einsum("ij,ij->i", tvec, pvec) * inv
            qvec = np.cross(tvec, e1)
            vv = np.einsum("ij,ij->i", D, qvec) * inv
            tt = np.einsum("ij,ij->i", e2, qvec) * inv
            eps = 1e-7
            hit = good & (uu >= -eps) & (vv >= -eps) & (uu + vv <= 1 + eps) & (tt > 1e-6)
            sign = np.where(np.einsum("ij,ij->i", self.fn[tri], D) < 0, 1, -1)
            out_r.append(ray[hit] + c0)
            out_t.append(tt[hit])
            out_s.append(sign[hit])
        if not out_r:
            return np.zeros(0, int), np.zeros(0), np.zeros(0, int), L
        r, t, s = np.concatenate(out_r), np.concatenate(out_t), np.concatenate(out_s)
        # drop duplicate hits on shared edges
        o = np.lexsort((t, r))
        r, t, s = r[o], t[o], s[o]
        dup = np.concatenate([[False], (r[1:] == r[:-1]) & (np.abs(t[1:] - t[:-1]) < 1e-4) & (s[1:] == s[:-1])])
        return r[~dup], t[~dup], s[~dup], L

    def path_inside(self, pts):
        """Length (mm) of each ray src->pt that lies inside the solid, plus winding (1 if the
        point itself is inside the solid)."""
        r, t, s, L = self.crossings(pts)
        n = len(np.asarray(pts).reshape(-1, 3))
        path = np.zeros(n)
        wind = np.zeros(n)
        if len(r):
            before = t < L[r]
            np.add.at(path, r[before], s[before] * (L[r[before]] - t[before]))
            np.add.at(wind, r[before], s[before])
        return np.maximum(path, 0.0), wind
