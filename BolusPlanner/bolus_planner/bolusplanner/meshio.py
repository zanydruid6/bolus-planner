"""Watertight bolus solid construction, quality checks and STL export."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import meshutil as mu


def bridge_outer(verts, faces, normals, t, crease):
    """Outer-surface positions. Vertices flagged `crease` take the harmonic (Laplace) interpolation of
    the outer positions of their un-flagged neighbours, so the outer surface bridges narrow skin
    creases instead of folding into the opposite wall. Returns (outer, t_eff)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    outer = verts + normals * t[:, None]
    if crease is None or not crease.any() or crease.all():
        return outer, np.linalg.norm(outer - verts, axis=1)
    A = mu.adjacency(len(verts), faces)
    deg = np.asarray(A.sum(1)).ravel()
    L = (sp.diags(deg) - A).tocsr()
    f = np.nonzero(crease)[0]
    u = np.nonzero(~crease)[0]
    Lff = L[f][:, f].tocsc()
    # flagged vertices whose connected group has no un-flagged neighbour would make Lff singular
    rhs = -(L[f][:, u] @ outer[u])
    try:
        sol = spsolve(Lff + 1e-9 * sp.eye(len(f)), rhs)
        outer = outer.copy()
        outer[f] = sol
    except Exception:
        pass
    return outer, np.linalg.norm(outer - verts, axis=1)


def build_solid(verts, faces, normals, t, t_edge: float = 1.0, crease=None):
    """Skin patch + thickness field -> closed, outward-oriented solid.

    inner surface = skin patch, outer surface = skin + t * normal, border walls join them.
    Parts thinner than t_edge are trimmed. Returns (verts, faces, info)."""
    outer_all, t = bridge_outer(verts, faces, normals, t, crease)
    keep_v = t >= t_edge
    fmask = keep_v[faces].all(1)
    if not fmask.any():
        raise ValueError("Optimised bolus is thinner than the minimum printable thickness everywhere.")
    for _ in range(20):  # remove pinch points (vertices shared by two boundary loops)
        f = faces[fmask]
        be = mu.boundary_edges(f)
        if len(be) == 0:
            break
        cnt = np.bincount(be.ravel(), minlength=len(verts))
        bad = cnt > 2
        if not bad.any():
            break
        fmask &= ~bad[faces].any(1)
    from scipy.sparse import csgraph
    _, labs = csgraph.connected_components(mu.adjacency(len(verts), faces[fmask]), directed=False)
    n_islands = len(np.unique(labs[np.unique(faces[fmask])]))
    area_all = mu.area_weights(verts, faces[fmask]).sum()
    lc = mu.largest_component(len(verts), faces[fmask])
    idx = np.nonzero(fmask)[0]
    fm2 = np.zeros(len(faces), bool)
    fm2[idx[lc]] = True
    v, f, used = mu.submesh(verts, faces, fm2)
    tt = t[used]
    nV = len(v)
    outer = outer_all[used]
    allv = np.concatenate([outer, v])
    be = mu.boundary_edges(f)
    a, b = be[:, 0], be[:, 1]
    walls = np.concatenate([np.stack([b, a, a + nV], 1), np.stack([a + nV, b + nV, b], 1)])
    allf = np.concatenate([f, f[:, ::-1] + nV, walls])
    area_kept = mu.area_weights(v, f).sum()
    info = dict(used=used, t=tt, t_eff_full=t, n_inner=nV, n_outer_faces=int(len(f)), islands_dropped=int(n_islands - 1),
                area_dropped_cm2=float((area_all - area_kept) / 100.0))
    return allv, allf.astype(np.int64), info


def signed_volume(verts, faces):
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def surface_area(verts, faces):
    return float(0.5 * np.linalg.norm(mu.face_normals(verts, faces, normalize=False), axis=1).sum())


def check_solid(verts, faces, info=None):
    """Printability / integrity checks. Returns dict (all numbers in mm / mm3)."""
    import trimesh
    m = trimesh.Trimesh(verts, faces, process=False)
    out = dict(
        watertight=bool(m.is_watertight),
        winding_consistent=bool(m.is_winding_consistent),
        volume_mm3=signed_volume(verts, faces),
        n_faces=int(len(faces)),
    )
    out["ok"] = out["watertight"] and out["winding_consistent"] and out["volume_mm3"] > 0
    if info is not None:
        n = info["n_inner"]
        t = info["t"]
        out["t_min"], out["t_mean"], out["t_max"] = float(t.min()), float(t.mean()), float(t.max())
        # fold-over of the offset surface (concave regions with radius < thickness): the outer
        # vertex must be at ~t from the skin, not closer to another part of the skin.
        tree = cKDTree(verts[n:])
        d, _ = tree.query(verts[:n])
        frac = float(np.mean(d < 0.8 * t))
        out["offset_foldover_fraction"] = frac
        out["islands_dropped"] = info["islands_dropped"]
        out["area_dropped_cm2"] = info["area_dropped_cm2"]
        out["sliver_dropped"] = info["islands_dropped"] > 0 and info["area_dropped_cm2"] < 0.1
        out["ok"] = out["ok"] and (info["islands_dropped"] == 0 or out["sliver_dropped"]) and frac < 0.02
    return out


def print_oriented(verts, faces, info):
    """Rotate so the mean outer-surface normal points +Z (outer face up, skin side down) and the
    part sits on z=0, convenient for slicers. Returns (verts, faces)."""
    fn = mu.face_normals(verts, faces[: info["n_outer_faces"]], normalize=False)
    m = fn.sum(0)
    z = m / max(np.linalg.norm(m), 1e-9)
    x = np.cross([0.0, 1.0, 0.0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross([1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    w = verts @ R.T
    w -= w.min(0)
    return w, faces


def export_stl(path: str, verts, faces, binary: bool = True):
    import trimesh
    m = trimesh.Trimesh(np.asarray(verts, float), np.asarray(faces, np.int64), process=False)
    m.export(path, file_type="stl" if binary else "stl_ascii")
    return path
