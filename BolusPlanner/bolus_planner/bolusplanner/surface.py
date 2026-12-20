"""Body segmentation and skin-surface extraction from CT."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import measure

from . import meshutil as mu
from .ct_io import CTVolume


@dataclass
class SkinSurface:
    verts: np.ndarray        # (N,3) LPS mm
    faces: np.ndarray        # (M,3)
    normals: np.ndarray      # (N,3) outward, smoothed (used for offsets)
    is_skin: np.ndarray      # (N,) False for artificial caps at the scan border
    h: float
    _tree: object = field(default=None, repr=False)

    @property
    def tree(self):
        if self._tree is None:
            self._tree = cKDTree(self.verts)
        return self._tree


def _ball_edt_dilate(mask, radius_mm, h):
    return ndi.distance_transform_edt(~mask, sampling=h) <= radius_mm


def segment_body(vol: CTVolume, threshold: float = -400.0, remove_couch: bool = True,
                 open_mm: float = 2.5) -> np.ndarray:
    """Boolean mask (filled, couch removed) on the volume's own grid (should be ~isotropic).

    threshold: HU of the air/skin interface (~half way between air and soft tissue)."""
    sp = np.array(vol.spacing)
    if sp.max() / sp.min() > 1.6:
        raise ValueError("segment_body expects a near-isotropic grid; call resample_isotropic first")
    h = float(sp.min())
    m = vol.hu > threshold
    for k in range(m.shape[0]):  # fill per axial slice (lungs, bowel gas, sinuses)
        m[k] = ndi.binary_fill_holes(m[k])
    if remove_couch and open_mm > 0:
        edt = ndi.distance_transform_edt(m, sampling=h)
        core = edt > open_mm
        lab, n = ndi.label(core, structure=np.ones((3, 3, 3)))
        if n == 0:
            return m
        sizes = ndi.sum(core, lab, index=np.arange(1, n + 1))
        core = lab == (1 + int(np.argmax(sizes)))
        m = _ball_edt_dilate(core, open_mm + 0.5 * h, h) & m
    lab, n = ndi.label(m, structure=np.ones((3, 3, 3)))
    if n > 1:
        sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    for k in range(m.shape[0]):
        m[k] = ndi.binary_fill_holes(m[k])
    return m


def extract_skin(vol: CTVolume, body: np.ndarray, level: float = -400.0, smooth_iters: int = 8,
                 progress=None) -> SkinSurface:
    h = float(min(vol.spacing))
    band = 3.0 * h
    d_in = ndi.distance_transform_edt(body, sampling=h)
    d_out = ndi.distance_transform_edt(~body, sampling=h)
    fld = np.clip(vol.hu, -1000.0, 200.0).astype(np.float32)
    fld[d_in > band] = 0.0
    fld[(d_out > band) & ~body] = -1000.0
    fld = ndi.gaussian_filter(fld, 0.6)
    pad = np.pad(fld, 1, constant_values=-1000.0)
    verts, faces, _n, _v = measure.marching_cubes(pad, level=level, spacing=(h, h, h))
    if progress:
        progress(0.5, "meshing skin")
    o = vol.origin_xyz
    verts = np.stack([o[0] + verts[:, 2] - h, o[1] + verts[:, 1] - h, o[2] + verts[:, 0] - h], 1)
    faces = faces.astype(np.int64)

    keep = mu.largest_component(len(verts), faces)
    verts, faces, _ = mu.submesh(verts, faces, keep)
    verts = mu.taubin_smooth(verts, faces, iters=smooth_iters)

    # orient outward: probe just outside along the normal
    vn = mu.vertex_normals(verts, faces)
    idx = np.random.default_rng(0).choice(len(verts), min(2000, len(verts)), replace=False)
    probe = verts[idx] + 1.5 * h * vn[idx]
    kji = vol.world_to_kji(probe)
    inside = ndi.map_coordinates(body.astype(np.float32), kji, order=1, mode="constant", cval=0.0) > 0.5
    if inside.mean() > 0.5:
        faces = faces[:, ::-1].copy()
        vn = -vn

    # normals used for offsets: extra smoothing
    ns = mu.smooth_field(vn, faces, iters=3)
    ns /= np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-9)

    # mark artificial caps where the scan ends
    lo, hi = vol.bounds()
    is_skin = np.ones(len(verts), bool)
    for a in range(3):
        for bound in (lo[a], hi[a]):
            near = np.abs(verts[:, a] - bound) < 1.6 * h
            is_skin &= ~(near & (np.abs(vn[:, a]) > 0.6))
    return SkinSurface(verts, faces, ns, is_skin, h)


def free_thickness(skin: SkinSurface, body: np.ndarray, vol: CTVolume, vert_ids, t_max: float,
                   step: float = 0.5, start: float = 0.75) -> np.ndarray:
    """Distance along the outward normal from each vertex until the ray re-enters the body mask
    (e.g. chin / shoulder / ear); capped at t_max. Prevents self-intersecting offsets."""
    v = skin.verts[vert_ids]
    n = skin.normals[vert_ids]
    s = np.arange(start, t_max + step, step)
    free = np.full(len(v), t_max, float)
    bf = body.astype(np.float32)
    hit_any = np.zeros(len(v), bool)
    for si in s:
        p = v + si * n
        val = ndi.map_coordinates(bf, vol.world_to_kji(p), order=1, mode="constant", cval=0.0)
        newly = (val > 0.5) & ~hit_any
        free[newly] = max(si - step, 0.0)
        hit_any |= newly
    return free
