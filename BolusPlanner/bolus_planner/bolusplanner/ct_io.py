"""CT volume loading (DICOM series, NIfTI) into a canonical LPS-aligned grid.

Canonical grid: array index order (k, j, i) == (z, y, x); world = origin + (i*dx, j*dy, k*dz) in
DICOM LPS millimetres, with +x = patient left, +y = posterior, +z = superior.  Any axis-aligned
acquisition orientation (flipped rows, reversed slice order, ...) is reoriented *exactly* by flips
and transposes (no interpolation); oblique / gantry-tilted data is resampled.
"""
from __future__ import annotations

import hashlib
import os
import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy import ndimage as ndi

AIR_HU = -1000.0


@dataclass
class CTVolume:
    hu: np.ndarray                      # (nz, ny, nx) float32
    spacing: tuple                      # (dz, dy, dx) mm
    origin: tuple                       # (x0, y0, z0) LPS mm, centre of voxel [0, 0, 0]
    patient_position: str = "HFS"
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.hu.shape

    @property
    def spacing_xyz(self):
        return np.array([self.spacing[2], self.spacing[1], self.spacing[0]], float)

    @property
    def origin_xyz(self):
        return np.asarray(self.origin, float)

    def world_to_kji(self, pts):
        """(N,3) LPS mm -> (3,N) float indices ordered (k, j, i) for scipy map_coordinates."""
        p = (np.asarray(pts, float) - self.origin_xyz) / self.spacing_xyz
        return p[..., ::-1].reshape(-1, 3).T

    def kji_to_world(self, kji):
        a = np.asarray(kji, float).reshape(3, -1).T[:, ::-1]
        return self.origin_xyz + a * self.spacing_xyz

    def bounds(self):
        """(lo, hi) LPS mm of the outer voxel faces."""
        n = np.array([self.shape[2], self.shape[1], self.shape[0]], float)
        lo = self.origin_xyz - 0.5 * self.spacing_xyz
        return lo, lo + n * self.spacing_xyz

    def axis_coords(self):
        """1D world coordinates of voxel centres along x, y, z."""
        o, s = self.origin_xyz, self.spacing_xyz
        return (o[0] + s[0] * np.arange(self.shape[2]),
                o[1] + s[1] * np.arange(self.shape[1]),
                o[2] + s[2] * np.arange(self.shape[0]))

    def describe(self):
        nz, ny, nx = self.shape
        dz, dy, dx = self.spacing
        return (f"{nx}x{ny}x{nz} voxels, {dx:.2f}x{dy:.2f}x{dz:.2f} mm, "
                f"{self.patient_position}")


# --------------------------------------------------------------------------------------
# Reorientation
# --------------------------------------------------------------------------------------
def reorient_to_lps(data_kji: np.ndarray, M: np.ndarray, t: np.ndarray, progress=None):
    """Bring data (axes k, j, i) whose voxel (i, j, k) sits at world = t + M @ [i, j, k] into the
    canonical LPS-aligned grid. Returns (hu(z,y,x), spacing(dz,dy,dx), origin(x,y,z), resampled)."""
    M = np.asarray(M, float)
    t = np.asarray(t, float)
    names = ("i", "j", "k")
    nvox = {"k": data_kji.shape[0], "j": data_kji.shape[1], "i": data_kji.shape[2]}
    assign, aligned = {}, True
    for a, name in enumerate(names):
        col = M[:, a]
        L = float(np.linalg.norm(col))
        w = int(np.argmax(np.abs(col)))
        if abs(col[w]) / L < 0.9995:  # > ~1.8 deg off an axis -> oblique
            aligned = False
        assign[name] = (w, 1.0 if col[w] >= 0 else -1.0, L)
    if aligned and sorted(v[0] for v in assign.values()) == [0, 1, 2]:
        pos = {"k": 0, "j": 1, "i": 2}
        order = [n for w in (2, 1, 0) for n, v in assign.items() if v[0] == w]
        arr = np.transpose(data_kji, [pos[n] for n in order])
        for ax_out, n in enumerate(order):
            if assign[n][1] < 0:
                arr = np.flip(arr, axis=ax_out)
        ijk0 = np.array([(nvox[n] - 1) if assign[n][1] < 0 else 0 for n in names], float)
        origin = t + M @ ijk0
        spacing = tuple(assign[n][2] for n in order)  # (dz, dy, dx)
        return np.ascontiguousarray(arr, dtype=np.float32), spacing, tuple(origin), False

    # ---- oblique: resample onto an LPS-aligned grid -------------------------------------
    Li = [np.linalg.norm(M[:, a]) for a in range(3)]
    dx = dy = float(min(Li[0], Li[1]))
    dz = float(Li[2])
    ni, nj, nk = nvox["i"], nvox["j"], nvox["k"]
    corners = np.array([[i, j, k] for i in (-0.5, ni - 0.5) for j in (-0.5, nj - 0.5)
                        for k in (-0.5, nk - 0.5)], float)
    cw = t + corners @ M.T
    lo, hi = cw.min(0), cw.max(0)
    shape_xyz = np.maximum(np.ceil((hi - lo) / np.array([dx, dy, dz])).astype(int), 1)
    origin = lo + 0.5 * np.array([dx, dy, dz])
    out = np.full((shape_xyz[2], shape_xyz[1], shape_xyz[0]), AIR_HU, np.float32)
    Minv = np.linalg.inv(M)
    xs = origin[0] + dx * np.arange(shape_xyz[0])
    ys = origin[1] + dy * np.arange(shape_xyz[1])
    X, Y = np.meshgrid(xs, ys)
    for kz in range(shape_xyz[2]):
        w = np.stack([X.ravel(), Y.ravel(), np.full(X.size, origin[2] + dz * kz)], 1)
        ijk = (w - t) @ Minv.T
        out[kz] = ndi.map_coordinates(data_kji, ijk[:, ::-1].T, order=1, mode="constant",
                                      cval=AIR_HU).reshape(X.shape)
        if progress and kz % 20 == 0:
            progress(kz / shape_xyz[2], "resampling oblique volume")
    return out, (dz, dy, dx), tuple(origin), True


# --------------------------------------------------------------------------------------
# DICOM
# --------------------------------------------------------------------------------------
@dataclass
class SeriesInfo:
    uid: str
    description: str
    files: list
    modality: str
    rows: int
    cols: int
    patient_position: str
    thickness: Optional[float]

    def label(self):
        return f"{self.description or 'series'} - {len(self.files)} slice(s) {self.cols}x{self.rows}"


def _list_files(path: str, recursive: bool = True, limit: int = 20000):
    if os.path.isfile(path):
        return [path]
    out = []
    for root, _dirs, names in os.walk(path):
        for n in sorted(names):
            out.append(os.path.join(root, n))
            if len(out) >= limit:
                return out
        if not recursive:
            break
    return out


def scan_dicom_folder(path: str, recursive: bool = True) -> list:
    """Find CT image series under `path` (header-only scan)."""
    import pydicom

    groups = {}
    for f in _list_files(path, recursive):
        if os.path.getsize(f) < 256:
            continue
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=[
                "Modality", "SeriesInstanceUID", "SeriesDescription", "Rows", "Columns",
                "PatientPosition", "SliceThickness", "ImagePositionPatient", "NumberOfFrames"])
        except Exception:
            continue
        if getattr(ds, "Modality", None) != "CT" or "ImagePositionPatient" not in ds:
            continue
        if int(getattr(ds, "NumberOfFrames", 1) or 1) > 1:
            continue  # Enhanced multi-frame CT is not supported
        uid = str(getattr(ds, "SeriesInstanceUID", "?"))
        g = groups.setdefault(uid, dict(files=[], ds=ds))
        g["files"].append(f)
    out = []
    for uid, g in groups.items():
        ds = g["ds"]
        th = getattr(ds, "SliceThickness", None)
        out.append(SeriesInfo(uid, str(getattr(ds, "SeriesDescription", "")), sorted(g["files"]), "CT",
                              int(ds.Rows), int(ds.Columns), str(getattr(ds, "PatientPosition", "") or "HFS"),
                              float(th) if th not in (None, "") else None))
    out.sort(key=lambda s: -len(s.files))
    return out


def load_dicom_series(source, progress: Optional[Callable] = None) -> CTVolume:
    """Load a CT series. `source` = SeriesInfo | folder path | single file | list of files."""
    import pydicom

    if isinstance(source, SeriesInfo):
        files = list(source.files)
    elif isinstance(source, (list, tuple)):
        files = list(source)
    elif os.path.isdir(source):
        series = scan_dicom_folder(source)
        if not series:
            raise ValueError(f"No readable single-frame CT DICOM images found in {source}")
        files = series[0].files
    else:
        files = [source]

    warnings_list = []
    slices = []
    for n, f in enumerate(files):
        ds = pydicom.dcmread(f)
        try:
            px = ds.pixel_array
        except RuntimeError as e:  # missing decompression plugin
            raise RuntimeError(f"Cannot decode pixel data of {os.path.basename(f)}: {e}\n"
                               "Install 'pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg'.") from e
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        icpt = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        slices.append((ds, px.astype(np.float32) * slope + icpt))
        if progress:
            progress((n + 1) / len(files), f"reading slice {n + 1}/{len(files)}")

    ds0 = slices[0][0]
    rows, cols = slices[0][1].shape
    if any(s[1].shape != (rows, cols) for s in slices):
        raise ValueError("Slices in the series have different matrix sizes.")
    iop = np.array([float(x) for x in getattr(ds0, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0])])
    rdir, cdir = iop[:3], iop[3:]
    ndir = np.cross(rdir, cdir)
    ndir /= np.linalg.norm(ndir)
    ps = [float(x) for x in ds0.PixelSpacing]
    dy, dx = ps[0], ps[1]

    ipp = np.array([[float(x) for x in s[0].ImagePositionPatient] for s in slices])
    pos = ipp @ ndir
    order = np.argsort(pos)
    pos, ipp = pos[order], ipp[order]
    data = np.stack([slices[o][1] for o in order])
    keep = np.concatenate([[True], np.diff(pos) > 0.01])  # drop duplicate positions
    if not keep.all():
        warnings_list.append(f"{(~keep).sum()} duplicate slice position(s) dropped")
    pos, ipp, data = pos[keep], ipp[keep], data[keep]

    nz = len(pos)
    if nz > 1:
        diffs = np.diff(pos)
        dz = float(np.median(diffs))
        if (diffs.max() - diffs.min()) > max(0.02 * dz, 0.05):
            warnings_list.append(
                f"non-uniform slice spacing ({diffs.min():.2f}-{diffs.max():.2f} mm): "
                f"resampled to {dz:.2f} mm")
            newpos = np.arange(pos[0], pos[-1] + 0.5 * dz, dz)
            hi = np.clip(np.searchsorted(pos, newpos), 1, nz - 1)
            lo = hi - 1
            w = ((newpos - pos[lo]) / (pos[hi] - pos[lo]))[:, None, None].clip(0, 1)
            data = (data[lo] * (1 - w) + data[hi] * w).astype(np.float32)
            ipp = ipp[0] + (newpos - pos[0])[:, None] * ndir
            nz = len(newpos)
    else:
        th = getattr(ds0, "SliceThickness", None)
        dz = float(th) if th not in (None, "") else 1.0
        warnings_list.append("single slice: no 3-D information (use 'extrude' for demos only)")

    # Padding / out-of-FOV values (e.g. -2048, -3024) -> air
    data = np.clip(data, AIR_HU, None)

    M = np.stack([dx * rdir, dy * cdir, dz * ndir], axis=1)
    hu, spacing, origin, resampled = reorient_to_lps(data, M, ipp[0], progress)
    if resampled:
        warnings_list.append("oblique / tilted acquisition: resampled onto an LPS-aligned grid")

    pp = str(getattr(ds0, "PatientPosition", "") or "")
    if pp not in ("HFS", "HFP", "FFS", "FFP"):
        warnings_list.append(f"PatientPosition '{pp}' not recognised: assuming HFS")
        pp = "HFS"
    pid = str(getattr(ds0, "PatientID", "") or "")
    meta = dict(
        source="dicom", n_slices=int(nz), kvp=getattr(ds0, "KVP", None),
        kernel=str(getattr(ds0, "ConvolutionKernel", "") or ""),
        series_description=str(getattr(ds0, "SeriesDescription", "") or ""),
        patient_hash=hashlib.sha256(pid.encode()).hexdigest()[:8] if pid else "",
        synthetic=bool(str(getattr(ds0, "PatientName", "")).startswith("SYNTHETIC")),
        warnings=warnings_list)
    return CTVolume(hu, spacing, origin, pp, meta)


# --------------------------------------------------------------------------------------
# NIfTI
# --------------------------------------------------------------------------------------
def load_nifti(path: str, hu_offset: float = 0.0) -> CTVolume:
    import nibabel as nib

    img = nib.load(path)
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError("NIfTI must be a 3-D volume")
    data = data + hu_offset
    A = img.affine  # voxel (i,j,k) -> RAS mm
    flip = np.diag([-1.0, -1.0, 1.0])  # RAS -> LPS
    M = flip @ A[:3, :3]
    t = flip @ A[:3, 3]
    data_kji = np.transpose(data, (2, 1, 0))  # (i,j,k) -> (k,j,i)
    data_kji = np.clip(data_kji, AIR_HU, None)
    hu, spacing, origin, resampled = reorient_to_lps(data_kji, M, t)
    warns = []
    if np.percentile(data, 1) > 100:
        warns.append("NIfTI values look offset (no air at ~-1000): check 'HU offset' (e.g. -1024)")
    if resampled:
        warns.append("oblique NIfTI: resampled onto an LPS-aligned grid")
    meta = dict(source="nifti", n_slices=hu.shape[0], warnings=warns, synthetic=False,
                patient_hash="", kvp=None, kernel="", series_description=os.path.basename(path))
    return CTVolume(hu, spacing, origin, "HFS", meta)


def load_volume(path: str, progress=None, hu_offset: float = 0.0) -> CTVolume:
    p = str(path)
    if os.path.isdir(p):
        return load_dicom_series(p, progress)
    low = p.lower()
    if low.endswith((".nii", ".nii.gz")):
        return load_nifti(p, hu_offset)
    return load_dicom_series(p, progress)


# --------------------------------------------------------------------------------------
# Working-resolution helpers
# --------------------------------------------------------------------------------------
def resample_isotropic(vol: CTVolume, h: float) -> CTVolume:
    """Resample onto an isotropic grid of spacing h (mm), keeping the same outer bounds."""
    lo, hi = vol.bounds()
    n_new = np.maximum(np.ceil((hi - lo) / h - 1e-6).astype(int), 1)  # (x,y,z)
    new_origin = lo + 0.5 * h
    sp = vol.spacing_xyz
    scale = np.array([h / sp[2], h / sp[1], h / sp[0]])  # (z,y,x)
    src = vol.hu
    sig = [0.3 * (s - 1.0) if s > 1.0 else 0.0 for s in scale]
    if any(s > 0 for s in sig):
        src = ndi.gaussian_filter(src, sig, mode="nearest")
    offset = ((new_origin - vol.origin_xyz) / sp)[::-1]
    out = ndi.affine_transform(src, np.diag(scale), offset=offset,
                               output_shape=(n_new[2], n_new[1], n_new[0]), order=1,
                               mode="constant", cval=AIR_HU).astype(np.float32)
    meta = dict(vol.meta)
    return CTVolume(out, (h, h, h), tuple(new_origin), vol.patient_position, meta)


def extrude_slices(vol: CTVolume, total_z_mm: float) -> CTVolume:
    """DEMO ONLY: replicate a thin stack of real slices along z (prismatic)."""
    nz = vol.shape[0]
    dz = vol.spacing[0]
    n_new = max(int(round(total_z_mm / dz)), nz)
    reps = int(np.ceil(n_new / nz))
    hu = np.concatenate([vol.hu] * reps, axis=0)[:n_new]
    z0 = vol.origin[2] - 0.5 * (n_new - nz) * dz
    meta = dict(vol.meta)
    meta["extruded"] = True
    meta["synthetic"] = False
    meta.setdefault("warnings", []).append(
        f"EXTRUDED from {nz} real slice(s) to {n_new * dz:.0f} mm - demonstration geometry only, "
        "not a real 3-D patient scan")
    return CTVolume(hu, vol.spacing, (vol.origin[0], vol.origin[1], z0), vol.patient_position, meta)
