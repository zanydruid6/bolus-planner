"""High-level workflow: prepare CT -> design bolus -> exact re-evaluation -> export."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np
from scipy import ndimage as ndi

from . import __version__, DISCLAIMER
from .calibration import Calibration, mass_density
from .ct_io import CTVolume, resample_isotropic
from .dosemodel import PlanContext
from .geometry import Beam, beam_frame
from .meshio import build_solid, check_solid, export_stl, print_oriented, signed_volume
from .optimize import (DesignParams, DesignProblem, build_problem, solve, surrogate_dose,
                       uniform_thickness, refine_path_factors)
from .raytrace import MeshTracer
from .surface import SkinSurface, extract_skin, segment_body


@dataclass
class PreparedCase:
    vol: CTVolume              # isotropic working volume
    body: np.ndarray
    skin: SkinSurface
    red: np.ndarray
    calib: Calibration
    patient_position: str
    meta: dict = field(default_factory=dict)


@dataclass
class Design:
    pb: DesignProblem
    t: np.ndarray
    history: list
    verts: np.ndarray           # solid
    faces: np.ndarray
    info: dict
    quality: dict
    evaluation: dict
    params: DesignParams
    beams: List[Beam]
    iso: np.ndarray
    norm_point: np.ndarray


def prepare_case(vol: CTVolume, calib: Optional[Calibration] = None, h: float = 2.0,
                 threshold: float = -400.0, remove_couch: bool = True,
                 progress: Optional[Callable] = None) -> PreparedCase:
    calib = calib or Calibration()
    h = float(max(h, 0.5))
    work = resample_isotropic(vol, h)
    if progress:
        progress(0.2, "segmenting body")
    body = segment_body(work, threshold, remove_couch)
    if body.sum() == 0:
        raise ValueError("Body segmentation is empty: check HU values / threshold.")
    if progress:
        progress(0.5, "extracting skin surface")
    skin = extract_skin(work, body, level=threshold)
    red = calib.to_red(work.hu)
    meta = dict(vol.meta)
    meta.update(h=h, threshold=threshold, calibration=calib.name)
    return PreparedCase(work, body, skin, red, calib, work.patient_position, meta)


def point_below_skin(case: PreparedCase, beam: Beam, aim, depth_mm: float) -> np.ndarray:
    """Point `depth_mm` below the skin entry along the beam axis through `aim` (LPS mm).

    The ray is traced from far outside towards `aim`; the first sample above the body mask is the
    skin entry. Use it to put the isocentre / normalisation point at a superficial target depth."""
    aim = np.asarray(aim, float)
    fr = beam_frame(beam, aim, case.patient_position)
    s = np.arange(0.0, 2.0 * fr.sad, 0.5)
    pos = fr.src[None] + s[:, None] * fr.axis[None]
    inside = ndi.map_coordinates(case.body.astype(np.float32), case.vol.world_to_kji(pos), order=1,
                                 mode="constant", cval=0.0) > 0.5
    hit = np.nonzero(inside)[0]
    if len(hit) == 0:
        raise ValueError("The beam axis through this point does not intersect the patient.")
    return fr.src + (s[hit[0]] + depth_mm) * fr.axis


def make_context(case: PreparedCase, beams, iso, norm_point=None, ds: float = 1.0) -> PlanContext:
    iso = np.asarray(iso, float)
    return PlanContext(case.red, case.vol.origin_xyz, case.vol.spacing_xyz, list(beams), iso,
                       case.patient_position, iso if norm_point is None else np.asarray(norm_point, float), ds)


def _eval_points(pb: DesignProblem):
    """All target points (n*K, 3) for the exact evaluation, with weights."""
    n, K = pb.target_pts.shape[:2]
    return pb.target_pts.reshape(-1, 3), np.repeat(pb.infield, K)


def evaluate_design(pb: DesignProblem, verts, faces, info, t_full: np.ndarray, rho: float):
    """Exact (ray-traced through the real mesh) dose at the target layer, vs. no bolus and a
    uniform bolus. t_full is the per-vertex thickness of the patch (before trimming)."""
    ctx = pb.ctx
    pts, infield = _eval_points(pb)
    p = pb.params
    # evaluate inside the field, excluding the penumbra (aperture < 0.97, ~3 mm inside the field edge), where no bolus can help
    w = np.repeat(pb.Aeff >= 0.97, pb.target_pts.shape[1])

    def stats(D):
        D = D[w]
        if D.size == 0:
            return {}
        return dict(mean=float(D.mean()), min=float(D.min()), max=float(D.max()),
                    p5=float(np.percentile(D, 5)), p95=float(np.percentile(D, 95)),
                    frac_in_range=float(np.mean((D >= p.dose_min_pct) & (D <= p.dose_max_pct))),
                    frac_under=float(np.mean(D < p.dose_min_pct)),
                    frac_over=float(np.mean(D > p.dose_max_pct)), n=int(D.size),
                    rms_violation=float(np.sqrt(np.mean(np.maximum(p.dose_min_pct - D, 0) ** 2
                                                        + np.maximum(D - p.dose_max_pct, 0) ** 2))))

    out = {}
    ref_open = ctx.reference(None)
    renorm = bool(p.renormalise)
    ref_of = (lambda bol: None) if renorm else (lambda bol: ref_open)
    D0 = ctx.dose_pct(pts, None)
    out["no_bolus"] = stats(D0)
    Dd = ctx.dose_pct(pts, (verts, faces), rho, ref=ref_of(1))
    out["norm_point_dose_pct"] = float(100.0 * ctx.reference((verts, faces), rho) / ref_open)
    out["optimised"] = stats(Dd)
    # uniform comparison on the same patch
    tu = uniform_thickness(pb, p.uniform_compare_mm)
    uv, uf, uinfo = build_solid(pb.verts, pb.faces, pb.normals, tu, min(p.t_edge_mm, p.uniform_compare_mm), pb.crease)
    Du = ctx.dose_pct(pts, (uv, uf), rho, ref=ref_of(1))
    out["uniform"] = stats(Du)
    out["uniform"]["thickness_mm"] = p.uniform_compare_mm
    out["uniform"]["volume_cm3"] = signed_volume(uv, uf) / 1000.0
    ok_pts = w & ~np.repeat(pb.crease, pb.target_pts.shape[1])
    out["surrogate_error"] = float(np.abs(surrogate_dose(pb, t_full).reshape(-1)[ok_pts] - Dd[ok_pts]).mean())
    # central-axis depth dose for each beam with and without the bolus
    ca = []
    for b, (beam, fr) in enumerate(zip(ctx.beams, ctx.frames)):
        ds_ = np.arange(0, 60.1, 2.0)  # mm along axis from the skin entry
        entry = pb.ctx.iso.copy()
        # walk along the axis from the source until density > 0.3
        s_ = np.arange(0, 2 * fr.sad, 1.0)
        pos = fr.src[None] + s_[:, None] * fr.axis[None]
        kji = ((pos - ctx.origin_xyz) / ctx.spacing_xyz)[:, ::-1].T
        r = ndi.map_coordinates(ctx.red, kji, order=1, mode="constant", cval=0.0)
        hit = np.nonzero(r > 0.3)[0]
        if len(hit) == 0:
            continue
        e = fr.src + s_[hit[0]] * fr.axis
        pts_ = e[None] + ds_[:, None] * fr.axis[None]
        ca.append(dict(beam=beam.name, depth_mm=ds_.tolist(),
                       no_bolus=ctx.dose_pct(pts_, None, per_beam=True)[1][b].tolist(),
                       bolus=ctx.dose_pct(pts_, (verts, faces), rho, per_beam=True, ref=ref_of(1))[1][b].tolist()))
    out["central_axis"] = ca
    out["_D_pts"] = (pts, Dd, D0)
    return out


def run_design(case: PreparedCase, beams, iso, norm_point, params: DesignParams,
               progress: Optional[Callable] = None) -> Design:
    ctx = make_context(case, beams, iso, norm_point)
    pb = build_problem(ctx, case.vol, case.body, case.skin, params, progress)
    if progress:
        progress(0.45, "optimising thickness")
    t, hist, res = solve(pb, lambda f, m: progress(0.45 + 0.4 * f, m) if progress else None)
    verts, faces, info = build_solid(pb.verts, pb.faces, pb.normals, t, params.t_edge_mm, pb.crease)
    refine_log = []
    for it in range(max(0, params.refine_iters)):
        if progress:
            progress(0.55 + 0.3 * it / max(params.refine_iters, 1), f"refinement pass {it + 1}/{params.refine_iters}: tracing the built bolus")
        chg = refine_path_factors(pb, verts, faces, info["t_eff_full"])
        refine_log.append(chg)
        t, hist2, res = solve(pb, None, t0=t)
        hist += hist2
        verts, faces, info = build_solid(pb.verts, pb.faces, pb.normals, t, params.t_edge_mm, pb.crease)
        if chg < 0.01:
            break
    if progress:
        progress(0.86, "building printable solid")
    quality = check_solid(verts, faces, info)
    if progress:
        progress(0.9, "exact dose re-evaluation (ray tracing through the mesh)")
    t = info["t_eff_full"]   # thickness actually built (creases bridged)
    ev = evaluate_design(pb, verts, faces, info, t, params.rho_bolus)
    ev["warnings"] = list(pb.warnings)
    ev["refine_changes"] = refine_log
    ev["optimizer"] = dict(iterations=int(res.nit), converged=bool(res.success), message=str(res.message),
                           final_cost=float(res.fun))
    if progress:
        progress(1.0, "done")
    return Design(pb, t, hist, verts, faces, info, quality, ev, params, list(beams),
                  np.asarray(iso, float), np.asarray(norm_point, float))


def evaluate_edited(design: Design, t_new: np.ndarray) -> Design:
    """Re-run solid + exact evaluation after the user edited the thickness map."""
    pb, p = design.pb, design.params
    t_new = np.clip(t_new, 0, pb.hi)
    verts, faces, info = build_solid(pb.verts, pb.faces, pb.normals, t_new, p.t_edge_mm, pb.crease)
    q = check_solid(verts, faces, info)
    ev = evaluate_design(pb, verts, faces, info, t_new, p.rho_bolus)
    old = design.evaluation
    ev["warnings"] = list(old.get("warnings", [])) + ["Thickness map was edited manually after optimisation."]
    ev["refine_changes"] = list(old.get("refine_changes", []))
    ev["optimizer"] = dict(old.get("optimizer", {}), edited=True)
    return Design(pb, t_new, design.history, verts, faces, info, q, ev, p, design.beams, design.iso,
                  design.norm_point)


# ----------------------------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------------------------
def export_all(design: Design, case: PreparedCase, outdir: str, name: str = "bolus",
               write_phantom: bool = True) -> dict:
    os.makedirs(outdir, exist_ok=True)
    files = {}
    ok = design.quality.get("ok", False)
    stl_patient = os.path.join(outdir, f"{name}_patient_coords.stl")
    export_stl(stl_patient, design.verts, design.faces)
    files["stl_patient_coords"] = stl_patient
    pv, pf = print_oriented(design.verts, design.faces, design.info)
    stl_print = os.path.join(outdir, f"{name}_print_orientation.stl")
    export_stl(stl_print, pv, pf)
    files["stl_print"] = stl_print
    thick = os.path.join(outdir, f"{name}_thickness_map.csv")
    pb = design.pb
    with open(thick, "w") as f:
        f.write("x_mm,y_mm,z_mm,thickness_mm\n")
        for (x, y, z), tt in zip(pb.verts, design.t):
            f.write(f"{x:.2f},{y:.2f},{z:.2f},{tt:.3f}\n")
    files["thickness_csv"] = thick
    if write_phantom:
        files.update(export_mc_phantom(design, case, outdir, name))
    rep = os.path.join(outdir, f"{name}_report.json")
    ev = {k: v for k, v in design.evaluation.items() if not k.startswith("_")}
    with open(rep, "w") as f:
        json.dump(dict(software=f"BolusPlanner {__version__}", disclaimer=DISCLAIMER,
                       ct=case.vol.describe(), ct_meta={k: v for k, v in case.meta.items() if k != "warnings"},
                       ct_warnings=case.meta.get("warnings", []), calibration=case.calib.name,
                       beams=[b.to_dict() for b in design.beams], isocentre_mm=design.iso.tolist(),
                       norm_point_mm=design.norm_point.tolist(), params=design.params.to_dict(),
                       solid_quality=design.quality, evaluation=ev,
                       stl_volume_cm3=design.quality.get("volume_mm3", 0) / 1000.0), f, indent=2, default=float)
    files["report_json"] = rep
    files["_ok"] = ok
    return files


def voxelize_bolus(design: Design, vol: CTVolume) -> np.ndarray:
    """Boolean mask of voxels (on vol's grid) inside the bolus solid."""
    fr = design.pb.ctx.frames[0]
    tr = MeshTracer(design.verts, design.faces, fr.src, fr.axis, fr.u, fr.v, fr.sad, pitch=2.0)
    lo, hi = design.verts.min(0) - 2, design.verts.max(0) + 2
    xs, ys, zs = vol.axis_coords()
    ix = np.nonzero((xs >= lo[0]) & (xs <= hi[0]))[0]
    iy = np.nonzero((ys >= lo[1]) & (ys <= hi[1]))[0]
    iz = np.nonzero((zs >= lo[2]) & (zs <= hi[2]))[0]
    mask = np.zeros(vol.shape, bool)
    if min(len(ix), len(iy), len(iz)) == 0:
        return mask
    X, Y, Z = np.meshgrid(xs[ix], ys[iy], zs[iz], indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    _, wind = tr.path_inside(P)
    inside = (wind > 0.5).reshape(X.shape)
    mask[np.ix_(iz, iy, ix)] = inside.transpose(2, 1, 0)
    return mask


def export_mc_phantom(design: Design, case: PreparedCase, outdir: str, name: str) -> dict:
    """EGSnrc .egsphant (air / lung / soft tissue / bone + BOLUS medium) of the CT with the bolus
    voxelised in, for independent Monte Carlo verification. Voxel size = working grid."""
    vol = case.vol
    hu = vol.hu.copy()
    bol = voxelize_bolus(design, vol) & (case.red < 0.3)  # only into air voxels (never overwrite patient)
    rho = mass_density(hu)
    med = np.zeros(hu.shape, np.int8)  # 1-based later
    med[hu >= -950] = 1          # LUNG
    med[hu >= -700] = 2          # SOFT (ICRU tissue)
    med[hu >= 200] = 3           # BONE
    med[hu < -950] = 0           # AIR
    medium_names = ["AIR521ICRU", "LUNG521ICRU", "ICRUTISSUE521ICRU", "ICRPBONE521ICRU", "BOLUS_WATER_EQ"]
    # soft tissue: compress lung/soft indices
    idx = np.zeros(hu.shape, np.int8)
    idx[hu >= -950] = 2
    idx[hu >= -700] = 3
    idx[hu >= 200] = 4
    idx[hu < -950] = 1
    rho = np.where(bol, design.params.rho_bolus, rho)
    idx = np.where(bol, 5, idx)
    nz, ny, nx = hu.shape
    sp = vol.spacing_xyz / 10.0  # cm
    lo, _ = vol.bounds()
    bx = (lo[0] / 10.0 + sp[0] * np.arange(nx + 1))
    by = (lo[1] / 10.0 + sp[1] * np.arange(ny + 1))
    bz = (lo[2] / 10.0 + sp[2] * np.arange(nz + 1))
    path = os.path.join(outdir, f"{name}.egsphant")
    with open(path, "w") as f:
        f.write(f"{len(medium_names)}\n")
        for m in medium_names:
            f.write(m + "\n")
        f.write(" ".join(["0.7"] * len(medium_names)) + "\n")
        f.write(f"{nx} {ny} {nz}\n")
        for b in (bx, by, bz):
            f.write(" ".join(f"{x:.4f}" for x in b) + "\n")
        for k in range(nz):
            for j in range(ny):
                f.write("".join(str(int(v)) for v in idx[k, j]) + "\n")
            f.write("\n")
        for k in range(nz):
            for j in range(ny):
                f.write(" ".join(f"{x:.3f}" for x in rho[k, j]) + "\n")
            f.write("\n")
    meta = os.path.join(outdir, f"{name}_mc_setup.json")
    with open(meta, "w") as f:
        json.dump(dict(
            note="Coordinates of the .egsphant are DICOM LPS cm. Beam parameters below are in the same "
                 "patient frame; convert to your MC code's convention. Compare with Monte Carlo before use.",
            isocentre_cm=(design.iso / 10).tolist(),
            beams=[dict(b.to_dict(), source_cm=(fr.src / 10).tolist(), axis=fr.axis.tolist(),
                        u=fr.u.tolist(), v=fr.v.tolist())
                   for b, fr in zip(design.beams, design.pb.ctx.frames)],
            bolus_voxels=int(bol.sum()), grid=[nx, ny, nz], voxel_cm=sp.tolist()), f, indent=2)
    np.save(os.path.join(outdir, f"{name}_bolus_mask.npy"), bol)
    return dict(egsphant=path, mc_setup=meta)
