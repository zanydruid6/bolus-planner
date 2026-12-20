"""Bolus thickness optimisation.

Unknown: thickness t_j (mm, measured along the smoothed outward skin normal) at every vertex j of
the visible skin patch.  For each target point P_jk (vertex j, depth z_k below the skin) and beam b
the dose is, to first order in the bolus thickness,

    S_bjk(t) = c_bjk * F_b( d0_bjk + kb_bj * t_j )        d0 = patient radiological depth (mm WET)
    D_jk     = 100 * sum_b S_bjk / S_ref(t)                kb = rho_bolus / cos(theta)  (slant path)

normalised to 100 % at the prescription point (also bolus dependent).  The cost penalises dose below
`dose_min` / above `dose_max` in the skin target layer, plus Dirichlet smoothness and material use.
The analytic gradient is exact for the surrogate; the final design is always re-evaluated with
exact ray tracing through the real bolus mesh (see pipeline.evaluate_design).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse import csgraph

from . import meshutil as mu
from .geometry import blurred_aperture
from .dosemodel import PlanContext, REF_SIGMA_MM
from .raytrace import rad_depth_points
from .surface import SkinSurface, free_thickness


@dataclass
class DesignParams:
    # clinical goals
    target_depth_mm: float = 3.0     # skin target layer: from z_min_mm down to this depth
    z_min_mm: float = 0.5            # shallowest evaluated depth (basal layer ~0.07-0.5 mm)
    n_depths: int = 4
    dose_min_pct: float = 95.0
    dose_max_pct: float = 107.0
    # bolus
    rho_bolus: float = 1.0           # relative electron density of printed material (measure it!)
    t_max_mm: float = 15.0
    t_edge_mm: float = 1.0           # thinner parts are trimmed off the printed model
    margin_mm: float = 10.0          # footprint margin beyond the field edge (iso plane)
    taper_mm: float = 10.0           # geodesic taper to zero at the footprint border
    cos_min: float = 0.3
    # weights
    w_under: float = 2.0
    w_over: float = 1.0
    smooth_weight: float = 0.3
    material_weight: float = 0.02
    init_mm: float = 4.0
    max_iter: int = 300
    uniform_compare_mm: float = 5.0
    vis_depth_mm: float = 2.0        # rad. depth (mm) tolerated between source and skin (partial volume)
    renormalise: bool = False        # False: 100% = open-field dose at the norm. point (fixed MU)
    safety_margin_pct: float = 1.5   # optimiser aims this far inside [dose_min, dose_max]
    refine_iters: int = 4            # re-linearisation passes against the exact traced mesh
    crease_mm: float = 4.0           # creases narrower than this are bridged, not followed

    def to_dict(self):
        return asdict(self)


@dataclass
class DesignProblem:
    params: DesignParams
    ctx: PlanContext
    # patch geometry
    verts: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    orig_idx: np.ndarray
    area: np.ndarray
    window: np.ndarray
    hi: np.ndarray
    lo: np.ndarray
    crease: np.ndarray
    free: np.ndarray
    # targets
    z: np.ndarray
    target_pts: np.ndarray          # (n,K,3)
    d0: np.ndarray                  # (nb,n,K)
    c: np.ndarray                   # (nb,n,K)
    kb: np.ndarray                  # (nb,n)
    vis: np.ndarray                 # (nb,n)
    Aeff: np.ndarray                # (n,)
    wA: np.ndarray                  # (n,)
    infield: np.ndarray             # (n,)
    # reference point
    d0r: np.ndarray
    cr: np.ndarray
    kr: np.ndarray
    vr: np.ndarray
    wr: np.ndarray                  # (nb,n) normalised weights of the bolus under the reference ray
    # smoothness operator
    Dedge: sp.csr_matrix = None
    wedge: np.ndarray = None
    warnings: list = field(default_factory=list)

    @property
    def n(self):
        return len(self.verts)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def build_problem(ctx: PlanContext, vol, body, skin: SkinSurface, params: DesignParams,
                  progress: Optional[Callable] = None) -> DesignProblem:
    nb = len(ctx.beams)
    V, N = skin.verts, skin.normals
    sv = np.nonzero(skin.is_skin)[0]
    vis_all = np.zeros((nb, len(V)), bool)
    for b, (beam, fr) in enumerate(zip(ctx.beams, ctx.frames)):
        u, v, z, R = fr.to_bev(V[sv])
        w = (fr.src - V[sv]) / np.maximum(R, 1e-6)[:, None]
        cos = np.einsum("ij,ij->i", N[sv], w)
        inside = ((np.abs(u) <= beam.field_x / 2 + params.margin_mm)
                  & (np.abs(v) <= beam.field_y / 2 + params.margin_mm) & (z > 0))
        cand = sv[inside & (cos > 0.15)]
        if len(cand):
            probe = V[cand] + 1.0 * N[cand]
            d = rad_depth_points(ctx.red, ctx.origin_xyz, ctx.spacing_xyz, fr.src, probe, ctx.ds)
            vis_all[b, cand[d < params.vis_depth_mm]] = True
        # close small holes (narrow creases fail the 1 mm probe test): majority vote of neighbours
        # inside the field footprint on surface that does not face away from the beam
        uu, vv, zz, RR = fr.to_bev(V)
        ww = (fr.src - V) / np.maximum(RR, 1e-6)[:, None]
        region = (skin.is_skin & (np.abs(uu) <= beam.field_x / 2 + params.margin_mm)
                  & (np.abs(vv) <= beam.field_y / 2 + params.margin_mm) & (zz > 0)
                  & (np.einsum("ij,ij->i", N, ww) > -0.2))
        Wn = mu.row_normalized(mu.adjacency(len(V), skin.faces))
        cur = vis_all[b].copy()
        for _ in range(4):
            cur = cur | ((Wn @ cur.astype(float) > 0.5) & region)
        vis_all[b] = cur
        if progress:
            progress(0.05 + 0.1 * (b + 1) / nb, f"visibility, beam {b + 1}/{nb}")
    foot = vis_all.any(0)
    fmask = foot[skin.faces].all(1)
    if not fmask.any():
        raise ValueError("No skin is visible inside any field. Check isocentre, gantry angle, "
                         "field size and that the beam actually enters the skin.")
    pv, pf, oi = mu.submesh(V, skin.faces, fmask)
    # drop tiny islands
    A = mu.adjacency(len(pv), pf)
    ncomp, lab = csgraph.connected_components(A, directed=False)
    aw0 = mu.area_weights(pv, pf)
    comp_area = np.bincount(lab, weights=aw0, minlength=ncomp)
    keepv = comp_area[lab] >= 100.0
    if not keepv.any():
        raise ValueError("Visible skin patch is smaller than 1 cm2.")
    fk = keepv[pf].all(1)
    pv, pf, sub = mu.submesh(pv, pf, fk)
    oi = oi[sub]
    n = len(pv)
    pn = N[oi]
    vis = vis_all[:, oi]
    area = mu.area_weights(pv, pf)

    # geodesic distance to the patch border -> taper window
    be = mu.boundary_edges(pf)
    D_e, w_e, L_e = mu.edge_laplacian(pv, pf)
    edges = np.unique(np.sort(np.concatenate([pf[:, [0, 1]], pf[:, [1, 2]], pf[:, [2, 0]]]), axis=1), axis=0)
    g = sp.coo_matrix((L_e, (edges[:, 0], edges[:, 1])), shape=(n, n))
    g = (g + g.T).tocsr()
    bidx = np.unique(be.ravel()) if len(be) else np.array([0])
    dist = csgraph.dijkstra(g, directed=False, indices=bidx, min_only=True)
    window = _smoothstep(dist / max(params.taper_mm, 1e-3))
    free = free_thickness(skin, body, vol, oi, params.t_max_mm)
    # narrow creases (the normal ray re-enters the body within crease_mm): the offset surface cannot
    # follow them, so the outer surface bridges them (see meshio.build_solid) and the optimiser is
    # free there
    crease = free < min(params.crease_mm, params.t_max_mm)
    hi = np.where(crease, params.t_max_mm, np.minimum(params.t_max_mm, 0.9 * free)) * window
    # inside the field the target must be covered by a printable (>= t_edge) bolus, which also keeps
    # the field region in one connected piece

    # target points under the skin
    K = max(1, params.n_depths)
    zk = np.linspace(params.z_min_mm, max(params.target_depth_mm, params.z_min_mm), K)
    pts = pv[:, None, :] - zk[None, :, None] * pn[:, None, :]
    flat = pts.reshape(-1, 3)
    d0 = np.zeros((nb, n, K))
    cc = np.zeros((nb, n, K))
    kb = np.zeros((nb, n))
    Asum = np.zeros(n)
    wsum = sum(b.weight for b in ctx.beams)
    for b, (beam, fr, mdl) in enumerate(zip(ctx.beams, ctx.frames, ctx.models)):
        d = rad_depth_points(ctx.red, ctx.origin_xyz, ctx.spacing_xyz, fr.src, flat, ctx.ds).reshape(n, K)
        u, v, zz, R = (a.reshape(n, K) for a in fr.to_bev(flat))
        sig = mdl.sigma_mm(d / 10.0) * (fr.sad / np.maximum(zz, 1.0))
        Ap = blurred_aperture(u, v, beam.field_x / 2, beam.field_y / 2, sig)
        cc[b] = beam.weight * (fr.sad / np.maximum(R, 1.0)) ** 2 * Ap
        d0[b] = d
        w = (fr.src - pv) / np.maximum(np.linalg.norm(fr.src - pv, axis=1), 1e-6)[:, None]
        cosv = np.clip(np.einsum("ij,ij->i", pn, w), params.cos_min, 1.0)
        kb[b] = np.where(vis[b], params.rho_bolus / cosv, 0.0)
        Asum += beam.weight * Ap[:, 0]
        if progress:
            progress(0.2 + 0.2 * (b + 1) / nb, f"target depths, beam {b + 1}/{nb}")
    Aeff = Asum / wsum
    wA = _smoothstep((Aeff - 0.93) / 0.05)   # penumbra (A < 0.93) carries no weight
    infield = Aeff >= 0.9
    lo = np.where(wA > 0.5, np.minimum(params.t_edge_mm + 0.25, hi), 0.0)

    # reference (normalisation) point
    P0 = ctx.norm_point[None, :]
    d0r = np.zeros(nb)
    cr = np.zeros(nb)
    kr = np.zeros(nb)
    vr = -np.ones(nb, int)
    wr = np.zeros((nb, n))
    for b, (beam, fr, mdl) in enumerate(zip(ctx.beams, ctx.frames, ctx.models)):
        d0r[b] = rad_depth_points(ctx.red, ctx.origin_xyz, ctx.spacing_xyz, fr.src, P0, ctx.ds)[0]
        u0, v0, z0, R0 = (a[0] for a in fr.to_bev(P0))
        sig = float(mdl.sigma_mm(d0r[b] / 10.0)) * fr.sad / max(z0, 1.0)
        A0 = float(blurred_aperture(u0, v0, beam.field_x / 2, beam.field_y / 2, sig))
        cr[b] = beam.weight * (fr.sad / max(R0, 1.0)) ** 2 * A0
        up, vp, _, _ = fr.to_bev(pv)
        dd = np.hypot(up - u0, vp - v0)
        dd[~vis[b]] = np.inf
        j = int(np.argmin(dd))
        if np.isfinite(dd[j]) and dd[j] < 6.0:
            vr[b], kr[b] = j, kb[b, j]
            ww = np.where(np.isfinite(dd), np.exp(-0.5 * (dd / REF_SIGMA_MM) ** 2), 0.0)   # matches dosemodel.reference stencil
            wr[b] = ww / max(ww.sum(), 1e-12)
    if cr.sum() <= 0:
        raise ValueError("The normalisation point is outside every field (no dose). Move the "
                         "isocentre/normalisation point into the beams.")
    warns = []
    in_field = wA > 0.5
    cov = float(np.mean(window[in_field] > 0.5)) if in_field.any() else 0.0
    if cov < 0.97:
        warns.append(f"{100 * (1 - cov):.0f}% of the in-field skin lies at the edge of the visible patch "
                     "(scan ends, beam leaves the body, or the surface turns away from the beam): "
                     "the bolus cannot cover it. Enlarge the CT coverage or reduce the field size.")
    if crease.any():
        warns.append(f"{100 * crease.mean():.0f}% of the patch lies in narrow skin creases (< {params.crease_mm:g} mm "
                     "free space); the bolus bridges them, which adds material there.")
    return DesignProblem(params, ctx, pv, pf, pn, oi, area, window, hi, lo, crease, free, zk, pts, d0, cc, kb, vis,
                         Aeff, wA, infield, d0r, cr, kr, vr, wr, D_e, w_e, warns)


def surrogate_dose(pb: DesignProblem, t: np.ndarray):
    """Dose (%) at the target points for thickness vector t (first-order surrogate)."""
    nb, n, K = pb.d0.shape
    models = pb.ctx.models
    Sr = 0.0
    for b in range(nb):
        xr = pb.d0r[b] + (float(pb.wr[b] @ (pb.kb[b] * t)) if pb.params.renormalise else 0.0)
        Sr += pb.cr[b] * models[b].F(xr / 10.0)
    S = np.zeros((n, K))
    for b in range(nb):
        S += pb.c[b] * models[b].F((pb.d0[b] + pb.kb[b][:, None] * t[:, None]) / 10.0)
    return 100.0 * S / Sr


def make_objective(pb: DesignProblem):
    p = pb.params
    nb, n, K = pb.d0.shape
    models = pb.ctx.models
    A_tot = pb.area.sum()
    wt = ((pb.wA * pb.area / A_tot)[:, None] / K) * np.ones((1, K))

    def fun(t):
        Sr, dSr = 0.0, np.zeros(n)
        for b in range(nb):
            gw = pb.wr[b] * pb.kb[b]
            xr = pb.d0r[b] + (float(gw @ t) if p.renormalise else 0.0)
            Sr += pb.cr[b] * models[b].F(xr / 10.0)
            if p.renormalise:
                dSr += pb.cr[b] * models[b].dF(xr / 10.0) * gw / 10.0
        S = np.zeros((n, K))
        dS = np.zeros((n, K))
        for b in range(nb):
            x = (pb.d0[b] + pb.kb[b][:, None] * t[:, None]) / 10.0
            S += pb.c[b] * models[b].F(x)
            dS += pb.c[b] * models[b].dF(x) * (pb.kb[b][:, None] / 10.0)
        D = 100.0 * S / Sr
        under = np.maximum(p.dose_min_pct + p.safety_margin_pct - D, 0.0)
        over = np.maximum(D - (p.dose_max_pct - p.safety_margin_pct), 0.0)
        Jd = float(np.sum(wt * (p.w_under * under ** 2 + p.w_over * over ** 2)))
        gD = wt * (-2.0 * p.w_under * under + 2.0 * p.w_over * over)
        g = (gD * 100.0 * dS / Sr).sum(1)
        g += dSr * float(np.sum(gD * (-100.0 * S / Sr ** 2)))
        Dt = pb.Dedge @ t
        Js = p.smooth_weight * float(np.sum(pb.wedge * Dt ** 2)) / A_tot
        g += p.smooth_weight * 2.0 * (pb.Dedge.T @ (pb.wedge * Dt)) / A_tot
        Jm = p.material_weight * float(pb.area @ t) / A_tot
        g += p.material_weight * pb.area / A_tot
        return Jd + Js + Jm, g

    return fun


def solve(pb: DesignProblem, progress: Optional[Callable] = None, t0: Optional[np.ndarray] = None):
    """Returns (t, history list of cost values, scipy result)."""
    fun = make_objective(pb)
    x0 = np.clip(pb.params.init_mm if t0 is None else t0, pb.lo, pb.hi)
    hist = []

    def cb(xk):
        f, _ = fun(xk)
        hist.append(f)
        if progress:
            progress(min(0.99, len(hist) / pb.params.max_iter), f"optimising: iteration {len(hist)}, cost {f:.4g}")

    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=list(zip(pb.lo, pb.hi)),
                   callback=cb, options=dict(maxiter=pb.params.max_iter, maxfun=4 * pb.params.max_iter,
                                             ftol=1e-11, gtol=1e-7, maxcor=20))
    return np.clip(res.x, pb.lo, pb.hi), hist, res


def uniform_thickness(pb: DesignProblem, t_mm: float) -> np.ndarray:
    """Constant-thickness reference bolus (clipped where the offset would hit the patient)."""
    return np.minimum(t_mm, 0.9 * pb.free)


def refine_path_factors(pb: DesignProblem, verts, faces, t_built: np.ndarray, damping: float = 1.0):
    """Successive linearisation: trace the real path through the built bolus mesh to a point just under
    each skin vertex and rescale the per-vertex slant factor kb by (traced path)/(kb*t). Fixes the
    first-order error of t/cos on curved, oblique skin. Updates pb.kb and pb.kr in place; returns the
    mean absolute relative change."""
    from .raytrace import MeshTracer
    from . import meshutil as mu
    ctx = pb.ctx
    nb = len(ctx.beams)
    probe = pb.verts - 0.3 * pb.normals
    change = []
    for b, fr in enumerate(ctx.frames):
        tr = MeshTracer(verts, faces, fr.src, fr.axis, fr.u, fr.v, fr.sad, pitch=2.0)
        path, _ = tr.path_inside(probe)
        pred = pb.kb[b] * t_built
        ok = (pred > 1.0) & (path > 0.0) & ~pb.crease & (pb.kb[b] > 0)
        r = np.ones(pb.n)
        r[ok] = np.clip(path[ok] / pred[ok], 0.4, 1.6)
        # smooth the correction on the mesh (weighted by validity) to avoid vertex noise
        wv = ok.astype(float)
        num = mu.smooth_field(r * wv, pb.faces, iters=2)
        den = mu.smooth_field(wv, pb.faces, iters=2)
        rs = np.where(den > 0.05, num / np.maximum(den, 1e-9), 1.0)
        rs = np.where(pb.kb[b] > 0, 1.0 + damping * (rs - 1.0), 1.0)
        pb.kb[b] = pb.kb[b] * rs
        change.append(float(np.mean(np.abs(rs[ok] - 1.0))) if ok.any() else 0.0)
    return float(np.mean(change))
