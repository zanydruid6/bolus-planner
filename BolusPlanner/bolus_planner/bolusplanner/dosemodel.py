"""Approximate photon dose model: radiological-depth TMR-like curve x inverse square x blurred
aperture, evaluated point-wise with exact ray tracing through CT and through the bolus mesh.

The depth-dose curve is   F(d) = K * B(d) * exp(-mu d),
   B(d) = 1 - (1-s0) * [a exp(-d/l1) + (1-a) exp(-d/l2)]          (build-up, d in cm)
which is smooth and has an analytic derivative (used by the optimiser).  Parameters are
generic literature-typical values for 6/10/15 MV open fields (surface dose ~10-15 %, d_max
1.3-2.9 cm) - they are NOT commissioned beam data.  Replace with your own beam data for real use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .geometry import Beam, BeamFrame, beam_frame, blurred_aperture
from .raytrace import rad_depth_points, MeshTracer


REF_RADIUS_MM = 6.0
REF_SIGMA_MM = REF_RADIUS_MM / np.sqrt(2.0)


@dataclass(frozen=True)
class EnergyModel:
    name: str
    mu_cm: float          # effective attenuation of the TMR-like curve (1/cm)
    s0: float             # relative surface dose (build-up intercept)
    a: float
    lam1_cm: float
    lam2_cm: float
    sigma0_mm: float      # lateral blur at the surface (1 sigma)
    sigma_k_mm_per_cm: float  # growth of lateral blur with radiological depth
    K: float = field(default=1.0, compare=False)
    d_max_cm: float = field(default=0.0, compare=False)

    def __post_init__(self):
        d = np.linspace(0, 40, 40001)
        raw = self._raw(d)
        i = int(np.argmax(raw))
        object.__setattr__(self, "K", 1.0 / float(raw[i]))
        object.__setattr__(self, "d_max_cm", float(d[i]))

    def _B(self, d):
        return 1.0 - (1.0 - self.s0) * (self.a * np.exp(-d / self.lam1_cm)
                                        + (1.0 - self.a) * np.exp(-d / self.lam2_cm))

    def _raw(self, d):
        return self._B(d) * np.exp(-self.mu_cm * d)

    def F(self, d_cm):
        d = np.maximum(d_cm, 0.0)
        return self.K * self._raw(d)

    def dF(self, d_cm):
        """dF/dd (per cm)."""
        d = np.maximum(d_cm, 0.0)
        Bp = (1.0 - self.s0) * (self.a / self.lam1_cm * np.exp(-d / self.lam1_cm)
                                + (1.0 - self.a) / self.lam2_cm * np.exp(-d / self.lam2_cm))
        return self.K * np.exp(-self.mu_cm * d) * (Bp - self.mu_cm * self._B(d))

    def sigma_mm(self, d_cm):
        return self.sigma0_mm + self.sigma_k_mm_per_cm * np.maximum(d_cm, 0.0)


MODELS = {
    "6X": EnergyModel("6X", 0.0405, 0.15, 0.85, 0.27, 0.70, 1.7, 0.25),
    "10X": EnergyModel("10X", 0.0315, 0.12, 0.80, 0.38, 0.90, 1.9, 0.22),
    "15X": EnergyModel("15X", 0.0272, 0.10, 0.75, 0.50, 1.20, 2.0, 0.20),
}


def model_for(beam: Beam) -> EnergyModel:
    if beam.energy not in MODELS:
        raise ValueError(f"energy {beam.energy!r} not in {list(MODELS)}")
    return MODELS[beam.energy]


@dataclass
class PlanContext:
    """Everything needed to evaluate relative dose at arbitrary points."""
    red: np.ndarray                 # (nz,ny,nx) relative electron density on the working grid
    origin_xyz: np.ndarray
    spacing_xyz: np.ndarray
    beams: list
    iso: np.ndarray
    patient_position: str
    norm_point: np.ndarray
    ds: float = 1.0

    def __post_init__(self):
        self.iso = np.asarray(self.iso, float)
        self.norm_point = np.asarray(self.norm_point, float)
        self.frames = [beam_frame(b, self.iso, self.patient_position) for b in self.beams]
        self.models = [model_for(b) for b in self.beams]

    def beam_terms(self, pts, bolus=None, rho_bolus: float = 1.0):
        """Returns per-beam (S, drad_mm): S = w * F(d) * (SAD/R)^2 * aperture, unnormalised.

        bolus: None or (verts, faces) of a closed outward-oriented solid."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        S = np.zeros((len(self.beams), len(pts)))
        DR = np.zeros_like(S)
        for b, (beam, fr, mdl) in enumerate(zip(self.beams, self.frames, self.models)):
            d = rad_depth_points(self.red, self.origin_xyz, self.spacing_xyz, fr.src, pts, self.ds)
            if bolus is not None:
                tr = MeshTracer(bolus[0], bolus[1], fr.src, fr.axis, fr.u, fr.v, fr.sad, pitch=2.0)
                path, _ = tr.path_inside(pts)
                d = d + rho_bolus * path
            u, v, z, R = fr.to_bev(pts)
            sig = mdl.sigma_mm(d / 10.0) * (fr.sad / np.maximum(z, 1.0))
            A = blurred_aperture(u, v, beam.field_x / 2, beam.field_y / 2, sig)
            S[b] = beam.weight * mdl.F(d / 10.0) * (fr.sad / np.maximum(R, 1.0)) ** 2 * A
            DR[b] = d
        return S, DR

    def reference(self, bolus=None, rho_bolus: float = 1.0) -> float:
        """Dose at the normalisation point, averaged over a 3x3 stencil (+-REF_RADIUS_MM, binomial
        weights, sigma ~ 4.2 mm) perpendicular to each beam. A pencil-ray model would otherwise let a
        narrow bolus bump over the normalisation ray 'shadow' the reference point, which real lateral
        scatter smooths out."""
        r = REF_RADIUS_MM
        offs = [(a, b, (0.5 if a == 0 else 0.25) * (0.5 if b == 0 else 0.25))
                for a in (-1, 0, 1) for b in (-1, 0, 1)]
        P = np.array([self.norm_point + r * a * fr.u + r * b * fr.v for fr in self.frames for a, b, _ in offs])
        S, _ = self.beam_terms(P, bolus, rho_bolus)
        tot = 0.0
        for bi in range(len(self.beams)):
            for k, (_, _, w) in enumerate(offs):
                tot += w * S[bi, bi * len(offs) + k]
        if tot <= 0:
            raise ValueError("normalisation point receives no dose from any beam "
                             "(outside every field?)")
        return tot

    def dose_pct(self, pts, bolus=None, rho_bolus: float = 1.0, per_beam: bool = False, ref=None):
        """Relative dose (%) renormalised so the normalisation point = 100 % *with this bolus*."""
        if ref is None:
            ref = self.reference(bolus, rho_bolus)
        S, DR = self.beam_terms(pts, bolus, rho_bolus)
        D = 100.0 * S.sum(0) / ref
        if per_beam:
            return D, 100.0 * S / ref, DR
        return D
