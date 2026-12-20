"""Beam geometry in DICOM LPS patient coordinates.

Conventions (documented because sign errors here are dangerous):

* Patient frame = DICOM LPS: +x -> patient left, +y -> patient posterior, +z -> patient superior.
* Room frame (IEC 61217 fixed): X_f = right when facing the gantry, Y_f = toward the gantry,
  Z_f = up.  Gantry 0 deg = source at the top, gantry angle increases clockwise as seen when
  facing the gantry (gantry 90 deg = source on the +X_f side = patient LEFT for head-first supine).
* Couch (patient-support) angle: positive = counter-clockwise seen from above.
* Collimator angle: positive = counter-clockwise as seen from the source.
* BEV axes: u = cross-plane (X jaws) direction, v = in-plane (Y jaws) direction. At gantry 0 /
  collimator 0 / couch 0, u = X_f and v = Y_f.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
from scipy.special import erf

# Room (X_f, Y_f, Z_f) -> patient LPS, all proper rotations (det = +1).
ROOM_TO_LPS = {
    "HFS": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
    "HFP": np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], float),
    "FFS": np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float),
    "FFP": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),
}
PATIENT_POSITIONS = tuple(ROOM_TO_LPS)


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def rotation_matrix(axis, deg: float) -> np.ndarray:
    """Right-handed Rodrigues rotation about `axis` by `deg` degrees."""
    a = unit(np.asarray(axis, float))
    t = np.deg2rad(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


@dataclass
class Beam:
    name: str = "B1"
    gantry: float = 0.0
    collimator: float = 0.0
    couch: float = 0.0
    field_x: float = 100.0  # mm at isocentre, along BEV u
    field_y: float = 100.0  # mm at isocentre, along BEV v
    energy: str = "6X"
    weight: float = 1.0
    sad: float = 1000.0

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Beam(**{k: d[k] for k in Beam.__dataclass_fields__ if k in d})


@dataclass
class BeamFrame:
    src: np.ndarray    # source position (LPS mm)
    axis: np.ndarray   # unit vector source -> isocentre (beam travel direction)
    u: np.ndarray
    v: np.ndarray
    iso: np.ndarray
    sad: float

    def to_bev(self, pts):
        """Project points to BEV. Returns (u_iso, v_iso, z_axial, r_src) with u,v magnified to the
        isocentre plane, z = distance from source along the axis, r = distance from source."""
        r = np.asarray(pts, float) - self.src
        z = r @ self.axis
        z_safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
        mag = self.sad / z_safe
        return (r @ self.u) * mag, (r @ self.v) * mag, z, np.linalg.norm(r, axis=-1)


def beam_frame(beam: Beam, iso, patient_position: str = "HFS") -> BeamFrame:
    if patient_position not in ROOM_TO_LPS:
        raise ValueError(f"unknown patient position {patient_position!r}")
    G = np.deg2rad(beam.gantry)
    s = np.array([np.sin(G), 0.0, np.cos(G)])    # iso -> source, room frame
    u = np.array([np.cos(G), 0.0, -np.sin(G)])
    v = np.array([0.0, 1.0, 0.0])
    R_col = rotation_matrix(s, beam.collimator)   # CCW seen from the source
    u, v = R_col @ u, R_col @ v
    R_couch = rotation_matrix([0, 0, 1], -beam.couch)  # patient rotates with the couch
    s, u, v = R_couch @ s, R_couch @ u, R_couch @ v
    M = ROOM_TO_LPS[patient_position]
    s, u, v = M @ s, M @ u, M @ v
    iso = np.asarray(iso, float)
    return BeamFrame(src=iso + beam.sad * s, axis=-s, u=u, v=v, iso=iso, sad=float(beam.sad))


def blurred_aperture(u, v, half_x, half_y, sigma):
    """Rectangular open field convolved with an isotropic Gaussian (analytic, separable).
    u, v, half_x, half_y, sigma in the same units (mm at the isocentre plane)."""
    s = np.maximum(sigma, 1e-3) * np.sqrt(2.0)
    ax = 0.5 * (erf((half_x - u) / s) + erf((half_x + u) / s))
    ay = 0.5 * (erf((half_y - v) / s) + erf((half_y + v) / s))
    return ax * ay
