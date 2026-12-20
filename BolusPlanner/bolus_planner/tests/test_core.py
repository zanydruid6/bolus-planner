"""Core verification tests. Run:  python -m pytest -q tests"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bolusplanner.calibration import Calibration
from bolusplanner.ct_io import CTVolume, reorient_to_lps, resample_isotropic, load_volume
from bolusplanner.dosemodel import MODELS
from bolusplanner.geometry import Beam, beam_frame, blurred_aperture
from bolusplanner.meshio import build_solid, check_solid, signed_volume
from bolusplanner.raytrace import MeshTracer, rad_depth_points

HERE = os.path.dirname(__file__)
REAL = os.path.join(HERE, "..", "sample_data", "real_dicom")


# ---------------------------------------------------------------- beam geometry conventions
@pytest.mark.parametrize("pos,gantry,expected_dir_to_source", [
    ("HFS", 0, (0, -1, 0)),     # anterior
    ("HFS", 90, (1, 0, 0)),     # patient LEFT
    ("HFS", 180, (0, 1, 0)),    # posterior
    ("HFS", 270, (-1, 0, 0)),   # patient RIGHT
    ("FFS", 90, (-1, 0, 0)),    # feet first: gantry 90 = patient RIGHT
    ("HFP", 0, (0, 1, 0)),      # prone: source over the back
])
def test_gantry_source_direction(pos, gantry, expected_dir_to_source):
    fr = beam_frame(Beam(gantry=gantry), [0, 0, 0], pos)
    d = fr.src / np.linalg.norm(fr.src)
    assert np.allclose(d, expected_dir_to_source, atol=1e-9)
    assert np.isclose(np.linalg.norm(fr.src), 1000.0)
    assert np.isclose(fr.axis @ d, -1.0)
    assert abs(fr.u @ fr.v) < 1e-12 and abs(fr.u @ fr.axis) < 1e-12 and abs(fr.v @ fr.axis) < 1e-12


def test_couch_rotation_moves_source():
    a = beam_frame(Beam(gantry=90, couch=0), [0, 0, 0], "HFS").src
    b = beam_frame(Beam(gantry=90, couch=90), [0, 0, 0], "HFS").src
    assert np.isclose(np.linalg.norm(a), np.linalg.norm(b)) and not np.allclose(a, b)
    # the couch rotates about the room vertical axis = the patient's AP (y) axis when supine, so the
    # source height above the patient (y) is unchanged ...
    assert np.isclose(a[1], b[1])
    # ... and IEC 61217: couch +90 deg (CCW seen from above) swings the head away, so a gantry-90
    # source (patient left at couch 0) ends up at the patient's feet (inferior = -z in LPS)
    assert np.allclose(a, (1000, 0, 0), atol=1e-6) and np.allclose(b, (0, 0, -1000), atol=1e-6)


def test_collimator_rotates_jaws_only():
    f0 = beam_frame(Beam(gantry=0, collimator=0), [0, 0, 0], "HFS")
    f90 = beam_frame(Beam(gantry=0, collimator=90), [0, 0, 0], "HFS")
    assert np.allclose(f0.src, f90.src)
    assert np.isclose(abs(f0.u @ f90.v), 1.0)


def test_aperture_is_half_at_edge_and_one_inside():
    assert np.isclose(blurred_aperture(50.0, 0.0, 50.0, 50.0, 2.0), 0.5, atol=1e-6)
    assert blurred_aperture(0.0, 0.0, 50.0, 50.0, 2.0) > 0.999
    assert blurred_aperture(80.0, 0.0, 50.0, 50.0, 2.0) < 1e-6


# ---------------------------------------------------------------- dose curve
@pytest.mark.parametrize("name", list(MODELS))
def test_depth_dose_shape(name):
    m = MODELS[name]
    assert np.isclose(m.F(m.d_max_cm), 1.0, atol=1e-9)                # normalised at d_max
    d = np.linspace(0.0, m.d_max_cm, 50)
    assert np.all(np.diff(m.F(d)) > 0)                                # build-up is monotonic
    assert 0.08 < float(m.F(0.0)) < 0.25                              # plausible surface dose
    assert m.F(20.0) < m.F(10.0) < 1.0                                # falls off beyond d_max
    h = 1e-6
    d = np.linspace(0.01, 15, 50)
    assert np.allclose((m.F(d + h) - m.F(d - h)) / (2 * h), m.dF(d), atol=1e-6)


def test_energy_ordering():
    assert MODELS["6X"].d_max_cm < MODELS["10X"].d_max_cm < MODELS["15X"].d_max_cm


# ---------------------------------------------------------------- calibration
def test_calibration_monotonic_and_water():
    c = Calibration()
    assert np.isclose(c.to_red(np.array([0.0]))[0], 1.0)
    assert c.to_red(np.array([-1000.0]))[0] == 0.0
    x = np.linspace(-1000, 3000, 200)
    assert np.all(np.diff(c.to_red(x)) >= 0)


def test_calibration_csv(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("HU,RED\n-1000,0\n0,1\n1000,1.6\n")
    c = Calibration.from_csv(str(p))
    assert np.isclose(c.to_red(np.array([500.0]))[0], 1.3)
    with pytest.raises(ValueError):
        (tmp_path / "bad.csv").write_text("a,b\n")
        Calibration.from_csv(str(tmp_path / "bad.csv"))


# ---------------------------------------------------------------- ray tracing
def _cube(a=10.0):
    v = np.array([[x, y, z] for x in (-a, a) for y in (-a, a) for z in (-a, a)], float)
    f = []
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    for q in quads:
        f += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    f = np.array(f)
    if signed_volume(v, f) < 0:
        f = f[:, ::-1]
    return v, f


def test_mesh_tracer_cube_path_length():
    v, f = _cube(10.0)
    src = np.array([0.0, 0.0, 500.0])
    fr = beam_frame(Beam(gantry=0), [0, 0, 0], "HFS")  # axis for binning only
    tr = MeshTracer(v, f, src, np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 500.0)
    pts = np.array([[0, 0, -50.0], [3, 4, -50.0], [0, 0, 0.0], [30, 0, -50.0], [0, 0, 5.0]])
    path, wind = tr.path_inside(pts)
    assert np.isclose(path[0], 20.0, atol=1e-6)        # full pass through the cube
    assert np.isclose(path[1], 20.0 * np.hypot(1.0, 5.0 / 550.0), atol=1e-6)  # slanted chord
    assert np.isclose(path[2], 10.0, atol=1e-6)       # ends at the centre: half way
    assert path[3] == 0.0                              # misses
    assert np.isclose(path[4], 5.0, atol=1e-6)         # ends 5 mm inside
    assert wind[2] == 1 and wind[0] == 0


def test_mesh_tracer_oblique_cube():
    v, f = _cube(10.0)
    src = np.array([100.0, 0.0, 100.0])
    ax = -src / np.linalg.norm(src)
    u = np.cross([0, 1.0, 0], ax)
    u /= np.linalg.norm(u)
    vv = np.cross(ax, u)
    tr = MeshTracer(v, f, src, ax, u, vv, float(np.linalg.norm(src)))
    # ray through the cube centre at 45 deg: chord of a cube along the diagonal in the x-z plane = 20*sqrt(2)
    path, _ = tr.path_inside(np.array([[-100.0, 0.0, -100.0]]))
    assert np.isclose(path[0], 20 * np.sqrt(2), atol=1e-5)


def test_rad_depth_water_slab():
    red = np.zeros((40, 40, 40), np.float32)
    red[10:30] = 1.0  # water slab: z index 10..29 -> 20 voxels * 2 mm = 40 mm
    org, sp = np.zeros(3), np.array([2.0, 2.0, 2.0])
    src = np.array([40.0, 40.0, 500.0])
    d = rad_depth_points(red, org, sp, src, np.array([[40.0, 40.0, 0.0]]), ds=0.5)
    assert np.isclose(d[0], 2.0 * 0 + (59.0 - 19.0) * 1.0, atol=1.0) or np.isclose(d[0], 40.0, atol=1.0)
    red2 = red * 0.5
    d2 = rad_depth_points(red2, org, sp, src, np.array([[40.0, 40.0, 0.0]]), ds=0.5)
    assert np.isclose(d2[0] / d[0], 0.5, atol=0.02)


# ---------------------------------------------------------------- CT orientation
def test_reorient_flips_and_slice_order():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(5, 6, 7)).astype(np.float32)  # (k,j,i)
    # voxel (i,j,k) at world = (-i*1, -j*2 + 100, k*3): x and y reversed
    M = np.diag([-1.0, -2.0, 3.0])
    t = np.array([0.0, 100.0, 0.0])
    hu, sp, org, resampled = reorient_to_lps(data, M, t)
    assert not resampled and np.allclose(sp, (3.0, 2.0, 1.0))
    # canonical voxel (z,y,x): world x ascending. original i=6 is the smallest x (= -6)
    assert np.allclose(org, (-6.0, 100 - 2 * 5, 0.0))
    assert np.allclose(hu[0, 0, 0], data[0, 5, 6])
    assert np.allclose(hu[2, 3, 4], data[2, 5 - 3, 6 - 4])


def test_reorient_swapped_axes():
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)  # k,j,i
    # i runs along +y, j runs along +x
    M = np.array([[0, 1.0, 0], [1.0, 0, 0], [0, 0, 1.0]])
    hu, sp, org, res = reorient_to_lps(data, M, np.zeros(3))
    assert not res and hu.shape == (2, 4, 3)
    assert np.allclose(hu, np.transpose(data, (0, 2, 1)))


def test_oblique_is_resampled():
    data = np.ones((10, 10, 10), np.float32) * 100
    c, s = np.cos(np.deg2rad(20)), np.sin(np.deg2rad(20))
    M = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    hu, sp, org, res = reorient_to_lps(data, M, np.zeros(3))
    assert res and np.isclose(hu.max(), 100.0, atol=1e-3)


def test_resample_isotropic_keeps_bounds_and_values():
    hu = np.full((10, 20, 20), -1000.0, np.float32)
    hu[:, 5:15, 5:15] = 40.0
    v = CTVolume(hu, (3.0, 1.0, 1.0), (0.0, 0.0, 0.0))
    w = resample_isotropic(v, 2.0)
    lo, hi = v.bounds()
    lo2, hi2 = w.bounds()
    assert np.all(np.abs(lo - lo2) < 1e-6) and np.all(hi2 >= hi - 1e-6)
    assert np.isclose(w.hu[w.shape[0] // 2, w.shape[1] // 2, w.shape[2] // 2], 40.0, atol=1.0)


@pytest.mark.skipif(not os.path.isdir(REAL), reason="sample data missing")
@pytest.mark.parametrize("fn", sorted(os.listdir(REAL)) if os.path.isdir(REAL) else [])
def test_real_dicom_loads(fn):
    v = load_volume(os.path.join(REAL, fn))
    assert v.shape[1:] == (512, 512)
    assert v.hu.min() >= -1000 and v.hu.max() > 300
    air = np.mean(v.hu < -900)
    assert 0.05 < air < 0.8          # air + body (cropped-FOV slices have little air)
    assert not v.meta["synthetic"]


# ---------------------------------------------------------------- solid construction
def test_solid_is_watertight_slab():
    n = 11
    xs = np.linspace(0, 50, n)
    X, Y = np.meshgrid(xs, xs)
    verts = np.stack([X.ravel(), Y.ravel(), np.zeros(n * n)], 1)
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i
            faces += [[a, b, c], [a, c, d]]
    faces = np.array(faces)
    normals = np.tile([0, 0, 1.0], (n * n, 1))
    t = np.full(n * n, 5.0)
    v, f, info = build_solid(verts, faces, normals, t, 1.0)
    q = check_solid(v, f, info)
    assert q["watertight"] and q["winding_consistent"] and q["ok"]
    assert np.isclose(q["volume_mm3"], 50 * 50 * 5.0, rtol=1e-6)


def test_solid_reports_dropped_islands():
    n = 9
    xs = np.linspace(0, 40, n)
    X, Y = np.meshgrid(xs, xs)
    verts = np.stack([X.ravel(), Y.ravel(), np.zeros(n * n)], 1)
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i
            faces += [[a, b, c], [a, c, d]]
    faces = np.array(faces)
    t = np.full(n * n, 4.0)
    t[(np.abs(verts[:, 0] - 20) < 6)] = 0.0   # a thin strip splits the patch in two
    v, f, info = build_solid(verts, faces, np.tile([0, 0, 1.0], (n * n, 1)), t, 1.0)
    assert info["islands_dropped"] >= 1
    assert not check_solid(v, f, info)["ok"]   # flagged as not OK


# ---------------------------------------------------------------- end to end on a synthetic slab
def _water_box():
    hu = np.full((60, 70, 70), -1000.0, np.float32)
    hu[:, 30:70, :] = 0.0             # body occupies y >= 60 mm... flat anterior surface at y index 30
    return CTVolume(hu, (2.0, 2.0, 2.0), (-70.0, -70.0, -60.0))


def test_end_to_end_flat_phantom():
    from bolusplanner.pipeline import prepare_case, run_design, point_below_skin
    from bolusplanner.optimize import DesignParams
    case = prepare_case(_water_box(), h=2.0, remove_couch=False)
    beam = Beam("AP", gantry=0, field_x=60, field_y=60)
    iso = point_below_skin(case, beam, [0, 20, 0], 15.0)
    d = run_design(case, [beam], iso, iso, DesignParams())
    q = d.quality
    assert q["ok"] and q["islands_dropped"] == 0
    ev = d.evaluation
    assert ev["optimised"]["frac_in_range"] > 0.95
    assert ev["no_bolus"]["frac_in_range"] < 0.1
    # flat phantom normal incidence: thickness should be nearly uniform where the field is flat
    inf = d.pb.Aeff >= 0.97
    assert np.std(d.t[inf]) < 1.0
    assert d.t[inf].max() < 1.25 * np.median(d.t[inf])   # no single-vertex spikes
    assert 0.5 < np.mean(d.t[inf]) < 12
    # exact vs surrogate agreement
    assert ev["surrogate_error"] < 3.0
