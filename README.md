**Patient-specific 3D-printed bolus design from CT** - skin-surface extraction, thickness optimisation,
dose evaluation, STL export and a Monte Carlo (EGSnrc) phantom, in a dark-brown desktop GUI.

![Results](docs/screenshot_results.jpg)

> ## ⚠️ Research and educational software - not a medical device
> The dose engine is a **generic radiological-depth model**. The 6X/10X/15X parameters are typical values,
> **not commissioned beam data**. It has not been validated clinically and has no regulatory clearance.
> Every design **must** be verified with a commissioned treatment planning system or Monte Carlo, checked for
> physical fit, and reviewed by a qualified medical physicist before any clinical use.

▶ **Watch the 30-second tutorial:** [`docs/tutorial_30s.mp4`](docs/tutorial_30s.mp4)

## Features
- **CT input:** DICOM series (series picker), single DICOM files, NIfTI, or a ZIP of a DICOM series; drag and drop.
  Handles flipped and oblique scans (resampled to an LPS grid) and HFS/HFP/FFS/FFP positions.
- **Skin surface:** body segmentation, couch removal, marching-cubes mesh with smoothing and outward normals.
- **Beam geometry:** IEC 61217 gantry, collimator and couch angles, field size, energy, weight, multiple beams.
- **Optimiser:** per-vertex thickness (L-BFGS-B, analytic gradient) that puts a chosen skin layer within a dose
  window, with smoothness and material terms, then re-linearised against the exact ray-traced mesh.
- **Dose evaluation:** exact radiological depth through the CT and through the bolus mesh; comparison of
  *no bolus* vs *uniform sheet* vs *optimised*; depth-dose, histogram, thickness map, dose overlay on the CT.
- **Printable solid:** watertight check, winding, fold-over, island detection, print orientation.
- **Manual editing:** scale, cap or locally add thickness, then re-evaluate exactly.
- **Export:** STL (patient coordinates and print orientation), thickness CSV, JSON report,
  `.egsphant` + `_mc_setup.json` + bolus mask for Monte Carlo.
- **Safeguards:** permanent disclaimer, failed print checks flagged, export needs explicit confirmation.

## Quick start
Needs Python 3.10 to 3.13.

```bash
git clone https://github.com/<your-user>/bolus-planner.git
cd bolus-planner
python -m venv venv
# Windows PowerShell:  .\venv\Scripts\Activate.ps1      macOS/Linux:  source venv/bin/activate
python -m pip install -r requirements.txt
python run_bolusplanner.py
```

On Linux, if the window does not open: `sudo apt install libxcb-cursor0`.

## Using it
1. **1 CT** - choose an example case and press *Load example case*, or use *File / ZIP...* /
   *DICOM folder...* / drag and drop your own scan.
2. **2 Beams / 3 Aim** - set the beam; click in a view to move the cursor; *Aim at cursor*.
3. **4 Design** - set the skin target depth and dose window, then *Optimise bolus*.
4. Review **Summary**, **Dose** and **Thickness / edit**; optionally edit thickness.
5. **Export / QA** - export the STL, report and Monte Carlo phantom.

| | |
|---|---|
| ![Beam setup](docs/screenshot_beam.jpg) | ![Dose](docs/screenshot_dose.jpg) |

## Example cases
`sample_data/cases.json` defines five setups on **real, de-identified single CT slices** (extruded along z
for the demo, flagged in the app):

| Case | Setup | Optimised in 95-107 % | Flat 5 mm sheet |
|---|---|---|---|
| Head, AP | AP 80x80 | 99.9 % | 93.9 % |
| Head, oblique | gantry 30, 70x70 | 97.5 % | 98.5 % |
| Abdomen, AP | AP 80x80 | 99.9 % | 99.9 % |
| Neck / upper back | PA (gantry 180) 80x80 | 99.9 % | 100 % |
| Neck with airway (hard) | AP 40x40, deep norm. | 30.6 % (warns) | 0.1 % |

Where the surface is nearly flat, a uniform sheet does as well as the optimised one - expected, not a fault.
The optimiser helps most on strongly curved surfaces. Numbers are from the engine's own model and
have **not** been compared with Monte Carlo.

## How it works
- **Point dose:** `F(d) = K * B(d) * exp(-mu d)` (two-exponential build-up) at radiological depth `d`,
  times inverse-square and an erf-blurred aperture that widens with depth.
- **Radiological depth:** ray-traced through the CT (HU to relative electron density, generic 120 kVp table or your
  own CSV) and, exactly, through the bolus mesh (Moller-Trumbore).
- **Optimisation:** thickness `t` along smoothed normals; surrogate `F(d0 + k t)` with quadratic under/over-dose
  penalties at several skin depths; narrow skin creases are bridged and flagged.
- **Solid:** inner surface = skin patch, outer = skin + t * normal, walls between; quality checks before export.

Coordinates are DICOM LPS (+x left, +y posterior, +z superior); arrays are (z, y, x).

## Project layout
```
run_bolusplanner.py        start the GUI
bolusplanner/
  ct_io.py  calibration.py  surface.py  raytrace.py  geometry.py
  dosemodel.py  optimize.py  meshio.py  meshutil.py  pipeline.py
  gui/  app.py  mainwindow.py  sliceview.py  theme.py
sample_data/               cases.json + real CT slices
tests/test_core.py         29 tests
docs/                      screenshots and tutorial video
```

## Tests
```bash
python -m pytest -q
```
Covers beam conventions, aperture and depth-dose shape, calibration, mesh ray-tracing, reorientation, loading the
real sample slices, watertight solids and an end-to-end flat-phantom design.

## Limitations
- Only single real CT slices were available for development; test on your own full 3-D CT.
- Generic dose model; no lateral electron transport or commissioned data. Expect errors of a few percent or more,
  worst at oblique incidence, air gaps, sharp skin features and in the penumbra.
- The default bolus relative electron density is 1.0; measure your material and infill.
- The optimiser's per-pass changes were still shrinking (about 4 %) at the default 4 refinement passes.
- Not validated clinically.

## QA checklist before any real use
- [ ] Recalculate in a commissioned TPS or with Monte Carlo (`.egsphant` is exported)
- [ ] Measure the printed material's electron density and infill; set it in the app
- [ ] Confirm the CT HU-to-density calibration matches the scanner
- [ ] Check couch/immobilisation removal on the CT
- [ ] Test-fit the print on the patient or a phantom; check air gaps
- [ ] Independent review by a qualified medical physicist

## Credits and data
Example CT slices come from open-source test datasets: [pydicom-data](https://github.com/pydicom/pydicom-data)
and [dicompyler-core](https://github.com/dicompyler/dicompyler-core). They are de-identified test images;
check their licences if you redistribute them. Built with NumPy, SciPy, scikit-image, pydicom, nibabel, trimesh,
numpy-stl, Matplotlib and PySide6.

## License
Add a `LICENSE` file (for example MIT). Third-party sample data keeps its own licence.
