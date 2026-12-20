# BolusPlanner

Patient-specific 3D-printed bolus design from CT: skin-surface extraction, per-vertex thickness
optimisation, radiological-depth dose evaluation, printable STL and Monte Carlo (EGSnrc) phantom export,
with a dark brown Qt GUI.

> **RESEARCH / EDUCATIONAL SOFTWARE - NOT A MEDICAL DEVICE.** The dose engine is a *generic*
> radiological-depth model (6X/10X/15X parameters are typical, **not commissioned beam data**). It is built to
> make designs that are *then verified* - it must not replace a commissioned TPS or Monte Carlo calculation,
> a physical fit check, or review by a qualified medical physicist.

## Run
    pip install -r requirements.txt
    python run_bolusplanner.py        # GUI (or: python -m bolusplanner)
    python -m pytest -q               # 28 tests

## Workflow (GUI)
1. **CT**: DICOM folder (series picker), NIfTI, or a bundled real sample slice. DICOM geometry (oblique, flipped,
   HFS/HFP/FFS/FFP) is converted to LPS. Load your scanner's HU-RED table (CSV `HU,RED`) via File menu.
2. **Prepare**: body segmentation (couch removal), skin mesh (marching cubes, Taubin-smoothed, outward normals).
3. **Beams**: gantry/collimator/couch (IEC 61217), field X/Y, energy, weight. Isocentre and the 100 % point are
   placed at a chosen depth below the skin along beam 1 through the cursor.
4. **Optimise**: thickness along normals; goal = skin layer (0.5-3 mm deep by default) within 95-107 % of open-field
   dose at the normalisation point. Re-linearised against the exact ray-traced mesh.
5. **Review**: no-bolus vs uniform vs optimised statistics, depth-dose, histogram, thickness map, 3-D view,
   dose overlay, print-quality checks. Edit thickness and re-evaluate exactly.
6. **Export**: STL (patient coordinates and print orientation), thickness CSV, JSON report, `.egsphant` +
   `_mc_setup.json` + bolus mask for Monte Carlo.

## Example cases and uploading your own
`sample_data/cases.json` defines five example setups on **real, de-identified CT slices** taken from public test
datasets (pydicom-data and dicompyler-core, both open-source). Each loads the CT, sets the beam and normalisation
depth, and prepares the case in one click ("Load example case" on the CT tab).

| Case | Scan | Setup | Result (optimised in 95-107 %) |
|---|---|---|---|
| Head AP | head, 0.48 mm | AP 80x80 | 99.9 % (flat 5 mm sheet: 93.9 %) |
| Head oblique | same head slice | gantry 30, 70x70 | 97.5 % (flat sheet: 98.5 %) |
| Abdomen AP | abdomen, 0.86 mm | AP 80x80 | 99.9 % (flat: 99.9 %) |
| Neck / upper back | lower neck, FFS | PA (gantry 180) 80x80 | 99.9 % (flat: 100 %) |
| Neck with airway | head-neck slice | AP 40x40, deep norm. | 30.6 % - challenging, warns |

Only 4 distinct real scans were obtainable, and each is a **single slice** (extruded along z for the demo).
"Head oblique" re-uses the head slice. Where the surface is nearly flat, a uniform sheet does as well as the
optimised one - that is expected, not a fault.

Use your own CT: **File / ZIP...** (DICOM file, NIfTI, or a .zip of a DICOM series), **DICOM folder...**, or drag
and drop a file, folder, zip or several slices onto the window. Zips are extracted to a temp folder with path checks.

## Method summary
- Point dose: `F(d)=K*B(d)*exp(-mu d)` (two-exponential build-up) at radiological depth `d` (ray-traced through the
  CT and, exactly, through the bolus mesh), x inverse-square x erf-blurred aperture.
- Optimiser: L-BFGS-B, analytic gradient, quadratic under/over-dose penalty at several skin depths, smoothness,
  material cost, bounds (no self-intersection in creases: narrow creases are bridged and flagged).
- Solid: skin patch (inner) + offset surface (outer) + walls; checks for watertightness, winding, volume, fold-over,
  dropped islands. A failing solid is flagged and export needs explicit confirmation.

## Limitations (read these)
- Only single real CT slices were available when this was built; they are extruded along z for demonstration
  (clearly flagged). Test with your own full 3-D CT.
- The dose model has no lateral electron transport or scatter from bolus edges beyond a Gaussian aperture blur,
  and no commissioned beam data. Typical errors vs MC are expected to be a few percent; quantify them with the
  exported phantom.
- Oblique incidence, air gaps and very sharp skin features are the main error sources.
- Printed-material electron density and infill must be measured; the default relative density is 1.0.
- Not validated clinically; no regulatory clearance.

## QA checklist before any real use
Verify with TPS/MC; measure material density; physical fit on patient/phantom; independent physicist review;
check couch/immobilisation removal in the CT; confirm CT HU-RED calibration.
