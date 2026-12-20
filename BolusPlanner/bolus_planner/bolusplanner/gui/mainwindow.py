"""BolusPlanner main window (dark brown)."""
from __future__ import annotations

import json
import os
import traceback

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from .. import DISCLAIMER, __version__
from ..calibration import Calibration
from ..ct_io import extrude_slices, load_volume, scan_dicom_folder, load_dicom_series
from ..dosemodel import MODELS
from ..geometry import PATIENT_POSITIONS, Beam
from ..optimize import DesignParams
from ..pipeline import (evaluate_edited, export_all, make_context, point_below_skin, prepare_case,
                        run_design)
from . import theme
from .sliceview import SliceView, _colormap_rgba, GEOM

SAMPLE_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "sample_data"))
SAMPLE_DIR = os.path.join(SAMPLE_ROOT, "real_dicom")
CASES_JSON = os.path.join(SAMPLE_ROOT, "cases.json")


# ------------------------------------------------------------------------------------------
class Worker(QtCore.QThread):
    progress = QtCore.Signal(float, str)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(lambda f, m="": self.progress.emit(float(f), str(m))))
        except Exception as e:  # noqa
            self.failed.emit(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")


def dspin(lo, hi, val, step=1.0, dec=1, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi); s.setValue(val); s.setSingleStep(step); s.setDecimals(dec)
    if suffix:
        s.setSuffix(suffix)
    return s


class MplPanel(QtWidgets.QWidget):
    def __init__(self, projection=None, parent=None, tight=True):
        super().__init__(parent)
        self.fig = Figure(figsize=(4, 3), dpi=100, tight_layout=tight)
        self.canvas = FigureCanvas(self.fig)
        self.ax = self.fig.add_subplot(111, projection=projection)
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)

    def redraw(self):
        self.canvas.draw_idle()


# ------------------------------------------------------------------------------------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setWindowTitle(f"BolusPlanner {__version__} - patient-specific 3D-printed bolus (research use)")
        self.resize(1560, 940)
        self.raw = None          # CTVolume as loaded
        self.case = None
        self.design = None
        self.baseline_design = None
        self.calib = Calibration()
        self.series = []
        self.worker = None
        self._dose_cache = None
        self._build_ui()
        self._set_state()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        # banner
        banner = QtWidgets.QLabel("  RESEARCH / EDUCATIONAL SOFTWARE - NOT A MEDICAL DEVICE.  Generic dose model; "
                                  "every design must be verified with a commissioned TPS or Monte Carlo and a "
                                  "physical fit check before any clinical use.")
        banner.setStyleSheet(f"background:{theme.ACCENT_LO}; color:white; padding:6px; font-weight:600;")
        banner.setWordWrap(True)

        # ---- left panel: workflow steps as a vertical tab rail
        steps = QtWidgets.QTabWidget(); steps.setTabPosition(QtWidgets.QTabWidget.North); steps.tabBar().setExpanding(True)
        steps.setObjectName("steps"); self.steps = steps
        for label, grp in (("1 CT", self._case_group()), ("2 Beams", self._beam_group()),
                           ("3 Aim", self._plan_group()), ("4 Design", self._param_group())):
            page = QtWidgets.QWidget(); pl = QtWidgets.QVBoxLayout(page); pl.setContentsMargins(8, 8, 8, 8)
            pl.addWidget(grp); pl.addStretch(1)
            sc = QtWidgets.QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(page)
            sc.setFrameShape(QtWidgets.QFrame.NoFrame)
            steps.addTab(sc, label)
        scroll = steps
        scroll.setMinimumWidth(400); scroll.setMaximumWidth(450)

        # ---- centre views
        self.views = {p: SliceView(p) for p in ("axial", "coronal", "sagittal")}
        for v in self.views.values():
            v.cursorChanged.connect(self._cursor_changed)
        self.view3d = MplPanel("3d", tight=False)
        grid = QtWidgets.QGridLayout(); grid.setSpacing(8)
        grid.addWidget(self.views["axial"], 0, 0, 3, 1)
        grid.addWidget(self.views["coronal"], 0, 1); grid.addWidget(self.views["sagittal"], 1, 1)
        grid.addWidget(self.view3d, 2, 1)
        grid.setColumnStretch(0, 5); grid.setColumnStretch(1, 3)
        for r in range(3):
            grid.setRowStretch(r, 1)
        centre = QtWidgets.QWidget(); centre.setLayout(grid)
        wl = QtWidgets.QHBoxLayout()
        self.lvl = QtWidgets.QSlider(Qt.Horizontal); self.lvl.setRange(-600, 1200); self.lvl.setValue(40)
        self.wid = QtWidgets.QSlider(Qt.Horizontal); self.wid.setRange(50, 3000); self.wid.setValue(400)
        self.lvl.valueChanged.connect(self._wl); self.wid.valueChanged.connect(self._wl)
        self.cb_bolus = QtWidgets.QCheckBox("bolus"); self.cb_bolus.setChecked(True)
        self.cb_dose = QtWidgets.QCheckBox("dose"); self.cb_dose.setChecked(True)
        self.cb_bolus.toggled.connect(self._refresh_overlays); self.cb_dose.toggled.connect(self._refresh_overlays)
        self.cursor_lbl = QtWidgets.QLabel("-"); self.cursor_lbl.setObjectName("muted")
        for w in (QtWidgets.QLabel("level"), self.lvl, QtWidgets.QLabel("width"), self.wid, self.cb_bolus, self.cb_dose,
                  self.cursor_lbl):
            wl.addWidget(w)
        cl = QtWidgets.QVBoxLayout(); cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(centre, 1); cl.addLayout(wl)
        cw = QtWidgets.QWidget(); cw.setLayout(cl)

        # ---- right: results
        right = self._results_tabs()
        right.setMinimumWidth(430); right.setMaximumWidth(560)

        split = QtWidgets.QSplitter()
        split.addWidget(scroll); split.addWidget(cw); split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([400, 700, 470])

        central = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(central); cv.setContentsMargins(0, 0, 0, 0); cv.setSpacing(0)
        head = QtWidgets.QFrame(); head.setObjectName("header")
        hl = QtWidgets.QHBoxLayout(head); hl.setContentsMargins(16, 8, 16, 8)
        logo = QtWidgets.QLabel("BOLUS<span style='color:%s'>PLANNER</span>" % theme.ACCENT_HI); logo.setObjectName("logo")
        logo.setTextFormat(Qt.RichText)
        sub = QtWidgets.QLabel("CT  ->  skin surface  ->  thickness optimisation  ->  STL"); sub.setObjectName("muted")
        self.chips = {k: QtWidgets.QLabel(k) for k in ("CT", "Case", "Design")}
        hl.addWidget(logo); hl.addSpacing(14); hl.addWidget(sub); hl.addStretch(1)
        for c in self.chips.values():
            c.setObjectName("chip"); c.setProperty("on", False); hl.addWidget(c)
        cv.addWidget(head); cv.addWidget(banner); cv.addWidget(split, 1)
        self.setCentralWidget(central)

        self.progress = QtWidgets.QProgressBar(); self.progress.setRange(0, 1000); self.progress.setMaximumWidth(280)
        self.status = self.statusBar(); self.status.addPermanentWidget(self.progress)
        self.progress.hide()
        self.status.showMessage("Load a CT series, or use the bundled real sample slices.")

        mb = self.menuBar(); fm = mb.addMenu("&File")
        for text, fn in (("Open DICOM folder...", self._open_folder), ("Open NIfTI / DICOM file...", self._open_file),
                         ("Load HU-RED calibration CSV...", self._open_calib), ("Quit", self.close)):
            a = fm.addAction(text); a.triggered.connect(fn)
        hm = mb.addMenu("&Help"); a = hm.addAction("About / disclaimer"); a.triggered.connect(self._about)

    def _case_group(self):
        g = QtWidgets.QGroupBox("1  CT data"); f = QtWidgets.QFormLayout(g)
        row = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("DICOM folder..."); b1.clicked.connect(self._open_folder)
        b2 = QtWidgets.QPushButton("File..."); b2.clicked.connect(self._open_file)
        row.addWidget(b1); row.addWidget(b2)
        f.addRow(row)
        b2.setText("File / ZIP...")
        b1.setToolTip("Choose a folder containing a DICOM CT series")
        b2.setToolTip("DICOM file, NIfTI (.nii/.nii.gz) or a .zip of a DICOM series. You can also drag and drop onto the window.")
        self.case_combo = QtWidgets.QComboBox()
        self.cases = []
        try:
            with open(CASES_JSON, encoding="utf-8") as fh:
                self.cases = json.load(fh)
        except Exception:  # noqa
            self.cases = []
        for c in self.cases:
            self.case_combo.addItem(c["title"])
        self.case_desc = QtWidgets.QLabel(""); self.case_desc.setObjectName("muted"); self.case_desc.setWordWrap(True)
        self.case_combo.currentIndexChanged.connect(self._case_changed)
        b3 = QtWidgets.QPushButton("Load example case"); b3.setObjectName("primary"); b3.clicked.connect(self._load_case)
        f.addRow(QtWidgets.QLabel("Example cases (real CT slices):")); f.addRow(self.case_combo); f.addRow(self.case_desc); f.addRow(b3)
        self._case_changed()
        self._pending_case = None
        self.series_combo = QtWidgets.QComboBox(); self.series_combo.setVisible(False)
        b4 = QtWidgets.QPushButton("Load selected series"); b4.setVisible(False); b4.clicked.connect(self._load_selected_series)
        self.series_btn = b4
        f.addRow(self.series_combo); f.addRow(b4)
        self.extrude_cb = QtWidgets.QCheckBox("Extrude single slices (DEMO geometry only)")
        self.extrude_cb.setChecked(True)
        self.extrude_len = dspin(40, 400, 120, 10, 0, " mm")
        f.addRow(self.extrude_cb); f.addRow("extrude length", self.extrude_len)
        self.h_spin = dspin(1.0, 4.0, 2.0, 0.5, 1, " mm"); f.addRow("working voxel", self.h_spin)
        self.thr_spin = dspin(-900, -100, -400, 50, 0, " HU"); f.addRow("skin threshold", self.thr_spin)
        self.couch_cb = QtWidgets.QCheckBox("remove couch / table"); self.couch_cb.setChecked(True); f.addRow(self.couch_cb)
        self.pos_combo = QtWidgets.QComboBox(); self.pos_combo.addItems(PATIENT_POSITIONS)
        f.addRow("patient position", self.pos_combo)
        self.calib_lbl = QtWidgets.QLabel("generic 120 kVp (replace with your scanner's!)"); self.calib_lbl.setObjectName("muted")
        self.calib_lbl.setWordWrap(True)
        f.addRow("HU-RED", self.calib_lbl)
        self.prep_btn = QtWidgets.QPushButton("Prepare case (segment + skin surface)")
        self.prep_btn.clicked.connect(self._prepare)
        f.addRow(self.prep_btn)
        self.ct_info = QtWidgets.QLabel("no CT loaded"); self.ct_info.setObjectName("muted"); self.ct_info.setWordWrap(True)
        f.addRow(self.ct_info)
        return g

    def _beam_group(self):
        g = QtWidgets.QGroupBox("2  Beams"); v = QtWidgets.QVBoxLayout(g)
        self.beam_tbl = QtWidgets.QTableWidget(0, 8)
        self.beam_tbl.setHorizontalHeaderLabels(["name", "G", "C", "T", "X mm", "Y mm", "MV", "wt"])
        for _c, _t in ((1, "Gantry angle (deg, IEC 61217)"), (2, "Collimator angle (deg)"), (3, "Couch angle (deg)"), (6, "Energy"), (7, "Relative weight")):
            self.beam_tbl.horizontalHeaderItem(_c).setToolTip(_t)
        self.beam_tbl.verticalHeader().setVisible(False); self.beam_tbl.setAlternatingRowColors(True)
        self.beam_tbl.setMinimumHeight(120)
        self.beam_tbl.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.beam_tbl.horizontalHeader().setSectionResizeMode(6, QtWidgets.QHeaderView.ResizeToContents)
        self.beam_tbl.cellChanged.connect(lambda *_: self._beams_edited())
        v.addWidget(self.beam_tbl)
        r = QtWidgets.QHBoxLayout()
        a = QtWidgets.QPushButton("+ beam"); a.clicked.connect(lambda: self._add_beam())
        d = QtWidgets.QPushButton("- remove"); d.clicked.connect(self._del_beam)
        r.addWidget(a); r.addWidget(d); v.addLayout(r)
        self._add_beam(Beam("AP", 0, 0, 0, 80, 80, "6X", 1.0))
        return g

    def _add_beam(self, b: Beam = None):
        b = b or Beam(f"B{self.beam_tbl.rowCount() + 1}", 0, 0, 0, 80, 80, "6X", 1.0)
        self.beam_tbl.blockSignals(True)
        r = self.beam_tbl.rowCount(); self.beam_tbl.insertRow(r)
        for c, val in enumerate([b.name, b.gantry, b.collimator, b.couch, b.field_x, b.field_y]):
            self.beam_tbl.setItem(r, c, QtWidgets.QTableWidgetItem(str(val)))
        cb = QtWidgets.QComboBox(); cb.addItems(list(MODELS)); cb.setCurrentText(b.energy)
        cb.currentTextChanged.connect(lambda *_: self._beams_edited())
        self.beam_tbl.setCellWidget(r, 6, cb)
        self.beam_tbl.setItem(r, 7, QtWidgets.QTableWidgetItem(str(b.weight)))
        self.beam_tbl.blockSignals(False)
        self._beams_edited()

    def _del_beam(self):
        r = self.beam_tbl.currentRow()
        if r >= 0 and self.beam_tbl.rowCount() > 1:
            self.beam_tbl.removeRow(r); self._beams_edited()

    def beams(self):
        out = []
        for r in range(self.beam_tbl.rowCount()):
            g = lambda c: self.beam_tbl.item(r, c).text()
            try:
                out.append(Beam(g(0) or f"B{r + 1}", float(g(1)), float(g(2)), float(g(3)), float(g(4)), float(g(5)),
                                self.beam_tbl.cellWidget(r, 6).currentText(), float(g(7))))
            except ValueError:
                raise ValueError(f"Beam table row {r + 1} has a non-numeric entry.")
        for b in out:
            if b.field_x <= 0 or b.field_y <= 0 or b.weight <= 0:
                raise ValueError(f"Beam {b.name}: field size and weight must be positive.")
        return out

    def _beams_edited(self):
        if hasattr(self, "views"):
            self._refresh_overlays()

    def _plan_group(self):
        g = QtWidgets.QGroupBox("3  Isocentre / normalisation"); f = QtWidgets.QFormLayout(g)
        self.aim_btn = QtWidgets.QPushButton("Aim at cursor (centre of the field)")
        self.aim_btn.clicked.connect(self._aim_from_cursor)
        self.aim_lbl = QtWidgets.QLabel("aim point: cursor"); self.aim_lbl.setObjectName("muted")
        self.iso_depth = dspin(0, 200, 15, 1, 1, " mm")
        self.iso_depth.setToolTip("Isocentre and 100 % normalisation point are placed this deep below the skin along beam 1.")
        f.addRow(self.aim_btn); f.addRow("depth below skin", self.iso_depth)
        self.iso_lbl = QtWidgets.QLabel("-"); self.iso_lbl.setObjectName("muted"); self.iso_lbl.setWordWrap(True)
        f.addRow(self.iso_lbl)
        self.aim_point = None
        return g

    def _param_group(self):
        g = QtWidgets.QGroupBox("4  Bolus design"); f = QtWidgets.QFormLayout(g)
        d = DesignParams()
        self.p_zmin = dspin(0.1, 5, d.z_min_mm, 0.1, 1, " mm"); self.p_zmax = dspin(1, 10, d.target_depth_mm, 0.5, 1, " mm")
        self.p_dmin = dspin(50, 100, d.dose_min_pct, 1, 1, " %"); self.p_dmax = dspin(100, 130, d.dose_max_pct, 1, 1, " %")
        self.p_rho = dspin(0.5, 1.5, d.rho_bolus, 0.01, 3, ""); self.p_tmax = dspin(2, 40, d.t_max_mm, 1, 1, " mm")
        self.p_edge = dspin(0.2, 5, d.t_edge_mm, 0.1, 1, " mm"); self.p_margin = dspin(0, 50, d.margin_mm, 1, 0, " mm")
        self.p_taper = dspin(1, 40, d.taper_mm, 1, 0, " mm"); self.p_smooth = dspin(0, 5, d.smooth_weight, 0.1, 2, "")
        self.p_refine = QtWidgets.QSpinBox(); self.p_refine.setRange(0, 10); self.p_refine.setValue(d.refine_iters)
        self.p_uniform = dspin(1, 20, d.uniform_compare_mm, 0.5, 1, " mm")
        for lbl, w, tip in (
                ("skin target: from", self.p_zmin, "Shallowest depth below the skin surface that must be covered"),
                ("... down to", self.p_zmax, "Deepest depth of the skin layer that must be covered"),
                ("dose min", self.p_dmin, "Of the open-field dose at the normalisation point"),
                ("dose max", self.p_dmax, ""),
                ("bolus rel. e-density", self.p_rho, "Measure it for your printing material and infill!"),
                ("max thickness", self.p_tmax, ""), ("trim below", self.p_edge, "Thinner parts are cut from the printed model"),
                ("margin past field", self.p_margin, ""), ("edge taper", self.p_taper, ""),
                ("smoothness", self.p_smooth, "Higher = easier to print / fit, less exact dose"),
                ("refinement passes", self.p_refine, "Re-linearises against the exact traced mesh"),
                ("uniform compare", self.p_uniform, "Flat sheet used as the comparison design")):
            w.setToolTip(tip); f.addRow(lbl, w)
        self.run_btn = QtWidgets.QPushButton("Optimise bolus"); self.run_btn.setObjectName("primary")
        self.run_btn.setMinimumHeight(36); self.run_btn.clicked.connect(self._run)
        f.addRow(self.run_btn)
        return g

    def params(self) -> DesignParams:
        return DesignParams(z_min_mm=self.p_zmin.value(), target_depth_mm=self.p_zmax.value(),
                            dose_min_pct=self.p_dmin.value(), dose_max_pct=self.p_dmax.value(),
                            rho_bolus=self.p_rho.value(), t_max_mm=self.p_tmax.value(), t_edge_mm=self.p_edge.value(),
                            margin_mm=self.p_margin.value(), taper_mm=self.p_taper.value(),
                            smooth_weight=self.p_smooth.value(), refine_iters=self.p_refine.value(),
                            uniform_compare_mm=self.p_uniform.value())

    # ------------------------------------------------------------------ results
    def _results_tabs(self):
        tabs = QtWidgets.QTabWidget()
        # summary
        s = QtWidgets.QWidget(); sl = QtWidgets.QVBoxLayout(s)
        self.verdict = QtWidgets.QLabel("No design yet"); self.verdict.setObjectName("h1"); self.verdict.setWordWrap(True)
        sl.addWidget(self.verdict)
        self.sum_tbl = QtWidgets.QTableWidget(0, 4)
        self.sum_tbl.setHorizontalHeaderLabels(["", "no bolus", f"uniform", "optimised"])
        self.sum_tbl.verticalHeader().setVisible(False)
        self.sum_tbl.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.sum_tbl.setMinimumHeight(330)
        self.sum_tbl.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        sl.addWidget(self.sum_tbl)
        self.warn_box = QtWidgets.QPlainTextEdit(); self.warn_box.setReadOnly(True)
        sl.addWidget(QtWidgets.QLabel("Warnings and checks")); sl.addWidget(self.warn_box, 1)
        tabs.addTab(s, "Summary")
        # plots
        self.plot_dd = MplPanel(); self.plot_hist = MplPanel(); self.plot_thk = MplPanel()
        p = QtWidgets.QWidget(); pl = QtWidgets.QVBoxLayout(p)
        pl.addWidget(self.plot_dd, 1); pl.addWidget(self.plot_hist, 1)
        tabs.addTab(p, "Dose")
        t = QtWidgets.QWidget(); tl = QtWidgets.QVBoxLayout(t)
        tl.addWidget(self.plot_thk, 1)
        tl.addWidget(self._edit_box())
        tabs.addTab(t, "Thickness / edit")
        # export
        e = QtWidgets.QWidget(); el = QtWidgets.QVBoxLayout(e)
        self.name_edit = QtWidgets.QLineEdit("bolus"); self.name_edit.setPlaceholderText("file name stem")
        el.addWidget(QtWidgets.QLabel("File name stem")); el.addWidget(self.name_edit)
        self.dose_btn = QtWidgets.QPushButton("Compute dose overlay on current slices"); self.dose_btn.clicked.connect(self._dose_overlay)
        el.addWidget(self.dose_btn)
        self.export_btn = QtWidgets.QPushButton("Export STL + report + MC phantom ..."); self.export_btn.setObjectName("primary")
        self.export_btn.setMinimumHeight(36); self.export_btn.clicked.connect(self._export)
        el.addWidget(self.export_btn)
        self.export_log = QtWidgets.QPlainTextEdit(); self.export_log.setReadOnly(True)
        el.addWidget(self.export_log, 1)
        qa = QtWidgets.QLabel(
            "Before printing / treating:\n"
            " - Verify dose with a commissioned TPS or Monte Carlo (.egsphant is exported).\n"
            " - Measure the printed material's electron density and infill; set it above.\n"
            " - Check physical fit on the patient or a phantom; check air gaps.\n"
            " - Review by a qualified medical physicist.")
        qa.setObjectName("muted"); qa.setWordWrap(True); el.addWidget(qa)
        tabs.addTab(e, "Export / QA")
        return tabs

    def _edit_box(self):
        g = QtWidgets.QGroupBox("Manual thickness edit (re-evaluated exactly)")
        f = QtWidgets.QGridLayout(g)
        self.e_scale = dspin(0.5, 1.5, 1.0, 0.05, 2, " x")
        self.e_cap = dspin(0.5, 40, 15, 0.5, 1, " mm")
        self.e_delta = dspin(-10, 10, 1.0, 0.5, 1, " mm"); self.e_rad = dspin(2, 100, 15, 1, 0, " mm")
        b1 = QtWidgets.QPushButton("Scale all"); b1.clicked.connect(lambda: self._edit("scale"))
        b2 = QtWidgets.QPushButton("Cap at max"); b2.clicked.connect(lambda: self._edit("cap"))
        b3 = QtWidgets.QPushButton("Add around cursor"); b3.clicked.connect(lambda: self._edit("local"))
        b4 = QtWidgets.QPushButton("Revert to optimised"); b4.clicked.connect(self._revert)
        f.addWidget(self.e_scale, 0, 0); f.addWidget(b1, 0, 1)
        f.addWidget(self.e_cap, 1, 0); f.addWidget(b2, 1, 1)
        f.addWidget(self.e_delta, 2, 0); f.addWidget(self.e_rad, 2, 1); f.addWidget(b3, 2, 2)
        f.addWidget(b4, 3, 0, 1, 3)
        self.edit_box = g
        return g

    # ------------------------------------------------------------------ state
    def _set_state(self):
        if hasattr(self, "chips"):
            for k, on in (("CT", self.raw is not None), ("Case", self.case is not None), ("Design", self.design is not None)):
                c = self.chips[k]; c.setProperty("on", bool(on)); c.style().unpolish(c); c.style().polish(c)
        has_raw = self.raw is not None
        has_case = self.case is not None
        has_des = self.design is not None
        busy = self.worker is not None and self.worker.isRunning()
        self.prep_btn.setEnabled(has_raw and not busy)
        self.run_btn.setEnabled(has_case and not busy)
        self.aim_btn.setEnabled(has_case and not busy)
        self.export_btn.setEnabled(has_des and not busy)
        self.dose_btn.setEnabled(has_des and not busy)
        self.edit_box.setEnabled(has_des and not busy)

    def _busy(self, label, fn, on_done):
        if self.worker is not None and self.worker.isRunning():
            return
        self.progress.setValue(0); self.progress.show(); self.status.showMessage(label)
        w = Worker(fn, self)
        w.progress.connect(lambda f, m: (self.progress.setValue(int(f * 1000)), self.status.showMessage(f"{label}: {m}")))
        w.done.connect(lambda r: self._finish(on_done, r))
        w.failed.connect(self._fail)
        self.worker = w
        self._set_state_busy()
        w.start()

    def _set_state_busy(self):
        for b in (self.prep_btn, self.run_btn, self.aim_btn, self.export_btn, self.dose_btn):
            b.setEnabled(False)
        self.edit_box.setEnabled(False)

    def _finish(self, on_done, r):
        self.progress.hide()
        self.worker.wait(); self.worker = None
        try:
            on_done(r)
        except Exception as e:  # noqa
            self._error(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")
        self._set_state()

    def _fail(self, msg):
        self.progress.hide()
        if self.worker is not None:
            self.worker.wait(); self.worker = None
        self._set_state()
        self.status.showMessage("Failed.")
        self._error(msg)

    def _error(self, msg):
        m = QtWidgets.QMessageBox(self); m.setIcon(QtWidgets.QMessageBox.Critical)
        m.setWindowTitle("Error"); m.setText(msg.split("\n\n")[0]); m.setDetailedText(msg)
        m.exec()

    # ------------------------------------------------------------------ loading
    def _open_folder(self, p=None):
        if not isinstance(p, str) or not p:
            p = QtWidgets.QFileDialog.getExistingDirectory(self, "DICOM folder")
        if not p:
            return
        try:
            self.series = scan_dicom_folder(p)
        except Exception as e:  # noqa
            return self._error(f"{type(e).__name__}: {e}")
        if not self.series:
            return self._error("No CT series found in that folder.")
        self.series_combo.clear()
        for s in self.series:
            self.series_combo.addItem(s.label())
        vis = len(self.series) > 1
        self.series_combo.setVisible(vis); self.series_btn.setVisible(vis)
        if not vis:
            self._load_series(self.series[0])
        else:
            self.status.showMessage(f"{len(self.series)} series found - pick one and press 'Load selected series'.")

    def _load_selected_series(self):
        self._load_series(self.series[self.series_combo.currentIndex()])

    def _open_file(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "CT file", "", "CT (*.nii *.nii.gz *.dcm *.zip);;All (*)")
        if p:
            self._ingest(p)

    def _case_changed(self):
        i = self.case_combo.currentIndex()
        if 0 <= i < len(self.cases):
            c = self.cases[i]
            self.case_desc.setText(f"[{c.get('difficulty', '')}] {c['description']}")

    def _load_case(self):
        i = self.case_combo.currentIndex()
        if not (0 <= i < len(self.cases)):
            return
        c = self.cases[i]
        path = os.path.join(SAMPLE_DIR, c["file"])
        if not os.path.exists(path):
            return self._error(f"Example file missing: {c['file']}")
        self._pending_case = c
        self.extrude_cb.setChecked(True); self.extrude_len.setValue(float(c.get("extrude_mm", 120)))
        self._load_path(path)

    def _apply_case_preset(self, c):
        self.beam_tbl.blockSignals(True)
        self.beam_tbl.setRowCount(0)
        self.beam_tbl.blockSignals(False)
        for b in c["beams"]:
            self._add_beam(Beam(b["name"], b["gantry"], b["collimator"], b["couch"], b["field_x"], b["field_y"],
                                b["energy"], b["weight"]))
        self.iso_depth.setValue(float(c.get("iso_depth", 15)))

    def _ingest(self, path):
        """Open anything the user hands over: DICOM file/folder, NIfTI, or a .zip of a DICOM series."""
        path = str(path)
        self._pending_case = None
        if os.path.isdir(path):
            return self._open_folder(path)
        if path.lower().endswith(".zip"):
            import tempfile
            import zipfile
            dest = tempfile.mkdtemp(prefix="bolusplanner_zip_")
            root = os.path.realpath(dest)
            try:
                with zipfile.ZipFile(path) as z:
                    for m in z.infolist():
                        tgt = os.path.realpath(os.path.join(dest, m.filename))
                        if not (tgt == root or tgt.startswith(root + os.sep)):
                            raise ValueError("Unsafe path inside zip file; refusing to extract.")
                        if m.file_size > 2 * 1024 ** 3:
                            raise ValueError("A file inside the zip is larger than 2 GB.")
                    z.extractall(dest)
            except Exception as e:  # noqa
                return self._error(f"Could not read the zip: {e}")
            return self._open_folder(dest)
        self._load_path(path)

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        urls = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        if not urls:
            return
        if len(urls) > 1 and all(os.path.isfile(u) for u in urls):
            urls = [os.path.dirname(urls[0])]      # several slices dropped -> read their folder as a series
        self._ingest(urls[0])

    def _load_path(self, p):
        self._busy("Loading CT", lambda prog: load_volume(p, prog), self._loaded)

    def _load_series(self, s):
        self._busy("Loading CT", lambda prog: load_dicom_series(s, prog), self._loaded)

    def _loaded(self, vol):
        warnings = []
        if vol.shape[0] < 5:
            if self.extrude_cb.isChecked():
                vol = extrude_slices(vol, self.extrude_len.value())
            else:
                warnings.append("Fewer than 5 slices: skin surface will be unreliable.")
        self.raw = vol
        self.case = None; self.design = None; self.baseline_design = None; self._dose_cache = None
        if vol.patient_position in PATIENT_POSITIONS:
            self.pos_combo.setCurrentText(vol.patient_position)
        self.ct_info.setText(vol.describe() + "\n" + "\n".join(vol.meta.get("warnings", []) + warnings))
        for v in self.views.values():
            v.set_volume(vol)
        self._refresh_overlays(); self._clear_results()
        self.status.showMessage("CT loaded. Choose beam geometry, then 'Prepare case'.")
        self._set_state()
        if self._pending_case is not None:
            c, self._pending_case = self._pending_case, None
            self._apply_case_preset(c)
            self._prepare()

    def _open_calib(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "HU,RED CSV", "", "CSV (*.csv *.txt)")
        if not p:
            return
        try:
            self.calib = Calibration.from_csv(p)
        except Exception as e:  # noqa
            return self._error(f"Could not read calibration: {e}")
        self.calib_lbl.setText(f"{self.calib.name} ({len(self.calib.hu)} points)")
        self.case = None; self.design = None; self._set_state()

    # ------------------------------------------------------------------ prepare
    def _prepare(self):
        vol = self.raw
        vol.patient_position = self.pos_combo.currentText()
        h, thr, couch, calib = self.h_spin.value(), self.thr_spin.value(), self.couch_cb.isChecked(), self.calib
        self._busy("Preparing", lambda prog: prepare_case(vol, calib, h, thr, couch, prog), self._prepared)

    def _prepared(self, case):
        self.case = case; self.design = None; self.baseline_design = None; self._dose_cache = None
        for v in self.views.values():
            v.set_volume(case.vol)
        n_cap = int((~case.skin.is_skin).sum())
        self.ct_info.setText(self.raw.describe() + f"\nworking grid {case.vol.describe()}\n"
                             f"skin mesh: {len(case.skin.verts)} vertices"
                             + ("\n" + "\n".join(case.meta.get("warnings", [])) if case.meta.get("warnings") else ""))
        idx = np.argwhere(case.body)
        c = case.vol.kji_to_world(idx.mean(0))[0]
        self.aim_point = c
        for v in self.views.values():
            v.set_cursor(c)
        self.aim_lbl.setText(f"aim point {np.round(c, 1)}")
        self._update_iso()
        self._clear_results(); self._refresh_overlays()
        self.status.showMessage("Case ready. Click in a view to move the cursor, 'Aim at cursor', then 'Optimise bolus'.")

    def _aim_from_cursor(self):
        self.aim_point = self.views["axial"].cursor.copy()
        self._update_iso()

    def _update_iso(self):
        if self.case is None or self.aim_point is None:
            return
        try:
            b = self.beams()[0]
            self.iso = point_below_skin(self.case, b, self.aim_point, self.iso_depth.value())
            self.iso_lbl.setText(f"isocentre / normalisation point: {np.round(self.iso, 1)} mm")
        except Exception as e:  # noqa
            self.iso = None
            self.iso_lbl.setText(f"! {e}")
        self._refresh_overlays()

    # ------------------------------------------------------------------ run
    def _run(self):
        try:
            beams = self.beams(); params = self.params()
            self._update_iso()
            if getattr(self, "iso", None) is None:
                raise ValueError("No valid isocentre: the first beam must pass through the patient at the aim point.")
        except Exception as e:  # noqa
            return self._error(str(e))
        case, iso = self.case, self.iso
        self._busy("Optimising", lambda prog: run_design(case, beams, iso, iso, params, prog), self._designed)

    def _designed(self, d):
        self.design = d; self.baseline_design = d; self._dose_cache = None
        self._show_design()
        self.status.showMessage("Design finished. Review the quality checks before exporting.")

    def _clear_results(self):
        self.verdict.setText("No design yet"); self.verdict.setStyleSheet("")
        self.sum_tbl.setRowCount(0); self.warn_box.clear()
        for p in (self.plot_dd, self.plot_hist, self.plot_thk, self.view3d):
            p.fig.clear();
        self.view3d.ax = self.view3d.fig.add_subplot(111, projection="3d")
        for p in (self.plot_dd, self.plot_hist, self.plot_thk):
            p.ax = p.fig.add_subplot(111)
        for p in (self.plot_dd, self.plot_hist, self.plot_thk, self.view3d):
            p.redraw()

    # ------------------------------------------------------------------ show results
    def _show_design(self):
        d = self.design; ev = d.evaluation; q = d.quality; p = d.params
        ok = bool(q.get("ok"))
        o = ev["optimised"]
        if ok and o.get("frac_in_range", 0) >= 0.9:
            self.verdict.setText(f"Design OK - {100 * o['frac_in_range']:.1f}% of skin target in "
                                 f"{p.dose_min_pct:.0f}-{p.dose_max_pct:.0f}%")
            self.verdict.setStyleSheet(f"color:{theme.OK}")
        elif ok:
            self.verdict.setText(f"Check: only {100 * o['frac_in_range']:.1f}% of the skin target is in range")
            self.verdict.setStyleSheet(f"color:{theme.WARN}")
        else:
            self.verdict.setText("Solid FAILED print checks - do not export for use")
            self.verdict.setStyleSheet(f"color:{theme.BAD}")
        rows = [("in range", "frac_in_range", lambda x: f"{100 * x:.1f} %"), ("under-dosed", "frac_under", lambda x: f"{100 * x:.1f} %"),
                ("over-dosed", "frac_over", lambda x: f"{100 * x:.1f} %"), ("min dose", "min", lambda x: f"{x:.1f} %"),
                ("5th pct", "p5", lambda x: f"{x:.1f} %"), ("mean", "mean", lambda x: f"{x:.1f} %"),
                ("95th pct", "p95", lambda x: f"{x:.1f} %"), ("max dose", "max", lambda x: f"{x:.1f} %"),
                ("RMS violation", "rms_violation", lambda x: f"{x:.2f}")]
        self.sum_tbl.setRowCount(len(rows) + 2)
        for r, (lab, key, fmt) in enumerate(rows):
            self.sum_tbl.setItem(r, 0, QtWidgets.QTableWidgetItem(lab))
            for c, k in enumerate(("no_bolus", "uniform", "optimised")):
                self.sum_tbl.setItem(r, c + 1, QtWidgets.QTableWidgetItem(fmt(ev[k][key]) if key in ev[k] else "-"))
        r = len(rows)
        self.sum_tbl.setItem(r, 0, QtWidgets.QTableWidgetItem("volume"))
        self.sum_tbl.setItem(r, 1, QtWidgets.QTableWidgetItem("-"))
        self.sum_tbl.setItem(r, 2, QtWidgets.QTableWidgetItem(f"{ev['uniform']['volume_cm3']:.1f} cm3"))
        self.sum_tbl.setItem(r, 3, QtWidgets.QTableWidgetItem(f"{q['volume_mm3'] / 1000:.1f} cm3"))
        self.sum_tbl.setItem(r + 1, 0, QtWidgets.QTableWidgetItem("thickness min/mean/max"))
        self.sum_tbl.setItem(r + 1, 3, QtWidgets.QTableWidgetItem(f"{q['t_min']:.1f}/{q['t_mean']:.1f}/{q['t_max']:.1f} mm"))
        lines = []
        lines.append(f"Solid watertight: {q.get('watertight')}   winding consistent: {q.get('winding_consistent')}")
        lines.append(f"Islands dropped: {q.get('islands_dropped', 0)}   fold-over fraction: {q.get('offset_foldover_fraction', 0):.3f}")
        lines.append(f"Surrogate vs exact mean error: {ev['surrogate_error']:.2f} % points")
        lines.append(f"Dose at normalisation point with bolus: {ev['norm_point_dose_pct']:.1f} % of open field")
        opt = {"iterations": 0, "converged": False, **ev["optimizer"]}
        lines.append(f"Optimiser: {opt['iterations']} its, converged={opt['converged']}; refinement changes "
                     + ", ".join(f"{c:.3f}" for c in ev["refine_changes"]))
        lines.append("")
        lines += [f"! {w}" for w in ev["warnings"]]
        lines += [f"! {w}" for w in self.case.meta.get("warnings", [])]
        lines.append("")
        lines.append(DISCLAIMER)
        self.warn_box.setPlainText("\n".join(lines))
        self._plots()
        self._refresh_overlays()
        self._plot3d()

    def _plots(self):
        d = self.design; ev = d.evaluation
        ax = self.plot_dd.ax; ax.clear()
        for ca in ev["central_axis"]:
            ax.plot(ca["depth_mm"], ca["no_bolus"], "--", color=theme.MUTED, label=f"{ca['beam']} no bolus")
            ax.plot(ca["depth_mm"], ca["bolus"], color=theme.ACCENT_HI, label=f"{ca['beam']} with bolus")
        ax.axhspan(d.params.dose_min_pct, d.params.dose_max_pct, color=theme.ACCENT, alpha=0.15)
        ax.set_xlabel("depth below skin entry (mm)"); ax.set_ylabel("dose (% of open-field norm)")
        ax.set_title("Central-axis depth dose"); ax.legend(loc="lower right")
        self.plot_dd.redraw()
        pts, Dd, D0 = ev["_D_pts"]
        ax = self.plot_hist.ax; ax.clear()
        bins = np.linspace(30, 130, 81)
        w = np.repeat(d.pb.Aeff >= 0.97, d.pb.target_pts.shape[1])
        ax.hist(D0[w], bins, color=theme.MUTED, alpha=0.7, label="no bolus")
        ax.hist(Dd[w], bins, color=theme.ACCENT_HI, alpha=0.9, label="optimised")
        ax.axvspan(d.params.dose_min_pct, d.params.dose_max_pct, color=theme.OK, alpha=0.12)
        ax.set_xlabel("dose in skin target layer (%)"); ax.set_ylabel("points"); ax.set_title("Skin-layer dose distribution")
        ax.legend(); self.plot_hist.redraw()
        # thickness map (2D scatter, projection onto BEV of beam 1)
        fr = d.pb.ctx.frames[0]
        u, v, _, _ = fr.to_bev(d.pb.verts)
        ax = self.plot_thk.ax; ax.clear()
        sc = ax.scatter(u, v, c=d.t, s=14, cmap=theme.red_cmap(), vmin=0, vmax=max(float(d.t.max()), 1.0))
        b = d.beams[0]
        ax.add_patch(matplotlib.patches.Rectangle((-b.field_x / 2, -b.field_y / 2), b.field_x, b.field_y, fill=False,
                                                  edgecolor="#ffd166", ls="--"))
        ax.set_aspect("equal"); ax.set_xlabel("BEV u (mm)"); ax.set_ylabel("BEV v (mm)")
        ax.set_title(f"Thickness map (mm), beam {b.name} view")
        if getattr(self, "_cbar", None) is not None:
            try:
                self._cbar.remove()
            except Exception:  # noqa
                pass
        self._cbar = self.plot_thk.fig.colorbar(sc, ax=ax, fraction=0.04)
        self.plot_thk.redraw()

    def _plot3d(self):
        d = self.design
        ax = self.view3d.ax; ax.clear()
        v, f = d.verts, d.faces
        if len(f) > 30000:
            f = f[::int(np.ceil(len(f) / 30000))]
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        tris = v[f]
        col = tris[:, :, :].mean(1)
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        shade = 0.35 + 0.65 * np.clip(n @ np.array([0.3, -0.6, 0.75]), 0, 1)
        cm = theme.red_cmap()
        rgba = cm(0.35 + 0.55 * shade)
        pc = Poly3DCollection(tris, facecolors=rgba, edgecolor="none"); ax.add_collection3d(pc)
        sk = d.pb.verts
        pass
        lo, hi = v.min(0), v.max(0); c = (lo + hi) / 2; r = (hi - lo).max() / 2 * 1.05
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1))
        # view from the beam source side so the outer surface is visible
        fr = d.pb.ctx.frames[0]; s = -fr.axis
        ax.view_init(elev=float(np.degrees(np.arcsin(np.clip(s[2], -1, 1)))), azim=float(np.degrees(np.arctan2(s[1], s[0]))))
        ax.set_title("Bolus solid, viewed from the source", fontsize=9)
        ax.set_axis_off()
        self.view3d.fig.subplots_adjust(left=0, right=1, bottom=0, top=0.95)
        self.view3d.redraw()

    # ------------------------------------------------------------------ overlays / cursor
    def _wl(self):
        for v in self.views.values():
            v.window = (float(self.lvl.value()), float(self.wid.value())); v.update()

    def _cursor_changed(self, x, y, z):
        c = np.array([x, y, z])
        for v in self.views.values():
            v.set_cursor(c)
        hu = ""
        vol = self.views["axial"].vol
        if vol is not None:
            i = np.clip(np.round((c - vol.origin_xyz) / vol.spacing_xyz).astype(int), 0, [vol.shape[2] - 1, vol.shape[1] - 1, vol.shape[0] - 1])
            hu = f"   HU {vol.hu[i[2], i[1], i[0]]:.0f}"
        self.cursor_lbl.setText(f"x {x:.1f}  y {y:.1f}  z {z:.1f} mm{hu}")

    def _refresh_overlays(self):
        if not hasattr(self, "views"):
            return
        mask = None; iso = getattr(self, "iso", None) if self.case is not None else None
        frames = []; beams = []
        try:
            beams = self.beams()
        except Exception:  # noqa
            beams = []
        if iso is not None and self.case is not None and beams:
            from ..geometry import beam_frame
            frames = [beam_frame(b, iso, self.case.patient_position) for b in beams]
        if self.design is not None and self.cb_bolus.isChecked():
            mask = self._bolus_mask()
        for v in self.views.values():
            v.set_overlays(mask, iso, iso, frames, beams)
            v.show_dose = self.cb_dose.isChecked()

    def _bolus_mask(self):
        key = id(self.design)
        if getattr(self, "_mask_key", None) != key:
            from ..pipeline import voxelize_bolus
            self._mask = voxelize_bolus(self.design, self.case.vol) & (self.case.red < 0.3)
            self._mask_key = key
        return self._mask

    def _dose_overlay(self):
        d, case = self.design, self.case
        cur = self.views["axial"].cursor.copy()

        def job(prog):
            ctx = d.pb.ctx
            ref = ctx.reference(None)
            out = {}
            lo, hi = case.vol.bounds()
            step = 3.0
            for pi, plane in enumerate(("axial", "coronal", "sagittal")):
                a, b, up, s = GEOM[plane]
                ga = np.arange(lo[a] + step / 2, hi[a], step)
                gb = np.arange(lo[b] + step / 2, hi[b], step)
                A, B = np.meshgrid(ga, gb)
                P = np.zeros(A.shape + (3,)); P[..., a] = A; P[..., b] = B; P[..., s] = cur[s]
                P = P.reshape(-1, 3)
                kji = ((P - case.vol.origin_xyz) / case.vol.spacing_xyz)[:, ::-1]
                from scipy import ndimage as ndi
                inside = ndi.map_coordinates(case.red, kji.T, order=1, mode="constant", cval=0.0) > 0.3
                # also bolus region
                D = np.full(len(P), np.nan)
                if inside.any():
                    D[inside] = ctx.dose_pct(P[inside], (d.verts, d.faces), d.params.rho_bolus, ref=ref)
                D = D.reshape(A.shape)
                # image rows: vertical axis increases upward for coronal/sagittal
                img = D[::-1] if up else D
                out[plane] = dict(plane=plane, coord=float(cur[s]), lo=(ga[0] - step / 2, gb[0] - step / 2),
                                  hi=(ga[-1] + step / 2, gb[-1] + step / 2), rgba=_colormap_rgba(img))
                prog((pi + 1) / 3, f"dose on {plane}")
            return out

        def done(out):
            self._dose_cache = out
            for p, v in self.views.items():
                v.set_dose(out[p])
            self.status.showMessage("Dose overlay (approximate model, % of open-field normalisation point).")

        self._busy("Dose overlay", job, done)

    # ------------------------------------------------------------------ editing
    def _edit(self, how):
        d = self.design
        t = d.t.copy()
        if how == "scale":
            t *= self.e_scale.value()
        elif how == "cap":
            t = np.minimum(t, self.e_cap.value())
        else:
            c = self.views["axial"].cursor
            r = self.e_rad.value()
            w = np.exp(-0.5 * (np.linalg.norm(d.pb.verts - c, axis=1) / (r / 2)) ** 2)
            t = np.maximum(t + self.e_delta.value() * w, 0)
        self._busy("Re-evaluating", lambda prog: evaluate_edited(d, t), self._edited)

    def _edited(self, nd):
        self.design = nd
        self._dose_cache = None
        for v in self.views.values():
            v.set_dose(None)
        self._show_design()
        self.status.showMessage("Edited design re-evaluated with the exact ray-traced model.")

    def _revert(self):
        if self.baseline_design is not None:
            self.design = self.baseline_design
            self._show_design()

    # ------------------------------------------------------------------ export
    def _export(self):
        d = self.design
        if not d.quality.get("ok"):
            r = QtWidgets.QMessageBox.warning(
                self, "Solid failed checks",
                "The solid failed the automatic print checks (see Summary). Exporting it is NOT recommended.\n\n"
                "Export anyway for inspection only?", QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No)
            if r != QtWidgets.QMessageBox.Yes:
                return
        r = QtWidgets.QMessageBox.question(
            self, "Research software", DISCLAIMER + "\n\nI understand and want to export.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
        if r != QtWidgets.QMessageBox.Yes:
            return
        out = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder")
        if not out:
            return
        name = "".join(ch for ch in self.name_edit.text() if ch.isalnum() or ch in "._-") or "bolus"
        case = self.case
        self._busy("Exporting", lambda prog: export_all(d, case, out, name), lambda files: self._exported(files, out))

    def _exported(self, files, out):
        lines = [f"Written to {out}:"] + [f"  {k}: {os.path.basename(v)}" for k, v in files.items() if not k.startswith("_")]
        if not files.get("_ok"):
            lines.append("WARNING: solid failed quality checks.")
        self.export_log.setPlainText("\n".join(lines))
        self.status.showMessage(f"Exported {len(files) - 1} files to {out}")

    def _about(self):
        QtWidgets.QMessageBox.information(self, "BolusPlanner", f"BolusPlanner {__version__}\n\n{DISCLAIMER}")
