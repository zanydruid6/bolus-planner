"""Orthogonal CT slice viewer with bolus / beam / dose overlays (QPainter, no extra deps)."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal, QPointF, QRectF

from . import theme

PLANES = ("axial", "coronal", "sagittal")
LABELS = {"axial": ("R", "L", "A", "P"), "coronal": ("R", "L", "S", "I"), "sagittal": ("A", "P", "S", "I")}
# (horizontal world axis, vertical world axis, vertical increases upward?, slice axis)
GEOM = {"axial": (0, 1, False, 2), "coronal": (0, 2, True, 1), "sagittal": (1, 2, True, 0)}


def _colormap_rgba(D, vmin=40.0, vmax=110.0, alpha=0.55):
    import matplotlib
    x = np.clip((D - vmin) / (vmax - vmin), 0, 1)
    rgba = (matplotlib.colormaps["turbo"](x) * 255).astype(np.uint8)
    rgba[..., 3] = np.where(np.isnan(D), 0, int(alpha * 255))
    return rgba


class SliceView(QtWidgets.QWidget):
    cursorChanged = Signal(float, float, float)

    def __init__(self, plane: str, parent=None):
        super().__init__(parent)
        self.plane = plane
        self.vol = None
        self.cursor = np.zeros(3)
        self.window = (40.0, 400.0)   # level, width
        self.bolus_mask = None
        self.iso = None
        self.norm = None
        self.frames = []
        self.beams = []
        self.dose = None              # dict(plane, coord, lo, hi, rgba)
        self.show_dose = True
        self.setMinimumSize(220, 200)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.WheelFocus)

    # ------------------------------------------------------------------ data
    def set_volume(self, vol):
        self.vol = vol
        lo, hi = vol.bounds()
        self.cursor = 0.5 * (lo + hi)
        self.bolus_mask = None
        self.dose = None
        self.update()

    def set_cursor(self, c, emit=False):
        self.cursor = np.asarray(c, float)
        if emit:
            self.cursorChanged.emit(*self.cursor)
        self.update()

    def set_overlays(self, bolus_mask=None, iso=None, norm=None, frames=None, beams=None):
        self.bolus_mask = bolus_mask
        self.iso, self.norm = iso, norm
        self.frames, self.beams = frames or [], beams or []
        self.update()

    def set_dose(self, d):
        self.dose = d
        self.update()

    # ------------------------------------------------------------------ slicing
    def _index(self):
        o, s = self.vol.origin_xyz, self.vol.spacing_xyz
        n = np.array([self.vol.shape[2], self.vol.shape[1], self.vol.shape[0]])
        return np.clip(np.round((self.cursor - o) / s).astype(int), 0, n - 1)

    def _slice(self, arr):
        i, j, k = self._index()
        if self.plane == "axial":
            return arr[k]
        if self.plane == "coronal":
            return arr[:, j, :][::-1]
        return arr[:, :, i][::-1]

    def _extent(self):
        lo, hi = self.vol.bounds()
        a, b, up, _ = GEOM[self.plane]
        return lo[a], hi[a], lo[b], hi[b]

    def _layout(self):
        alo, ahi, blo, bhi = self._extent()
        w, h = ahi - alo, bhi - blo
        W, H = self.width() - 8, self.height() - 8
        sc = min(W / w, H / h)
        x0 = 4 + (W - w * sc) / 2
        y0 = 4 + (H - h * sc) / 2
        return alo, ahi, blo, bhi, sc, x0, y0

    def w2s(self, p):
        alo, ahi, blo, bhi, sc, x0, y0 = self._layout()
        a, b, up, _ = GEOM[self.plane]
        px = x0 + (p[a] - alo) * sc
        py = y0 + ((bhi - p[b]) if up else (p[b] - blo)) * sc
        return QPointF(px, py)

    def s2w(self, pt):
        alo, ahi, blo, bhi, sc, x0, y0 = self._layout()
        a, b, up, _ = GEOM[self.plane]
        va = alo + (pt.x() - x0) / sc
        vb = (bhi - (pt.y() - y0) / sc) if up else (blo + (pt.y() - y0) / sc)
        return a, b, float(va), float(vb)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor(theme.BG0))
        if self.vol is None:
            p.setPen(QtGui.QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, f"{self.plane.upper()}\nload a CT")
            return
        alo, ahi, blo, bhi, sc, x0, y0 = self._layout()
        target = QRectF(x0, y0, (ahi - alo) * sc, (bhi - blo) * sc)
        lvl, wid = self.window
        sl = self._slice(self.vol.hu)
        g = np.clip((sl - (lvl - wid / 2)) / wid, 0, 1)
        g8 = np.ascontiguousarray((g * 255).astype(np.uint8))
        img = QtGui.QImage(g8.data, g8.shape[1], g8.shape[0], g8.shape[1], QtGui.QImage.Format_Grayscale8)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
        p.drawImage(target, img.copy())

        if self.dose is not None and self.show_dose and self.dose["plane"] == self.plane:
            d = self.dose
            if abs(d["coord"] - self.cursor[GEOM[self.plane][3]]) < 0.51 * max(self.vol.spacing):
                rg = np.ascontiguousarray(d["rgba"])
                im = QtGui.QImage(rg.data, rg.shape[1], rg.shape[0], rg.shape[1] * 4, QtGui.QImage.Format_RGBA8888)
                a, b, up, _ = GEOM[self.plane]
                r = QRectF(self.w2s_pt(d["lo"], d["hi"], 0), self.w2s_pt(d["lo"], d["hi"], 1))
                p.drawImage(r.normalized(), im.copy())

        if self.bolus_mask is not None:
            m = self._slice(self.bolus_mask.astype(np.uint8))
            rgba = np.zeros(m.shape + (4,), np.uint8)
            rgba[m > 0] = (217, 154, 91, 150)
            rgba = np.ascontiguousarray(rgba)
            im = QtGui.QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.shape[1] * 4, QtGui.QImage.Format_RGBA8888)
            p.drawImage(target, im.copy())

        # beams
        for fr, beam in zip(self.frames, self.beams):
            self._draw_beam(p, fr, beam)
        # iso / norm point
        if self.iso is not None:
            self._marker(p, self.iso, QtGui.QColor("#ffd166"), "ISO")
        if self.norm is not None and (self.iso is None or np.linalg.norm(np.asarray(self.norm) - np.asarray(self.iso)) > 1.0):
            self._marker(p, self.norm, QtGui.QColor("#7bdff2"), "N")
        # cursor
        pen = QtGui.QPen(QtGui.QColor(255, 255, 255, 70), 1, Qt.DashLine)
        p.setPen(pen)
        c = self.w2s(self.cursor)
        p.drawLine(QPointF(target.left(), c.y()), QPointF(target.right(), c.y()))
        p.drawLine(QPointF(c.x(), target.top()), QPointF(c.x(), target.bottom()))
        # orientation labels + info
        l, r, t, b = LABELS[self.plane]
        p.setPen(QtGui.QColor(theme.ACCENT_HI))
        f = p.font(); f.setBold(True); f.setPointSize(10); p.setFont(f)
        cx, cy = self.width() / 2, self.height() / 2
        p.drawText(QPointF(8, cy), l); p.drawText(QPointF(self.width() - 16, cy), r)
        p.drawText(QPointF(cx, 16), t); p.drawText(QPointF(cx, self.height() - 6), b)
        f.setBold(False); f.setPointSize(8); p.setFont(f)
        p.setPen(QtGui.QColor(theme.MUTED))
        sl_axis = GEOM[self.plane][3]
        p.drawText(QPointF(10, 30), f"{self.plane}   {'xyz'[sl_axis]} = {self.cursor[sl_axis]:.1f} mm")
        p.setPen(QtGui.QColor(theme.LINE))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def w2s_pt(self, lo, hi, corner):
        """Screen point of a dose-image corner (0 = top-left, 1 = bottom-right) for this plane."""
        a, b, up, _ = GEOM[self.plane]
        ca = lo[0] if corner == 0 else hi[0]
        cb = (hi[1] if up else lo[1]) if corner == 0 else (lo[1] if up else hi[1])
        q = np.zeros(3)
        q[a], q[b] = ca, cb
        return self.w2s(q)

    def _marker(self, p, w, color, label):
        pt = self.w2s(np.asarray(w, float))
        p.setPen(QtGui.QPen(color, 2))
        p.drawEllipse(pt, 5, 5)
        p.drawLine(QPointF(pt.x() - 9, pt.y()), QPointF(pt.x() + 9, pt.y()))
        p.drawLine(QPointF(pt.x(), pt.y() - 9), QPointF(pt.x(), pt.y() + 9))
        f = p.font(); f.setPointSize(7); f.setBold(True); p.setFont(f)
        p.drawText(QPointF(pt.x() + 8, pt.y() - 7), label)

    def _draw_beam(self, p, fr, beam):
        corners = [(sx * beam.field_x / 2, sy * beam.field_y / 2) for sx in (-1, 1) for sy in (-1, 1)]
        edge_pts = [fr.iso + cu * fr.u + cv * fr.v for cu, cv in corners]
        pen = QtGui.QPen(QtGui.QColor(255, 209, 102, 150), 1.2, Qt.DashLine)
        p.setPen(pen)
        for e in edge_pts:
            d = (e - fr.src); d /= np.linalg.norm(d)
            far = fr.src + d * (fr.sad + 250)
            p.drawLine(self.w2s(fr.src + d * (fr.sad - 400)), self.w2s(far))
        p.setPen(QtGui.QPen(QtGui.QColor(255, 209, 102, 230), 1.6))
        p.drawLine(self.w2s(fr.iso - fr.axis * 400), self.w2s(fr.iso + fr.axis * 250))

    # ------------------------------------------------------------------ interaction
    def _pick(self, pos):
        if self.vol is None:
            return
        a, b, va, vb = self.s2w(pos)
        c = self.cursor.copy()
        c[a], c[b] = va, vb
        lo, hi = self.vol.bounds()
        self.cursor = np.clip(c, lo, hi)
        self.cursorChanged.emit(*self.cursor)
        self.update()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._pick(ev.position())

    def mouseMoveEvent(self, ev):
        if ev.buttons() & Qt.LeftButton:
            self._pick(ev.position())

    def wheelEvent(self, ev):
        if self.vol is None:
            return
        ax = GEOM[self.plane][3]
        step = self.vol.spacing_xyz[ax] * (1 if ev.angleDelta().y() > 0 else -1)
        lo, hi = self.vol.bounds()
        self.cursor[ax] = float(np.clip(self.cursor[ax] + step, lo[ax], hi[ax]))
        self.cursorChanged.emit(*self.cursor)
        self.update()
