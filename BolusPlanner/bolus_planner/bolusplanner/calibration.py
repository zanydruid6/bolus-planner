"""HU -> relative electron density (RED) and mass density calibration."""
from __future__ import annotations

import csv
import numpy as np

# Generic ~120 kVp CT-number to relative electron density table. This is a STARTING POINT:
# replace with your scanner's measured calibration (Settings -> load CSV "HU,RED").
GENERIC_HU = np.array([-1000, -800, -500, -100, 0, 100, 300, 1000, 3000], float)
GENERIC_RED = np.array([0.0, 0.19, 0.49, 0.95, 1.0, 1.07, 1.16, 1.50, 2.50], float)

# Approximate mass density (g/cm3) for Monte Carlo phantom export.
MASS_HU = np.array([-1000, -950, -700, -100, 0, 100, 300, 1000, 2000], float)
MASS_RHO = np.array([0.0012, 0.05, 0.30, 0.93, 1.00, 1.06, 1.20, 1.65, 2.10], float)


class Calibration:
    def __init__(self, hu=GENERIC_HU, red=GENERIC_RED, name="generic 120 kVp"):
        hu = np.asarray(hu, float)
        red = np.asarray(red, float)
        order = np.argsort(hu)
        self.hu, self.red, self.name = hu[order], red[order], name
        if len(self.hu) < 2 or np.any(np.diff(self.hu) <= 0):
            raise ValueError("calibration needs >= 2 strictly increasing HU points")
        if np.any(self.red < 0):
            raise ValueError("relative electron density must be >= 0")

    def to_red(self, hu):
        return np.interp(hu, self.hu, self.red).astype(np.float32)

    @staticmethod
    def from_csv(path):
        rows = []
        with open(path, newline="") as f:
            for row in csv.reader(f):
                try:
                    rows.append((float(row[0]), float(row[1])))
                except (ValueError, IndexError):
                    continue  # header / comments
        if len(rows) < 2:
            raise ValueError("no numeric 'HU,RED' rows found")
        a = np.array(rows)
        return Calibration(a[:, 0], a[:, 1], name=str(path))


def mass_density(hu):
    return np.interp(hu, MASS_HU, MASS_RHO)
