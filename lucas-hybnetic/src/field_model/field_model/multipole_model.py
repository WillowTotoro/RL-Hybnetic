"""
Fitted multipole/phasor model of the 4 permanent-magnet field.

Direct port of matlab/NewFieldModel/{hybnetic_basis,hybnetic_magnet_field,
hybnetic_field}.m. Only the permanent-magnet physics is ported here — the
coil model stays the existing analytic Petruska expansion in field_models.py.

Frame/unit conventions (see matlab/NewFieldModel/hybnetic_field.m docstring):
  - Fitted coefficients live in the "SIM" frame, millimeters, field in mT.
  - This module's public function takes/returns T-frame meters/Tesla (matching
    field_models.py) and does the SIM<->T-frame conversion internally via the
    fixed rotation Rs2r.
  - Magnet angle: MATLAB phi is degrees; this module takes radians (matching
    field_models.py's magnet_angle convention) and converts.

ANGLE_SIGN / ANGLE_OFFSET_DEG are placeholders pending empirical validation
against the old dipole model / MATLAB reference values (see the project plan,
Step 5) — the "phi=0 aligned" reference and rotation sense of the new fitted
model have not yet been confirmed to match field_models.py's
"angle=0 -> +x_T, increasing angle rotates clockwise about z" convention.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# --- SIM <-> T-frame rotation (matches MATLAB hybnetic_field.m's Rs2r) ---
# Verified by hand against MAGNET_POSITIONS in field_models.py (see plan doc):
# x_sim = x_real, y_sim = -z_real, z_sim = y_real.
_RS2R = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, -1.0, 0.0],
])

# TODO(validate): confirm against Step 0(b) MATLAB reference sweeps before relying
# on absolute angle behavior (only the phasor/linearity structure is guaranteed).
ANGLE_SIGN = 1.0
ANGLE_OFFSET_DEG = 0.0

_NCOLS = [3, 9, 19, 34, 55]


def hybnetic_basis(p: np.ndarray, lmax: int) -> np.ndarray:
    """Port of hybnetic_basis.m for a single point.

    p: (3,) normalized dimensionless position (p - center) / Ln.
    Returns (K, 3) basis fields, K = _NCOLS[lmax - 1]. Columns are the
    harmonic multipole basis fields; rows 0/1/2 of the second axis are
    Bx/By/Bz (matches MATLAB's pages 1/2/3).
    """
    X, Y, Z = float(p[0]), float(p[1]), float(p[2])
    r2 = X * X + Y * Y + Z * Z
    r2_2 = r2 * r2
    r2_3 = r2_2 * r2
    rp5 = r2 ** 2.5
    rp7 = r2 ** 3.5
    rp9 = r2 ** 4.5
    rp11 = r2 ** 5.5
    rp13 = r2 ** 6.5

    B = np.zeros((55, 3))

    # --- Bx (comp 0) ---
    B[0, 0] = -3 * X * Z / rp5
    B[1, 0] = -3 * X * Y / rp5
    B[2, 0] = (-2 * X**2 + Y**2 + Z**2) / rp5
    B[3, 0] = 3 * X * (-X**2 - Y**2 + 4 * Z**2) / rp7
    B[4, 0] = 15 * X * Y * Z / rp7
    B[5, 0] = 3 * X * (-X**2 + 4 * Y**2 - Z**2) / rp7
    B[6, 0] = 3 * Z * (4 * X**2 - Y**2 - Z**2) / rp7
    B[7, 0] = 3 * Y * (4 * X**2 - Y**2 - Z**2) / rp7
    B[8, 0] = 3 * X * (2 * X**2 - 3 * Y**2 - 3 * Z**2) / rp7
    B[9, 0] = 15 * X * Z * (3 * X**2 + 3 * Y**2 - 4 * Z**2) / rp9
    B[10, 0] = 15 * X * Y * (X**2 + Y**2 - 6 * Z**2) / rp9
    B[11, 0] = 15 * X * Z * (X**2 - 6 * Y**2 + Z**2) / rp9
    B[12, 0] = 15 * X * Y * (3 * X**2 - 4 * Y**2 + 3 * Z**2) / rp9
    B[13, 0] = 3 * (-35 * X**2 * Z**2 + 5 * (X**2 + Z**2) * r2 - r2_2) / rp9
    B[14, 0] = 15 * Y * Z * (-6 * X**2 + Y**2 + Z**2) / rp9
    B[15, 0] = 3 * (-35 * X**2 * Y**2 + 5 * (X**2 + Y**2) * r2 - r2_2) / rp9
    B[16, 0] = 15 * X * Z * (-4 * X**2 + 3 * Y**2 + 3 * Z**2) / rp9
    B[17, 0] = 15 * X * Y * (-4 * X**2 + 3 * Y**2 + 3 * Z**2) / rp9
    B[18, 0] = 3 * (-35 * X**4 + 30 * X**2 * r2 - 3 * r2_2) / rp9
    B[19, 0] = 45 * X * (21 * Z**4 - 14 * Z**2 * r2 + r2_2) / rp11
    B[20, 0] = 315 * X * Y * Z * (-X**2 - Y**2 + 2 * Z**2) / rp11
    B[21, 0] = 15 * X * (63 * Y**2 * Z**2 - 7 * (Y**2 + Z**2) * r2 + r2_2) / rp11
    B[22, 0] = 315 * X * Y * Z * (-X**2 + 2 * Y**2 - Z**2) / rp11
    B[23, 0] = 45 * X * (21 * Y**4 - 14 * Y**2 * r2 + r2_2) / rp11
    B[24, 0] = 15 * Z * (63 * X**2 * Z**2 - 7 * (3 * X**2 + Z**2) * r2 + 3 * r2_2) / rp11
    B[25, 0] = 15 * Y * (63 * X**2 * Z**2 - 7 * (X**2 + Z**2) * r2 + r2_2) / rp11
    B[26, 0] = 15 * Z * (63 * X**2 * Y**2 - 7 * (X**2 + Y**2) * r2 + r2_2) / rp11
    B[27, 0] = 15 * Y * (63 * X**2 * Y**2 - 7 * (3 * X**2 + Y**2) * r2 + 3 * r2_2) / rp11
    B[28, 0] = 15 * X * (63 * X**2 * Z**2 - 7 * (X**2 + 3 * Z**2) * r2 + 3 * r2_2) / rp11
    B[29, 0] = 315 * X * Y * Z * (2 * X**2 - Y**2 - Z**2) / rp11
    B[30, 0] = 15 * X * (63 * X**2 * Y**2 - 7 * (X**2 + 3 * Y**2) * r2 + 3 * r2_2) / rp11
    B[31, 0] = 45 * Z * (21 * X**4 - 14 * X**2 * r2 + r2_2) / rp11
    B[32, 0] = 45 * Y * (21 * X**4 - 14 * X**2 * r2 + r2_2) / rp11
    B[33, 0] = 15 * X * (63 * X**4 - 70 * X**2 * r2 + 15 * r2_2) / rp11
    B[34, 0] = 315 * X * Z * (-33 * Z**4 + 30 * Z**2 * r2 - 5 * r2_2) / rp13
    B[35, 0] = 315 * X * Y * (-33 * Z**4 + 18 * Z**2 * r2 - r2_2) / rp13
    B[36, 0] = 315 * X * Z * (-33 * Y**2 * Z**2 + 3 * (3 * Y**2 + Z**2) * r2 - r2_2) / rp13
    B[37, 0] = 315 * X * Y * (-33 * Y**2 * Z**2 + 3 * (Y**2 + 3 * Z**2) * r2 - r2_2) / rp13
    B[38, 0] = 315 * X * Z * (-33 * Y**4 + 18 * Y**2 * r2 - r2_2) / rp13
    B[39, 0] = 315 * X * Y * (-33 * Y**4 + 30 * Y**2 * r2 - 5 * r2_2) / rp13
    B[40, 0] = 45 * (-231 * X**2 * Z**4 + 21 * Z**2 * (6 * X**2 + Z**2) * r2 - 7 * (X**2 + 2 * Z**2) * r2_2 + r2_3) / rp13
    B[41, 0] = 315 * Y * Z * (-33 * X**2 * Z**2 + 3 * (3 * X**2 + Z**2) * r2 - r2_2) / rp13
    B[42, 0] = 15 * (-693 * X**2 * Y**2 * Z**2 - 6 * r2_3 + 63 * r2 * (X**2 * Y**2 + X**2 * Z**2 + Y**2 * Z**2)) / rp13
    B[43, 0] = 315 * Y * Z * (-33 * X**2 * Y**2 + 3 * (3 * X**2 + Y**2) * r2 - r2_2) / rp13
    B[44, 0] = 45 * (-231 * X**2 * Y**4 + 21 * Y**2 * (6 * X**2 + Y**2) * r2 - 7 * (X**2 + 2 * Y**2) * r2_2 + r2_3) / rp13
    B[45, 0] = 945 * X * Z * (-11 * X**2 * Z**2 + 3 * (X**2 + Z**2) * r2 - r2_2) / rp13
    B[46, 0] = 315 * X * Y * (-33 * X**2 * Z**2 + 3 * (X**2 + 3 * Z**2) * r2 - r2_2) / rp13
    B[47, 0] = 315 * X * Z * (-33 * X**2 * Y**2 + 3 * (X**2 + 3 * Y**2) * r2 - r2_2) / rp13
    B[48, 0] = 945 * X * Y * (-11 * X**2 * Y**2 + 3 * (X**2 + Y**2) * r2 - r2_2) / rp13
    B[49, 0] = 45 * (-231 * X**4 * Z**2 + 21 * X**2 * (X**2 + 6 * Z**2) * r2 - 7 * (2 * X**2 + Z**2) * r2_2 + r2_3) / rp13
    B[50, 0] = 315 * Y * Z * (-33 * X**4 + 18 * X**2 * r2 - r2_2) / rp13
    B[51, 0] = 45 * (-231 * X**4 * Y**2 + 21 * X**2 * (X**2 + 6 * Y**2) * r2 - 7 * (2 * X**2 + Y**2) * r2_2 + r2_3) / rp13
    B[52, 0] = 315 * X * Z * (-33 * X**4 + 30 * X**2 * r2 - 5 * r2_2) / rp13
    B[53, 0] = 315 * X * Y * (-33 * X**4 + 30 * X**2 * r2 - 5 * r2_2) / rp13
    B[54, 0] = 45 * (-231 * X**6 + 315 * X**4 * r2 - 105 * X**2 * r2_2 + 5 * r2_3) / rp13

    # --- By (comp 1) ---
    B[0, 1] = -3 * Y * Z / rp5
    B[1, 1] = (X**2 - 2 * Y**2 + Z**2) / rp5
    B[2, 1] = -3 * X * Y / rp5
    B[3, 1] = 3 * Y * (-X**2 - Y**2 + 4 * Z**2) / rp7
    B[4, 1] = 3 * Z * (-X**2 + 4 * Y**2 - Z**2) / rp7
    B[5, 1] = 3 * Y * (-3 * X**2 + 2 * Y**2 - 3 * Z**2) / rp7
    B[6, 1] = 15 * X * Y * Z / rp7
    B[7, 1] = 3 * X * (-X**2 + 4 * Y**2 - Z**2) / rp7
    B[8, 1] = 3 * Y * (4 * X**2 - Y**2 - Z**2) / rp7
    B[9, 1] = 15 * Y * Z * (3 * X**2 + 3 * Y**2 - 4 * Z**2) / rp9
    B[10, 1] = 3 * (-35 * Y**2 * Z**2 + 5 * (Y**2 + Z**2) * r2 - r2_2) / rp9
    B[11, 1] = 15 * Y * Z * (3 * X**2 - 4 * Y**2 + 3 * Z**2) / rp9
    B[12, 1] = 3 * (-35 * Y**4 + 30 * Y**2 * r2 - 3 * r2_2) / rp9
    B[13, 1] = 15 * X * Y * (X**2 + Y**2 - 6 * Z**2) / rp9
    B[14, 1] = 15 * X * Z * (X**2 - 6 * Y**2 + Z**2) / rp9
    B[15, 1] = 15 * X * Y * (3 * X**2 - 4 * Y**2 + 3 * Z**2) / rp9
    B[16, 1] = 15 * Y * Z * (-6 * X**2 + Y**2 + Z**2) / rp9
    B[17, 1] = 3 * (-35 * X**2 * Y**2 + 5 * (X**2 + Y**2) * r2 - r2_2) / rp9
    B[18, 1] = 15 * X * Y * (-4 * X**2 + 3 * Y**2 + 3 * Z**2) / rp9
    B[19, 1] = 45 * Y * (21 * Z**4 - 14 * Z**2 * r2 + r2_2) / rp11
    B[20, 1] = 15 * Z * (63 * Y**2 * Z**2 - 7 * (3 * Y**2 + Z**2) * r2 + 3 * r2_2) / rp11
    B[21, 1] = 15 * Y * (63 * Y**2 * Z**2 - 7 * (Y**2 + 3 * Z**2) * r2 + 3 * r2_2) / rp11
    B[22, 1] = 45 * Z * (21 * Y**4 - 14 * Y**2 * r2 + r2_2) / rp11
    B[23, 1] = 15 * Y * (63 * Y**4 - 70 * Y**2 * r2 + 15 * r2_2) / rp11
    B[24, 1] = 315 * X * Y * Z * (-X**2 - Y**2 + 2 * Z**2) / rp11
    B[25, 1] = 15 * X * (63 * Y**2 * Z**2 - 7 * (Y**2 + Z**2) * r2 + r2_2) / rp11
    B[26, 1] = 315 * X * Y * Z * (-X**2 + 2 * Y**2 - Z**2) / rp11
    B[27, 1] = 45 * X * (21 * Y**4 - 14 * Y**2 * r2 + r2_2) / rp11
    B[28, 1] = 15 * Y * (63 * X**2 * Z**2 - 7 * (X**2 + Z**2) * r2 + r2_2) / rp11
    B[29, 1] = 15 * Z * (63 * X**2 * Y**2 - 7 * (X**2 + Y**2) * r2 + r2_2) / rp11
    B[30, 1] = 15 * Y * (63 * X**2 * Y**2 - 7 * (3 * X**2 + Y**2) * r2 + 3 * r2_2) / rp11
    B[31, 1] = 315 * X * Y * Z * (2 * X**2 - Y**2 - Z**2) / rp11
    B[32, 1] = 15 * X * (63 * X**2 * Y**2 - 7 * (X**2 + 3 * Y**2) * r2 + 3 * r2_2) / rp11
    B[33, 1] = 45 * Y * (21 * X**4 - 14 * X**2 * r2 + r2_2) / rp11
    B[34, 1] = 315 * Y * Z * (-33 * Z**4 + 30 * Z**2 * r2 - 5 * r2_2) / rp13
    B[35, 1] = 45 * (-231 * Y**2 * Z**4 + 21 * Z**2 * (6 * Y**2 + Z**2) * r2 - 7 * (Y**2 + 2 * Z**2) * r2_2 + r2_3) / rp13
    B[36, 1] = 945 * Y * Z * (-11 * Y**2 * Z**2 + 3 * (Y**2 + Z**2) * r2 - r2_2) / rp13
    B[37, 1] = 45 * (-231 * Y**4 * Z**2 + 21 * Y**2 * (Y**2 + 6 * Z**2) * r2 - 7 * (2 * Y**2 + Z**2) * r2_2 + r2_3) / rp13
    B[38, 1] = 315 * Y * Z * (-33 * Y**4 + 30 * Y**2 * r2 - 5 * r2_2) / rp13
    B[39, 1] = 45 * (-231 * Y**6 + 315 * Y**4 * r2 - 105 * Y**2 * r2_2 + 5 * r2_3) / rp13
    B[40, 1] = 315 * X * Y * (-33 * Z**4 + 18 * Z**2 * r2 - r2_2) / rp13
    B[41, 1] = 315 * X * Z * (-33 * Y**2 * Z**2 + 3 * (3 * Y**2 + Z**2) * r2 - r2_2) / rp13
    B[42, 1] = 315 * X * Y * (-33 * Y**2 * Z**2 + 3 * (Y**2 + 3 * Z**2) * r2 - r2_2) / rp13
    B[43, 1] = 315 * X * Z * (-33 * Y**4 + 18 * Y**2 * r2 - r2_2) / rp13
    B[44, 1] = 315 * X * Y * (-33 * Y**4 + 30 * Y**2 * r2 - 5 * r2_2) / rp13
    B[45, 1] = 315 * Y * Z * (-33 * X**2 * Z**2 + 3 * (3 * X**2 + Z**2) * r2 - r2_2) / rp13
    B[46, 1] = 15 * (-693 * X**2 * Y**2 * Z**2 - 6 * r2_3 + 63 * r2 * (X**2 * Y**2 + X**2 * Z**2 + Y**2 * Z**2)) / rp13
    B[47, 1] = 315 * Y * Z * (-33 * X**2 * Y**2 + 3 * (3 * X**2 + Y**2) * r2 - r2_2) / rp13
    B[48, 1] = 45 * (-231 * X**2 * Y**4 + 21 * Y**2 * (6 * X**2 + Y**2) * r2 - 7 * (X**2 + 2 * Y**2) * r2_2 + r2_3) / rp13
    B[49, 1] = 315 * X * Y * (-33 * X**2 * Z**2 + 3 * (X**2 + 3 * Z**2) * r2 - r2_2) / rp13
    B[50, 1] = 315 * X * Z * (-33 * X**2 * Y**2 + 3 * (X**2 + 3 * Y**2) * r2 - r2_2) / rp13
    B[51, 1] = 945 * X * Y * (-11 * X**2 * Y**2 + 3 * (X**2 + Y**2) * r2 - r2_2) / rp13
    B[52, 1] = 315 * Y * Z * (-33 * X**4 + 18 * X**2 * r2 - r2_2) / rp13
    B[53, 1] = 45 * (-231 * X**4 * Y**2 + 21 * X**2 * (X**2 + 6 * Y**2) * r2 - 7 * (2 * X**2 + Y**2) * r2_2 + r2_3) / rp13
    B[54, 1] = 315 * X * Y * (-33 * X**4 + 30 * X**2 * r2 - 5 * r2_2) / rp13

    # --- Bz (comp 2) ---
    B[0, 2] = (X**2 + Y**2 - 2 * Z**2) / rp5
    B[1, 2] = -3 * Y * Z / rp5
    B[2, 2] = -3 * X * Z / rp5
    B[3, 2] = 3 * Z * (-3 * X**2 - 3 * Y**2 + 2 * Z**2) / rp7
    B[4, 2] = 3 * Y * (-X**2 - Y**2 + 4 * Z**2) / rp7
    B[5, 2] = 3 * Z * (-X**2 + 4 * Y**2 - Z**2) / rp7
    B[6, 2] = 3 * X * (-X**2 - Y**2 + 4 * Z**2) / rp7
    B[7, 2] = 15 * X * Y * Z / rp7
    B[8, 2] = 3 * Z * (4 * X**2 - Y**2 - Z**2) / rp7
    B[9, 2] = 3 * (-35 * Z**4 + 30 * Z**2 * r2 - 3 * r2_2) / rp9
    B[10, 2] = 15 * Y * Z * (3 * X**2 + 3 * Y**2 - 4 * Z**2) / rp9
    B[11, 2] = 3 * (-35 * Y**2 * Z**2 + 5 * (Y**2 + Z**2) * r2 - r2_2) / rp9
    B[12, 2] = 15 * Y * Z * (3 * X**2 - 4 * Y**2 + 3 * Z**2) / rp9
    B[13, 2] = 15 * X * Z * (3 * X**2 + 3 * Y**2 - 4 * Z**2) / rp9
    B[14, 2] = 15 * X * Y * (X**2 + Y**2 - 6 * Z**2) / rp9
    B[15, 2] = 15 * X * Z * (X**2 - 6 * Y**2 + Z**2) / rp9
    B[16, 2] = 3 * (-35 * X**2 * Z**2 + 5 * (X**2 + Z**2) * r2 - r2_2) / rp9
    B[17, 2] = 15 * Y * Z * (-6 * X**2 + Y**2 + Z**2) / rp9
    B[18, 2] = 15 * X * Z * (-4 * X**2 + 3 * Y**2 + 3 * Z**2) / rp9
    B[19, 2] = 15 * Z * (63 * Z**4 - 70 * Z**2 * r2 + 15 * r2_2) / rp11
    B[20, 2] = 45 * Y * (21 * Z**4 - 14 * Z**2 * r2 + r2_2) / rp11
    B[21, 2] = 15 * Z * (63 * Y**2 * Z**2 - 7 * (3 * Y**2 + Z**2) * r2 + 3 * r2_2) / rp11
    B[22, 2] = 15 * Y * (63 * Y**2 * Z**2 - 7 * (Y**2 + 3 * Z**2) * r2 + 3 * r2_2) / rp11
    B[23, 2] = 45 * Z * (21 * Y**4 - 14 * Y**2 * r2 + r2_2) / rp11
    B[24, 2] = 45 * X * (21 * Z**4 - 14 * Z**2 * r2 + r2_2) / rp11
    B[25, 2] = 315 * X * Y * Z * (-X**2 - Y**2 + 2 * Z**2) / rp11
    B[26, 2] = 15 * X * (63 * Y**2 * Z**2 - 7 * (Y**2 + Z**2) * r2 + r2_2) / rp11
    B[27, 2] = 315 * X * Y * Z * (-X**2 + 2 * Y**2 - Z**2) / rp11
    B[28, 2] = 15 * Z * (63 * X**2 * Z**2 - 7 * (3 * X**2 + Z**2) * r2 + 3 * r2_2) / rp11
    B[29, 2] = 15 * Y * (63 * X**2 * Z**2 - 7 * (X**2 + Z**2) * r2 + r2_2) / rp11
    B[30, 2] = 15 * Z * (63 * X**2 * Y**2 - 7 * (X**2 + Y**2) * r2 + r2_2) / rp11
    B[31, 2] = 15 * X * (63 * X**2 * Z**2 - 7 * (X**2 + 3 * Z**2) * r2 + 3 * r2_2) / rp11
    B[32, 2] = 315 * X * Y * Z * (2 * X**2 - Y**2 - Z**2) / rp11
    B[33, 2] = 45 * Z * (21 * X**4 - 14 * X**2 * r2 + r2_2) / rp11
    B[34, 2] = 45 * (-231 * Z**6 + 315 * Z**4 * r2 - 105 * Z**2 * r2_2 + 5 * r2_3) / rp13
    B[35, 2] = 315 * Y * Z * (-33 * Z**4 + 30 * Z**2 * r2 - 5 * r2_2) / rp13
    B[36, 2] = 45 * (-231 * Y**2 * Z**4 + 21 * Z**2 * (6 * Y**2 + Z**2) * r2 - 7 * (Y**2 + 2 * Z**2) * r2_2 + r2_3) / rp13
    B[37, 2] = 945 * Y * Z * (-11 * Y**2 * Z**2 + 3 * (Y**2 + Z**2) * r2 - r2_2) / rp13
    B[38, 2] = 45 * (-231 * Y**4 * Z**2 + 21 * Y**2 * (Y**2 + 6 * Z**2) * r2 - 7 * (2 * Y**2 + Z**2) * r2_2 + r2_3) / rp13
    B[39, 2] = 315 * Y * Z * (-33 * Y**4 + 30 * Y**2 * r2 - 5 * r2_2) / rp13
    B[40, 2] = 315 * X * Z * (-33 * Z**4 + 30 * Z**2 * r2 - 5 * r2_2) / rp13
    B[41, 2] = 315 * X * Y * (-33 * Z**4 + 18 * Z**2 * r2 - r2_2) / rp13
    B[42, 2] = 315 * X * Z * (-33 * Y**2 * Z**2 + 3 * (3 * Y**2 + Z**2) * r2 - r2_2) / rp13
    B[43, 2] = 315 * X * Y * (-33 * Y**2 * Z**2 + 3 * (Y**2 + 3 * Z**2) * r2 - r2_2) / rp13
    B[44, 2] = 315 * X * Z * (-33 * Y**4 + 18 * Y**2 * r2 - r2_2) / rp13
    B[45, 2] = 45 * (-231 * X**2 * Z**4 + 21 * Z**2 * (6 * X**2 + Z**2) * r2 - 7 * (X**2 + 2 * Z**2) * r2_2 + r2_3) / rp13
    B[46, 2] = 315 * Y * Z * (-33 * X**2 * Z**2 + 3 * (3 * X**2 + Z**2) * r2 - r2_2) / rp13
    B[47, 2] = 15 * (-693 * X**2 * Y**2 * Z**2 - 6 * r2_3 + 63 * r2 * (X**2 * Y**2 + X**2 * Z**2 + Y**2 * Z**2)) / rp13
    B[48, 2] = 315 * Y * Z * (-33 * X**2 * Y**2 + 3 * (3 * X**2 + Y**2) * r2 - r2_2) / rp13
    B[49, 2] = 945 * X * Z * (-11 * X**2 * Z**2 + 3 * (X**2 + Z**2) * r2 - r2_2) / rp13
    B[50, 2] = 315 * X * Y * (-33 * X**2 * Z**2 + 3 * (X**2 + 3 * Z**2) * r2 - r2_2) / rp13
    B[51, 2] = 315 * X * Z * (-33 * X**2 * Y**2 + 3 * (X**2 + 3 * Y**2) * r2 - r2_2) / rp13
    B[52, 2] = 45 * (-231 * X**4 * Z**2 + 21 * X**2 * (X**2 + 6 * Z**2) * r2 - 7 * (2 * X**2 + Z**2) * r2_2 + r2_3) / rp13
    B[53, 2] = 315 * Y * Z * (-33 * X**4 + 18 * X**2 * r2 - r2_2) / rp13
    B[54, 2] = 315 * X * Z * (-33 * X**4 + 30 * X**2 * r2 - 5 * r2_2) / rp13

    K = _NCOLS[lmax - 1]
    return B[:K, :]


def one_magnet(p: np.ndarray, phi_deg: float, coeffs: dict) -> np.ndarray:
    """Port of the inner one_magnet() in hybnetic_magnet_field.m.

    p: (3,) mm, SIM frame. phi_deg: rotation angle, degrees.
    coeffs: dict with keys Ln, Lmax, useCore, magnet_center, core_center,
    coef_A, coef_Bb, coef_Cc (see multipole_coeffs.load_coeffs).
    Returns (3,) field, mT, SIM frame.
    """
    Ln = coeffs['Ln']
    Lmax = int(coeffs['Lmax'])
    use_core = bool(coeffs['useCore'])

    Pn = (p - coeffs['magnet_center']) / Ln
    Bm = hybnetic_basis(Pn, Lmax)
    if use_core:
        Pnc = (p - coeffs['core_center']) / Ln
        Bc_basis = hybnetic_basis(Pnc, Lmax)

    c = math.cos(math.radians(phi_deg))
    s = math.sin(math.radians(phi_deg))
    weights = (('coef_A', c), ('coef_Bb', s), ('coef_Cc', 1.0))

    B = np.zeros(3)
    for comp in range(3):
        val = 0.0
        for key, w in weights:
            coef_comp = coeffs[key][:, comp]
            basis_vec = (
                np.concatenate([Bm[:, comp], Bc_basis[:, comp]])
                if use_core else Bm[:, comp]
            )
            val += w * float(np.dot(basis_vec, coef_comp))
        B[comp] = val
    return B


# --- Magnet-index dispatch, verified against MAGNET_POSITIONS in field_models.py ---
# (index -> which fitted coefficient set, and whether it's the x-mirror magnet)
_DISPATCH = {
    0: ('C2', True),   # MAGNET_POSITIONS[0] = mirror of C2 ("magnet 4")
    1: ('C1', True),   # MAGNET_POSITIONS[1] = mirror of C1 ("magnet 3")
    2: ('C2', False),  # MAGNET_POSITIONS[2] = C2 direct ("magnet 2")
    3: ('C1', False),  # MAGNET_POSITIONS[3] = C1 direct ("magnet 1")
}

_MIRROR_D = np.array([-1.0, 1.0, 1.0])

# Empirical per-magnet field-magnitude correction factors from bench
# calibration, indexed by magnet_index (0-3) matching MAGNET_POSITIONS /
# magnet_N_joint ordering in field_models.py (magnet_index 0 = magnet 1, ...).
MAGNET_CAL_FACTOR = [1.058, 0.996, 1.021, 1.041]


def field_from_index(magnet_index: int, magnet_angle_rad: float, field_pos_T: np.ndarray) -> np.ndarray:
    """Field of one fitted permanent magnet, T-frame meters/radians/Tesla in, out.

    magnet_index: 0-3, indexing into field_models.MAGNET_POSITIONS.
    """
    from field_model import multipole_coeffs

    coeff_key, mirror = _DISPATCH[magnet_index]
    coeffs = multipole_coeffs.load_coeffs()[coeff_key]

    p_real_mm = np.asarray(field_pos_T, dtype=float) * 1000.0
    p_sim = _RS2R.T @ p_real_mm

    phi_deg = ANGLE_SIGN * math.degrees(magnet_angle_rad) + ANGLE_OFFSET_DEG

    if mirror:
        p_sim_eval = np.array([-p_sim[0], p_sim[1], p_sim[2]])
        B_sim = one_magnet(p_sim_eval, 180.0 + phi_deg, coeffs) * _MIRROR_D
    else:
        B_sim = one_magnet(p_sim, -phi_deg, coeffs)

    B_real_mT = _RS2R @ B_sim
    return B_real_mT * 1e-3 * MAGNET_CAL_FACTOR[magnet_index]
