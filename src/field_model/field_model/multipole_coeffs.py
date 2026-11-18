"""Loader for the fitted multipole coefficients used by multipole_model.py.

Coefficients are stored in hybnetic_magnet_coeffs.npz, generated once from
matlab/NewFieldModel/hybnetic_model.mat by
matlab/NewFieldModel/convert_to_npz.py (see the project plan, Step 1). This
module has no h5py/MATLAB dependency at runtime — only numpy's .npz loader.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_COEFF_PATH = Path(__file__).with_name('hybnetic_magnet_coeffs.npz')
_cache = None


def load_coeffs() -> dict:
    """Returns {'C1': {...}, 'C2': {...}}, each a dict with keys Ln, Lmax,
    useCore, magnet_center, core_center, coef_A, coef_Bb, coef_Cc."""
    global _cache
    if _cache is not None:
        return _cache

    if not _COEFF_PATH.exists():
        raise FileNotFoundError(
            f"{_COEFF_PATH} not found. Generate it from "
            "matlab/NewFieldModel/hybnetic_model.mat by running "
            "matlab/NewFieldModel/convert_to_npz.py (requires the model "
            "first resaved as MATLAB v7 format, see the project plan Step 0)."
        )

    data = np.load(_COEFF_PATH)
    coeffs = {}
    for prefix in ('C1', 'C2'):
        coeffs[prefix] = {
            'Ln': float(data[f'{prefix}_Ln']),
            'Lmax': int(data[f'{prefix}_Lmax']),
            'useCore': bool(data[f'{prefix}_useCore']),
            'magnet_center': data[f'{prefix}_magnet_center'],
            'core_center': data[f'{prefix}_core_center'],
            'coef_A': data[f'{prefix}_coef_A'],
            'coef_Bb': data[f'{prefix}_coef_Bb'],
            'coef_Cc': data[f'{prefix}_coef_Cc'],
        }
    _cache = coeffs
    return coeffs
