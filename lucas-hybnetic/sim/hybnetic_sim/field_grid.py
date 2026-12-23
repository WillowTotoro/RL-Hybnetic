"""Fast lookup of the fitted 4-magnet field model (coil off) for simulation.

Each magnet's field is linear in cos(phi) and sin(phi) (see multipole_model.py):

    B_i(p, phi_i) = A_i(p) cos(phi_i) + S_i(p) sin(phi_i) + C_i(p)

so the phasors A, S, C of all 4 magnets are evaluated once on a regular grid
with the repository's own `field_from_index` and cached to disk. At run time
the field and its gradient at any point are a trilinear interpolation plus a
4-term sum, cheap enough to call every physics step and from an RL loop.
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_SRC = Path(__file__).resolve().parents[2] / 'src'
_FIELD_MODEL = REPO_SRC / 'field_model'
if str(_FIELD_MODEL) not in sys.path:
    sys.path.insert(0, str(_FIELD_MODEL))

from field_model import multipole_model  # noqa: E402

N_MAGNETS = 4
CACHE_DIR = Path(__file__).resolve().parent / '.cache'


def magnet_phasors_direct(p):
    """Return (3 terms, 4 magnets, 3) phasors at one T-frame point, from the model."""
    out = np.empty((3, N_MAGNETS, 3))
    for i in range(N_MAGNETS):
        b0 = multipole_model.field_from_index(i, 0.0, p)
        b90 = multipole_model.field_from_index(i, math.pi / 2, p)
        b180 = multipole_model.field_from_index(i, math.pi, p)
        c = 0.5 * (b0 + b180)
        out[0, i] = 0.5 * (b0 - b180)   # A: cos term
        out[1, i] = b90 - c             # S: sin term
        out[2, i] = c                   # C: constant term
    return out


def field_direct(angles, p):
    """Total permanent-magnet field straight from the repository model (reference)."""
    return sum(multipole_model.field_from_index(i, angles[i], p) for i in range(N_MAGNETS))


def _plane(args):
    """Phasors on one x = const plane: (ny, nz, 3, 4, 3)."""
    x, ys, zs = args
    return np.stack([np.stack([magnet_phasors_direct(np.array([x, y, z])) for z in zs])
                     for y in ys])


def _model_fingerprint():
    coeff = Path(multipole_model.__file__).with_name('hybnetic_magnet_coeffs.npz')
    h = hashlib.sha1(coeff.read_bytes())
    h.update(Path(multipole_model.__file__).read_bytes())
    return h.hexdigest()[:12]


class PhasorFieldGrid:
    """Phasors on a regular grid; field and gradient by trilinear interpolation."""

    def __init__(self, axes, phasors):
        self.axes = [np.asarray(a, dtype=float) for a in axes]
        self.lo = np.array([a[0] for a in self.axes])
        self.step = np.array([a[1] - a[0] for a in self.axes])
        self.shape = np.array([len(a) for a in self.axes])
        # phasors: (nx, ny, nz, 3 terms, 4 magnets, 3 components)
        self.phasors = phasors
        grads = np.gradient(phasors, *self.axes, axis=(0, 1, 2))
        # d/dx_j stacked last: (nx, ny, nz, 3, 4, 3, 3j)
        self.dphasors = np.stack(grads, axis=-1)

    @classmethod
    def build(cls, x, y, z, spacing, workers=None, cache=True, verbose=True):
        axes = [np.arange(lo, hi + 0.5 * spacing, spacing) for lo, hi in (x, y, z)]
        key = hashlib.sha1(repr((x, y, z, spacing, _model_fingerprint())).encode()).hexdigest()[:12]
        path = CACHE_DIR / f'field_grid_{key}.npz'
        if cache and path.exists():
            return cls(axes, np.load(path)['phasors'])
        if verbose:
            n = math.prod(len(a) for a in axes)
            print(f'Building field grid: {n} points x 4 magnets (cached afterwards) ...',
                  flush=True)
        jobs = [(x_val, axes[1], axes[2]) for x_val in axes[0]]
        with ProcessPoolExecutor(workers) as pool:
            phasors = np.stack(list(pool.map(_plane, jobs)))  # (nx, ny, nz, 3, 4, 3)
        if cache:
            CACHE_DIR.mkdir(exist_ok=True)
            part = path.with_name(f'{path.stem}.{os.getpid()}.npz')      # another process may be reading path
            np.savez_compressed(part, phasors=phasors)
            os.replace(part, path)
        return cls(axes, phasors)

    def contains(self, p):
        p = np.asarray(p)
        return bool(np.all(p >= self.lo) and np.all(p <= self.lo + self.step * (self.shape - 1)))

    def _weights(self, p):
        u = (np.asarray(p, dtype=float) - self.lo) / self.step
        u = np.clip(u, 0.0, self.shape - 1 - 1e-9)
        i0 = np.floor(u).astype(int)
        f = u - i0
        return i0, f

    def _interp(self, table, p):
        (i, j, k), (fx, fy, fz) = self._weights(p)
        c = table[i:i + 2, j:j + 2, k:k + 2]
        c = c[0] * (1 - fx) + c[1] * fx
        c = c[0] * (1 - fy) + c[1] * fy
        return c[0] * (1 - fz) + c[1] * fz

    def phasors_at(self, p):
        """(A, S, C) phasors, each (4 magnets, 3), and their gradients (4, 3, 3)."""
        ph = self._interp(self.phasors, p)
        dph = self._interp(self.dphasors, p)
        return ph, dph

    def field_and_gradient(self, angles, p):
        """B (3,) in tesla and G (3, 3) with G[i, j] = dB_i/dx_j at T-frame point p."""
        ph, dph = self.phasors_at(p)
        w = np.stack([np.cos(angles), np.sin(angles), np.ones(N_MAGNETS)])  # (3, 4)
        b = np.einsum('tm,tmc->c', w, ph)
        g = np.einsum('tm,tmcj->cj', w, dph)
        return b, g
