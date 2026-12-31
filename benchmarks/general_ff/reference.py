"""Physical convention and independent reference for THEMol's MBIS shard.

Distances are in Å, atomic charges in e, moments in e Å and e Å², potentials
in kcal/(mol e). The stored moments describe the electrons' positive number
density. Only the conversion function below changes their signs.
"""

from __future__ import annotations

import hashlib
import json
import operator
from functools import lru_cache
from pathlib import Path

import molpy as mp
import numpy as np

ELEMENTS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)
VDW = dict(
    zip(
        ELEMENTS,
        (1.20, 1.92, 1.70, 1.55, 1.52, 1.47, 2.10, 1.80, 1.80, 1.75, 1.85, 1.98),
        strict=True,
    )
)
COULOMB = 332.0637132991921  # R137 convention, real units
DEBYE = 4.803204712570263
VERSION = "themol-mbis-physical-v2"


def physical_moments(stored_dipole, stored_quadrupole):
    moments = mp.ff.charge.AtomicMultipoles(
        np.asarray(stored_dipole, dtype=float),
        np.asarray(stored_quadrupole, dtype=float),
        electron_density=True,
    )
    return moments.dipoles, moments.quadrupoles


# These R137 protocols sign the little-endian bytes of every probe. The
# last bit of unit-vector trigonometry varies by math library. Keep only
# the registered directions. MolPy constructs and filters every shell.
_SURFACE_FILE = Path(__file__).with_name("surface_directions.json")
_SURFACE_SHA = "371330b4675b238c3ace327f03473ace93c20cf525935d844412b1863a29389a"


@lru_cache(maxsize=1)
def _load_surface_grids(path):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != _SURFACE_SHA:
        raise ValueError("Changed surface directions")
    grids = {}
    for key, vectors in json.loads(blob).items():
        n, phase = key.split("-", 1)
        grids[int(n), float(phase)] = mp.builder.SurfaceGrid(np.asarray(vectors, dtype=float))
    return grids


def points(z, x, scales=(1.4, 1.7, 2.0), count=24, *, phase=0.0, samples=None):
    """Exposed MolPy shells with the smallest requested scale as burial threshold."""
    count, phase = operator.index(count), float(phase)
    grid = _load_surface_grids(_SURFACE_FILE).get((count, phase))
    if grid is None:
        grid = mp.builder.SurfaceGrid.fibonacci(count, phase=phase)
    return grid.points(
        np.asarray(x, dtype=float), [VDW[v] for v in z], scales, tolerance=1e-9, count=samples
    )


def design(p, x, q, mu):
    grid = mp.ff.charge.EspGrid(
        np.asarray(p, dtype=float), np.asarray(x, dtype=float), coulomb=COULOMB
    )
    return grid.charge_design, grid.potential(
        np.asarray(q, dtype=float), np.asarray(mu, dtype=float)
    )


def correct_legacy(gram, rhs, const, dipole, q, x):
    """Reflect the old +stored dipole around the monopole contribution."""
    gq = gram @ q
    return 2 * gq - rhs, const + 4 * q @ (gq - rhs), 2 * q @ x - dipole


def oracle(a, v, eq, net):
    """LS in a basis of zero-sum, tied corrections on a connected graph.

    The incidence matrix of a connected graph spans all zero-sum corrections.
    Eliminate the largest equivalence class to impose the net charge exactly.
    """
    tie = np.eye(eq.max() + 1)[eq]
    size = tie.sum(0)
    k = int(size.argmax())
    u = tie[:, k] / size[k]
    basis = np.delete(tie - u[:, None] * size, k, axis=1)
    origin = net * u
    sol = np.linalg.lstsq(a @ basis, v - a @ origin, rcond=1e-12)[0]
    return origin + basis @ sol
