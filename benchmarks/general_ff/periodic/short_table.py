"""Short-range, valence-minus-point energy and force tabulation in real units."""

from __future__ import annotations

import molpy as mp
import numpy as np
from spherical import valence_delta

INNER = 0.55
TAPER = 8.0
CUTOFF = 10.0
LENGTH = 16385
REAL = 332.06371
COUL14 = 5.0 / 6.0


def smooth(r):
    # Exact zeros of value and slope at the cutoff, including for complex steps.
    t = (CUTOFF - r) / (CUTOFF - TAPER)
    return np.where(
        r.real <= TAPER,
        1.0,
        np.where(r.real >= CUTOFF, 0.0, t**3 * (10.0 + t * (-15.0 + 6.0 * t))),
    )


def interaction(r, left, right, dielectric):
    """Energy and -dE/dr by complex-step differentiation of the entire switched correction."""
    if not np.isfinite(dielectric) or dielectric <= 0:
        raise ValueError("Invalid permittivity")
    r = np.asarray(r, dtype=np.float64)
    if not np.isfinite(r).all() or (r <= 0).any():
        raise ValueError("Nonpositive or nonfinite distance")
    dx = 1e-20
    z = r + dx * 1j
    e = (REAL / dielectric) * valence_delta(z, left, right) * smooth(z) / z
    if not np.isfinite(e).all():
        raise ValueError("Invalid valence correction")
    return e.real, -e.imag / dx


def parameters(site):
    q = site["q_e"]
    c = site["core_e"]
    k = site["k_inv_A"]
    if not (np.isfinite([q, c, k]).all() and c > 0.0 and c > q and k > 0.0):
        raise ValueError("Bad valence table")
    return c, c - q, k


def table(path, a, b, dielectric):
    left, right = parameters(a), parameters(b)
    # Change only the input mesh. Keep analytical samples as-is. An inflection
    # too close to a knot can place its derivative outside both adjacent secants.
    # Such meshes fail the native table loader's force consistency diagnostic.
    for n in range(2001, 2257):
        r = np.linspace(INNER, CUTOFF, n)
        e, f = interaction(r, left, right, dielectric)
        if not len(mp.io.lammps.LammpsPairTable("CLOUD", r, e, f).inconsistent):
            break
    else:
        raise ValueError(f"No verified spline grid for {path.name}")
    h = 1e-5
    _, ends = interaction(INNER + h * np.array([-2, -1, 1, 2]), left, right, dielectric)
    fp = (ends[0] - 8 * ends[1] + 8 * ends[2] - ends[3]) / (12 * h)
    curve = mp.io.lammps.LammpsPairTable("CLOUD", r, e, f, fprime=(fp, 0.0))
    with path.open("w") as stream:
        stream.write("# UNITS: real  CONTRIBUTOR: MolNex  COMMENT: valence minus point\n")
        stream.write(str(curve))
    return n
