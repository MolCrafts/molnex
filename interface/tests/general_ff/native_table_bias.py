"""Quantify the real-space erfc approximation independently of any spline.

See LAMMPS stable_22Jul2025_update4 src/KSPACE/pair_coul_long.cpp and
src/ewald_const.h. The textbook five-coefficient approximation is used only
for a residual diagnostic. It never enters fitted labels, tables or dynamics.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import molpy as mp
import numpy as np
from scipy.special import erfc

from native_tables.oracle import derivatives
from nonbonded.identity import digest, read, save
from nonbonded.pair_check import peak
from nonbonded.pair_export import REAL
from periodic_check import L, ewald


def residual(x, q, alpha):
    r = mp.Box.cube(L).pairwise_delta(x, x).transpose(1, 0, 2)
    d = mp.op.vector_lengths(r)
    np.fill_diagonal(d, 1.0)
    h = alpha * d
    t = 1.0 / (1.0 + 0.3275911 * h)
    p = np.polynomial.polynomial.polyval(
        t, [0.0, 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429]
    )
    delta = p * np.exp(-h * h) - erfc(h)
    w = REAL * np.outer(q, q) / d
    w[d >= 12.0] = 0
    np.fill_diagonal(w, 0.0)
    force = w * (delta + (1.12837917 - 2 / np.sqrt(np.pi)) * h * np.exp(-h * h)) / d**2
    return 0.5 * (w * delta).sum(), (force[:, :, None] * r).sum(1)


def measure(folder):
    with np.load(folder / "audit.npz") as z:
        x, f, meta, t = (z[k] for k in ("x", "f", "site", "thermo"))
    if len(x) == 513:
        x, f, t = x[::32], f[::32], t[::32]
    if len(x) != 17:
        raise ValueError("Wrong frame count")
    g = float(
        re.search(
            r"G vector \(1/distance\) = (\S+)", (folder / "engine.log").read_text()
        ).group(1)
    )
    q = meta[:, 3]
    scale = (meta[:, 1, None] != meta[None, :, 1]).astype(float)
    _, force, _ = derivatives(read(folder / "parameters.json"), x)
    orig = []
    left = []
    for j, y in enumerate(x):
        e, r = ewald(y, q, scale, 0.36, REAL)
        bias, delta = residual(y, q, g)
        de, df = t[j, 2] + t[j, 3] - e, f[j] - r - force[j]
        orig.append([abs(de), peak(df)])
        left.append([abs(de - bias), peak(df - delta)])
    return dict(
        deck=digest(folder / "deck.json"),
        alpha=g,
        max_error=np.max(orig, axis=0).tolist(),
        max_unexplained=np.max(left, axis=0).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    d = p.parse_args().study
    report = {k: measure(d / k) for k in ("boxes/mix", "resolved/mix", "neutral")}
    print(report)
    print(save(d / "evidence/real_space.json", report))
