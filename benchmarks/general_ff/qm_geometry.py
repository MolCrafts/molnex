"""Audit a QM candidate in map order against the classical export limits."""

from __future__ import annotations

import molpy as mp
import numpy as np


def findings(mol, xyz):
    """Report the failing pairs with one-based atom maps before generating probes."""
    x = np.asarray(xyz, dtype=float)
    if x.shape != (mol.n_atoms, 3) or not np.isfinite(x).all():
        raise ValueError("Expected one finite coordinate triple per mapped atom")
    bad = mp.Box(mp.core.Cell.undefined()).covalent_violations(
        x,
        mol.topology(),
        mol.covalent_radii(),
        bond_ratio=(0.65, 1.30),
        min_contact_ratio=1.10,
        bond_length=(0.55, 2.8),
    )
    issues = [
        dict(kind=item.kind, maps=[i + 1 for i in item.pair], distance_A=item.distance)
        for item in bad
    ]
    try:
        mp.perceive.validate_stereo(mol, x)
    except ValueError as exc:
        issues.append(dict(kind="stereo", reason=str(exc)))
    return issues
