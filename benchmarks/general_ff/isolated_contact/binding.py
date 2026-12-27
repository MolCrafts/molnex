"""Bind a registered rigid geometry to its mapped, stereochemical bond graph."""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import defaultdict
from pathlib import Path

import molpy as mp
import numpy as np

from chemistry import mapped_mol
from isolated_contact.blocks import ensure
from nonbonded.identity import read

ATLAS = "60be94385abf371e362afd232749c3b1e47eba7aa82573126b45a993e8efb0e5"


def fingerprint(smiles, xyz):
    """Canonicalize a small graph using its coordinate distance signatures.

    A tied signature must resolve jointly with all distances and the bonds.
    Every allowed permutation is visited. Neither SMILES order nor input atom
    numbers serve as a tie breaker.
    """
    mol = mapped_mol(smiles)
    z = [atom["atomic_number"] for atom in mol.atoms]
    x = np.asarray(xyz, float)
    n = len(z)
    ensure(10 <= n <= 17 and x.shape == (n, 3) and np.isfinite(x).all(), "Invalid J geometry")
    d = np.rint(mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, x) * 1.0e5).astype(np.int64)
    groups = defaultdict(list)
    for i, row in enumerate(d.tolist()):
        groups[(z[i], tuple(sorted(zip(z, row, strict=True))))].append(i)
    ensure(
        math.prod(math.factorial(len(v)) for v in groups.values()) <= 32,
        "Unsupported site degeneracy",
    )
    best = None
    for blocks in itertools.product(*(itertools.permutations(groups[k]) for k in sorted(groups))):
        ids = [i for block in blocks for i in block]
        mp.core.AtomMap.from_rows(ids).assign(mol)
        graph = mp.io.smiles.write_smiles(
            mol, canonical=True, hydrogens="explicit_all", include_stereo=True
        )
        # A reflection cannot be inferred from pair distances. Non-negligible
        # oriented volumes separate the two handednesses in 3-D templates.
        points = x[ids] - x[ids[0]]
        volumes = mp.op.cross_products(points[:, None], points[None, :]) @ points.T
        sign = (volumes > 1.0e-3).astype(np.int8) - (volumes < -1.0e-3).astype(np.int8)
        candidate = (
            graph.encode() + b"\0" + d[np.ix_(ids, ids)].astype("<i8").tobytes() + sign.tobytes()
        )
        if best is None or candidate < best:
            best = candidate
    return hashlib.sha256(best).hexdigest()


def validate(items):
    accepted = read(Path(__file__).with_name("geometry.json"), ATLAS)
    keys = [fingerprint(s, coords[0]) for s, coords in items.values()]
    ensure(
        len(accepted) == 511
        and len(keys) == 2
        and len(set(keys)) == 2
        and all(k in accepted for k in keys),
        "Coordinate-to-atom binding or rigid J template does not match",
    )
