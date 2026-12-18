"""Partner-dependent short-range table with a nested 8 / 16 class lookup.

Only exported graph identities determine the category. The first 512
coefficients and the PCA transform are identical to those of 26A. Every
additional channel can be removed without changing the earlier feature map.
"""

from __future__ import annotations

import molpy as mp
import numpy as np

from chemistry import mapped_mol
from cross_domain import context
from nonbonded.descriptors import LIMITS

CLASSES = (
    "H_C",
    "H_polar",
    "C_sp3",
    "C_other",
    "N_positive",
    "N_sp3",
    "N_other",
    "O_negative",
    "O_terminal",
    "O_other",
    "F",
    "Cl_Br_I",
    "P_low",
    "P_high",
    "S_low",
    "S_high",
)
PARENT = np.array([0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 7, 7], dtype=np.int32)
NC = len(CLASSES)
WIDTH = 1024
COARSE = context.WIDTH


def classify(mol):
    groups = mp.core.AtomPartition(mp.perceive.perceive_symmetry_classes(mol))
    sym = groups.averaging_matrix()
    parent = context.category(mol)
    # Average resonance-dependent formal charges and valences before branching.
    valences = mp.perceive.perceive_explicit_valences(mol)
    if None in valences:
        raise ValueError("Partner classes require localized bonds")
    hybrid = mp.perceive.perceive_hybridizations(mol)
    attributes = np.column_stack(
        (
            mol.formal_charges(),
            valences,
            mol.topology().neighbor_counts(),
            [h == mp.perceive.Hybridization.Sp3 for h in hybrid],
        )
    )
    category = parent.copy()
    for i, (z, values) in enumerate(zip(mol.atomic_numbers(), sym @ attributes, strict=True)):
        q, val, degree, tetra = values
        if z == 7:
            category[i] = 4 if q > 1e-8 else (5 if tetra > 0.5 else 6)
        elif z == 8:
            category[i] = 7 if q < -1e-8 else (8 if degree < 1.5 else 9)
        elif z in {9, 17, 35, 53}:
            category[i] = 10 if z == 9 else 11
        elif z in {15, 16}:
            category[i] = (12 if z == 15 else 14) + int(val > 3.5 or q > 1e-8)
    if not np.array_equal(parent, PARENT[category]) or not np.allclose(
        sym @ category, category, atol=1e-12, rtol=0
    ):
        raise ValueError("Partner class conflicts with a parent class or chemical symmetry")
    return category


def basis(site, hidden, transform):
    parent, even = context.symmetrize(site, hidden)
    original, prior = context.basis(site, even, transform)
    category = classify(mapped_mol(site["smiles"]))
    if not np.array_equal(parent, PARENT[category]):
        raise ValueError("Incorrect graph mapping")
    n = len(category)
    one = np.eye(NC)[category]
    direct = np.concatenate([one, one * np.asarray(site["q"])[:, None]], axis=1)
    extra = (0.5 * np.eye(NC)[None, :, :, None] * direct[:, None, None, :]).reshape(n, NC, -1)
    full = np.concatenate([original[:, PARENT, :], extra], axis=2)
    if full.shape != (n, NC, WIDTH) or not np.isfinite(full).all():
        raise ValueError("Invalid descriptors")
    return category, full, prior


def parameters(site, hidden, transform, weights):
    if weights.shape not in ((COARSE, 4), (WIDTH, 4)) or not np.isfinite(weights).all():
        raise ValueError("Invalid readout")
    if len(weights) == COARSE:
        return context.parameters(site, hidden, transform, weights)
    category, block, prior = basis(site, hidden, transform)
    fields = prior[:, None, :] * np.exp(np.tanh(block @ weights) * np.asarray(LIMITS))
    if not (fields > 0).all() or not np.isfinite(fields).all():
        raise ValueError("Invalid 16-channel table")
    return category, fields
