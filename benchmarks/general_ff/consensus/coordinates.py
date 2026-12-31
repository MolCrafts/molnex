"""Generate offline conformers solely from the mapped graph, with fixed seeds."""

from __future__ import annotations

from copy import copy

import molpy as mp
import numpy as np

import chemistry
from chemistry import mapped_mol
from conditioned.table import coordinates

SEEDS = tuple(range(1103, 1111))
MOLPY = "0.20.1"


def sample(mol, seed):
    instance = copy(mol)
    try:
        chemistry.relax(instance, seed)
    except chemistry.TypingError:
        return None, "missing MMFF"
    except chemistry.EmbeddingError:
        return None, "embedding"
    except chemistry.RelaxationError:
        return None, "MMFF convergence"
    try:
        x = coordinates(instance.coords.tolist(), instance).numpy()
    except ValueError:
        return None, "invalid geometry"
    return x, None


def embed(smiles):
    if mp.__version__ != MOLPY:
        raise ValueError("Different MolPy version")
    mol = mapped_mol(smiles)
    if mol.n_atoms > 70:
        raise ValueError("At most 70 explicit atoms per molecule")
    result = []
    for seed in SEEDS:
        try:
            x, reason = sample(mol, seed)
        except (RuntimeError, ValueError) as exc:
            x, reason = None, type(exc).__name__
        result.append(dict(seed=seed, x=x.tolist() if x is not None else None, reason=reason))
    return result


def align_rmsd(x, y, heavy):
    a, b = np.asarray(x, dtype=float)[heavy], np.asarray(y, dtype=float)[heavy]
    if a.shape != b.shape or not a.shape[0] or a.shape[1:] != (3,):
        raise ValueError("Expected the same heavy atoms")
    return mp.op.superpose(a, b).rmsd


def diversity(z, positions):
    heavy = np.asarray(z) > 1
    if not heavy.any():
        heavy = ~heavy
    unique = []
    for x in positions:
        if all(align_rmsd(x, y, heavy) >= 0.1 for y in unique):
            unique.append(x)
    return len(unique)
