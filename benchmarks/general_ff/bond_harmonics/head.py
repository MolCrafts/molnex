"""A bond-conditioned torsion head operating on a single materialized R1 graph.

All topology decisions are offline. No model or geometry-dependent parameter
generation is needed inside MD. Energies in kcal/mol and distances in Å.
"""

from __future__ import annotations

import itertools
from collections import Counter
from typing import NamedTuple

import numpy as np
import torch

from torsion_scan.common import require

FAMILIES = ((6, 6), (6, 8))
FEATURES = ("bias", "end_C", "end_O", "q_center", "q_end", "q_edges")
WIDTH = len(FAMILIES) * len(FEATURES)
SHAPE = (3, WIDTH)
MODES = ("control", "multiple")
BASE = "433d13835d7072e299e15f43edb2c1fc0d7dded21f03df7a5d68bd9243fc8b82"
R1 = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"


class Paths(NamedTuple):
    atoms: np.ndarray
    features: np.ndarray
    host: np.ndarray


def paths(row, terms):
    """Enumerate all length-three paths once and prove that the host covers them."""
    z = row["z"]
    n = len(z)
    q = np.asarray(row["q"], float)
    require(
        n >= 4
        and all(type(v) is int and v in (1, 6, 8) for v in z)
        and q.shape == (n,)
        and np.isfinite(q).all()
        and abs(q.sum()) < 1.0e-10
        and row["net"] == 0,
        "Expected neutral C/H/O site parameters",
    )
    adj = [set() for _ in z]
    for a, b in row["bonds"]:
        require(
            type(a) is type(b) is int and 0 <= a < n and 0 <= b < n and a != b and b not in adj[a],
            "Invalid graph edge",
        )
        adj[a].add(b)
        adj[b].add(a)
    seen = {0}
    todo = [0]
    while todo:
        for j in adj[todo.pop()] - seen:
            seen.add(j)
            todo.append(j)
    require(
        len(seen) == n
        and len(row["bonds"]) == n - 1
        and all(len(u) == {1: 1, 6: 4, 8: 2}[v] for v, u in zip(z, adj, strict=True)),
        "Only fully saturated connected C/H/O trees",
    )
    keys = {}
    for j, k in row["bonds"]:
        for i, l in itertools.product(adj[j] - {k}, adj[k] - {j}):
            p = (i, j, k, l)
            keys[min(p, p[::-1])] = p
    require(bool(keys) and len(keys) == len(terms), "Need one term per path")
    atoms = []
    params = []
    for t in terms:
        require(
            len(t) == 7
            and all(type(v) is int for v in t[:4])
            and type(t[4]) in (int, float)
            and np.isfinite(t[4])
            and t[4] > 0
            and type(t[5]) is int
            and t[5] in (-1, 1)
            and type(t[6]) is int
            and t[6] == 3,
            "Expected the host threefold harmonic",
        )
        p = tuple(v - 1 for v in t[:4])
        require(keys.pop(min(p, p[::-1]), None) is not None, "Missing or duplicated graph path")
        atoms.append(p)
        params.append([t[4], t[4] * t[5]])
    counts = Counter(tuple(sorted(p[1:3])) for p in atoms)
    out = np.zeros((len(terms), *SHAPE))
    methyl = [z[j] == 6 and sum(z[i] == 1 for i in adj[j]) == 3 for j in range(n)]
    for b, (i, j, k, l) in enumerate(atoms):
        family = tuple(sorted((z[j], z[k])))
        require(family in FAMILIES, "Uncalibrated center")
        col = FAMILIES.index(family) * len(FEATURES)
        f = np.array(
            [
                1.0,
                int(z[i] == 6) + int(z[l] == 6),
                int(z[i] == 8) + int(z[l] == 8),
                q[j] + q[k],
                q[i] + q[l],
                q[i] * q[j] + q[k] * q[l],
            ]
        )
        first = 2 if methyl[j] or methyl[k] else 0
        out[b, first:, col : col + len(f)] = f / counts[tuple(sorted((j, k)))]
    return Paths(np.array(atoms, dtype=np.int64), out, np.array(params, float))


def amplitudes(features, weights):
    """(paths, 3, width) times (3, width) gives cosine amplitudes."""
    return (features * weights).sum(-1)


def polynomial(host, additions):
    """K + dK cos(3φ) plus the residual series in LAMMPS multi/harmonic form."""
    k, dk = host.unbind(-1)
    a, b, c = additions.unbind(-1)
    c = c + dk
    return torch.stack((k - b, a - 3 * c, 2 * b, 4 * c, torch.zeros_like(k)), -1)


def export(host, features, weights):
    return polynomial(host, amplitudes(features, weights))


def delta(x, atoms, additions):
    """Independent continuous torsion energy on fixed explicit-atom geometry."""
    a, b, c, d = x[:, atoms, :].unbind(2)
    axis = c - b
    left = torch.linalg.cross(b - a, axis)
    right = torch.linalg.cross(axis, d - c)
    cosine = (left * right).sum(-1) / (
        torch.linalg.vector_norm(left, dim=-1) * torch.linalg.vector_norm(right, dim=-1)
    )
    terms = torch.stack((cosine, 2 * cosine.square() - 1, cosine * (4 * cosine.square() - 3)), -1)
    return (terms * additions).sum((1, 2))


def energy_and_force(x, atoms, additions):
    def total(coords):
        e = delta(coords, atoms, additions)
        return e.sum(), e

    grad, energies = torch.func.grad(total, has_aux=True)(x)
    return energies, -grad


def selection(mode):
    require(mode in MODES, "Wrong harmonic selection")
    mask = np.ones(SHAPE, bool)
    if mode == "control":
        mask[:2] = False
    return mask


def coefficients(spec, w):
    w = np.asarray(w)
    require(w.shape == SHAPE and w.dtype == np.float64 and np.isfinite(w).all(), "Invalid readout")
    args = (torch.from_numpy(x) for x in (spec.host, spec.features, w))
    return export(*args).numpy()


def predict(xyz, spec, w):
    x = torch.as_tensor(xyz, dtype=torch.float64)
    atoms = torch.from_numpy(spec.atoms)
    weights = torch.as_tensor(w, dtype=torch.float64)
    a = amplitudes(torch.from_numpy(spec.features), weights)
    energy, force = energy_and_force(x, atoms, a)
    require(torch.isfinite(energy).all() and torch.isfinite(force).all(), "Degenerate torsion")
    return energy.numpy(), force.numpy()
