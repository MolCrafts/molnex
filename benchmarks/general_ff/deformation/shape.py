"""Graph-only predictors of reference bond lengths and cosines for a deformation response."""

from __future__ import annotations

from dataclasses import dataclass

import molpy as mp
import numpy as np

from deformation import records
from field_response.common import require


@dataclass(frozen=True)
class Topology:
    node: np.ndarray
    bonds: np.ndarray
    angles: np.ndarray
    planes: np.ndarray
    separated: np.ndarray
    three: np.ndarray
    length: np.ndarray
    cosine: np.ndarray


def equivalent(arr, ids):
    """Average features by atom class or by a pair of endpoint classes."""
    labels = np.asarray(ids)
    if labels.ndim == 2:
        require(labels.shape[1] == 2, "Expected two endpoint classes")
        # Compact sparse labels before encoding a pair. Callers choose the
        # endpoint order, including sorting the two ends of undirected bonds.
        atoms = mp.core.AtomPartition(labels.ravel())
        left, right = atoms.indices.reshape(-1, 2).T
        labels = left * atoms.n_classes + right
    groups = mp.core.AtomPartition(labels)
    values = np.asarray(arr, dtype=float)
    require(values.ndim == 2 and len(values) == groups.n_atoms, "Inconsistent feature rows")
    means = np.column_stack([groups.means(column) for column in values.T])
    return means[groups.indices]


def paths(g):
    n = len(g.z)
    # All paths refer only to mapped neighbors. No frame-dependent edge creation.
    top = mp.Topology(n)
    top.add_bonds(g.bonds.tolist())
    # The response model stores the centre before the two sorted endpoints.
    angles = top.angles()[:, [1, 0, 2]].astype(int)
    angles = angles[np.lexsort(angles[:, ::-1].T)]
    planes = top.impropers().astype(int)
    pairs, one_four = top.nonbonded_pairs(include_disconnected=True)
    three = pairs[one_four].astype(int)
    separate = pairs[~one_four].astype(int)
    return angles, planes, separate, three


def product(u, v):
    return (u[:, :, None] * v[:, None, :]).reshape(len(u), u.shape[1] * v.shape[1])


def endpoint(u, v):
    return [u + v, abs(u - v), u * v]


def features(g, w):
    nodes = equivalent(g.nodes, g.eq)
    edges = equivalent(g.edges, np.sort(g.eq[g.bonds], axis=1))
    atoms = np.column_stack((np.ones(len(g.z)), nodes, g.q, 4 * records.project(g.h, w)))
    i, j = g.bonds.T
    # Bond order times element indicators plus an unordered pair dictionary.
    a, b = nodes[i, :12], nodes[j, :12]
    length = np.column_stack(
        (
            *endpoint(atoms[i], atoms[j]),
            edges,
            product(a + b, edges),
            product(a, b) + product(b, a),
        )
    )
    angles, planes, distant, three = paths(g)
    c, l, r = angles.T
    connectivity = np.zeros((len(nodes), len(nodes), 6))
    connectivity[i, j] = connectivity[j, i] = edges
    arm = connectivity[c, l] + connectivity[c, r]
    cosine = np.column_stack(
        (
            atoms[c],
            *endpoint(atoms[l], atoms[r]),
            arm,
            product(nodes[c], arm),
            product(nodes[c, :12], nodes[l, :12] + nodes[r, :12]),
            connectivity[l, r],
        )
    )
    return Topology(atoms, g.bonds, angles, planes, distant, three, length, cosine)


def measure(x, top):
    space = mp.Box(mp.core.Cell.undefined())
    length = space.bond_lengths(x, top.bonds)
    _, cos = space.bond_angle_components(x, top.angles[:, [1, 0, 2]])
    require(np.isfinite(cos).all() and length.min() > 0.1, "Invalid geometry")
    return length, cos


def fit(training):
    """Only training-side conformer means determine the topology-to-reference map."""
    require(all(r.split == "fit" and r.eligible for r in training), "Training-only reference map")
    w = records.pca(training)
    bucket = {"length": [], "cosine": []}
    for r in training:
        t = features(r.g, w)
        for k, y in zip(bucket, measure(r.x, t), strict=True):
            bucket[k].append((getattr(t, k), y.mean(0)))
    for k in list(bucket):
        use = bucket.pop(k)
        x = np.concatenate([v[0] for v in use])
        target = np.concatenate([v[1] for v in use])
        reg = 0.1
        w[k] = np.linalg.solve(x.T @ x + reg * np.eye(x.shape[1]), x.T @ target)
    return w


def predict(t, w):
    return np.clip(t.length @ w["length"], 0.80, 2.85), np.clip(t.cosine @ w["cosine"], -1.0, 0.7)


def evaluate(rows, w):
    data = []
    for r in rows:
        t = features(r.g, w)
        x = measure(r.x, t)
        data.append([abs(a.mean(0) - b) for a, b in zip(x, predict(t, w), strict=True)])
    return [
        np.quantile(np.concatenate(v), [0.5, 0.95, 0.99, 1.0]).tolist()
        for v in zip(*data, strict=True)
    ]
