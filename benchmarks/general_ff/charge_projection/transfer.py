"""Conservative graph-only readouts for the frozen permanent charge column."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from deformation import basis, records, response, shape
from field_response.common import require
from reference import DEBYE

LIMIT = 0.08
WIDTH = 57
BLOCKS = ("edge", "centered", "pi", "field")
MODES = {
    "edge": (0,),
    "centered": (1,),
    "pi": (2,),
    "mixed": (0, 1),
    "propagate": (0, 2, 3),
    "all": (0, 1, 2, 3),
}
SIZE = len(BLOCKS) * WIDTH
BASES = ("shared", "r1")


def laplacian(n, edges, strength):
    i, j = edges.T
    a = np.zeros((n, n))
    a[i, j] = a[j, i] = strength
    return np.diag(a.sum(0)) - a


def channels(node, bonds, edges, eq):
    """Return a linear charge basis in units of e for unit scalar coefficients."""
    n = len(node)
    require(node.shape == (n, WIDTH) and edges.shape == (len(bonds), 6), "Descriptor shape")
    l = laplacian(n, bonds, 1.0)
    pi = laplacian(n, bonds, np.maximum(edges[:, 3], edges[:, 4]))
    identity = np.eye(n)
    # Molecular graph only. A constant component cannot pass through I-(I+6L)^-1.
    spread = identity - np.linalg.solve(identity + 6 * pi, identity)
    source = node[:, 12] + node[:, 24]
    signal = np.linalg.solve(identity + 3 * l, source - source.mean())
    gated = np.tanh(4 * signal)[:, None] * node
    output = np.column_stack(
        (0.5 * l @ node, 0.25 * (node - node.mean(0)), 0.5 * spread @ node, 0.5 * spread @ gated)
    )
    values = shape.equivalent(output, eq)
    require(
        np.isfinite(values).all() and abs(values.sum(0)).max() < 1e-10, "Not a conserved operator"
    )
    return values


def design(g, w):
    v = shape.equivalent(g.nodes, g.eq)
    node = np.column_stack((v, g.q, 4 * records.project(g.h, w)))
    edges = shape.equivalent(g.edges, np.sort(g.eq[g.bonds], axis=1))
    return channels(node, g.bonds, edges, g.eq)


def ids(mode):
    return np.concatenate([np.arange(i * WIDTH, (i + 1) * WIDTH) for i in MODES[mode]])


def bounded(raw):
    """A single scale per graph preserves neutrality and all equivalences."""
    require(np.isfinite(raw).all() and raw.ndim in (1, 2), "Bad static correction")
    q = np.asarray(raw)
    peak = np.abs(q).max(axis=0)
    result = q / np.maximum(1.0, peak / LIMIT)
    require(
        np.abs(result.sum(0)).max() < 1e-9 and np.max(abs(result)) <= LIMIT + 1e-12, "Charge bounds"
    )
    return result


def corrected(g, w, delta):
    original = response.export(g, w, w["all"])
    if delta is None:
        return original
    require(delta.shape == (SIZE,), "Invalid correction")
    return replace(original, charges=g.q + bounded(design(g, w) @ delta))


def field_jacobian(t, x):
    """d molecular dipole / d q in D/e, including the two intramolecular field terms."""
    out = x.transpose(1, 0, 2).copy()
    for amplitude, ids_ in ((t.sites[:, 4], t.third), (t.sites[:, 5], t.remote)):
        i, j = ids_.T
        r = x[:, i] - x[:, j]
        v = (r / (basis.SOFT2 + (r * r).sum(2, keepdims=True)) ** 1.5).transpose(1, 0, 2)
        np.add.at(out, j, amplitude[i, None, None] * v)
        np.add.at(out, i, -amplitude[j, None, None] * v)
    return out.transpose(1, 2, 0) * DEBYE


def absolute(g, t, x):
    sites = response.corrections(t, x).sum(1)
    charge = np.einsum("fnd,n->fd", x, t.charges - g.q)
    return basis.base(g, x) + (sites + charge) * DEBYE
