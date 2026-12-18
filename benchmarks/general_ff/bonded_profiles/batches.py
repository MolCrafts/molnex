"""Capacity-sorted graph batches with exact index offsets and quadratic force losses."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch
from torch import nn

from bonded_profiles import readout, statistics
from field_response.common import require

# For each integer input column, 0 indexes a vertex, 1 a unique bond.
REF = {1: (0, 0), 4: (0, 1, 1), 7: (0, 0, 1, 1, 1), 10: (0, 1, 1, 1)}
ORDERS = np.array([2, 2, 6, 1], int)


def graph_input(graphs):
    # Integer indices are stored exactly as small float32 numbers only in the scratch file.
    loc = np.array([[len(v) for v in g] for g in graphs])
    offsets = np.cumsum(loc, axis=0) - loc
    offsets = offsets[:, [0, 1]]
    output = []
    for j, k in enumerate(statistics.W):
        col = np.concatenate([g[j] for g in graphs])
        if j in REF:
            require(np.array_equal(col, col.astype(np.int64)), "Non-integral graph reference")
            col = col.astype(np.int64)
            col += np.repeat(offsets[:, REF[j]], loc[:, j], axis=0)
        require(col.shape == (loc[:, j].sum(), k), "Unexpected packed shape")
        output.append(col)
    return tuple(output)


def selector(counts, width):
    sizes = np.asarray(counts, dtype=int) * ORDERS
    starts = np.cumsum(sizes, axis=0) - sizes
    totals = sizes.sum(0)
    starts += np.cumsum(totals) - totals
    n = int(np.sum(totals))
    indices = np.full((len(counts), width), n, dtype=np.int64)
    for i, (off, span) in enumerate(zip(starts, sizes, strict=True)):
        cursor = 0
        for k, count in zip(off, span, strict=True):
            indices[i, cursor : cursor + count] = np.arange(k, k + count)
            cursor += count
        indices[i, cursor] = n + 1
    require(np.array_equal(np.sort(indices[indices < n]), np.arange(n)), "Mixed coefficient order")
    return indices


def fill_gram(y, trim):
    """Copy a row-major packed upper triangle and complete the symmetric matrix."""
    n = len(y)
    offsets = np.cumsum(np.arange(n, 0, -1))
    require(len(trim) == offsets[-1], "Quadratic coefficients")
    first = 0
    for j, last in enumerate(offsets):
        y[j, j:] = trim[first:last]
        y[j:, j] = trim[first:last]
        first = last


class Batch:
    def __init__(self, db, ids, *, dtype=torch.float32):
        self.ids = tuple(map(int, ids))
        rows = [db.rows[i] for i in self.ids]
        cols = max(r[7] for r in rows) + 1
        width = ((cols + 15) // 16) * 16
        n = len(ids)
        frames = max(r[8] for r in rows)
        typ = np.float32 if dtype == torch.float32 else np.float64
        h = np.zeros((n, width, width), dtype=typ)
        z = np.zeros((n, frames, width), dtype=typ)
        graphs = []
        for j, (i, r) in enumerate(zip(self.ids, rows, strict=True)):
            g, tri, u = db[i]
            m, d = u.shape
            require(m == r[8] and d == r[7] + 1, "Matrix dimensions")
            fill_gram(h[j, :d, :d], tri)
            z[j, :m, :d] = u / np.sqrt(m)
            graphs.append(g)
        sel = selector([r[3:7] for r in rows], width)
        self.inputs = readout.tensors(graph_input(graphs), dtype)
        self.stats = (torch.from_numpy(sel), torch.from_numpy(h), torch.from_numpy(z))
        self.molecules = n
        self.atoms = sum(r[9] for r in rows)
        self.size = sum(a.numel() * a.element_size() for a in (*self.inputs, *self.stats))


def blocks(db, batch, ids=None):
    ids = range(len(db.rows)) if ids is None else ids
    order = sorted(ids, key=lambda i: db.rows[i][7])
    return [order[j : j + batch] for j in range(0, len(order), batch)]


def prepare(db, batch, ids=None):
    start = perf_counter()
    result = [Batch(db, indices) for indices in blocks(db, batch, ids)]
    print(
        "Packed",
        len(result),
        sum(r.molecules for r in result),
        sum(r.atoms for r in result),
        round(sum(r.size for r in result) * 1e-9, 3),
        "GB",
        round(perf_counter() - start, 2),
        "s",
        flush=True,
    )
    return result


def predictions(model, inputs, sel):
    terms, raw = model(*inputs)
    c = readout.vector(terms)
    result = torch.cat((c, c.new_zeros(1), c.new_ones(1)))[sel]
    regularization = sum(v.square().sum() / max(1, v.numel()) for v in raw)
    return result, regularization


class Loss(nn.Module):
    def __init__(self, model, weight, penalty, scale):
        super().__init__()
        self.model = model
        self.weight = weight
        self.penalty = penalty
        self.scale = scale

    def forward(self, inputs, sel, gram, energy):
        c, reg = predictions(self.model, inputs, sel)
        v = c.unsqueeze(-1)
        force = (torch.bmm(gram, v).squeeze(-1) * c).sum(1)
        relative = torch.bmm(energy, v).square().sum((1, 2))
        score = force + self.weight * relative
        robust = ((score + self.scale**2).sqrt() - self.scale).mean()
        return robust + self.penalty * reg, force, relative, reg
