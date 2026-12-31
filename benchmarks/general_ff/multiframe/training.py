"""Atom-budget packs for paired conformers and a single symmetric charge table."""

from __future__ import annotations

import numpy as np
import torch

from fixed_fit.contract import load, require
from fixed_fit.packing import Batches, power, ranges, tensors
from multiframe import kernel, oracle


def gram_indices(n, owner):
    # Global atom endpoints of each entry of the block diagonal Gram matrices.
    off = np.cumsum(n, dtype=np.int64) - n
    start = np.cumsum(n * n, dtype=np.int64) - n * n
    k = np.arange(len(owner)) - start[owner]
    return off[owner] + k // n[owner], off[owner] + k % n[owner]


def centered(a):
    """Expand the loss around the unmodified charges once, outside the hot path."""
    n = a["n"]
    offsets = np.cumsum(n, dtype=np.int64) - n
    q = np.stack([a[p + "_original"] for p in kernel.BASES], 1)
    new = np.repeat(np.arange(len(n)), n * n)
    left, right = gram_indices(n, new)
    if not np.array_equal(left, np.repeat(np.arange(len(q)), np.repeat(n, n))):
        raise ValueError("Misordered Gram rows")
    start = np.r_[0, np.cumsum(np.repeat(n, n))[:-1]]
    gq = np.add.reduceat(a["gram"].T[:, None, :] * q[right, :, None], start, axis=0)
    gq = gq[:, :, (0, 1, 0)]
    b = np.column_stack((a["linear"].T, a["mbis_linear"]))
    c = np.column_stack((a["constant"].T, a["mbis_constant"]))
    m = np.stack((*a["moment"], a["mbis_moment"]), axis=1)
    r = a["xyz"].transpose(1, 0, 2)[:, (0, 1, 0), :]
    linear = 2 * (gq - b[:, None, :])
    zero = (
        np.add.reduceat(q[:, :, None] * (gq - 2 * b[:, None, :]), offsets, axis=0) + c[:, None, :]
    )
    dip = (
        np.add.reduceat(q[:, :, None, None] * r[:, None, :, :], offsets, axis=0) - m[:, None, :, :]
    )
    if not (zero >= -1.0e-9).all() or not all(np.isfinite(x).all() for x in (linear, zero, dip)):
        raise ValueError("Invalid reference expansion")
    return q, linear, zero, dip


def pad(a, cap):
    shape = list(a.shape)
    if shape[0] > cap:
        raise ValueError("Tensor overflow")
    shape[0] = cap
    out = np.zeros(shape, dtype=a.dtype)
    out[: len(a)] = a
    return out


def metric(values, names=kernel.ARMS):
    require(
        np.isfinite(values).all() and values.min() > -1.0e-8, "Nonfinite or negative validation"
    )
    y = np.sqrt(np.maximum(0, values))
    out = {}
    for arm, k in enumerate(names):
        e = y[:, arm, :2]
        first, second = e.mean(0)
        score = (first + 2 * second) / 3.0
        out[k] = dict(
            score=float(score[0] + 3.0 * score[1]),
            first=first.tolist(),
            alternate=second.tolist(),
            paired=e.mean((0, 1)).tolist(),
            mbis=y[:, arm, 2].mean(0).tolist(),
            maximum=e.max(0).tolist(),
            p95=np.percentile(e, 95, axis=0).tolist(),
        )
    return out


class Samples(Batches):
    model = kernel

    def __init__(self, root, device):
        h, a = load(root, device)
        require(
            len(h["records"])
            == len(set(h["records"]))
            == len(set(h["groups"]))
            == len(a["n"])
            == 2304
            and a["n"].sum() == 62229
            and a["m"].sum() == 64355
            and a["count"].min() > 0,
            "Incomplete roster",
        )
        self.prepare(a, device, np.arange(len(a["n"])))
        self.splits(
            np.flatnonzero(~a["dev"]),
            np.flatnonzero(a["dev"]),
            np.array(h["groups"]),
            a["n"],
            a["n"],
            (24, 29),
        )
        for ids, expected in ((self.fit, 640), (self.dev, 128)):
            require(
                np.bincount(a["net"][ids] + 1).tolist() == [expected] * 3, "Missing charge band"
            )

    def prepare(self, a, device, original):
        self.device = device
        self.arr = a
        self.original = original
        n = a["n"]
        self.counts = n
        m = a["m"]
        require(n.min() >= 19 and n.max() <= 34 and m.min() > 0, "Unexpected molecule size")
        n_atom = n.sum()
        n_bond = m.sum()
        require(
            a["gram"].shape == (2, (n * n).sum())
            and a["xyz"].shape == (2, n_atom, 3)
            and a["ij"].shape == (n_bond, 2)
            and a["formal"].shape == (n_atom,)
            and a["eq"].min() >= 0
            and np.all(a["eq"] < np.repeat(n, n))
            and a["ij"].min() >= 0
            and np.all(a["ij"] < np.repeat(n, m)[:, None]),
            "Malformed topology",
        )
        self.q, self.linear, self.zero, self.mu = centered(a)
        self.channels = torch.ones((8, 3), device=device, dtype=torch.bool)
        self.active = self.channels.to(torch.float64)[None]
        bases = np.stack([a[k + "_w"].reshape(3, 256) for k in kernel.BASES], 0)
        self.fixed = tensors(
            device, bases.repeat(4, axis=0).transpose(2, 0, 1), np.array(kernel.MIX)[None]
        )
        ids = self.tiny_ids("real")
        self.audit = self.pack(ids, self.sizes(128, [ids]))
        before = kernel.charges(torch.zeros_like(self.fixed[0]), self.fixed, self.audit)
        require(float((before - self.audit.origin).abs().max()) < 1.0e-10, "Baseline mismatch")

    def sizes(self, cap, batches):
        n = self.arr["n"]
        m = self.arr["m"]
        return (
            cap,
            power(1 + max(len(ids) for ids in batches)),
            power(1 + max(int(m[ids].sum()) for ids in batches)),
            power(1 + max(int((n[ids] ** 2).sum()) for ids in batches)),
        )

    def pack(self, ids, capacity, steps=None):
        a = self.arr
        na, ng, nb, nc = capacity
        n = a["n"][ids]
        owner, at = ranges(a["n"], ids)
        pair_owner, edge = ranges(a["m"], ids)
        block, gr = ranges(a["n"] ** 2, ids)
        require(
            len(ids) < ng and len(at) < na and len(edge) <= nb and len(gr) <= nc,
            "Capacity exhausted",
        )
        off = np.cumsum(n, dtype=np.int64) - n

        def two(suffix, col, cap):
            return np.stack([pad(a[p + suffix][col], cap) for p in kernel.BASES])

        nodes = two("_atom", at, na)
        edges = two("_bond", edge, nb)
        base = np.repeat(two("_base", edge, nb).T, 4, axis=1)
        ij = np.empty((2, nb), np.int64)
        ij[:, : len(edge)] = a["ij"][edge].T + off[pair_owner]
        ij[:, len(edge) :] = len(at) + np.arange(nb - len(edge)) % (na - len(at))
        index = np.empty((2, na), np.int64)
        eq = a["eq"][at] + off[owner]
        index[0, : len(at)] = owner
        index[1, : len(at)] = eq
        index[0, len(at) :] = len(ids) + np.arange(na - len(at)) % (ng - len(ids))
        index[1, len(at) :] = np.arange(len(at), na)
        props = pad(np.column_stack((a["formal"][at], 1.0 / np.bincount(eq)[eq])), na)
        graph = np.zeros((ng, 3))
        graph[: len(n), 0] = 1.0 / n
        graph[: len(n), 1] = 1.0 / len(n) if steps is None else steps / len(self.fit)
        graph[: len(n), 2] = 1.0
        contact = np.empty((2, nc), np.int64)
        contact[:, : len(gr)] = np.stack(gram_indices(n, block))
        contact[:, len(gr) :] = len(at) + np.arange(nc - len(gr)) % (na - len(at))
        gram = pad(a["gram"][:, gr].T, nc)
        xyz = pad(a["xyz"][:, at, :].transpose(1, 0, 2), na)

        def repeat(arr, part, cap):
            return np.repeat(pad(arr[part], cap), 4, axis=1)

        args = tensors(
            self.device,
            nodes,
            edges,
            base,
            ij,
            index,
            props,
            graph,
            contact,
            gram,
            xyz,
            repeat(self.q, at, na),
            repeat(self.linear, at, na),
            repeat(self.zero, ids, ng),
            repeat(self.mu, ids, ng),
        )
        return kernel.Batch(*args)

    def live(self, batch):
        return batch.graph[:, 2]

    def validation(self, output, w):
        return metric(output)

    def invariants(self, state):
        batch = self.audit
        q = kernel.charges(state[0], self.fixed, batch)
        n = self.arr["n"][self.tiny_ids("real")].sum()
        sums = q.new_zeros((len(batch.graph), 8)).index_add(0, batch.lookup[0], q)
        residual = float((sums[:3] - q.new_tensor([-1, 0, 1])[:, None]).abs().max())
        eq = batch.lookup[1][:n].cpu().numpy()
        _, first, inv = np.unique(eq, return_index=True, return_inverse=True)
        symmetry = float(abs(q[:n] - q[torch.tensor(first[inv], device=q.device)]).max())
        require(
            residual < 1.0e-9
            and symmetry < 1.0e-11
            and torch.isfinite(q).all()
            and float(q[n:].abs().max()) == 0.0,
            "Invalid static table",
        )
        return dict(drift=residual, symmetry=symmetry, min_q=float(q.min()), max_q=float(q.max()))

    def accuracy_cases(self):
        ids = self.fit
        a = self.arr
        extremes = []
        for v in (a["n"], a["m"], np.abs(a["moment"]).max((0, 2)), np.max(self.zero, axis=(1, 2))):
            extremes.extend(ids[[np.argmax(v[ids]), np.argmin(v[ids])]])
        return np.unique(np.r_[self.rng_order[:9], self.tiny_ids("real"), extremes])

    def tiny_ids(self, case):
        ids = np.flatnonzero(np.isin(self.original, kernel.TINY_IDS))
        require(
            len(ids) == 3
            and self.arr["net"][ids].tolist() == [-1, 0, 1]
            and not self.arr["dev"][ids].any(),
            "Wrong overfit partition",
        )
        return ids

    def tiny_batch(self, case, ids, capacity):
        batch = self.pack(ids, capacity)
        if case == "attainable":
            # Access to the exact target charges is limited to an imitable,
            # synthetic overfit. The data path still uses G and both poses.
            target = oracle.teacher(self, ids)
            n = len(batch.origin)
            batch = batch._replace(
                origin=tensors(self.device, pad(target, n))[0],
                linear=batch.linear * 0.0,
                zero=batch.zero * 0.0,
                dipole=batch.dipole * 0.0,
            )
        return self.fixed, batch

    independent = oracle.independent
    reference = oracle.reference
