"""One contact-budget pack plus a compact subset for actually supervised force contacts."""

from __future__ import annotations

import numpy as np
import torch

from fixed_fit.contract import load, require
from fixed_fit.packing import Batches, power, tensors
from rigid_force import kernel, oracle


def summarized(values, group):
    e = np.asarray(values)
    n = np.bincount(group)
    live = n > 0
    return [
        float((np.bincount(group, abs(e))[live] / n[live]).mean()),
        float(np.sqrt(np.bincount(group, e**2)[live] / n[live]).mean()),
    ]


def metric(g, organic, values):
    require(
        organic.sum() == 1536 and len(values) == 22760 and np.isfinite(values).all(),
        "Incomplete validation",
    )
    scores = {}
    for i, name in enumerate(kernel.ARMS):
        e = values[:, i, 0]
        f = np.linalg.norm(values[organic, i, 2:], axis=1)
        old = summarized(e[~organic], g[~organic])
        new = summarized(e[organic], g[organic])
        force = summarized(f, g[organic])
        energy = 0.5 * (np.array(old) + new)
        score = 0.25 * (energy[0] + 0.5 * energy[1]) + 3.0 / 16 * (force[0] + 0.5 * force[1])
        scores[name] = dict(
            score=float(score),
            des=old,
            organic=new,
            energy=energy.tolist(),
            force=force,
            energy_max=float(abs(e).max()),
            force_max=float(f.max()),
            force_p95=float(np.percentile(f, 95)),
        )
    return scores


class Samples(Batches):
    model = kernel

    def __init__(self, root, device):
        meta, a = load(root, device)
        require(
            meta["schema"] == "30A"
            and len(set(meta["records"])) == 6852
            and a["domain"].sum() == 13824
            and a["sapt"].sum() == 207658
            and not (a["has_force"] & ~a["domain"]).any(),
            "Validation or label mismatch",
        )
        self.prepare(a, device)
        require(
            len(self.fit) == 204122
            and len(self.dev) == 22760
            and self.nforce == 3 * meta["references"]["fit"]["pairs"]
            and a["has_force"][self.dev].sum() == 1536
            and self.ns == 49225,
            "Data gap",
        )
        require(
            np.isin(a["widths"], [512, 1024]).all() and np.isin(a["organic"], [0.25, 0.5]).all(),
            "Unknown readout",
        )
        for w, n in zip(a["start"].transpose(1, 0, 2), a["widths"], strict=True):
            require(not w[n:].any(), "Invalid base dimensions")
        for flag in (False, True):
            selected = self.fit[a["domain"][self.fit] == flag]
            np.testing.assert_allclose(self.mass[selected].sum(), 1.0, rtol=0, atol=1.0e-12)

    def prepare(self, a, device):
        self.device = device
        self.arr = a
        self.splits(
            np.flatnonzero(~a["dev"]),
            np.flatnonzero(a["dev"]),
            a["pair"],
            a["n"],
            a["atoms"],
            (12, 20),
        )
        self.offset = np.cumsum(a["n"], dtype=np.int64) - a["n"]
        self.org_start = int(a["n"][~a["domain"]].sum())
        self.nforce = int(a["has_force"][self.fit].sum())
        require(
            self.org_start + len(a["direction"]) == len(a["r"])
            and self.nforce > 0
            and (a["r"] > 0).all()
            and (a["prior"] > 0).all(),
            "Geometry mismatch",
        )
        train = a["pair"][self.fit]
        nc = np.bincount(train)
        self.mass = np.zeros(len(a["n"]))
        self.mass[self.fit] = a["scale"][self.fit] / (np.count_nonzero(nc) * nc[train])
        self.channels = torch.ones((8, 4), device=device, dtype=torch.bool)
        mask = (np.arange(1024)[:, None, None] < np.tile(a["widths"], 4)[None, :, None]).astype(
            float
        )
        self.active = tensors(device, mask)[0]
        self.ns = len(a["features"])
        self.sitecap = power(self.ns + 1)
        h = np.zeros((self.sitecap, 1024))
        h[: self.ns] = a["features"]
        prior = np.ones((self.sitecap, 4))
        prior[: self.ns] = a["prior"]
        self.fixed = tensors(
            device,
            h,
            prior,
            a["limits"],
            np.tile(a["start"], (1, 4, 1)),
            mask,
            np.array([0.0, 1.0] * 4),
            np.tile(a["organic"], 4),
            np.repeat(kernel.LAMBDAS, 2),
        )
        require(all(a[k].min() >= 0 and a[k].max() < self.ns for k in ("l", "u")), "Unknown atom")

    def sizes(self, cap, batches):
        a = self.arr
        size = max(int(a["n"][ids][a["has_force"][ids]].sum()) for ids in batches)
        return cap, power(1 + max(len(ids) for ids in batches)), power(1 + size)

    def pack(self, ids, capacity, steps=None):
        a = self.arr
        cap, frames, n_derivative = capacity
        n = a["n"][ids]
        count = int(n.sum())
        start = np.cumsum(n, dtype=np.int64) - n
        g = np.repeat(np.arange(len(ids)), n)
        ix = np.arange(count) + (self.offset[ids] - start)[g]
        selected = np.flatnonzero(a["has_force"][ids][g])
        total = len(selected)
        require(len(ids) < frames and count <= cap and total <= n_derivative, "Batch overflow")
        idx = np.empty((3, cap), np.int64)
        idx[0, :count] = a["l"][ix]
        idx[1, :count] = a["u"][ix]
        idx[2, :count] = g
        dead = np.arange(cap - count)
        idx[:2, count:] = self.ns + dead % (self.sitecap - self.ns)
        idx[2, count:] = len(ids) + dead % (frames - len(ids))
        radius = np.full(cap, 8.0)
        radius[:count] = a["r"][ix]
        meta = np.zeros((frames, 9))
        mass = np.full(len(ids), 1.0 / len(ids)) if steps is None else steps * self.mass[ids]
        active = a["has_force"][ids]
        fmass = (
            active / max(int(active.sum()), 1) if steps is None else active * steps / self.nforce
        )
        meta[: len(ids)] = np.column_stack(
            (
                a["cp"][ids] - a["y"][ids],
                a["pol"][ids],
                a["dispersion"][ids],
                a["sapt"][ids],
                a["domain"][ids],
                mass,
                np.ones(len(ids)),
                active,
                fmass,
            )
        )
        derivative = np.zeros((2, n_derivative), np.int64)
        derivative[0, :total] = selected
        derivative[1, :total] = g[selected]
        pad = np.arange(n_derivative - total)
        derivative[0, total:] = pad % cap
        derivative[1, total:] = len(ids) + pad % (frames - len(ids))
        direction = np.zeros((n_derivative, 3))
        direction[:total] = a["direction"][ix[selected] - self.org_start]
        reference = np.zeros((frames, 2, 3))
        reference[: len(ids), 0] = a["cp_force"][ids] - a["force"][ids]
        reference[: len(ids), 1] = a["pol_force"][ids]
        return tensors(self.device, idx, radius, meta, derivative, direction, reference)

    def live(self, p):
        return p[2][:, 6]

    def invariants(self, state):
        require(all(torch.equal(t, t * self.active) for t in state), "Masked channel changed")
        values = kernel.table(state[0], self.fixed)[: self.ns]
        require((values > 0.0).all() and torch.isfinite(values).all(), "Nonphysical coefficient")
        return dict(minima=values.amin(0).tolist(), maxima=values.amax(0).tolist())

    def validation(self, output, w):
        a = self.arr
        return metric(a["pair"][self.dev], a["has_force"][self.dev], output)

    def tiny_ids(self, case):
        a = self.arr
        if case == "gradient":
            allowed = a["has_force"] & (abs(a["y"]) < 10.0) & (a["rep0"] > 1.0) & (a["rep0"] < 16.0)
        else:
            allowed = (
                a["sapt"] & (a["dispersion"] < -0.75) & (abs(a["y"]) < 8.0) & (a["rep0"] < 15.0)
            )
        ids = []
        for i in self.rng_order:
            if allowed[i] and all(a["pair"][i] != a["pair"][j] for j in ids):
                ids.append(int(i))
            if len(ids) == 4:
                break
        require(len(ids) == 4, "Need four pairs")
        return np.asarray(ids)

    def tiny_batch(self, case, ids, capacity):
        return self.fixed, self.pack(ids, capacity)

    def accuracy_cases(self):
        a = self.arr
        picks = []
        for tag in kernel.LIMITS:
            picks.extend(self.tiny_ids(tag))
        force = np.linalg.norm(a["force"], axis=1)
        for field in (a["y"], a["atoms"], force):
            picks.extend(self.fit[[np.argmin(field[self.fit]), np.argmax(field[self.fit])]])
        return np.unique(np.r_[picks, self.rng_order[:10]])

    reference = oracle.reference
    independent = oracle.independent
