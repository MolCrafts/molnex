"""Capacity-first batches and disjoint development statistics for the 65A readouts."""

from __future__ import annotations

import numpy as np
import torch

from fixed_fit.contract import load, require
from medium_fit import kernel, oracle
from rigid_force import training as parent

METRICS = ("des", "organic", "force", "medium", "medium_force")
IMPORTANCE = np.array([0.15, 0.15, 0.10, 0.30, 0.30])


def scores(a, ids, residual):
    if (
        residual.shape != (len(ids), 5)
        or not np.isfinite(residual).all()
        or not a["dev"][ids].all()
    ):
        raise ValueError("Invalid development residuals")
    g = a["pair"][ids]
    old = ~a["domain"][ids]
    new = a["medium"][ids]
    small = ~old & ~new
    force = np.linalg.norm(residual[:, 2:], axis=1)
    if (old.sum(), small.sum(), new.sum()) != (21224, 1536, 960):
        raise ValueError("Missing development cases")
    return np.asarray(
        [
            parent.summarized(e[subset], g[subset])
            for e, subset in (
                (residual[:, 0], old),
                (residual[:, 0], small),
                (force, small),
                (residual[:, 0], new),
                (force, new),
            )
        ]
    )


def report(values, control):
    if (
        values.shape != (5, 2)
        or control.shape != (5, 2)
        or not np.isfinite([values, control]).all()
        or (values < 0).any()
        or (control <= 0).any()
    ):
        raise ValueError("Invalid scores or normalization")
    ratio = (values @ [1.0, 0.5]) / (control @ [1.0, 0.5])
    return dict(
        score=float(IMPORTANCE @ ratio),
        relative=ratio.tolist(),
        **dict(zip(METRICS, values.tolist(), strict=True)),
    )


def batch_weight(a, ids, steps, forces):
    active = a["has_force"][ids]
    medium = a["medium"][ids]
    if steps is None:
        return active / max(int(active.sum()), 1)
    return steps * active / np.where(medium, forces[1], forces[0])


def compact(fixed, batch, ns):
    """Prune dead CPU rows for miniature fits only. Production and CUDA stay padded."""
    index, distance, meta, deriv, unit, force = batch
    valid = meta[:, 6].bool()
    get = valid[index[2]]
    active = valid[deriv[1]]
    n = int(valid.sum())
    m = int(get.sum())
    d = int(active.sum())
    for mask, count in ((valid, n), (get, m), (active, d)):
        require(mask[:count].all() and not mask[count:].any(), "Non-prefix batch")
    address = index[:, :m].clone()
    sites, local = torch.unique(address[:2], sorted=True, return_inverse=True)
    require(sites.min() >= 0 and sites.max() < ns, "Invalid live site")
    address[:2] = local.view_as(address[:2])
    pieces = tuple(item.index_select(0, sites) for item in fixed[:2]) + fixed[2:]
    short = (address, distance[:m], meta[:n], deriv[:, :d], unit[:d], force[:n])
    return pieces, short


class Samples(parent.Samples):
    model = kernel

    def __init__(self, root, device):
        meta, a = load(root, device)
        require(
            meta["schema"] == kernel.NAME
            and len(meta["records"]) == len(set(meta["records"])) == 9604,
            "Invalid pair catalogue",
        )
        self.prepare(a, device)

    def prepare(self, a, device):
        super().prepare(a, device)
        medium = a["medium"]
        require(
            len(self.fit) == 211418
            and len(self.dev) == 23720
            and len(np.unique(a["pair"][self.fit])) == 8532
            and a["domain"].sum() == 22080
            and np.array_equal(a["domain"], a["has_force"])
            and medium.sum() == 8256
            and medium[self.dev].sum() == 960
            and medium[-8256:].all()
            and not (medium & ~a["domain"]).any()
            and a["sapt"].sum() == 207658
            and not (a["sapt"] & a["domain"]).any()
            and self.ns == 107026
            and len(a["r"]) == 17656093
            and np.all(a["widths"] == 1024)
            and np.all(a["organic"] == 0.5),
            "Coverage or array mismatch",
        )
        self.forces = (self.nforce - int(medium[self.fit].sum()), int(medium[self.fit].sum()))
        require(self.forces == (12288, 7296), "Missing force examples")
        self.fixed = (*self.fixed[:7], torch.as_tensor(np.repeat(kernel.TAU, 2), device=device))
        for flag in (~a["domain"], a["domain"] & ~medium, medium):
            np.testing.assert_allclose(
                self.mass[self.fit[flag[self.fit]]].sum(), 1.0, atol=1e-12, rtol=0
            )

    def pack(self, ids, capacity, steps=None):
        packed = super().pack(ids, capacity, steps)
        # Preserve all six static tensors and all dead rows. Encode the third domain
        # in the existing domain column, and normalize each force source separately.
        meta = packed[2][: len(ids)]
        meta[:, 4] += torch.as_tensor(self.arr["medium"][ids], device=self.device)
        meta[:, 8] = torch.as_tensor(
            batch_weight(self.arr, ids, steps, self.forces), device=self.device
        )
        return packed

    def validation(self, output, w):
        return {
            name: report(scores(self.arr, self.dev, output[:, j]), self.arr["initial"][j % 2])
            for j, name in enumerate(kernel.ARMS)
        }

    def tiny_ids(self, case):
        a = self.arr
        if case == "des":
            count = 8
            allowed = (
                a["sapt"] & (a["dispersion"] < -0.75) & (abs(a["y"]) < 8.0) & (a["rep0"] < 15.0)
            )
        elif case in ("gradient", "medium"):
            count = 4
            allowed = (
                a["has_force"]
                & (a["medium"] == (case == "medium"))
                & (abs(a["y"]) < 10.0)
                & (a["rep0"] > 1.0)
                & (a["rep0"] < 16.0)
            )
        else:
            raise ValueError("Unknown miniature fit")
        ids = []
        for j in self.rng_order:
            if allowed[j] and all(a["pair"][j] != a["pair"][k] for k in ids):
                ids.append(int(j))
            if len(ids) == count:
                break
        require(len(ids) == count, "Insufficient fit examples")
        if case == "des":
            np.testing.assert_array_equal(super().tiny_ids(case), ids[:4])
        # All tau=0 heads need the same four active legacy pairs in both force tests.
        if case == "medium":
            return np.r_[self.tiny_ids("gradient"), ids]
        return np.asarray(ids)

    def tiny_batch(self, case, ids, capacity):
        fixed, batch = super().tiny_batch(case, ids, capacity)
        if self.device == "cpu":
            return compact(fixed, batch, self.ns)
        return fixed, batch

    def accuracy_cases(self):
        ids = super().accuracy_cases()
        return np.unique(np.r_[ids, self.tiny_ids("medium")])

    reference = oracle.reference
    independent = oracle.independent
