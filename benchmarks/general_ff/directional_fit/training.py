"""Precompute the frozen geometry and pack complete scans. No labels in the readout."""

from __future__ import annotations

import numpy as np
import torch

from directional_fit import kernel, oracle
from fixed_fit.contract import load, require
from fixed_fit.packing import Batches, tensors


def scores(errors):
    """Four separate equally paired questions. Input carries one trailing pose axis."""
    errors = np.asarray(errors)
    require(errors.shape[-1] == 30 and np.isfinite(errors).all(), "Incomplete grid")
    z = errors[..., 10:].reshape(*errors.shape[:-1], 5, 4)
    return np.stack(
        (
            np.abs(errors[..., :10]).mean(-1),
            np.abs(z).mean((-1, -2)),
            np.abs(errors[..., :5] - errors[..., 5:10]).mean(-1),
            np.abs(z[..., 4:, :] - z[..., :4, :]).mean((-1, -2)),
        ),
        axis=-1,
    )


def metrics(errors):
    raw = scores(errors)
    require(raw.shape == (16, 8, 4), "Wrong development set")
    report = {}
    for name, avg in zip(kernel.ARMS, raw.mean(0), strict=True):
        report[name] = dict(score=float(avg @ np.array([0.5, 0.5, 0.125, 0.125])), mae=avg.tolist())
    return report


class Samples(Batches):
    model = kernel

    def __init__(self, root, device):
        header, a = load(root, device)
        require(
            header["schema"] == kernel.NAME and len(set(header["ids"])) == 48, "Wrong data source"
        )
        self.prepare(a, device)

    def prepare(self, a, device):
        self.device = device
        self.arr = a
        require(
            a["xyz"].shape == (48, 30, 3, 3)
            and a["q"].shape == (48, 2)
            and a["p2"].shape == a["qm"].shape == (48, 30)
            and all(np.isfinite(v).all() for v in a.values())
            and all(a[k].shape == (48,) for k in ("element", "n", "pilot", "fit", "family"))
            and a["fit"].dtype == a["pilot"].dtype == np.bool_
            and a["element"].dtype == np.int64
            and set(a["element"]) == {0, 1},
            "Invalid fitting arrays",
        )
        self.splits(
            np.flatnonzero(a["fit"]),
            np.flatnonzero(~a["fit"]),
            a["family"],
            np.full(48, 30, dtype=np.int64),
            a["n"],
            (13, 15),
        )
        require(
            (len(self.fit), len(self.dev)) == (32, 16)
            and set(a["family"][self.fit]) == {1, 3, 5, 7}
            and set(a["family"][self.dev]) == {2, 6}
            and a["pilot"].sum() == 4
            and not a["pilot"][self.dev].any()
            and all(
                np.array_equal(np.bincount(a["element"][i]), [len(i) // 2] * 2)
                for i in (self.fit, self.dev, np.flatnonzero(a["pilot"]))
            ),
            "Unexpected training or development families",
        )
        x = a["xyz"]

        def length(x):
            return np.linalg.norm(x, axis=-1)

        u = x[:, :, 0] - x[:, :, 1]
        v = x[:, :, 2] - x[:, :, 1]
        r = length(v)
        R = length(u - v)
        require(
            length(u).min() > 1.5
            and length(u).max() < 2.5
            and np.ptp(length(u), axis=1).max() < 1e-9
            and R.max() < 14
            and r.min() > 2.0,
            "Invalid contact",
        )
        angle = np.clip(-np.sum(u * v, axis=-1) / length(u) / r, 0, 1)
        deg = np.array([180] * 5 + [130] * 5 + np.repeat([100, 115, 145, 160, 170], 4).tolist())
        rad = np.array([2.5, 2.9, 3.3, 3.9, 5.0] * 2 + [2.7, 3.1, 3.6, 4.4] * 5)
        require(
            np.max(abs(r - rad)) < 1e-9 and np.max(abs(angle + np.cos(np.deg2rad(deg)))) < 1e-9,
            "Reordered grid",
        )
        self.angle = angle
        self.distance = np.stack([r, R], axis=-1)
        xq, pq = a["q"].T
        self.features = np.column_stack(
            (
                np.tanh((xq - np.array([-0.14, -0.10])[a["element"]]) / 0.08),
                np.tanh((pq - 0.02) / 0.04),
                np.array([3.45, 3.65])[a["element"]],
            )
        )
        active = np.ones(kernel.SHAPE)
        active[:, :4, 4:] = 0.0
        powers = np.array([4.0, 8.0, 16.0, 32.0] * 2).reshape(1, 8, 1)
        self.fixed = tensors(device, active, powers)
        self.active = self.fixed[0]
        self.channels = self.active[0] > 0

    def sizes(self, cap, batches):
        # Every pair has exactly 30 poses. Two slots of its 32-slot budget stay unused.
        rows = cap // 32
        require(max(len(b) for b in batches) <= rows, "Too many scans")
        return cap, rows

    def pack(self, ids, capacity, steps=None):
        a = self.arr
        cap, size = capacity
        n = len(ids)
        require(0 < n <= size and 30 * n <= cap, "Oversized batch")
        gather = np.zeros(size, dtype=np.int64)
        gather[:n] = ids
        gather[n:] = ids[0]
        live = (np.arange(size) < n).astype(float)
        mass = live * (1 / n if steps is None else steps / len(self.fit))
        return tensors(
            self.device,
            a["element"][gather],
            self.features[gather],
            self.distance[gather],
            self.angle[gather],
            a["p2"][gather] - a["qm"][gather],
            live,
            mass,
            np.ones(2),
        )

    def live(self, batch):
        return batch[5]

    def tiny_ids(self, case):
        require(case in kernel.LIMITS, "Wrong tiny test")
        return np.flatnonzero(self.arr["pilot"])

    def accuracy_cases(self):
        return self.tiny_ids("both")

    def tiny_batch(self, case, ids, capacity):
        packed = self.pack(ids, capacity)
        enabled = np.array([case != "direction", case != "energy"], dtype=float)
        return self.fixed, (*packed[:-1], *tensors(self.device, enabled))

    def invariants(self, state):
        require(all(torch.equal(w, w * self.active) for w in state), "Inactive parameter changed")
        all_ids = np.arange(48)
        coeff = kernel.coefficients(
            state[0], self.fixed, tensors(self.device, self.arr["element"][all_ids], self.features)
        )
        values = torch.stack(coeff)
        require(
            torch.isfinite(values).all()
            and (values > 0).all()
            and (coeff[1] > coeff[3]).all()
            and (coeff[0] < 96).all()
            and (coeff[1] < 5.4).all(),
            "Invalid coefficients",
        )
        return dict(minimum=values.amin((1, 2)).tolist(), maximum=values.amax((1, 2)).tolist())

    def validation(self, output, w):
        return metrics(output)

    reference = oracle.reference
    independent = oracle.independent
