"""Extend the rank and positive-response tests to two off-plane polar vectors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from local_readout import calibrate, physics
from offsite_response import fit
from offsite_response import operator as m
from site_fields import bounds as b


def group():
    # x reversal exchanges H+/H-, y reversal exchanges V+/V-.
    x = np.kron(np.eye(5)[[0, 2, 1, 3, 4]], np.diag([-1.0, 1.0, 1.0]))
    y = np.kron(np.eye(5)[[0, 1, 2, 4, 3]], np.diag([1.0, -1.0, 1.0]))
    return np.stack((np.eye(15), x, y, x @ y))


class Extended(b.Design):
    def __init__(self, fields, targets):
        self.fields, self.targets = fields, targets
        self.group = group()
        scales = [np.sqrt(np.sqrt(len(targets)) * np.linalg.norm(k)) for k in targets]
        f = [v / s for v, s in zip(fields, scales, strict=True)]
        k = [v / s**2 for v, s in zip(targets, scales, strict=True)]
        self.y = np.concatenate([v.ravel() for v in k])
        self.identity = np.concatenate([np.eye(v.shape[0]).ravel() for v in k])
        self.axes = b.sym_basis(self.group)
        t = b.average(sum(x @ x.T for x in f), self.group)
        lam, u = np.linalg.eigh(t)
        require(lam.min() > 1.0e-12 * lam.max() and lam.max() > 0, "Insufficient field support")
        self.transform = (u / np.sqrt(lam)) @ u.T
        scaled = [self.transform @ v for v in f]
        self.a = np.column_stack(
            [np.concatenate([(v.T @ q @ v).ravel() for v in scaled]) for q in self.axes]
        )
        self.raw = self.axes.reshape(len(self.axes), -1)
        self.gram = self.a.T @ self.a
        self.c = self.a.T @ self.y
        self.dual_step = self.adjoint(self.identity)
        np.testing.assert_allclose(self.dual_step, np.eye(15), rtol=0, atol=1.0e-9)

    def matrix(self, x):
        return (x @ self.raw).reshape(15, 15)


def rank(xs, targets, local, tag):
    design = b.Design if tag == "joint" else Extended
    native = b.report(local, xs, targets)
    result = {}
    for name, select in [("all", slice(None)), ("near", slice(1, 2))]:
        op = design(xs[select], targets[select])
        free = op.unrestricted()
        psd = op.constrained(maxiter=200000)
        require(
            free["rms"] <= psd["rms"] + 1.0e-9
            and psd["rms"] <= b.report(local, xs[select], targets[select])["rms"] + 1.0e-8,
            "Inconsistent error ordering",
        )
        raw = np.column_stack(
            [np.concatenate([(z.T @ w @ z).ravel() for z in xs[select]]) for w in op.axes]
        )
        result[name] = dict(
            reciprocal=free,
            positive=psd,
            dimension=len(op.axes),
            effective_rank=int(np.linalg.matrix_rank(raw)),
        )
        print(
            tag, name, len(op.axes), free["rms"], psd["rms"], psd["certificate"]["gap"], flush=True
        )
    return dict(native=native, limits=result)


def main(root, source, parent, pin):
    table = fit.load(root, pin)
    x, _, _, groups, u, y = calibrate.data(source, parent)
    t = calibrate.load(source, m.MODEL)["joint"]
    ext = m.inputs(t, x, groups)
    _, _, local, _, fe = m.training(*ext, torch.tensor(table["fitted"], dtype=torch.float64))
    x5 = [np.tile(np.eye(3), (5, 1)), *(np.sqrt(physics.ELECTRIC) * f.T for f in fe.numpy())]
    a = torch.tensor(t["alpha"] * 2, dtype=torch.float64)
    field, h = physics.interaction(*physics.inputs(t, x, groups), a, t["thole"])
    x3 = [
        np.tile(np.eye(3), (3, 1)),
        *(
            np.sqrt(physics.ELECTRIC) * f.T
            for f in field[:, :3, 3:].sum(2).reshape(3, 8, 9).numpy()
        ),
    ]
    targets = [u, *y]
    results = dict(
        joint=rank(x3, targets, np.linalg.inv(h[0, :9, :9].numpy()), "joint"),
        virtual=rank(x5, targets, np.linalg.inv(local.numpy()), "virtual"),
    )
    np.testing.assert_allclose(
        [z["relative"] for z in results["virtual"]["native"]["blocks"]],
        table["errors"],
        atol=1.0e-9,
        rtol=0,
    )
    print(
        c.save(
            root / "records/capacity.json",
            dict(
                table=pin, operator=c.digest(__file__), basis=c.digest(b.__file__), groups=results
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "parent"):
        parser.add_argument(key, type=Path)
    parser.add_argument("pin")
    torch.set_num_threads(1)
    main(**vars(parser.parse_args()))
