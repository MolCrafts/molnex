"""Algebra, exchange, planar limit and gradient checks before locking the readout."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from pyramidal import geometry, readout
from pyramidal.chemistry_n import Site
from pyramidal.observations import WIDTH

DATA = "3ff608a14047d2d5a19dad1e3e546d0347ac2c64b29472a8f53fa9077ff14b23"


def tiny(d):
    x = d.features
    # An unregularized interpolant is used only to detect a sign, packing or scale error.
    a = d.t[:, None] * x
    w, _, rank, _ = np.linalg.lstsq(a, d.y, rcond=1.0e-11)
    tiny = float(np.max(abs(a @ w - d.y)))
    c.require(rank == len(d.t) and tiny < 1.0e-9, "Tiny fit")
    analytic = 2.0 * a.T @ (a @ (0.5 * w) - d.y)
    u = analytic / np.linalg.norm(analytic)

    def loss(v):
        return np.square(a @ v - d.y).sum()

    h = 1.0e-5
    numeric = (loss(0.5 * w + h * u) - loss(0.5 * w - h * u)) / (2 * h)
    error = float(abs(numeric - analytic @ u))
    c.require(error < 1.0e-9, "Bad graph fit gradient")
    result, stats = readout.solve(d, np.ones(len(d.t), dtype=bool))
    c.require(len(result["C"]) == WIDTH + 1, "Wrong dimension")
    return dict(n=len(d.t), rank=int(rank), maximum=tiny, fd=error, linear=stats)


def shape():
    a = Site("amine", 0, 1, 2, 3)
    b = Site("amine", 0, 1, 3, 2)

    def vectors(x, s=a):
        return geometry.directions(x, [s]).vector[0]

    def xyz(height):
        return torch.tensor(
            [[0.0, 0.0, 0.0], [1.34, 0, 0], [-0.51, 0.89, height], [-0.51, -0.89, height]],
            dtype=torch.double,
        )

    rng = np.random.default_rng(117)
    baseline = xyz(0.2)
    err = 0.0
    for _ in range(16):
        rot = torch.from_numpy(np.linalg.qr(rng.normal(size=(3, 3)))[0])
        for sign in (-1, 1):
            u = sign * rot
            shift = torch.from_numpy(rng.normal(size=3))
            for site in (a, b):
                err = max(
                    err,
                    (vectors(baseline @ u + shift, site) - vectors(baseline) @ u)
                    .abs()
                    .max()
                    .item(),
                )
    c.require(err < 1.0e-12 and vectors(xyz(0)).abs().max() == 0.0, "Broken covariance")
    step = 1.0e-6
    fd = 0.0
    direction = torch.from_numpy(rng.normal(size=(4, 3)))
    for height in (0.0, 1.0e-8, -1.0e-8, 0.21, -0.21):
        x = xyz(height).requires_grad_()
        out = vectors(x)
        actual = torch.autograd.functional.jvp(vectors, x, direction)[1]
        exact = (vectors(x + step * direction) - vectors(x - step * direction)) / (2 * step)
        fd = max(fd, float((actual - exact).detach().abs().max()))
        c.require(
            torch.isfinite(out).all() and abs(out[2].item()) <= abs(height), "Discontinuous plane"
        )
    c.require(fd < 1.0e-8, "Plane derivative")
    return dict(covariance=err, derivative=fd)


def run(root, path):
    data = readout.load(root, path, DATA, "train", True)
    record = dict(
        program=c.digest(__file__),
        readout=c.digest(readout.__file__),
        data=DATA,
        shape=shape(),
        tiny=tiny(data),
    )
    print(record)
    print(c.save(root / "records/pilot.json", record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("path", type=Path)
    a = p.parse_args()
    run(a.root, a.path)
