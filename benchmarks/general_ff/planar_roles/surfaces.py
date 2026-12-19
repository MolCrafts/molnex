"""Quadratic summaries for the original full MBIS source against static point charges."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
import torch

import reference
from field_response import common as c
from mbis import MbisRecord
from planar_roles import catalog, encode

RADII = (1.6, 2.0)


def components(record):
    shells = record.shells
    arrays = record.z, shells.populations, shells.inverse_widths, record.mu, record.theta
    return tuple(torch.as_tensor(t, dtype=torch.float64) for t in arrays)


def truth(group, row):
    record = MbisRecord(group, row["smiles"], row["z"], 0)
    for k, value in (("x", record.x), ("q", record.q), ("mu", record.mu)):
        saved = np.asarray(row[k])
        c.require(
            saved.shape == value.shape and np.max(abs(saved - value)) < 1e-6, f"Changed MBIS {k}"
        )
    return components(record)


def field(grid, s):
    z, pop, widths, mu, theta = (t.detach().cpu().double().numpy() for t in s)
    return grid.density_potential(
        z, mp.ff.charge.SlaterShells(pop, widths), mp.ff.charge.AtomicMultipoles(mu, theta)
    )


def gram(x, p, s):
    grid = mp.ff.charge.EspGrid(p.numpy(), x.numpy(), coulomb=reference.COULOMB)
    gram, rhs, constant = grid.charge_quadratic(field(grid, s))
    return np.block([[gram, -rhs[:, None]], [-rhs[None, :], np.array([[constant]])]])


def check(x, p, s, g):
    q = np.array(s[0].numpy() - s[1].numpy().sum(1))
    dx = p.numpy()[:, None] - x.numpy()[None]
    norm = np.linalg.norm(dx, axis=2)
    e = dx / norm[:, :, None]
    _, pop, width, mu, theta = (u.numpy() for u in s)
    t = width[None] * norm[:, :, None]
    pen = (pop[None] * (1 + 0.5 * t) * np.exp(-t)).sum(2)
    potential = (
        q[None]
        + pen
        + np.einsum("pni,ni->pn", e, mu) / norm
        + np.einsum("pni,nij,pnj->pn", e, theta, e) / norm**2
    )
    charge = q + np.sin(np.arange(len(q))) * 0.01
    residual = (reference.COULOMB * (charge[None] - potential) / norm).sum(1)
    v = np.r_[charge, 1.0]
    diff = float(abs(v @ g @ v - (residual**2).mean()))
    c.require(diff < 1.0e-8, "Independent surface projection")
    return diff


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    rows = encode.inputs(a.root, a.dataset, a.shard)
    _, origin = catalog.metadata(a.data, a.shard)
    file = a.data / str(a.shard) / origin["hdf5"]
    c.require(c.digest(file) == origin["hdf5_sha256"], "Unverified shard")
    a.work.mkdir()
    blocks = []
    probes = []
    errors = []
    with h5py.File(file, "r") as f:
        for i, r in enumerate(rows):
            x = torch.tensor(r["x"], dtype=torch.float64)
            source = truth(f[r["uid"]], r)
            parts = []
            for scale in RADII:
                p = torch.from_numpy(
                    reference.points(r["z"], x.numpy(), (scale,), count=40, phase=0.521)
                )
                probes.append(len(p))
                g = gram(x, p, source)
                if i < 32 or i % 256 == 0:
                    errors.append(check(x, p, source, g))
                parts.append(g)
            blocks.append(np.array(parts).ravel())
            if (i + 1) % 500 == 0:
                print(i + 1, max(errors))
    binary = a.work / "gram.npy"
    np.save(binary, np.concatenate(blocks))
    receipt = dict(
        shard=a.shard,
        inputs=encode.READ[a.shard],
        radii=RADII,
        program=c.digest(__file__),
        raw=origin["hdf5_sha256"],
        rows=len(rows),
        samples=sum(probes),
        minimum=min(probes),
        checked=len(errors),
        max_error=max(errors),
        sha=c.digest(binary),
    )
    print(c.save(a.work / "record.json", receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "dataset", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("shard", type=int)
    run(p.parse_args())
