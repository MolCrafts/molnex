"""Encode R1 atomic moments in bonded LAMMPS frames on a specified rigid geometry."""

from __future__ import annotations

import molpy as mp
import numpy as np
import torch

import axes


def original(row, x):
    if "recipe" not in row:
        return torch.zeros_like(x), x.new_zeros((len(x), 3, 3))
    code = torch.as_tensor(row["recipe"], dtype=torch.long, device=x.device)
    raw = x.new_tensor(row["coeff"])
    if raw.shape not in ((len(x), 2), (len(x), 5)):
        raise ValueError("Unknown R1 permanent readout")
    coeff = torch.nn.functional.pad(raw, (0, 5 - raw.shape[1]))
    return axes.moments(coeff, *axes.basis(x, code))


def neighbors(row):
    top = mp.Topology(len(row["z"]))
    if len(row["bonds"]):
        top.add_bonds(row["bonds"])
    return [set(top.neighbors(i)) for i in range(top.n_atoms)]


def choose(x, adj, i, m, t, *, linear=False):
    if not np.any(m) and not np.any(t):
        return dict(atoms=[], mu=[0.0] * 3, theta=np.zeros((3, 3)).tolist())

    def axis(j):
        return mp.op.normalize(x[j] - x[i])

    # A second bonded neighbor is preferred for equally well-conditioned
    # frames.  A terminal site can use a neighbor of its z atom.
    triples = [(j, i, k) for j in sorted(adj[i]) for k in sorted((adj[i] | adj[j]) - {i, j})]
    space = mp.Box(mp.core.Cell.undefined())
    sine, _ = space.bond_angle_components(np.asarray(x, dtype=float), triples)
    candidates = [
        ((round(float(s), 10), int(k in adj[i]), -j, -k), j, k)
        for (j, _, k), s in zip(triples, sine, strict=True)
        if s >= 1e-3
    ]
    if candidates:
        _, j, k = max(candidates)
        basis = mp.op.orthonormal_frame(axis(j), axis(k)).T[[1, 2, 0]]
        mu = basis @ m
        tensor = basis @ t @ basis.T
        if not np.allclose(basis.T @ mu, m, atol=1e-12, rtol=0.0) or not np.allclose(
            basis.T @ tensor @ basis, t, atol=1e-12, rtol=0.0
        ):
            raise ValueError("Lossy frame rotation")
        return dict(atoms=[j, k], mu=mu.tolist(), theta=tensor.tolist())
    for j in sorted(adj[i]):
        z = axis(j)
        mz = float(z @ m)
        zz = float(z @ t @ z)
        lab = zz * (1.5 * np.outer(z, z) - 0.5 * np.eye(3))
        if np.allclose(m, mz * z, atol=1e-12, rtol=0.0) and np.allclose(
            t, lab, atol=1e-12, rtol=0.0
        ):
            return dict(
                atoms=[j], mu=[0.0, 0.0, mz], theta=np.diag([-0.5 * zz, -0.5 * zz, zz]).tolist()
            )
    # R1 LINE defines the physical axis from the difference of two opposite
    # unit bond vectors. For a numerically almost straight geometry avoid
    # dividing by a near-zero sine to construct an arbitrary transverse axis.
    if linear and len(adj[i]) == 2 and not np.any(m):
        j, k = sorted(adj[i])
        z = axis(j)
        opposite = axis(k)
        d = z - opposite
        closure = float(mp.op.vector_lengths(z + opposite))
        if closure <= 1e-6:
            u = mp.op.normalize(d)
            original = (u @ t @ u) * (1.5 * np.outer(u, u) - 0.5 * np.eye(3))
            zz = float(z @ t @ z)
            residual = float(np.linalg.norm(t - zz * (1.5 * np.outer(z, z) - 0.5 * np.eye(3))))
            if np.linalg.norm(t - original) <= 1e-12 and residual <= 1e-7:
                return dict(
                    atoms=[j],
                    mu=[0.0, 0.0, 0.0],
                    theta=np.diag([-0.5 * zz, -0.5 * zz, zz]).tolist(),
                    projection=dict(closure=closure, quadrupole_error=residual),
                )
    raise ValueError("No stable bonded frame for a nonaxial multipole")


def project(row, xyz):
    adj = neighbors(row)
    m, t = original(row, torch.as_tensor(xyz, dtype=torch.float64))
    if (
        not torch.isfinite(m).all()
        or not torch.isfinite(t).all()
        or torch.abs(torch.diagonal(t, dim1=1, dim2=2).sum(1)).max() > 1e-12
    ):
        raise ValueError("Missing or non-traceless R1 moments")
    return [
        choose(xyz, adj, i, u, v, linear="recipe" in row and row["recipe"][i][0] == axes.LINE)
        for i, (u, v) in enumerate(zip(m.numpy(), t.numpy(), strict=True))
    ]


def multipole(site, offset, charge, frame):
    refs = [offset + k for k in frame["atoms"]]
    if len(refs) > 2:
        raise ValueError("Expected a rigid or bisector frame")
    if frame.get("axis") == "bisector":
        if len(refs) != 2:
            raise ValueError("Expected two bisector axes")
        refs = [-v for v in refs]
    return mp.io.lammps.TinkerMultipole(site, refs, charge, frame["mu"], frame["theta"])
