"""Independent minimum-image short-range derivatives for rigid periodic controls.

The validator gathers every intermolecular site pair directly from template
parameters. No native types, spline coefficients or engine code are used.
"""

from __future__ import annotations

import molpy as mp
import numpy as np
import torch

from molpot.potentials.elec.slater import slater_overlap, slater_potential
from nonbonded.pair_export import CUT, INNER, REAL, TAPER


def short(x, box, ii, jj, a, b, *, electric=REAL, taper=TAPER, cut=CUT):
    dx = x.index_select(1, ii) - x.index_select(1, jj)
    r = torch.linalg.vector_norm(dx - box * torch.round(dx / box), dim=2)
    qa, ca, ka, aa, ba, da, ra = a.unbind(-1)
    qb, cb, kb, ab, bb, db, rb = b.unbind(-1)
    va, vb = qa - ca, qb - cb
    delta = (
        (ca * cb - qa * qb) / r
        + va * cb * slater_potential(r, ka)[0]
        + ca * vb * slater_potential(r, kb)[0]
        + va * vb * slater_overlap(r, ka, kb)
    )
    t = torch.sqrt(ba * bb) * r
    rep = aa * ab * torch.exp(-t) * (1.0 + t + t.square() / 3.0)
    disp = -da * db / (r.pow(6) + (ra + rb).pow(6))
    u = torch.clamp((r - taper) / (cut - taper), 0.0, 1.0)
    switch = 1.0 - u.pow(3) * (10.0 + u * (-15.0 + 6.0 * u))
    return ((electric * delta + rep + disp) * switch).sum(1)


def inputs(tables, instances, box, x, *, taper=TAPER, cut=CUT):
    species = []
    molecules = []
    for template in instances:
        t = tables[template["name"]]
        n = len(t["q"])
        species.extend([(t, j) for j in range(n)])
        molecules.extend([template["molecule"]] * n)
    mol = np.asarray(molecules)
    if len(species) != x.shape[1]:
        raise ValueError("Different site count")
    i, j = np.nonzero(np.triu(mol[:, None] != mol[None, :], 1))
    d = x[:, i] - x[:, j]
    norms = mp.Box.cube(box).bond_lengths(x, np.column_stack((i, j)))
    if np.min(norms) <= INNER:
        raise ValueError("Inside table boundary")

    def row(i, j):
        t, u = species[i]
        v, w = species[j]
        abcd = dict(zip(t["blocks"], t["abcd"][u], strict=True))[v["category"][w]]
        return [t[k][u] for k in ("q", "core", "grid")] + abcd

    a = np.array([row(left, right) for left, right in zip(i, j, strict=True)])
    b = np.array([row(right, left) for left, right in zip(i, j, strict=True)])
    count = {
        "near": int((norms[0] <= taper).sum()),
        "switch": int(((norms[0] > taper) & (norms[0] < cut)).sum()),
        "outside": int((norms[0] >= cut).sum()),
        "wrapped": int((np.max(abs(d[0]), axis=-1) > box / 2).sum()),
        "closest_A": float(np.min(norms)),
    }
    return (
        torch.from_numpy(x).requires_grad_(True),
        box,
        torch.from_numpy(i),
        torch.from_numpy(j),
        torch.from_numpy(a),
        torch.from_numpy(b),
    ), count


def derivatives(params, x, verify=False):
    args, contact = inputs(params["templates"], params["instances"], params["box_A"], x)
    e = short(*args)
    f = -torch.autograd.grad(e.sum(), args[0])[0]
    if verify:
        test = (args[0].detach().requires_grad_(True), *args[1:])
        graph = torch._dynamo.explain(short)(*test)
        if graph.graph_count != 1 or graph.graph_break_count:
            raise ValueError(graph.break_reasons)
        result = torch.compile(short, backend="eager", fullgraph=True)(*test)
        torch.testing.assert_close(result, e, rtol=0, atol=1e-9)
        torch.testing.assert_close(
            -torch.autograd.grad(result.sum(), test[0])[0], f, rtol=0, atol=1e-8
        )
    return e.detach().numpy(), f.detach().numpy(), contact
