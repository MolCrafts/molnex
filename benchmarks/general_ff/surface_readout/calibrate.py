"""Check the native point-charge limit, real training batches and both loss gradients."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import reference
from field_response import common as c
from field_response.common import require
from molecular_anchor import data, graph
from molecular_anchor import operator as op
from molecular_anchor.calibrate import maxdiff
from native_quadrupole.calibrate import permuted
from native_rank import frames
from native_rank import reference as native
from rigid_force import radial
from surface_readout import grid, linear


def signature(code=c.digest):
    return dict(
        calibration=code(__file__),
        program=code(grid.__file__),
        loss=code(linear.__file__),
        prior=graph.signature(code),
        graphs=data.GRAPHS,
        estimator=code(op.__file__),
        reader=code(data.__file__),
        static=code(native.__file__),
        radial=code(radial.__file__),
        pilot=grid.PILOT,
        spec=grid.SPEC,
    )


def probe(row, x, points):
    """Independent charge penetration plus autograd of the native multipole energy."""
    n = len(x)
    probe = dict(q=[1.0], core=[1.0], grid=[4.0])
    xyz = np.concatenate((np.broadcast_to(x, (len(points), n, 3)), points[:, None]), 1)
    cp = np.column_stack(radial.charge(row, probe, *radial.displacement(xyz, n)))
    mu, theta = frames.original(row, torch.from_numpy(x))
    dip = torch.cat([mu, torch.zeros_like(mu[:1])])
    quad = torch.cat([theta, torch.zeros_like(theta[:1])]) / 3
    q = torch.zeros(n + 1, dtype=torch.float64)
    q[-1] = 1.0
    xx = torch.tensor(xyz, requires_grad=True)
    energy = (
        native.permanent(
            xx,
            q,
            dip.expand(len(points), -1, -1),
            quad.expand(len(points), -1, -1, -1),
            torch.arange(n),
            torch.full((n,), n),
        )
        * reference.COULOMB
    )
    force = -torch.autograd.grad(energy.sum(), xx)[0][:, -1]
    return cp + np.column_stack((energy.detach().numpy(), force.numpy()))


def verify(item, sm, samples, stats, w, loader, rng):
    parent, x, h, eq = item
    p = samples[1][:11, :3]
    dep, count = grid.deploy((parent, h, eq), stats, w)
    coeff = sm.emit(sm.raw(w))
    direct = grid.observed(dep, x, p)
    analytic = grid.observed(dict(parent, coeff=sm.base.tolist()), x, p) + grid.design(
        parent, x, p, sm.transform
    ) @ sm.raw(w)
    err = dict(
        head=maxdiff(coeff, np.asarray(dep["coeff"])),
        operator=maxdiff(direct, analytic),
        native=maxdiff(direct, probe(dep, x, p)),
        parent=maxdiff(grid.observed(parent, x, p), probe(parent, x, p)),
    )
    step = 1e-5
    diff = []
    for dx in step * np.eye(3):
        diff.append(
            (grid.observed(dep, x, p - dx)[:, 0] - grid.observed(dep, x, p + dx)[:, 0])
            / (2 * step)
        )
    fd = maxdiff(direct[:, 1:], np.column_stack(diff))
    rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    shift = np.array([-0.6, 0.4, 1.3])
    order = rng.permutation(len(x))
    fresh = graph.encode(permuted(parent["smiles"], order), loader)
    moved, _ = grid.deploy(fresh, stats, w)
    y = grid.observed(moved, (x @ rot + shift)[order], p @ rot + shift)
    err.update(
        remap=maxdiff(coeff[order], np.asarray(moved["coeff"])),
        field=maxdiff(np.column_stack((direct[:, 0], direct[:, 1:] @ rot)), y),
    )
    print("physics", err, fd, flush=True)
    require(
        max(err.values()) < 1e-8 and fd < 1e-6 and 0 < count < w.size,
        "Physical or slicing mismatch",
    )
    return dict(**err, fd=fd, weights=count)


def gradients(systems, scale, sm, w, rng, compile_it):
    g = linear.compress(systems)
    z = linear.matrix(sm.features, sm.components)
    out = {}
    compiler = None
    for mode in linear.MODES:
        normal = linear.local(g, scale, mode)
        m = linear.joint(systems, scale, mode)
        test = linear.factor(normal, z)
        args = [torch.from_numpy(a) for a in (sm.features, sm.components, w, m[:, :-1].copy())]
        args[2].requires_grad_(True)
        fn = grid.forward
        if compile_it and mode == "JF":
            expl = torch._dynamo.explain(fn)(*args)
            compiler = dict(graphs=expl.graph_count, breaks=expl.graph_break_count)
            require(compiler == {"graphs": 1, "breaks": 0}, "Unexpected graph break")
            fn = torch.compile(fn, dynamic=False, fullgraph=True)
        pred = fn(*args)
        loss = (pred - torch.from_numpy(m[:, -1])).square().sum()
        grad = torch.autograd.grad(loss, args[2])[0].numpy().ravel()
        residual = test[:, :-1] @ w.ravel() - test[:, -1]
        analytic = 2 * (test[:, :-1].T @ residual)
        direction = rng.normal(size=w.size)
        direction /= np.linalg.norm(direction)

        def at(t):
            d = sm.raw((w.ravel() + t * direction).reshape(w.shape))
            v = m[:, :-1] @ d - m[:, -1]
            return v @ v

        dx = 1e-5
        numeric = (at(dx) - at(-dx)) / (2 * dx)
        err = dict(
            value=maxdiff(m[:, :-1] @ sm.raw(w), pred.detach().numpy()),
            objective=abs(float(loss.detach()) - float(residual @ residual)),
            gradient=maxdiff(analytic, grad),
            fd=float(abs(numeric - direction @ grad)),
        )
        # Recover exactly planted local coefficients on the real surface basis.
        known = rng.normal(size=len(sm.a.T))
        a = m[:, :-1]
        fit = np.linalg.lstsq(a, a @ known, rcond=1e-11)[0]
        err["planted"] = maxdiff(fit, known)
        print(mode, err, flush=True)
        require(max(err.values()) < 1.0e-6, "Reduced training operator mismatch")
        out[mode] = err
    return out, compiler


def run(root, anchors, contacts, prior, weights):
    sources, stats, train = data.load(anchors, contacts, prior)
    ids = sorted(train)[:6]
    samples = grid.load(root, "pilot", grid.PILOT, ids)
    loader = graph.loader(weights, graph.ELEMENTS)
    rng = np.random.default_rng(110)
    w = rng.normal(size=(5, op.WIDTH)) * 0.03
    cases = []
    for tag in ids:
        item = sources[tag]
        sm = data.build(item, stats)
        systems = linear.components(item, samples[tag], sm, train[tag])
        cases.append((tag, sm, systems))
    scale = np.sqrt(np.mean([linear.compress(s)[:, -1, -1] for _, _, s in cases], axis=0))
    probes = {}
    for tag, sm, systems in cases:
        physics = verify(sources[tag], sm, samples[tag], stats, w, loader, rng)
        checks, comp = gradients(systems, scale, sm, w.copy(), rng, not probes)
        if comp:
            compiler = comp
        probes[tag] = dict(physical=physics, training=checks)
    records = [(linear.compress(e), sm.features, sm.components) for _, sm, e in cases]
    normal = linear.normal(records, scale, "JF")
    fit, report = linear.solve(normal)
    actual = np.mean([linear.slices(r, fit) for r in records], axis=0)
    exact = float(actual @ linear.weights(scale, "JF") ** 2)
    require(report["data"] < 0.75 and abs(exact - report["data"]) < 1.0e-9, "Pilot fit failure")
    print(report)
    print(
        c.save(
            root / "records/calibration.json",
            dict(signature=signature(), compiler=compiler, probes=probes, tiny=report),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "anchors", "contacts", "prior", "weights"):
        parser.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
