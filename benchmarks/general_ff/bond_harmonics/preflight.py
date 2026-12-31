"""Real-geometry, symmetry, derivative and zero-correction checks before the small linear solve."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from bond_harmonics import fit, head, inputs
from torsion_scan import common as c


def compile_test(fn, args):
    report = torch._dynamo.explain(fn)(*args)
    c.require(report.graph_count == 1 and report.graph_break_count == 0, "Graph breaks")
    eager = fn(*args)
    got = torch.compile(fn, backend="eager", fullgraph=True)(*args)
    torch.testing.assert_close(got, eager, atol=1.0e-12, rtol=0.0)
    return dict(graphs=report.graph_count, breaks=report.graph_break_count, ops=report.op_count)


def symmetry(row, terms):
    spec = head.paths(row, terms)
    rng = np.random.default_rng(137)
    n = len(row["z"])
    order = rng.permutation(n)
    inv = np.argsort(order)
    new = dict(
        row,
        z=[row["z"][i] for i in order],
        q=[row["q"][i] for i in order],
        bonds=[[int(inv[j]), int(inv[i])] for i, j in row["bonds"][::-1]],
    )
    changed = [[*[int(inv[i - 1]) + 1 for i in t[:4][::-1]], *t[4:]] for t in terms[::-1]]
    reverse = head.paths(new, changed)
    np.testing.assert_array_equal(order[reverse.atoms[::-1, ::-1]], spec.atoms)
    np.testing.assert_allclose(reverse.features[::-1], spec.features, rtol=0.0, atol=1.0e-14)
    w = rng.normal(size=head.SHAPE)
    coeff = head.coefficients(spec, w)
    np.testing.assert_allclose(head.coefficients(reverse, w)[::-1], coeff, atol=1.0e-14, rtol=0.0)
    a = np.linspace(-np.pi, np.pi, 91)[:, None]
    host = spec.host[:, 0] + np.cos(3 * a) * spec.host[:, 1]
    z = head.coefficients(spec, np.zeros(head.SHAPE))

    def power(v):
        return sum(v[:, i] * np.cos(a) ** i for i in range(5))

    np.testing.assert_allclose(power(z), host, atol=1.0e-13, rtol=0.0)
    direct = host + np.cos(a * fit.ORDERS) @ np.einsum("bnw,nw->bn", spec.features, w).T
    err = float(abs(power(coeff) - direct).max())
    c.require(err < 1.0e-12, "Polynomial differs from Fourier basis")
    return err


def run(root, previous, existing, staged):
    torch.set_num_threads(1)
    inputs.verify(root)
    systems, graphs = inputs.bundle(previous, existing, staged, True)
    peaks = {}
    paths = {}
    for name, row in graphs.items():
        p = row["params"]
        paths[name] = symmetry(p["templates"][name], p["harmonic"][name]["dihedrals"])
    for k, item in systems.items():
        spec = graphs[k.split("-")[0]]["spec"]
        peaks[k] = fit.sanity(item, spec, *fit.design(item, spec))
    spec = graphs["ethanol"]["spec"]
    rng = np.random.default_rng(137)
    x = torch.tensor(np.array(systems["ethanol-CO"]["xyz"])[:3])
    w = torch.from_numpy(rng.normal(size=head.SHAPE))
    host = torch.from_numpy(spec.host)
    f = torch.from_numpy(spec.features)
    amp = head.amplitudes(f, w)
    atoms = torch.from_numpy(spec.atoms)
    graph = dict(
        export=compile_test(head.export, (host, f, w)),
        forces=compile_test(head.energy_and_force, (x, atoms, amp)),
    )
    c.require(
        torch.autograd.gradcheck(head.export, (host, f, w.requires_grad_())),
        "Head gradient mismatch",
    )
    de, df = head.energy_and_force(x, atoms, amp * 0.0)
    c.require(not torch.count_nonzero(de) and not torch.count_nonzero(df), "Nonzero baseline force")
    # A known, noiseless 36-parameter problem. The penalized optimum is analytic.
    eye = np.eye(np.prod(head.SHAPE))
    a = np.stack((eye, eye), axis=1)
    b = a @ w.detach().numpy().reshape(-1)
    fit0, opt = fit.solve(a, b, "multiple")
    np.testing.assert_allclose(
        fit0, w.detach().numpy() / (1.0 + fit.PENALTY * len(a) / 2), rtol=0.0, atol=1.0e-12
    )
    print(graph, peaks, flush=True)
    print(
        c.save(
            root / "evidence/ready.json",
            dict(
                sources=inputs.sources(),
                calibration=c.digest(fit.__file__),
                program=c.digest(__file__),
                compiler=graph,
                checks=peaks,
                optimum=opt,
                polynomial=paths,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "previous", "existing", "staged"):
        p.add_argument(n, type=Path)
    run(**vars(p.parse_args()))
