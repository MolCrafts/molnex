"""Inspect rank, derivatives and symmetry on real fit graphs, before fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import axes
from axis_support import census
from field_response import common as c
from field_response.common import require
from molecular_anchor import data, graph
from molecular_anchor import operator as op
from native_quadrupole import calibrate as existing
from native_quadrupole import projection
from native_rank import frames

STRESS = ("m56af623afd1c3c161a2cb1e1", "mcf84b875ae9010a93d8ec6e1")


def signature(code=c.digest):
    return dict(
        program=code(__file__),
        kernel=code(op.__file__),
        data=code(data.__file__),
        reader=graph.signature(code),
        graphs=data.GRAPHS,
        train=graph.TRAIN,
        axes=code(axes.__file__),
        native=code(frames.__file__),
    )


def maxdiff(a, b):
    return float(np.max(abs(a - b), initial=0))


def derivatives(sm, w, rng, compile_graph):
    val = sm.raw(w)
    args = [
        torch.from_numpy(np.ascontiguousarray(a))
        for a in (sm.features, sm.components, w, sm.projector, sm.transform, sm.a)
    ]
    args[0].requires_grad_(True)
    args[2].requires_grad_(True)
    exact = (sm.a @ val, sm.transform @ val, sm.transform @ (sm.projector @ val))
    compiler = None
    kernel = op.forward
    if compile_graph:
        explain = torch._dynamo.explain(op.forward)(*args)
        compiler = dict(graphs=explain.graph_count, breaks=explain.graph_break_count)
        require(compiler == {"graphs": 1, "breaks": 0}, "Compiler graph break")
        kernel = torch.compile(op.forward, fullgraph=True, dynamic=False)
    result = kernel(*args)
    error = max(maxdiff(t.detach().numpy(), q) for t, q in zip(result, exact, strict=True))
    coeffs = [torch.tensor(rng.normal(size=j.shape)) for j in result]

    def linear(parts):
        return sum((d * t).sum() for d, t in zip(coeffs, parts, strict=True))

    variables = (args[0], args[2])
    direction = [torch.from_numpy(rng.normal(size=x.shape)) for x in variables]
    grad = torch.autograd.grad(linear(result), variables)
    eager = torch.autograd.grad(linear(op.forward(*args)), variables)
    backward = max(float(abs(i - j).max()) for i, j in zip(grad, eager, strict=True))
    derivative = sum(float((d * t).sum()) for d, t in zip(direction, grad, strict=True))

    def at(dx):
        changed = args.copy()
        for k, t in zip((0, 2), direction, strict=True):
            changed[k] = args[k].detach() + dx * t
        return float(linear(op.forward(*changed)))

    numeric = (at(1.0e-6) - at(-1.0e-6)) / 2.0e-6
    gap = abs(numeric - derivative)
    require(error < 1.0e-10 and backward < 1.0e-9 and gap < 1.0e-7, "Derivative disagreement")
    return dict(value=error, backward=backward, difference=gap), compiler


def test_system(sm, w, item, stats, loader, rng):
    parent, x, h, eq = item
    p = sm.projector
    a = sm.a
    u = sm.raw(w)
    t = (sm.transform * op.NORM5[None, :, None] / op.UNIT).reshape(-1, len(u))
    errors = dict(
        orthogonality=maxdiff(t.T @ t, np.eye(len(u))),
        projector=maxdiff(p @ p, p),
        range=maxdiff(a @ p, a),
        recovery=maxdiff(sm.inverse @ (a @ (p @ u)), p @ u),
        design=maxdiff(a @ u, sm.design() @ w.ravel()),
        slice=maxdiff(u, sm.raw(w, False)),
    )
    shift = np.array([1.5, -0.3, 2.2])
    rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    y = x @ rot + shift
    order = rng.permutation(len(x))
    fresh, h2, ties = graph.encode(existing.permuted(parent["smiles"], order), loader)
    other = data.build((fresh, y[order], h2, ties), stats)
    for k in ("q", "core", "grid", "coeff"):
        errors[k] = maxdiff(np.asarray(parent[k])[order], np.asarray(fresh[k]))
    errors["hidden"] = maxdiff(h[order], h2)
    native = 0.0
    for key, li, ri in (
        ("direct", u, other.raw(w)),
        ("projected", p @ u, other.projector @ other.raw(w)),
    ):
        ce = sm.emit(li)
        moved = other.emit(ri)
        fitted = dict(parent, coeff=ce.tolist())
        native = max(native, census.native_error(projection.render(fitted, x), x, rng))
        errors[key] = maxdiff(ce[order], moved)
        errors[key + "_linear"] = maxdiff(op.measured(fitted, x), sm.origin + a @ li)
        v, t = (o.numpy() for o in frames.original(fitted, torch.from_numpy(x)))
        lab = op.aggregate(
            parent["q"],
            mp.op.transform_points(mp.op.center_points(x)[0], np.eye(3), shift),
            v,
            t,
        )
        original = op.measured(fitted, x)
        cross = np.outer(shift, original[:3])
        errors[key + "_translation"] = maxdiff(
            lab[3:], original[3:] + op.traceless(cross + cross.T).ravel()
        )
        errors[key + "_tie"] = max(np.ptp(ce[eq == i], axis=0).max().item() for i in set(eq))
    print("operator", errors, flush=True)
    require(max(errors.values()) < 1.0e-8 and native < 1.0e-6, "Operator or symmetry check")
    return dict(errors=errors, native=native)


def run(root, contacts, prior, weights):
    sources, stats, train = data.load(root, contacts, prior)
    loader = graph.loader(weights, graph.ELEMENTS)
    rng = np.random.default_rng(108)
    w = rng.normal(size=(5, op.WIDTH)) * 0.05
    result = {}
    examples = []
    labels = []
    for tag in dict.fromkeys([*STRESS, *train]):
        require(tag in train, "Probe split")
        sm = data.build(sources[tag], stats)
        if len(sm.spectrum) < 8:
            continue
        print(tag, len(sm.spectrum), flush=True)
        grad, check = derivatives(sm, w.copy(), rng, not result)
        if check:
            compiler = check
        result[tag] = dict(**test_system(sm, w, sources[tag], stats, loader, rng), grad=grad)
        examples.append(sm.design())
        labels.append(data.target(train[tag]) - sm.origin)
        if len(result) == 6:
            break
    a = np.vstack(examples)
    b = np.concatenate(labels)
    require(
        len(result) == 6 and np.linalg.matrix_rank(a, tol=1e-9) == 48,
        "Missing independent targets",
    )
    got = np.linalg.lstsq(a, b, rcond=1e-10)[0]
    gap = maxdiff(a @ got, b)
    # Recover an implanted weight vector on the identifiable subspace.
    truth = a.T @ rng.normal(size=len(a))
    fitted = np.linalg.lstsq(a, a @ truth, rcond=1e-10)[0]
    implanted = maxdiff(fitted, truth)
    require(gap < 1.0e-8 and implanted < 1.0e-8, "Small overfit failed")
    print(
        c.save(
            root / "records/calibration.json",
            dict(
                signature=signature(),
                probes=result,
                compiler=compiler,
                gap=gap,
                implanted=implanted,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "prior", "weights"):
        parser.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
