"""Compile the bounded head and verify values and derivatives through symmetry changes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from molecular_anchor import data
from molecular_anchor.calibrate import maxdiff
from symmetry_filter import census, smooth

CENSUS = "4b31bc89b2dc40e02a667cff5acecb81c0327547c963407178a99c0a8276de22"


def signature():
    return dict(
        audit=c.digest(__file__),
        kernel=c.digest(smooth.__file__),
        census=census.signature(),
        geometry=CENSUS,
    )


def matrix(a):
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    reference = (vt.T * (s / (s**2 + smooth.TAU**2))) @ u.T
    b = smooth.inverse(torch.from_numpy(a)).numpy()
    value = maxdiff(b, reference)
    gain = float(np.linalg.norm(b, 2))
    require(gain <= smooth.GAIN + 1e-10 and value < 1.0e-9, "Unbounded or unstable map")
    return dict(gain=gain, svd=value)


def check(args, rng, compile_mode=False):
    args = list(args)
    selected = [0, 2, 4]
    variables = [args[i].detach().clone().requires_grad_() for i in selected]
    for i, value in zip(selected, variables, strict=True):
        args[i] = value
    compiler = None
    fn = smooth.forward
    if compile_mode:
        explanation = torch._dynamo.explain(fn)(*args)
        compiler = dict(graphs=explanation.graph_count, breaks=explanation.graph_break_count)
        require(compiler == {"graphs": 1, "breaks": 0}, "Kernel graph break")
        fn = torch.compile(fn, dynamic=False, fullgraph=True)
    a = args[-1].detach().numpy()
    test = matrix(a)
    expected = smooth.forward(*args)
    actual = fn(*args)
    gap = max(
        maxdiff(x.detach().numpy(), y.detach().numpy())
        for x, y in zip(expected, actual, strict=True)
    )
    cotangents = [torch.tensor(rng.normal(size=x.shape)) for x in actual]
    grads = torch.autograd.grad(actual, variables, cotangents)
    reference = torch.autograd.grad(expected, variables, cotangents)
    backward = max(maxdiff(x.numpy(), y.numpy()) for x, y in zip(reference, grads, strict=True))
    vectors = [torch.tensor(rng.normal(size=x.shape)) for x in variables]
    vectors = [v / v.norm() for v in vectors]
    deriv = sum(float((g * v).sum()) for g, v in zip(grads, vectors, strict=True))

    def at(dx):
        p = args.copy()
        for i, v in zip(selected, vectors, strict=True):
            p[i] = p[i].detach() + dx * v
        return sum(
            float((x * y).sum()) for x, y in zip(smooth.forward(*p), cotangents, strict=True)
        )

    step = 1e-5
    numeric = (at(step) - at(-step)) / (2 * step)
    error = abs(numeric - deriv)
    print("grad", test, gap, backward, error, flush=True)
    require(error < 1e-6 and backward < 1e-8 and gap < 1e-9, "Unstable derivative")
    return dict(**test, value=gap, backward=backward, gradient=error), compiler


def run(root, parent, contacts, prior):
    d = c.read(root / "records/symmetry.json", CENSUS)
    require(d["signature"] == census.signature(), "Wrong census")
    sources, w, stats, _, labels = census.load(root, parent, contacts, prior)
    order = sorted(
        [k for k in sources if labels[k][0] == "fit"],
        key=lambda tag: d["diagnostics"][tag]["condition"],
    )
    chosen = order[:3] + order[-3:]
    rng = np.random.default_rng(109)
    probes = {}
    for tag in chosen:
        item = sources[tag]
        b = smooth.build(item, stats)
        s = data.build(item, stats)
        require(np.array_equal(b[-2], s.a) and np.array_equal(b[-1], s.base), "Basis replay")
        args = smooth.arguments(b, w)
        checked, comp = check(args, rng, not probes)
        if comp:
            compiler = comp
        result, change = smooth.forward(*args)
        y = smooth.forward(*smooth.arguments(b, w, False))[0]
        err = maxdiff(result.numpy(), y.numpy())
        desired = s.emit(result.numpy())
        row, n = smooth.predict(item, stats, w)
        require(
            err < 1e-10
            and maxdiff(desired, np.asarray(row["coeff"])) < 1e-10
            and np.array_equal(row["q"], item[0]["q"])
            and n < w.size,
            "Invalid graph slicing",
        )
        probes[tag] = dict(**checked, sliced=n, slice=err)
    # Explicit null, repeated singular values, and nonzero values at maximum gain.
    synthetic = {}
    for label, small in (("zero", 0.0), ("tiny", 1e-12), ("peak", smooth.TAU)):
        s = np.asarray([2.0, 2.0, 1.0, 0.5, 0.1, small, small, small])
        a = np.zeros((12, 17))
        a[:8, :8] = np.diag(s)
        synthetic[label] = matrix(a)
    require(abs(synthetic["peak"]["gain"] - smooth.GAIN) < 1e-9, "Tight bound not verified")
    print(
        c.save(
            root / "records/calibration.json",
            dict(signature=signature(), compiler=compiler, probes=probes, synthetic=synthetic),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "contacts", "prior"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
