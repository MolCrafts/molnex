"""Offline regression under exact molecular constraints. No fluid or trimer target."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from anchored_source import basis as m
from field_response import common as c
from field_response.common import require


def verify(args):
    a, ref, base, penalty = args
    graph = torch._dynamo.explain(m.solve)(*args)
    require(graph.graph_count == 1 and graph.graph_break_count == 0, "Regression graph")
    compiled = torch.compile(m.solve, dynamic=False, fullgraph=True)

    def backward(fun):
        variable = ref.detach().clone().requires_grad_(True)
        ans, loss, _, _ = fun(a, variable, base, penalty)
        metric = loss + 0.01 * ans.square().sum()
        return ans.detach().numpy(), torch.autograd.grad(metric, variable)[0].numpy()

    eager, g = backward(m.solve)
    result, grad = backward(compiled)
    maximum = float(np.max(abs(g - grad)))
    np.testing.assert_allclose(result, eager, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(g, grad, rtol=1e-9, atol=1e-10)
    rng = np.random.default_rng(106137)
    delta = torch.tensor(rng.standard_normal(ref.shape))
    delta /= delta.norm()

    def fn(t):
        x, loss, *_ = m.solve(a, ref + t * delta, base, penalty)
        return float(loss + 0.01 * x.square().sum())

    slope = (fn(1e-6) - fn(-1e-6)) / 2e-6
    fd = abs(slope - float((delta.numpy() * g).sum()))
    require(fd < 1e-6, "Source-label derivative mismatch")
    planted = torch.tensor(rng.standard_normal(5))
    dummy = base + a @ planted
    recovered, _, _, _ = m.solve(a, dummy, base, penalty * 0)
    inverse = float((recovered - planted).abs().max())
    require(inverse < 1e-9, "Unidentifiable local direction")
    return dict(
        graphs=graph.graph_count,
        breaks=graph.graph_break_count,
        grad=maximum,
        finite=fd,
        recovery=inverse,
    )


def train(x, old, sets, targets, *, compiler=True):
    solutions = m.linear(old["B"], x, old["Q"])
    objects, closest, null, sv = solutions
    control, design, base = m.design(old["B"], x, sets, solutions)
    tables = dict(old, C=control)
    records = {}
    for method in ("U", "T"):
        args = tuple(
            torch.as_tensor(v, dtype=torch.float64)
            for v in (design[method], targets[method], base[method], m.RIDGE)
        )
        probe = verify(args) if method == "U" and compiler else None
        coeff, loss, gram, f = m.solve(*args)
        xhat = coeff.numpy()
        F = f.numpy()
        scale = np.linalg.norm(targets[method], axis=(1, 2), keepdims=True) * np.sqrt(len(sets))
        y = ((targets[method] - base[method]) / scale).ravel()
        ref, _, rank, _ = np.linalg.lstsq(
            np.vstack((F, np.sqrt(m.RIDGE) * np.eye(len(xhat)))),
            np.r_[y, np.zeros(len(xhat))],
            rcond=None,
        )
        values = np.linalg.svd(F, compute_uv=False)
        require(rank == len(xhat) == 5 and values[-1] > 1e-8, "Not identifiable")
        np.testing.assert_allclose(xhat, ref, rtol=0, atol=1e-10)
        arm = m.advance(old["B"], objects, closest + null @ xhat)
        m.check(arm, old["B"], old["Q"], x)
        tables[method] = arm
        pred = m.field(arm, x, sets)
        np.testing.assert_allclose(
            base[method] + design[method] @ xhat, pred[method], rtol=0.0, atol=1e-12
        )
        records[method] = dict(
            local=xhat.tolist(),
            delta=(closest + null @ xhat).tolist(),
            loss=float(loss),
            condition=float(np.linalg.cond(gram.numpy())),
            spectrum=values.tolist(),
            compiler=probe,
        )
    m.check(control, old["B"], old["Q"], x)
    return tables, dict(
        components=objects.tolist(),
        closest=closest.tolist(),
        null=null.tolist(),
        singular=sv.tolist(),
        fits=records,
    )


def run(root, placement, labels):
    require(c.digest(root / "evidence/spec.md") == m.SPEC, "Changed specification")
    x, old, sets, targets = m.inputs(placement, labels)
    tables, record = train(x, old, sets, targets)
    errors = {}
    data = c.read(labels / "records/readout.json", m.core.TABLE)
    for arm, t in tables.items():
        fields = m.field(t, x, sets)
        if arm in ("B", "Q"):
            prev = data["arms"][{"Q": "moment", "B": "base"}[arm]]
            np.testing.assert_allclose(fields["response"], prev["response"], atol=1e-10, rtol=0)
        errors[arm] = m.measure(fields, targets)
        print(
            arm,
            {
                k: round(float(np.mean([q["relative"] for q in v])), 5)
                for k, v in errors[arm].items()
            },
            flush=True,
        )
    print("fit", record["fits"])
    out = root / "records/table.json"
    print(
        c.save(
            out,
            dict(
                spec=m.SPEC,
                operator=c.digest(m.__file__),
                code=c.digest(__file__),
                historical=m.core.TABLE,
                source=m.PLACEMENT,
                training=m.core.DATA,
                scale=m.SCALE,
                penalty=m.RIDGE,
                origin=x.tolist(),
                templates=tables,
                record=record,
                errors=errors,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "placement", "labels"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
