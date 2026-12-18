"""Calibrate on training blocks only, then fit independent native table parameters."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from scipy.optimize import least_squares

from field_response import common as c
from field_response.common import require
from local_readout import calibrate, physics
from offsite_response import operator as model
from recorded_sources import sources_for


class Objective(calibrate.Objective):
    def __init__(self, args, initial, u, kernel, penalized=True):
        super().__init__(args, initial, u, kernel, "joint")
        self.size = 4
        self.penalized = penalized

    def actual(self, x):
        u, blocks, _, _ = model.evaluate(self.args, self.unpack(x))
        return [
            (a - b) / np.linalg.norm(b)
            for a, b in zip((u, *blocks), self.reference, strict=True)
        ]

    def fit(self):
        x0 = self.initial
        out = least_squares(
            lambda v: self.residual(v, self.penalized),
            x0,
            jac="3-point",
            bounds=np.log([model.LOW, model.HIGH]),
            method="trf",
            ftol=1.0e-11,
            xtol=1.0e-11,
            gtol=1.0e-11,
            max_nfev=4096,
        )
        require(
            out.success
            and np.isfinite(out.x).all()
            and 2 * out.cost <= np.sum(self.residual(x0, self.penalized) ** 2) + 1.0e-12,
            "No converged fit",
        )
        return self.unpack(out.x), dict(
            cost=2 * float(out.cost),
            evaluations=out.nfev,
            optimality=float(out.optimality),
            status=int(out.status),
            active=out.active_mask.tolist(),
            initial=self.rank(x0),
            final=self.rank(out.x),
        )


def symmetry(water, x, sets, args, initial):
    u, r, _, _ = model.evaluate(args, initial)
    rotation = mp.op.rotvec_to_matrix([0.4, 0.36, -0.52])
    shift = [0.7, -2.3, 0.9]

    def transform(a):
        return np.asarray(a)[..., [0, 2, 1], :] @ rotation + shift

    other = model.inputs(water, transform(x), [transform(a) for a in sets])
    ut, rt, _, _ = model.evaluate(other, initial)
    gap = float(max(abs(ut - rotation.T @ u @ rotation).max(), abs(rt - r).max()))
    require(gap < 1.0e-9, "Broken rigid or H-swap covariance")
    return gap


def check_graph(args, initial):
    p = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
    report = torch._dynamo.explain(model.training)(*args, p)
    require(report.graph_count == 1 and report.graph_break_count == 0, "Compiler graph break")
    compiled = torch.compile(model.training, fullgraph=True, dynamic=False)

    def objective(out):
        return out[0].square().sum() + out[1].square().mean()

    e = model.training(*args, p)
    b = compiled(*args, p)
    error = float(max((v - u).abs().max().detach() for u, v in zip(e, b, strict=True)))
    g = torch.autograd.grad(objective(b), p)[0]
    ref = torch.autograd.grad(objective(e), p)[0]
    grad = float((g - ref).abs().max())
    with torch.no_grad():
        h = 2.0e-6
        fd = torch.stack(
            [
                (
                    objective(model.training(*args, p + v))
                    - objective(model.training(*args, p - v))
                )
                / (2 * h)
                for v in h * torch.eye(len(p), dtype=p.dtype)
            ]
        )
    diff = float((fd - g).abs().max())
    require(
        error < 1.0e-10 and grad < 1.0e-8 and diff < 1.0e-6,
        ("Loss or gradient", error, grad, diff),
    )
    return dict(graphs=1, breaks=0, forward=error, backward=grad, finite_difference=diff)


def signature(code=c.digest):
    return dict(
        spec=model.SPEC,
        behavior=code(model.__file__),
        fit=code(__file__),
        readout=model.MODEL,
        previous=calibrate.signature(code),
        penalty=calibrate.PENALTY,
    )


def fit(root, source, parent):
    require(c.digest(root / "evidence/spec.md") == model.SPEC, "Changed experiment")
    current = calibrate.load(source, model.MODEL)
    x, t, moments, groups, u, y = calibrate.data(source, parent)
    water, report = physics.project(t, x, moments)
    baseline = physics.sites(t)
    args = physics.inputs(water, x, groups)
    refit, _ = calibrate.Objective(args, baseline, u, y, "joint").fit()
    reference = physics.sites(current["joint"])
    replay = float(abs(refit - reference).max())
    require(replay < 1.0e-8, "Unable to reproduce three-site training")
    print("3-site control", reference, replay, flush=True)
    args = model.inputs(water, x, groups)
    initial = np.array([0.70 * baseline[0], baseline[1], 0.15 * baseline[0], baseline[2]])
    verified = symmetry(water, x, groups, args, initial)
    synthetic = np.array([1.01, 0.16, 0.105, 0.485])
    pu, py, _, _ = model.evaluate(args, synthetic)
    solved, probes = Objective(args, initial, pu, py, False).fit()
    require(
        probes["final"]["rank"] == 4
        and probes["cost"] < 1.0e-14
        and abs(solved - synthetic).max() < 1.0e-6,
        "Small-sample recovery failed",
    )
    print("representable", probes, verified, flush=True)
    compiled = check_graph(args, initial)
    print("compiled", compiled, flush=True)
    obj = Objective(args, initial, u, y)
    result, stats = obj.fit()
    uniform, local, control, _ = model.evaluate(args, result)
    errors = [float(np.linalg.norm(a)) for a in obj.actual(np.log(result))]
    print("fitted", result, errors, stats, flush=True)
    dest = root / "records/table.json"
    require(not dest.exists(), "Existing model")
    print(
        c.save(
            dest,
            dict(
                signature=signature(),
                before=initial.tolist(),
                joint=reference.tolist(),
                replay=replay,
                calibration=probes,
                compiler=compiled,
                symmetry=verified,
                projection=report,
                diagnostics=control,
                solution=stats,
                fitted=result.tolist(),
                errors=errors,
                template=model.template(water, result),
                uniform=uniform.tolist(),
                response=local.tolist(),
                steps=0,
                approved=False,
            ),
        )
    )


def load(root, pin):
    table = c.read(root / "records/table.json", pin)
    require(
        table["signature"] == signature(sources_for(root / "records/table.json"))
        and table["steps"] == 0
        and not table["approved"]
        and table["compiler"]["graphs"] == 1
        and table["compiler"]["breaks"] == 0,
        "Unverified model",
    )
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "parent"):
        parser.add_argument(name, type=Path)
    torch.set_num_threads(1)
    fit(**vars(parser.parse_args()))
