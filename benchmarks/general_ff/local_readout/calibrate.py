"""One template, three bounded free parameters, identical external field shapes per branch."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

from field_response import common as c
from field_response.common import require
from local_readout import design as k
from local_readout import physics as p
from recorded_sources import sources_for
from response_transfer import decompose as independent

DATA = "64bbff79b37144ef7fc87a23196007a26b3292bae6a597f0dff4933d732278a9"
PRODUCER = "6b289cdb4c096b5a2d1d9f517f3d57f5af8ecbf6c0287824940e44adaf9c0cbe"
TENSOR = "2fcae156db85093a944ef60e768beb920099ab5243d7a338c1933a1152dce9ea"
PENALTY = 1e-4


def signature(code=c.digest):
    require(
        c.digest(p.frames.axes.__file__) == k.AXES
        and c.digest(p.frames.__file__) == k.FRAMES
        and c.digest(independent.__file__) == TENSOR
        and c.digest(Path(__file__).with_name("quantum_data.py")) == PRODUCER,
        "Changed native convention or data program",
    )
    return dict(
        inputs=k.native_stamp(code),
        labels=DATA,
        source=code(__file__),
        operator=code(p.__file__),
        check=TENSOR,
        penalty=PENALTY,
        limits=k.LIMITS.tolist(),
    )


def data(root, parent):
    x, t = k.water(root, parent)
    target = c.read(root / "records/supervision.json", DATA)
    code = sources_for(root / "records/supervision.json")
    head = target["header"]
    require(
        head["inputs"] == k.native_stamp(code)
        and head["source"] == code(Path(__file__).with_name("quantum_data.py"))
        and head["external"]
        == code(Path(__file__).resolve().parents[1] / "water_fields/external.py")
        and head["reference"] == code(Path(c.__file__).with_name("quantum.py"))
        and target["diagnostics"]["lowest"] > 0,
        "Inconsistent monomer geometry or labels",
    )
    # A signed response belongs to the exact nuclei used in its calculation.
    # Check MolPy's reconstruction before reusing those pinned coordinates.
    origin = np.asarray(target["origin"], dtype=float)
    np.testing.assert_allclose(x, origin, atol=1e-13, rtol=0, equal_nan=False)
    groups = []
    desired = []
    for j, (r, v, n) in enumerate(k.placements(x)):
        y = c.read(root / f"records/set-{j}.json", target["shells"][j])
        require(
            y["header"] == head
            and y["distance"] == r
            and y["draws"] == n
            and len(y["cases"]) == 8
            and max(q["reciprocity"] for q in y["cases"]) < 1e-6
            and y["diagnostics"]["residual"] < 1e-7
            and y["diagnostics"]["charge"] < 1e-8,
            "Unknown water potential",
        )
        sources = np.asarray(y["sources"], dtype=float)
        np.testing.assert_allclose(v, sources, atol=1e-13, rtol=0, equal_nan=False)
        groups.append(sources)
        desired.append(y["target"])
    matrices = np.asarray(desired)
    uniform = np.asarray(target["uniform"])
    require(
        matrices.shape == (3, 8, 8)
        and uniform.shape == (3, 3)
        and min(np.linalg.eigvalsh(uniform).min(), np.linalg.eigvalsh(matrices).min()) > 0,
        "Unstable labels",
    )
    return origin, t, target["moments"], groups, uniform, matrices


def predict(args, params):
    u, kernel, block, res = p.training(*args, torch.as_tensor(params, dtype=torch.float64))
    low = float(torch.linalg.eigvalsh(block).min())
    err = float(res.abs().max())
    require(
        low > 0 and err < 1e-10 and torch.isfinite(kernel).all() and torch.isfinite(u).all(),
        "Unstable response problem",
    )
    return u.numpy(), kernel.numpy(), low, err


def parity(args, x):
    u, arr, low, err = predict(args, x)
    coords, q, mu, quad = [a.numpy() for a in args]
    alpha = x[[0, 1, 1, 0, 1, 1]]
    equivalent = alpha * (independent.THOLE / x[2])
    owners = np.repeat([0, 1], 3)
    fields = []
    for j, y in enumerate(coords):
        f = independent.Frame(y, owners, q, mu[j], quad[j], np.zeros((6, 6), bool))
        fields.append(independent.source(f, equivalent)[:3, 3:].sum(1).ravel())
    h = independent.Operator(coords[0, :3]).matrix(equivalent[:3])[0]
    h += np.diag(np.repeat(1 / alpha[:3] - 1 / equivalent[:3], 3))
    uniform = np.tile(np.eye(3), (3, 1))
    reference = uniform.T @ np.linalg.solve(h, uniform)
    k0 = np.array(
        [v @ np.linalg.solve(h, v.T) * p.ELECTRIC for v in np.array(fields).reshape(-1, 8, 9)]
    )
    np.testing.assert_allclose(k0, arr, atol=1e-10, rtol=0)
    np.testing.assert_allclose(reference, u, atol=1e-10, rtol=0)
    return dict(
        low=low,
        residual=err,
        uniform=float(abs(reference - u).max()),
        local=float(abs(k0 - arr).max()),
    )


class Objective:
    def __init__(self, args, initial, u, kernel, arm):
        self.args = args
        self.initial = np.log(initial)
        self.reference = (u, *kernel)
        self.active = 1 if arm == "uniform" else 4
        self.size = 3 if arm == "joint" else 2

    def unpack(self, x):
        return np.exp(np.r_[x, self.initial[self.size :]])

    def actual(self, x):
        uniform, local, *_ = predict(self.args, self.unpack(x))
        return [
            (a - b) / np.linalg.norm(b)
            for a, b in zip((uniform, *local), self.reference, strict=True)
        ]

    def residual(self, x, penalty=True):
        terms = [v.ravel() / np.sqrt(self.active) for v in self.actual(x)[: self.active]]
        if penalty:
            terms.append(np.sqrt(PENALTY / self.size) * (x - self.initial[: self.size]))
        return np.concatenate(terms)

    def rank(self, x):
        h = 1e-5
        a = np.column_stack(
            [
                (self.residual(x + r, False) - self.residual(x - r, False)) / (2 * h)
                for r in np.eye(self.size) * h
            ]
        )
        vals = np.linalg.svd(a, compute_uv=False)
        return dict(
            rank=int((vals > vals[0] * 1e-8).sum()), singular=vals.tolist(), variables=len(x)
        )

    def fit(self):
        x0 = self.initial[: self.size]
        out = least_squares(
            self.residual,
            x0,
            jac="3-point",
            bounds=np.log(k.LIMITS[:, : self.size]),
            method="trf",
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
            max_nfev=4096,
        )
        require(
            out.success
            and np.isfinite(out.x).all()
            and out.cost * 2 <= np.sum(self.residual(x0) ** 2) + 1e-12,
            "Unconverged bounded fit",
        )
        return self.unpack(out.x), dict(
            cost=2 * float(out.cost),
            evaluations=out.nfev,
            optimality=float(out.optimality),
            flag=int(out.status),
            active=out.active_mask.tolist(),
            initial=self.rank(x0),
            final=self.rank(out.x),
        )


def sanity(args, params):
    test = torch.as_tensor(params, dtype=torch.float64)
    compiled = torch._dynamo.explain(p.training)(*args, test)
    require(
        compiled.graph_count == 1 and compiled.graph_break_count == 0,
        "Graph break on true response batch",
    )
    alt = params.copy()
    alt[2] = 0.24
    return dict(
        graphs=compiled.graph_count,
        breaks=compiled.graph_break_count,
        original=parity(args, params),
        altered=parity(args, alt),
    )


def run(root, parent):
    torch.set_num_threads(1)
    sig = signature()
    x, t, moments, sets, uniform, matrices = data(root, parent)
    projected, info = p.project(t, x, moments)
    before = p.inputs(t, x, sets)
    after = p.inputs(projected, x, sets)
    init = p.sites(t)
    checks = sanity(after, init)
    print("moments", info, "parity", checks, flush=True)
    arms = {}
    for arm in k.ARMS:
        active = before if arm == "base" else after
        row = t if arm == "base" else projected
        func = Objective(active, init, uniform, matrices, arm)
        if arm in ("base", "moment"):
            values, diag = init.copy(), None
        else:
            values, diag = func.fit()
        u, local, low, res = predict(active, values)
        difference = [
            float(np.linalg.norm(e)) for e in func.actual(np.log(values[: func.size]))
        ]
        check = parity(active, values)
        arms[arm] = dict(
            template=p.with_sites(row, values),
            errors=difference,
            solution=diag,
            uniform=u.tolist(),
            response=local.tolist(),
            min_eigenvalue=low,
            residual=res,
            checks=check,
        )
        print(arm, values.tolist(), difference, diag, flush=True)
    print(
        c.save(
            root / "records/readout.json",
            dict(
                signature=sig,
                projection=info,
                checks=checks,
                arms=arms,
                domain="water graph, isolated static transfer",
                steps=0,
                short_range=None,
            ),
        )
    )


def load(root, pin):
    item = c.read(root / "records/readout.json", pin)
    require(
        len(pin) == 64
        and c.digest(root / "evidence/spec.md") == k.SPEC
        and item["signature"] == signature(sources_for(root / "records/readout.json"))
        and item["steps"] == 0
        and item["short_range"] is None
        and item["checks"]["graphs"] == 1
        and not item["checks"]["breaks"]
        and set(item["arms"]) == set(k.ARMS),
        "Incompatible static water release",
    )
    return {m: item["arms"][m]["template"] for m in k.ARMS}


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("parent", type=Path)
    run(**vars(arg.parse_args()))
