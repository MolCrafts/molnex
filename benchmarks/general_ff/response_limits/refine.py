"""Recheck stationary points where the bounded least-squares solver hit its iteration limit."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
from scipy.optimize import minimize

from chemistry import mapped_mol
from field_response import common as c
from field_response.induced import Objective, Operator
from nonbonded.induction import ELEMENT
from response_limits import capacity as base

VERSION = "a9aff67ee47752ab87ca87d58de655d14ca6e10cc6e8899224af562705c05f62"
PRODUCER = "39041481c3cd99be70caeb01900cbe588c7dd85f3e346cda4d2732a68f495fed"


def stationary(obj, x0):
    lo, hi = np.log([c.LOW, c.HIGH])

    def loss(x):
        value, jac = obj.at(x)
        return 0.5 * float(value @ value), jac.T @ value

    sol = minimize(
        loss,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(lo, hi)] * len(x0),
        options=dict(maxiter=5000, gtol=1.0e-11, ftol=1.0e-15, maxls=64),
    )
    v, grad = loss(sol.x)
    pg = sol.x - np.clip(sol.x - grad, lo, hi)
    return np.exp(sol.x[obj.group]), dict(
        error=float(np.sqrt(2 * v)),
        kkt=float(abs(pg).max()),
        iterations=int(sol.nit),
        status=str(sol.message),
        converged=bool(sol.success),
    )


def run(root, source, existing):
    report = c.read(root / "records/response.json", VERSION)
    c.require(
        report["source"] == PRODUCER
        and report["spec"] == base.SPEC
        and report["control"] == base.R1,
        "Initial study",
    )
    graphs = {v["uid"]: v for v in c.read(source / "analysis/graphs.json", base.GRAPHS)["records"]}
    data = {v["uid"]: v for v in c.read(source / "analysis/tensors.json", base.TABLE)}
    score = c.read(existing / "evaluation/scores.json", base.R1)
    pred = c.read(existing / "evaluation/predictions.json", score["predictions"])["predictions"]
    records = {}
    for uid, v in report["records"].items():
        s = v["scalar"]
        if s["starts"][s["selected"]]["converged"]:
            continue
        g = graphs[uid]
        raw = data[uid]
        target = np.array(raw["A"])
        op = Operator(raw["x"])
        eq = mp.perceive.perceive_symmetry_classes(mapped_mol(g["smiles"]))
        group = mp.core.AtomPartition(eq).indices
        a = np.asarray(pred[uid]["alpha"])
        e = np.array([ELEMENT[z] for z in raw["z"]])
        obj = Objective(op, group, a, target, 3, 0.0)
        rng = np.random.default_rng(137)
        starts = [
            a,
            e,
            *(np.full(op.n, u) for u in (0.6, 2.0, 3.99)),
            *(rng.uniform(0.1, 3.95, size=op.n) for _ in range(3)),
        ]
        sols = [stationary(obj, np.log(x[obj.first])) for x in starts]
        best, index = min(
            (m["error"], i) for i, (_, m) in enumerate(sols) if m["kkt"] < 1.0e-7 and m["converged"]
        )
        trial = sols[index][0]
        met = base.compare(op.solve(trial, False)[:3, :3], target)
        c.require(abs(met["relative"] - best) < 1.0e-10, "Objective mismatch")
        records[uid] = dict(met, chosen=index, previous=s["relative"], starts=[v for _, v in sols])
        print(uid, best, s["relative"], sols[index][1]["kkt"], flush=True)
    print(
        c.save(
            root / "records/stationary.json",
            dict(previous=VERSION, source=c.digest(__file__), records=records),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "source", "existing"):
        p.add_argument(n, type=Path)
    run(**vars(p.parse_args()))
