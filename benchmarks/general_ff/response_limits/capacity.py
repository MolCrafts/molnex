"""Check scalar polarizability capacity at fixed geometries. No trajectory integration."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
from scipy.optimize import brentq, least_squares
from tensor_source import REGISTER, read_xyz

from chemistry import mapped_mol
from field_response import common as c
from field_response.induced import Objective, Operator, isotropic
from nonbonded.induction import ELEMENT

SPEC = "af2fe0b4832b9b77643cc4acc5a83880b5319b5536f2d86a9d0d292997f80bcd"
R1 = "4662c5882bbcca11b17044bd7689cf26cd26395431a3b9b0ee155e84a563a8ac"
GRAPHS = "a528febff09f51a28ec08193f2252c889c01e98476d8862e03172aca83b03cd3"
TABLE = "8528b443e8edaa83649b9d63231f03b8376028ea4b79d74a1887ccec05d21dee"
EXPERIMENT = 87.4


def compare(y, target):
    delta = y - target
    return dict(
        eigenvalues=np.linalg.eigvalsh(y).tolist(),
        iso=isotropic(y),
        relative=float(np.linalg.norm(delta) / np.linalg.norm(target)),
        major=float(np.linalg.eigvalsh(y)[-1] - np.linalg.eigvalsh(target)[-1]),
    )


def tied_bound(op, threshold=100.0):
    """Bound the complete equal-site inverse-alpha interval via block row sums.

    For H(x), x = 1/alpha, dH_ij/dx has two transverse eigenvalues
    gamma exp(-v) and a longitudinal eigenvalue gamma exp(-v) (1-3v).
    On each interval, bound each factor separately by its largest magnitude.
    Once H(center) - drift I is positive definite, its inverse is an upper
    bound in positive semidefinite order for all H(x)^(-1) on the interval.
    """
    gamma = c.THOLE
    fields = op.fields[:, :3]
    lo, hi = 1.0 / c.HIGH, 1.0 / c.LOW
    todo = [(lo, hi)]
    proofs = []
    while todo:
        l, r = todo.pop()
        mid = (l + r) / 2.0
        a = np.full(op.n, 1.0 / mid)
        vmin, vmax = gamma * op.r3 * l, gamma * op.r3 * r
        upper = (
            gamma
            * np.exp(-vmin)
            * np.maximum(1.0, np.maximum(abs(1 - 3 * vmin), abs(1 - 3 * vmax)))
        )
        np.fill_diagonal(upper, 1.0)
        drift = (r - l) / 2 * float(upper.sum(1).max()) * (1.0 + 1.0e-12) + 1.0e-9
        h = op.matrix(a)[0]
        val, vec = np.linalg.eigh(h)
        if val[0] > drift:
            bound = float(np.sum((vec.T @ fields) ** 2 / (val[:, None] - drift)) / 3) + 1.0e-7
            if bound < threshold:
                proofs.append([l, r, drift, float(val[0]), bound])
                continue
        c.require(r - l > 1e-7 and len(proofs) < 20000, "No certificate at this threshold")
        todo.extend([(mid, r), (l, mid)])
    c.require(
        proofs[0][0] == lo
        and proofs[-1][1] == hi
        and all(a[1] == b[0] for a, b in zip(proofs, proofs[1:], strict=False)),
        "Interval gap",
    )
    return dict(covered=[lo, hi], upper=max(p[-1] for p in proofs), parts=proofs)


def best(op, group, sites, target):
    rng = np.random.default_rng(137)
    starts = [
        *sites,
        *(np.full(op.n, a) for a in (0.6, 2.0, 3.99)),
        *(rng.uniform(0.1, 3.95, size=op.n) for _ in range(3)),
    ]
    obj = Objective(op, group, sites[0], target, 3, 0.0)
    tried = []
    stable = []
    for start in starts:
        try:
            answer = least_squares(
                lambda x: obj.at(x)[0],
                np.log(start[obj.first]),
                jac=lambda x: obj.at(x)[1],
                bounds=np.log([c.LOW, c.HIGH]),
                max_nfev=256,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
            trial = np.exp(answer.x[group])
            value = op.solve(trial, False)[:3, :3]
            metric = compare(value, target)
            tried.append(
                dict(
                    converged=bool(answer.success),
                    evaluations=int(answer.nfev),
                    gradient=float(answer.optimality),
                    relative=metric["relative"],
                )
            )
            stable.append((metric, trial, len(tried) - 1))
        except ValueError as err:
            if "Non-positive mutual response" not in str(err):
                raise
            tried.append(dict(unstable=True))
    c.require(stable, "No stable witness")
    metric, trial, i = min(stable, key=lambda row: row[0]["relative"])
    return dict(
        metric,
        starts=tried,
        selected=i,
        minimum=float(trial.min()),
        maximum=float(trial.max()),
        at_bound=int(((trial < c.LOW + 0.001) | (trial > c.HIGH - 0.001)).sum()),
    )


def charge_flow(x, delta):
    x = mp.op.center_points(x)[0]
    np.testing.assert_allclose(x.sum(0), 0, atol=1e-10)
    shape = x.T @ x
    norm = float((shape * shape).sum())
    c.require(norm > 0.0, "No carbon extent")
    strength = max(0.0, float((shape * delta).sum() / norm))
    return strength, shape


def run(root, source, existing):
    c.require(c.digest(root / "evidence/spec.md") == SPEC, "Study changed")
    record = c.read(source / "source/sources.json", REGISTER)
    file = source / "source/showcase_2_coords.xyz"
    c.require(c.digest(file) == record[file.name]["sha256"], "Wrong extension data")
    raw = {
        r["uid"]: r for r in read_xyz(source / "source").values() if r["source"] == "showcase_2"
    }
    data = {
        r["uid"]: r
        for r in c.read(source / "analysis/tensors.json", TABLE)
        if r["source"] == "showcase_2"
    }
    records = c.read(source / "analysis/graphs.json", GRAPHS)["records"]
    graphs = {v["uid"]: v for v in records}
    score = c.read(existing / "evaluation/scores.json", R1)
    pred = c.read(existing / "evaluation/predictions.json", score["predictions"])["predictions"]
    c.require(
        len(data) == 12 and data == raw and set(data) <= set(pred),
        "Reference conversion mismatch",
    )
    rows = {}
    coeff = {}
    proof = None
    for uid, item in sorted(data.items()):
        idx = item["index"]
        z = item["z"]
        x = np.asarray(item["x"])
        target = np.asarray(item["A"])
        op = Operator(x)
        mol = mapped_mol(graphs[uid]["smiles"])
        groups = mp.core.AtomPartition(mp.perceive.perceive_symmetry_classes(mol))
        group = groups.indices
        a = np.asarray(pred[uid]["alpha"])
        e = np.array([ELEMENT[i] for i in z])
        output = op.solve(a, False)[:3, :3]
        np.testing.assert_allclose(output, pred[uid]["tensor"], atol=1e-10, rtol=0.0)
        family = "polyene" if idx <= 7 else "acene" if idx <= 11 else "cage"
        result = dict(
            method=item["method"],
            family=family,
            atoms=len(z),
            carbon=z.count(6),
            groups=groups.n_classes,
            reference=np.linalg.eigvalsh(target).tolist(),
            r1=compare(output, target),
            element=compare(op.solve(e, False)[:3, :3], target),
            scalar=best(op, group, [a, e], target),
        )
        if family == "cage":
            c.require(result["groups"] == 1 and len(z) == 60, "Not the tied carbon cage")
            proof = tied_bound(op)

            def response(alpha):
                return isotropic(op.solve(np.full(op.n, alpha), False))

            match = brentq(lambda a: response(a) - EXPERIMENT, c.LOW, c.HIGH)
            result["external"] = dict(
                volume=EXPERIMENT,
                site=match,
                check=response(match),
                target=isotropic(target),
                at_high=response(c.HIGH),
                upper=proof["upper"],
            )
        elif item["method"] == "B3LYP":
            estimate, shape = charge_flow(x[np.asarray(z) == 6], target - output)
            g = coeff.setdefault(family, estimate)
            result["flow"] = dict(
                g=g, anchor=idx in (2, 9), **compare(output + g * shape, target)
            )
        rows[uid] = result
        print(
            idx,
            family,
            round(result["r1"]["relative"], 4),
            round(result["scalar"]["relative"], 4),
            round(result.get("flow", {}).get("relative", -1), 4),
            flush=True,
        )
    print(rows["showcase_2-0012"]["external"])
    print(
        c.save(
            root / "records/response.json",
            dict(
                spec=SPEC,
                control=R1,
                source=c.digest(__file__),
                records=rows,
                certificate=proof,
                coefficients=coeff,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "existing"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
