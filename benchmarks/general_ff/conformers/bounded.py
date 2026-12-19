"""Static charge and bounded local dipole oracles on all and held-out poses.

Clarabel is used only in this standalone diagnostic. A linear support function
computed independently gives a lower bound on each convex objective.
"""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import molpy as mp
import numpy as np

import axes
from chemistry import features, mapped_mol
from conformers import capacity
from conformers.data import DATA, describe, frame, inputs
from conformers.resample import bootstrap
from nonbonded.identity import digest, hashtext, read, save
from reference import DEBYE

PRIOR = "883b3856f802154902a4edfc91cc38b3cfe732c9c91cf9b7cd71428ff96f93a2"
SPEC = "5efee44d080b8b96cdd366e63b1e76001f8bce73683eb05061a5f762d12bc93e"
LIMIT = 1.5
MODELS = {"charge": 0.0, "half": 0.5, "unit": 1.0}
STATE = {}


def linear_minimum(grad, count, net, radius):
    """Fill cheapest charges first, then align each ball against its gradient."""
    n = len(count)
    order = np.argsort(grad[:n] / count)
    available = 2.0 * LIMIT * count[order]
    budget = net + LIMIT * count.sum()
    increment = np.clip(budget + available - available.cumsum(), 0.0, available)
    q = increment / count[order] - LIMIT
    if abs(q @ count[order] - net) > 1e-10:
        raise ValueError("Infeasible net charge")
    cost = grad[:n][order] @ q
    if radius:
        cost -= radius * np.linalg.norm(grad[n:].reshape(n, 2), axis=1).sum()
    return cost


def feasible(v, count, net, radius):
    """Make the numerical solution feasible even at active inequality bounds."""
    n = len(count)
    out = v.copy()
    q = np.clip(out[:n], -LIMIT, LIMIT)
    err = net - q @ count
    if err:
        room = np.copysign(LIMIT, err) - q
        q += room * (err / (room @ count))
    out[:n] = q
    if radius:
        p = out[n:].reshape(n, 2)
        p /= np.maximum(1.0, np.linalg.norm(p, axis=1, keepdims=True) / radius)
    if (
        not np.isfinite(out).all()
        or abs(q @ count - net) > 1e-10
        or np.max(abs(q)) > LIMIT + 1e-12
    ):
        raise ValueError("Table infeasible")
    return out


def solve(a, y, count, net, radius, ridge):
    import clarabel as cl
    from scipy import sparse

    m, n, d = len(a), len(count), a.shape[-1]
    if n == 0 or abs(net) >= LIMIT * count.sum() or (d != n * (3 if radius else 1)):
        raise ValueError("Parameter dimensions or charge")
    op = a.reshape(-1, d)
    target = y.ravel()
    scale = np.r_[count, np.repeat(count, 2)] if radius else count
    hess = op.T @ op / m + np.diag(ridge * scale)
    linear = -op.T @ target / m
    eye = np.eye(d)
    rows = [count @ eye[:n], eye[:n], -eye[:n]]
    rhs = np.r_[net, np.full(n * 2, LIMIT)]
    cones = [cl.ZeroConeT(1), cl.NonnegativeConeT(2 * n)]
    if radius:
        offset = np.zeros((n, 3, d))
        offset[:, 1:, :] = -eye[n:].reshape(n, 2, d)
        rows.append(offset.reshape(-1, d))
        rhs = np.r_[rhs, np.tile([radius, 0.0, 0.0], n)]
        cones.extend(cl.SecondOrderConeT(3) for _ in range(n))
    mat = sparse.csc_matrix(np.vstack(rows))
    gram = sparse.triu(sparse.csc_matrix(hess), format="csc")
    opts = cl.DefaultSettings()
    opts.max_threads = 1
    opts.verbose = False
    opts.tol_gap_abs = opts.tol_gap_rel = opts.tol_feas = 1.0e-10
    sol = cl.DefaultSolver(gram, linear, mat, rhs, cones, opts).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        raise ValueError(("Conic fit", sol.status))
    v = feasible(np.asarray(sol.x), count, net, radius)
    r = op @ v - target
    loss = float(r @ r / m)
    obj = loss + ridge * ((v * v) @ scale)
    grad = 2.0 * (op.T @ r / m + ridge * scale * v)
    gap = float(grad @ v - linear_minimum(grad, count, net, radius))
    if not (-1.0e-8 <= gap <= 1.0e-4 * (1.0 + obj)) or not np.isfinite(loss):
        raise ValueError(("Linearized gap", gap, obj))
    peak = float(np.max(np.abs(v[:n])))
    mu = float(np.linalg.norm(v[n:].reshape(n, 2), axis=1).max()) if radius else 0.0
    if mu > radius + 1e-10:
        raise ValueError("Dipole limit")
    return v, dict(
        rms=float(np.sqrt(loss)),
        lower=float(np.sqrt(max(0.0, obj - max(0.0, gap)))),
        gap=max(0.0, gap),
        peak_q=peak,
        peak_mu=mu,
    )


def run_one(r, x, mu, eq, recipe):
    unit_z, unit_x = capacity.local(x, recipe)
    groups = mp.core.AtomPartition(eq)
    idx, count = groups.indices, groups.counts
    n = groups.n_classes
    tied = groups.membership_matrix()
    poles = DEBYE * np.einsum("mnc,ng->mcg", mp.op.center_points(x)[0], tied)
    local = np.einsum("mnck,ng->mcgk", np.stack([unit_z, unit_x], axis=-1), tied)
    full = np.concatenate((poles, local.reshape(len(x), 3, 2 * n)), axis=-1)
    ids = sorted(range(len(x)), key=lambda i: hashtext(f"32-pose|{r['uid']}|{i}"))
    test = ids[: len(x) // 5]
    train = ids[len(test) :]
    out = {}
    for name, b in MODELS.items():
        a = full if b else poles
        _, all_stats = solve(a, mu, count, r["net"], b, 0.0)
        v, held = solve(a[train], mu[train], count, r["net"], b, 0.01)
        pred = a[test] @ v
        q = v[:n][idx]
        atomic = np.zeros_like(x[test])
        if b:
            terms = v[n:].reshape(n, 2)[idx]
            atomic = unit_z[test] * terms[:, 0, None] + unit_x[test] * terms[:, 1, None]
        actual = DEBYE * np.einsum(
            "mnc,n->mc", mp.op.center_points(x[test])[0], q
        ) + atomic.sum(1)
        np.testing.assert_allclose(pred, actual, rtol=0.0, atol=1e-10)
        held.pop("lower")
        out[name] = dict(
            all=all_stats,
            fit=held,
            test=float(np.linalg.norm(pred - mu[test]) / np.sqrt(len(test))),
        )
    for k, j in (("half", "charge"), ("unit", "half")):
        if out[k]["all"]["lower"] > out[j]["all"]["rms"] + 1e-8:
            raise ValueError("Nested ball")
    return dict(uid=r["uid"], net=r["net"], group=r["group"], holdout=len(test), **out)


def one(i):
    r = STATE["rows"][i]
    x, mu = frame(STATE["data"], r)
    f = features(mapped_mol(r["smiles"]))
    eq = f["equivalent"]
    recipe = axes.recipes(np.array(r["z"]), f["pairs"], eq, f["node"])
    result = run_one(r, x, mu, eq, recipe)
    check = STATE["check"][i]
    if check["uid"] != r["uid"]:
        raise ValueError("Ordering")
    for k in MODELS:
        free = check["both" if MODELS[k] else "tied"]["rms"]
        if result[k]["all"]["rms"] + 1e-8 < free:
            raise ValueError("Lower bound")
    return result


def summary(rows):
    held = np.array([[r[k]["test"] for k in MODELS] for r in rows])
    delta = held[:, 1:] - held[:, :1]
    lo, hi = bootstrap(delta, [r["group"] for r in rows])
    methods = {}
    for j, k in enumerate(MODELS):
        entry = {
            tag: {col: describe([r[k][tag][col] for r in rows]) for col in rows[0][k][tag]}
            for tag in ("all", "fit")
        }
        entry["test"] = describe(held[:, j])
        if j:
            idx = j - 1
            entry["paired"] = dict(
                delta=float(delta[:, idx].mean()),
                lower=float(lo[idx]),
                upper=float(hi[idx]),
                fraction_better=float((delta[:, idx] < 0.0).mean()),
            )
        methods[k] = entry
    return dict(n=len(rows), test_frames=sum(r["holdout"] for r in rows), methods=methods)


def run(root, workers):
    import clarabel

    if not 1 <= workers <= 8 or digest(root / "evidence/bounds.md") != SPEC:
        raise ValueError("Protocol")
    h, a = inputs(root)
    prior = read(root / "evidence/capacity.json", PRIOR)
    if prior["data"] != DATA or prior["sources"]["analysis"] != digest(Path(capacity.__file__)):
        raise ValueError("Prior oracle")
    STATE.update(rows=h["records"], data=a, check=prior["results"])
    rows = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, r in enumerate(pool.map(one, range(len(h["records"])), chunksize=8), 1):
            rows.append(r)
            if i % 512 == 0:
                print(i, flush=True)
    stats = {}
    for k, neutral in (("neutral", True), ("charged", False)):
        stats[k] = summary([r for r in rows if (r["net"] == 0) == neutral])
        for name, entry in stats[k]["methods"].items():
            print(
                k,
                name,
                entry["all"]["lower"]["mean"],
                entry["all"]["rms"]["mean"],
                entry["fit"]["rms"]["mean"],
                entry["test"]["mean"],
                entry.get("paired"),
            )
    print(
        save(
            root / "evidence/bounded.json",
            dict(
                prior=PRIOR,
                input=DATA,
                protocol=SPEC,
                source=digest(Path(__file__)),
                solver=clarabel.__version__,
                stats=stats,
                records=rows,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
