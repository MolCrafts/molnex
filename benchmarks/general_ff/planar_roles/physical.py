"""Post-score audit. Keep paired, per-atom and whole-molecule measures distinct."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from planar_roles import encode, linear, point, roles, score

COLUMNS = ["pair_atom_mae_e", "all_atom_mae_e", "esp16", "dipole_D", "esp20"]


def observe(r, h, q0, g, w):
    """Use R1 physical monopoles alone. No effective charge, mu, theta or vdW terms."""
    d = linear.summarize(r, h, q0, g)
    delta = linear.amplitudes(h, w)[:, 0]
    ids = np.asarray(r["install"]).ravel()
    target = np.asarray(r["q"])
    vals = []
    for shift in (np.zeros_like(delta), delta, d.target):
        change = roles.changes(len(q0), r["install"], shift)
        errors = abs(q0 + change - target)
        vals.append([errors[ids].mean(), errors.mean(), *d.errors(shift)])
    # The exact paired contrast is a lower bound on MAE with a fixed mean.
    a = np.array(vals)
    c.require(
        np.isfinite(a).all() and np.all(a[2, :2] <= a[:2, :2] + 1.0e-12), "Inconsistent atom errors"
    )
    return a


def audit(root, work):
    rng = np.random.default_rng(score.SEED + 1)
    c.read(root / "records/score.json", point.RESULT)
    frozen, fields = linear.evidence(root, 2)
    path = work / "field2v1/gram.npy"
    data = work / "enc2v1/frozen.npz"
    c.require(
        c.digest(path) == fields["sha"] and c.digest(data) == frozen["sha"],
        "Changed physical inputs",
    )
    with np.load(data, allow_pickle=False) as fp:
        v = {k: fp[k] for k in ("uids", "atoms", "sites", "features", "physical")}
    rows = encode.inputs(root, work / "raw2v1", 2)
    np.testing.assert_array_equal(v["uids"], [r["uid"] for r in rows])
    gram = np.load(path, mmap_mode="r", allow_pickle=False)
    heads = dict(zip(linear.TASKS, score.sealed(root), strict=True))
    i = j = k = 0
    items = {kind: [] for kind in heads}
    for r, n, m in zip(rows, v["atoms"], v["sites"], strict=True):
        size = 2 * (n + 1) ** 2
        kind = r["group_kind"]
        if kind in items:
            a = observe(
                r,
                v["features"][j : j + m],
                v["physical"][i : i + n],
                gram[k : k + size].reshape(2, n + 1, n + 1),
                heads[kind],
            )
            items[kind].append(a)
        i += n
        j += m
        k += size
    c.require((i, j, k) == (len(v["physical"]), len(v["features"]), len(gram)), "Missing samples")
    results = {}
    for kind, arr in items.items():
        x = np.stack(arr)
        results[kind] = dict(
            n=len(x),
            mean=x.mean(0).tolist(),
            delta=score.paired(x[:, 1] - x[:, 0], rng),
            best_pair=score.paired(x[:, 2] - x[:, 0], rng),
        )
        print(kind, results[kind]["mean"])
    return dict(
        program=c.digest(__file__),
        score=point.RESULT,
        physical=True,
        effective=False,
        production=False,
        post_score=True,
        columns=COLUMNS,
        methods=["R1", "Q", "exact_difference"],
        by_family=results,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "output"):
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    print(c.save(a.output, audit(a.root, a.work)))
