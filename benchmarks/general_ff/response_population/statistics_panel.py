"""Scaffold-level historical contrasts with paired, stratified uncertainty."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from deformation import basis
from field_response.common import require
from nonbonded.identity import digest, read, save
from response_population import evaluate

PREDICTIONS = "c569748e6216e5dc523cb339b8a2edc236dea5d1f1bb55086ad7c96d5766f5c5"
KEYS = (
    "first_D",
    "other_D",
    "motion_D",
    "all_atoms_D",
    "mean_D",
    "opposite",
    "count",
    "reference_D",
)
METHODS = evaluate.METHODS
TESTS = (
    ("r1_all", "r1"),
    ("shared_all", "r1_all"),
    ("physical_all", "r1_all"),
    ("shared_all", "prior"),
    ("r1", "prior"),
)
REPS = 4096
SEED = 132


def one(x, z, p, y):
    d = p - y[:, None]
    err = np.linalg.norm(d, axis=-1)
    op = basis.align(x, z > 1)
    a = basis.align(x, np.ones(len(z), bool))
    m = p[1:] @ op[1:] - p[0]
    target = basis.differences(y, op)
    motion = np.linalg.norm(m - target[:, None], axis=-1)
    residual = d[1:] @ a[1:] - d[0]
    other = np.linalg.norm(residual, axis=-1)
    backwards = np.einsum("fni,fi->fn", m, target) < 0.0
    ones = np.ones(len(METHODS))
    values = [
        err[0],
        err[1:].mean(0),
        motion.mean(0),
        other.mean(0),
        err.mean(0),
        backwards.sum(0),
        ones * (len(x) - 1),
        ones * np.linalg.norm(target, axis=1).mean(),
    ]
    v = np.stack(values, axis=1)
    require(
        v.shape == (len(METHODS), len(KEYS)) and np.isfinite(v).all(), "Changed response layout"
    )
    return v


def bootstrap(y, net):
    rng = np.random.default_rng(SEED)
    n = len(y)
    require(
        y.shape == (n, len(METHODS), len(KEYS)) and net.shape == (n,) and n > 0,
        "Wrong scaffold counts",
    )
    d = np.stack(
        [y[:, METHODS.index(a), :5] - y[:, METHODS.index(b), :5] for a, b in TESTS], axis=1
    )
    samples = []
    for start in range(0, REPS, 64):
        count = min(REPS - start, 64)
        w = np.zeros((count, n))
        for k in sorted(set(net.tolist())):
            ids = np.flatnonzero(net == k)
            selected = rng.choice(ids, size=(count, len(ids)))
            np.add.at(w, (np.arange(count)[:, None], selected), 1.0)
        require(np.all(w.sum(1) == n), "Resampling errors")
        samples.append((w @ d.reshape(n, -1) / n).reshape(count, len(TESTS), 5))
    bounds = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    out = {}
    for j, (a, b) in enumerate(TESTS):
        out[a + "_vs_" + b] = {
            k: dict(
                mean=float(d[:, j, t].mean()),
                ci95=bounds[:, j, t].tolist(),
                improved=int((d[:, j, t] < 0).sum()),
                worse_05=int((d[:, j, t] > 0.5).sum()),
                better_05=int((d[:, j, t] < -0.5).sum()),
            )
            for t, k in enumerate(KEYS[:5])
        }
    return out


def overview(y):
    n = len(y)
    require(n > 0, "Empty group")
    scores = {}
    for j, name in enumerate(METHODS):
        per = y[:, j]
        scores[name] = {}
        for i, k in enumerate(KEYS[:5]):
            values = per[:, i]
            change = values - y[:, 0, i]
            scores[name][k] = dict(
                mean=float(values.mean()),
                p95=float(np.quantile(values, 0.95)),
                maximum=float(values.max()),
                worst_rise=float(change.max()),
                worse_05=int((change > 0.5).sum()),
                better_05=int((change < -0.5).sum()),
            )
        scores[name]["opposite"] = int(per[:, 5].sum())
    return dict(
        n=n, pairs=int(y[:, 0, 6].sum()), reference_D=float(y[:, 0, 7].mean()), metrics=scores
    )


def run(root):
    rows, path = evaluate.data(root)
    dest = root / "records"
    pred = read(dest / "predictions.json", PREDICTIONS)
    require(
        pred["program"] == digest(evaluate.__file__)
        and pred["arrays"] == digest(dest / "predictions.npy")
        and pred["source"] == evaluate.POP
        and pred["methods"] == list(METHODS),
        "Prediction order",
    )
    estimates = np.load(dest / "predictions.npy", allow_pickle=False)
    with np.load(path, allow_pickle=False) as d:
        pos = d["coords"]
        target = d["dipoles"]
    results = []
    for r in rows:
        n, k, j = len(r["z"]), r["frames"], r["offset"]
        sl = slice(r["start"], r["start"] + k)
        x = pos[j : j + k * n].reshape(k, n, 3)
        results.append(one(x, np.array(r["z"]), estimates[sl], target[sl]))
    raw = np.stack(results)
    good = np.array([r["geometry"]["frames"] == 0 for r in rows])
    net = np.array([r["net"] for r in rows])
    keep = np.array([r["primary"] for r in rows])
    valid = abs(net) <= 1
    require(
        np.all(good[keep] & valid[keep])
        and len({r["group"] for r in rows if r["primary"]}) == int(keep.sum()),
        "Mask integrity",
    )
    out = {
        "primary": overview(raw[keep]),
        "all_good": overview(raw[good & valid]),
        "all_in_range": overview(raw[valid]),
        "all": overview(raw),
    }
    for n in (-1, 0, 1):
        out[str(n)] = overview(raw[keep & (net == n)])
    for label, m in (
        ("low", raw[:, 0, -1] <= 1.0),
        ("high", raw[:, 0, -1] > 1.0),
        ("flagged", ~good),
    ):
        if (keep & m).any() or label == "flagged":
            out[label] = overview(raw[m] if label == "flagged" else raw[keep & m])
    paired = bootstrap(raw[keep], net[keep])
    for k, v in out.items():
        print(
            k, v["n"], [round(u["motion_D"]["mean"], 4) for u in v["metrics"].values()], flush=True
        )
    np.savez(dest / "scores.npz", raw=raw, net=net, good=good, primary=keep)
    print(
        save(
            dest / "scores.json",
            dict(
                code=digest(__file__),
                methods=METHODS,
                columns=KEYS,
                arrays=digest(dest / "scores.npz"),
                source=PREDICTIONS,
                seed=SEED,
                reps=REPS,
                paired=paired,
                groups=out,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
