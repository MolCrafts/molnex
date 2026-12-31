"""Training-side structural ablations. Outputs only a candidate, never a default model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from deformation import basis, project
from field_response.common import require
from nonbonded.identity import digest, read, save

DATA = "a5cd85744aaa273f21e5922e721c06e526dbb83bdee7bdf0041b6daca22f5c0d"
TERMS = tuple(basis.SCALES)
ARMS = dict(
    offset=("offset",),
    stretch=("stretch",),
    angles=("stretch", "bend", "tilt"),
    local=TERMS[:4],
    fields=TERMS[4:6],
    remote=(*TERMS[:4], "remote"),
    response=TERMS[:6],
    all=TERMS,
)
REGS = (0.001, 0.01, 0.1)
DIFF = (0.5, 2.0)


def indices(names, width):
    require(width % len(TERMS) == 0, "Incomplete channels")
    blocks = np.arange(width).reshape(len(TERMS), -1)
    return np.concatenate([blocks[TERMS.index(k)] for k in names])


def operators(root):
    header = read(root / "records/operators.json", DATA)
    f = root / "records/operators.npz"
    require(
        header["source"] == digest(project.__file__)
        and header["basis"] == basis.BASIS_125
        and header["shape"] == basis.SHAPE
        and header["arrays"] == digest(f),
        "Wrong operators",
    )
    with np.load(f, allow_pickle=False) as p:
        return dict(p)


def by_graph(x, sizes):
    return (
        np.add.reduceat(np.asarray(x, dtype=float), np.r_[0, sizes.cumsum()[:-1]], axis=0)
        / sizes
    )


def metrics(y, dy, dp, sizes):
    n = sizes - 1
    errors = np.linalg.norm(y, axis=1)
    delta = np.linalg.norm(dy, axis=1)
    initial = np.r_[0, sizes.cumsum()[:-1]]
    other = by_graph(errors, sizes) * sizes
    reference = dp + dy
    angular = np.sum(reference * dp, axis=1)
    return dict(
        first_D=errors[initial],
        other_D=(other - errors[initial]) / n,
        mean_D=other / sizes,
        response_D=by_graph(delta, n),
        rms_D=np.sqrt(by_graph(errors**2, sizes)),
        opposite=by_graph(angular < 0, n),
        n_opposite=np.add.reduceat((angular < 0).astype(int), np.r_[0, n.cumsum()[:-1]]),
    )


def describe(m, net, base=None):
    stats = {}
    for key, ids in [(str(k), net == k) for k in (-1, 0, 1)] + [
        ("all", np.ones(len(net), bool))
    ]:
        sub = {k: float(v[ids].mean()) for k, v in m.items()}
        sub["n"] = int(ids.sum())
        sub["n_opposite"] = int(m["n_opposite"][ids].sum())
        for k in ("mean_D", "first_D", "response_D"):
            sub[k + "_p95"] = float(np.quantile(m[k][ids], 0.95))
            sub[k + "_max"] = float(np.max(m[k][ids]))
            if base is not None:
                gap = m[k][ids] - base[k][ids]
                sub[k + "_worst_increase"] = float(gap.max())
                sub[k + "_better"] = int((gap < -1.0e-10).sum())
        stats[key] = sub
    return stats


def score(stats):
    return (
        sum(
            r["mean_D"] + r["first_D"] * 0.25 + r["response_D"] + 0.125 * r["response_D_p95"]
            for k, r in stats.items()
            if k != "all"
        )
        / 3
    )


def run(root):
    data = operators(root)
    a, b = data["first"], data["change"]
    options = {}
    weights = {}
    for name, terms in ARMS.items():
        ix = indices(terms, len(a) - 1)
        for reg in REGS:
            for diff in DIFF:
                tag = f"{name}_{reg}_{diff}"
                weights[tag] = project.solve(a + diff * b, ix, reg)
                options[tag] = dict(arm=name, terms=terms, ridge=reg, difference=diff)
    base = metrics(data["y"], data["dy"], data["dp"], data["sizes"])
    old = describe(base, data["net"])
    print(
        "base",
        round(score(old), 3),
        [[round(old[k][v], 3) for v in ("mean_D", "response_D")] for k in ("-1", "0", "1")],
    )
    coefs = np.column_stack(list(weights.values()))
    add = data["matrix"].reshape(-1, len(a) - 1) @ coefs
    response = data["motion"].reshape(-1, len(a) - 1) @ coefs
    for j, (tag, cfg) in enumerate(options.items()):
        v = add[:, j].reshape(-1, 3)
        dv = response[:, j].reshape(-1, 3)
        m = metrics(data["y"] - v, data["dy"] - dv, data["dp"] + dv, data["sizes"])
        stats = describe(m, data["net"], base)
        cfg.update(stats=stats, score=score(stats))
    selected = {}
    for arm in ARMS:
        a = min(
            [v for v in options if options[v]["arm"] == arm], key=lambda k: options[k]["score"]
        )
        selected[arm] = a
        r = options[a]
        print(
            a,
            round(r["score"], 3),
            [
                [round(r["stats"][k][v], 3) for v in ("mean_D", "response_D")]
                for k in ("-1", "0", "1")
            ],
            flush=True,
        )
    dst = root / "records/ablation.npz"
    np.savez(dst, **weights)
    print(
        save(
            dst.with_suffix(".json"),
            dict(
                data=DATA,
                program=digest(__file__),
                arrays=digest(dst),
                original=old,
                options=options,
                selected=selected,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
