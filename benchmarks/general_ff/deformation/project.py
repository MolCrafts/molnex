"""Multi-frame absolute and change losses assembled per whole molecule in CPU float64."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from deformation import basis, records
from field_response.common import require
from nonbonded.identity import digest, save
from reference import DEBYE


@dataclass(frozen=True)
class View:
    uid: str
    net: int
    split: str
    matrix: np.ndarray
    motion: np.ndarray
    y: np.ndarray
    dy: np.ndarray
    predicted: np.ndarray
    dp: np.ndarray


def one(row, w):
    x = row.x
    e = basis.base(row.g, x)
    a = basis.design(row.g, x, w)
    shift = row.target - e
    op = basis.align(x, row.g.z > 1)
    return View(
        row.uid,
        row.net,
        row.split,
        a,
        basis.differences(a, op),
        shift,
        basis.differences(shift, op),
        e,
        basis.differences(e, op),
    )


def pack(rows):
    counts = {v: sum(r.net == v for r in rows) for v in (-1, 0, 1)}
    require(min(counts.values()) > 0 and sum(counts.values()) == len(rows), "Not charge-balanced")
    weights = [1 / (3 * counts[r.net]) for r in rows]

    def gather(kind, target):
        data = []
        for r, k in zip(rows, weights, strict=True):
            a, y = getattr(r, kind), getattr(r, target)
            data.append(
                np.concatenate((a, y[..., None]), axis=-1).reshape(-1, a.shape[-1] + 1)
                * np.sqrt(k / len(y))
            )
        return np.concatenate(data)

    return gather("matrix", "y"), gather("motion", "dy")


def gram(rows):
    require(all(r.split == "fit" for r in rows), "Development row in fit")
    a, b = pack(rows)
    return a.T @ a, b.T @ b


def solve(g, ids, ridge):
    require(
        ridge > 0
        and len(ids) > 0
        and len(np.unique(ids)) == len(ids)
        and min(ids) >= 0
        and max(ids) < len(g) - 1,
        "Invalid projection",
    )
    h = g[np.ix_(ids, ids)]
    h.flat[:: len(h) + 1] += ridge
    w = np.zeros(len(g) - 1)
    w[ids] = np.linalg.solve(h, g[ids, -1])
    require(np.isfinite(w).all(), "Invalid fit")
    return w


def direct(data, w):
    return data[:, :-1] @ w - data[:, -1]


def pilot(cases, w):
    rows = [
        r for net in (-1, 0, 1) for r in [q for q in cases if q.net == net and q.split == "fit"][:3]
    ]
    require(len(rows) == 9, "Missing pilot")
    views = [one(r, w) for r in rows]
    a, b = pack(views)
    first, delta = gram(views)
    n = a.shape[1] - 1
    ids = np.arange(n)
    eye = np.eye(n)
    reg = 0.01
    m = np.concatenate((a, b))
    beta = solve(first + delta, ids, reg)
    y = np.r_[m[:, -1], np.zeros(n)]
    x = np.vstack((m[:, :-1], np.sqrt(reg) * eye))
    baseline = float(m[:, -1] @ m[:, -1])
    ref = np.linalg.lstsq(x, y, rcond=None)[0]
    actual = float(direct(m, beta) @ direct(m, beta))
    gap = float(abs(beta - ref).max())
    for data, term in zip([a, b], [first, delta], strict=True):
        err = np.r_[beta, -1.0]
        np.testing.assert_allclose(
            err @ term @ err, direct(data, beta) @ direct(data, beta), rtol=1e-10, atol=1e-11
        )
    rng = np.random.default_rng(125137)
    synthetic = rng.normal(scale=0.03, size=n)
    artificial = np.column_stack((m[:, :-1], m[:, :-1] @ synthetic))
    fit = solve(artificial.T @ artificial, ids, 1e-9)
    ratio = float(np.linalg.norm(direct(artificial, fit)) / np.linalg.norm(artificial[:, -1]))
    u = rng.normal(size=n)
    u /= np.linalg.norm(u)

    def objective(v):
        y = direct(m, v)
        return y @ y + reg * (v @ v)

    grad = 2 * (m[:, :-1].T @ direct(m, synthetic) + reg * synthetic)
    step = 1.0e-5
    diff = abs(
        (objective(synthetic + step * u) - objective(synthetic - step * u)) / (2 * step) - grad @ u
    )
    # Independently accumulate static coefficients on every molecular geometry.
    mismatch = 0.0
    for row, v in zip(rows, views, strict=True):
        out = np.zeros_like(v.y)
        for block, coef in zip(
            basis.terms(row.g, row.x, w), beta.reshape(len(basis.SCALES), -1), strict=True
        ):
            response = block.features @ coef * basis.SCALES[block.kind]
            out += np.einsum("fij,i->fj", block.vectors, response) * DEBYE
        mismatch = max(mismatch, float(abs(out - v.matrix @ beta).max()))
    require(
        gap < 1.0e-8
        and actual < baseline
        and ratio < 1.0e-3
        and diff < 1.0e-7
        and mismatch < 1.0e-10,
        "Projection pilot failed",
    )
    return dict(
        first=baseline,
        last=actual,
        direct=gap,
        synthetic=ratio,
        gradient=float(diff),
        vectors=mismatch,
    )


def run(root):
    start = perf_counter()
    w = basis.geometry(root)
    cases = records.cases(root)
    validation = pilot(cases, w)
    print("pilot", validation, flush=True)
    views = []
    for j, r in enumerate(cases):
        views.append(one(r, w))
        if j % 256 == 0:
            print("view", j, round(perf_counter() - start, 2), flush=True)
    first, change = gram([r for r in views if r.split == "fit"])
    dst = root / "records/operators.npz"
    dev = [r for r in views if r.split == "dev"]
    np.savez(
        dst,
        first=first,
        change=change,
        net=[r.net for r in dev],
        sizes=[len(r.y) for r in dev],
        **{
            k: np.concatenate([getattr(r, k) for r in dev])
            for k in ("matrix", "motion", "y", "dy", "predicted", "dp")
        },
    )
    print(
        save(
            dst.with_suffix(".json"),
            dict(
                source=digest(__file__),
                basis=digest(basis.__file__),
                shape=basis.SHAPE,
                arrays=digest(dst),
                pilot=validation,
                fit=len(cases) - len(dev),
                dev=len(dev),
                features=first.shape[0] - 1,
                seconds=perf_counter() - start,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
