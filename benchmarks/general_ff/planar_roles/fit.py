"""Real-sample feasibility and one frozen graph-only fit per motif family."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from planar_roles import linear as m


def pilot(data):
    singles = [r for r in data if len(r.target) == 1 and abs(r.target[0]) > 0.005]
    chosen = singles[:6]
    x = np.vstack([r.hidden for r in chosen]) / np.sqrt(m.SIZE)
    y = np.concatenate([r.target for r in chosen])
    weight = np.linalg.lstsq(x, y, rcond=1.0e-11)[0]
    residual = float(np.max(abs(x @ weight - y)))
    c.require(
        len(chosen) == 6 and np.linalg.matrix_rank(x) == 6 and residual < 1.0e-10, "Tiny fit failed"
    )
    steps = 1.0e-6
    fd = []
    for d in data[:24]:
        a, b = d.quadratic()
        delta = np.full(len(b), 0.002)
        for idx in range(len(b)):

            def loss(shift):
                u = delta.copy()
                u[idx] += shift
                e = d.errors(u)
                return 0.25 * e[0] ** 2 + e[1] ** 2

            fd.append(abs((loss(steps) - loss(-steps)) / (2 * steps) - 2 * (a @ delta - b)[idx]))
        e0 = d.errors(np.zeros_like(d.target))
        eb = d.errors(d.oracle())
        c.require(
            0.25 * eb[0] ** 2 + eb[1] ** 2 <= 0.25 * e0[0] ** 2 + e0[1] ** 2 + 1.0e-10,
            "Invalid oracle",
        )
    c.require(max(fd) < 1.0e-7, ("Finite difference", max(fd)))
    return dict(n=len(y), maximum=residual, difference=float(max(fd)))


def describe(data, w):
    target = np.concatenate([r.target for r in data])
    x = np.vstack([r.hidden for r in data])
    pred = m.amplitudes(x, w)
    np.testing.assert_array_equal(m.amplitudes(-x, w), -pred)
    np.testing.assert_array_equal(m.amplitudes(np.zeros_like(x), w), np.zeros_like(pred))
    strong = np.abs(target) > 0.005
    errors = []
    for r in data:
        q, e = m.amplitudes(r.hidden, w).T
        errors.append([r.errors(d) for d in (np.zeros_like(q), q, e, r.oracle())])
    stats = np.mean(np.array(errors), axis=0)
    return dict(
        n=len(data),
        centers=len(target),
        strong=int(strong.sum()),
        q_mae=float(np.mean(abs(target - pred[:, 0]))),
        zero=float(np.mean(abs(target))),
        q_sign=float(np.mean(pred[strong, 0] * target[strong] > 0)) if strong.any() else None,
        effective={k: v.tolist() for k, v in zip(("R1", "Q", "E", "oracle"), stats, strict=True)},
    )


def run(a):
    groups = m.load(a.root, a.work, 1)
    c.require(all(len(g) > 100 for g in groups.values()), "Missing motif")
    results = {}
    weights = []
    for name, data in groups.items():
        train = [r for r in data if not r.dev]
        dev = [r for r in data if r.dev]
        check = pilot(train)
        print(name, "pilot", check)
        w, report = m.fit(train)
        diagnostic = describe(dev, w)
        print(name, "development", diagnostic)
        final, all_fit = m.fit(data)
        results[name] = dict(
            train=len(train),
            pilot=check,
            fit=report,
            dev=diagnostic,
            full=all_fit,
            n=len(data),
            hash=m.array_digest(final),
        )
        weights.append(final)
    selection = m.signature()
    selection.update(program=c.digest(__file__), order=m.TASKS, targets=m.TARGETS)
    a.dest.mkdir()
    np.save(a.dest / "weights.npy", np.array(weights))
    print(
        c.save(
            a.dest / "lock.json",
            dict(
                selected=selection,
                weights=c.digest(a.dest / "weights.npy"),
                records=results,
                scored_held=False,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "dest"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
