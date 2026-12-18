"""Joint static plus analytic response coefficients with development-only selection."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import lsq_linear

from axis_balance import assess, fit, labels, motion, panel, static
from deformation import basis, response, shape
from deformation_native import codec, validation
from field_response.common import digest, require, save
from three_axis import moments

SPEC = "c7c53a2c486176d4486482561dd6279d32ef9def3fb56e88e017d27ec31fd48a"
PRIOR = "e15e11bf04c40b5cf3267919dfcd021c5caddc9a3ffefdd4d82294ffffd0655b"
SCALE = np.array([*fit.SCALE, 0.5, 0.25, 0.5, 0.15])
WEIGHT = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
REG = (0.0001, 0.001, 0.01, 0.1)


def fingerprint(code=digest):
    files = [
        __file__,
        motion.__file__,
        basis.__file__,
        response.__file__,
        shape.__file__,
        moments.__file__,
        codec.__file__,
        validation.__file__,
    ]
    return {Path(p).name: code(p) for p in files}


def origin(g):
    return np.r_[static.extract(g), np.zeros(4)]


def evaluate(g, r, s, x, grids, params):
    row = static.write(g, params[:5])
    return motion.signals(row, motion.parameters(row, params[5:], r, s), x, grids)


def design(g, r, s, source):
    base = origin(g)
    result = []
    for row, y in source:
        x = np.array(row["x"])
        grids = [labels.points(row, k) for k in (1.6, 2.0)]
        u = evaluate(g, r, s, x, grids, base)
        predictions = [evaluate(g, r, s, x, grids, base + w) for w in np.diag(SCALE)]
        matrices = [np.stack([c[j] - v for c in predictions], axis=1) for j, v in enumerate(u)]
        result.append((u, matrices, y))
    return result


def objective(xtrain):
    terms = []
    for k, unit in enumerate(fit.UNITS):
        z = np.vstack(
            [
                np.column_stack([a[k], y[k] - u[k]])
                / (unit * (1 if k == 0 else np.sqrt(len(y[k]))))
                for u, a, y in xtrain
            ]
        )
        terms.append(z)
    return terms[0], np.vstack(terms[1:])


def solve(blocks, prior, w, reg):
    dip, pot = blocks
    z = np.vstack(
        [dip * np.sqrt(w), pot, np.column_stack([np.sqrt(18 * reg) * np.eye(9), np.zeros(9)])]
    )
    a, b = z[:, :-1], z[:, -1]
    limits = motion.BOUNDS
    dx = lsq_linear(
        a,
        b,
        bounds=((-limits - prior) / SCALE, (limits - prior) / SCALE),
        method="bvls",
        tol=1e-12,
    )
    require(dx.success and dx.optimality < 1.0e-6, "Unconverged coefficient solve")
    return np.clip(prior + SCALE * dx.x, -limits, limits)


def summary(dev, weights):
    rows = []
    for u, a, y in dev:
        pred = [v + m @ weights for v, m in zip(u, a, strict=True)]
        rows.append(fit.measure(pred, y))
    return fit.summary(rows)


def loss(result, base, previous):
    means = np.array(result["mean"])
    return (
        result["reversed"] + result["missing"],
        int((means >= base["mean"]).sum()),
        int((means > np.array(previous["mean"]) + 1e-10).sum()),
        float((means / fit.UNITS).sum()),
    )


def preflight(g, r, example):
    row, _ = example
    x = np.asarray(row["x"])
    grids = [labels.points(row, k) for k in (1.6, 2.0)]
    u = fit.outputs(row, g)
    prior = origin(g)
    s = motion.COSINES[1]
    actual = evaluate(g, r, s, x, grids, prior)
    zero = max(float(abs(m - n).max()) for m, n in zip(u, actual, strict=True))
    rng = np.random.default_rng(148)
    shifted = prior + SCALE * rng.uniform(-0.1, 0.1, 9)
    old, a, y = design(g, r, s, [example])[0]
    v = (shifted - prior) / SCALE
    truth = evaluate(g, r, s, x, grids, shifted)
    mismatch = max(
        float(np.max(abs(p + matrix @ v - target)))
        for p, matrix, target in zip(old, a, truth, strict=True)
    )
    dm, dp = objective([(old, a, y)])
    both = np.vstack([dm, dp])

    def residual(q):
        return both[:, :-1] @ q - both[:, -1]

    grad = both[:, :-1].T @ residual(v)
    vec = rng.normal(size=9)
    eps = 1.0e-6

    def square(q):
        res = residual(q)
        return float(res @ res) * 0.5

    error = abs((square(v + eps * vec) - square(v - eps * vec)) / (2 * eps) - vec @ grad) / (
        1 + abs(vec @ grad)
    )
    table = motion.parameters(g, shifted[5:], r, s)
    delta = response.corrections(table, x[None])[0]
    diff = float(abs(delta - validation.delta(table, torch.from_numpy(x)).numpy()).max())
    require(
        max(zero, mismatch, diff) < 1.0e-10 and error < 1.0e-7, "Analytic response mismatch"
    )
    return dict(zero=zero, linear=mismatch, gradient=error, partition=diff)


def train(root, source):
    require(
        digest(root / "evidence/spec.md") == SPEC
        and digest(source / "records/lock.json") == PRIOR,
        "Changed plan",
    )
    graphs, selected = assess.frozen(source)
    _, data = fit.load(source, False)
    checks = {k: preflight(graphs[k], panel.SPECIES[k][2], v[0]) for k, v in data.items()}
    print("verified", max(max(t.values()) for t in checks.values()), flush=True)
    choices = {}
    params = {}
    for k, samples in data.items():
        g = graphs[k]
        r = panel.SPECIES[k][2]
        prior = origin(g)
        train = [q for q in samples if q[0]["split"] == "fit"]
        dev = [q for q in samples if q[0]["split"] == "dev"]
        require(len(train) == 18 and len(dev) == 8, "Development size")
        base = fit.evaluate(g, dev)
        control = fit.evaluate(static.correct(g, selected), dev)
        v = np.r_[selected[k]["parameters"], np.zeros(4)]
        best = (loss(control, base, control), v, -0.4, control, None)
        for cosine in motion.COSINES:
            blocks = objective(design(g, r, cosine, train))
            valid = design(g, r, cosine, dev)
            for weight in WEIGHT:
                for reg in REG:
                    fitrow = solve(blocks, prior, weight, reg)
                    scores = summary(valid, (fitrow - prior) / SCALE)
                    rank = loss(scores, base, control)
                    if rank < best[0]:
                        best = (rank, fitrow, cosine, scores, dict(weight=weight, reg=reg))
        score, v, s, result, trial = best
        info = dict(
            prior=prior[:5].tolist(), parameters=v.tolist(), cosine=s, radius=r, donor=None
        )
        params[k] = info
        altered, t = motion.apply(g, params)
        actual = fit.summary(
            [
                fit.measure(
                    motion.signals(
                        altered,
                        t,
                        np.asarray(z["x"]),
                        [labels.points(z, u) for u in (1.6, 2.0)],
                    ),
                    y,
                )
                for z, y in dev
            ]
        )
        np.testing.assert_allclose(actual["mean"], result["mean"], atol=1.0e-10, rtol=0)
        require(
            actual["reversed"] == result["reversed"] and actual["missing"] == result["missing"],
            "Changed signal",
        )
        choices[k] = dict(before=base, static=control, after=actual, choice=trial)
        print(
            k,
            np.round(control["mean"], 5),
            np.round(actual["mean"], 5),
            score[:3],
            trial,
            flush=True,
        )
    for k, other in fit.TRANSFER.items():
        entry = params[other]
        v = origin(graphs[k]) + np.asarray(entry["parameters"]) - origin(graphs[other])
        params[k] = dict(
            prior=origin(graphs[k])[:5].tolist(),
            donor=other,
            cosine=entry["cosine"],
            radius=panel.SPECIES[k][2],
            parameters=np.clip(v, -motion.BOUNDS, motion.BOUNDS).tolist(),
        )
    dst = root / "records"
    h = save(dst / "selected.json", params)
    print(
        save(
            dst / "fit.json",
            dict(
                spec=SPEC,
                source=PRIOR,
                programs=fingerprint(),
                preflight=checks,
                choices=choices,
                labels=digest(source / "records/development.json"),
                parameters=h,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source"):
        p.add_argument(name, type=Path)
    train(**vars(p.parse_args()))
