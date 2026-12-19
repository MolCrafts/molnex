"""Separate the 12-6 core failure from the low-energy contact fit before transfer."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bonded_profiles import pair_fit as fit
from bonded_profiles import pairs, vdw
from field_response.common import digest, read, require, save

PRIMARY = "024d4330d203c37f2606900b40e7ecceaafb8029e27752501abfdfee2114004d"
SPEC = "fc2cca137560729c2d1204209058e351cbffbbdf0218b681ba22d52e180c89b5"
GRID = (
    (1.5, 0.25, 0.01),
    (3.0, 0.25, 0.01),
    (5.0, 0.25, 0.01),
    (3.0, 0.75, 0.01),
    (3.0, 0.75, 0.04),
    (3.0, 0.25, 0.05),
    (3.0, 0.15, 0.002),
    (1.5, 0.75, 0.08),
)


def projection(p, x):
    # Linear least squares in log sigma, weighted by observed contact frequencies
    # and the pair well depth. Tiny or unobserved types inherit their source value.
    i, j = pairs.I, pairs.J
    values = fit.parameters(x)
    s, e = values.T
    freq = np.asarray(p.A[:, : len(i)].astype(bool).T @ p.weight)
    weights = freq * np.sqrt(e[i] * e[j])
    b = 0.5 * (np.eye(len(s))[i] + np.eye(len(s))[j])
    target = np.log(0.5 * (s[i] + s[j])) - b @ np.log(s)
    h = b.T @ (weights[:, None] * b)
    delta = np.linalg.solve(h + 0.012 * np.eye(len(s)), b.T @ (weights * target))
    change = np.clip(delta, -0.045, 0.075)
    # Bound contact radii even for lightly sampled hydrogens.
    new = x.reshape(-1, 2).copy()
    new[:, 0] += change / fit.LIMIT[0]

    def error(d):
        return float(np.sqrt(np.average(np.expm1(b @ d - target) ** 2, weights=weights)))

    require(
        error(change) <= error(0 * change), "Mixing projection did not reduce contact discrepancy"
    )
    return new.ravel(), dict(
        before=error(0 * change), after=error(change), max_log_adjustment=float(abs(change).max())
    )


def per_domain(p, r, mask):
    count = np.add.reduceat(mask.astype(int), p.ptr[:-1])
    valid = count > 0
    if not valid.any():
        return None, None

    def avg(v):
        return np.add.reduceat(v * mask, p.ptr[:-1])[valid] / count[valid]

    a = np.stack([avg(abs(r)), np.sqrt(avg(r * r))], axis=1)
    return dict(
        pairs=len(a),
        pair_mae=float(a[:, 0].mean()),
        pair_rmse=float(a[:, 1].mean()),
        whole=fit.summary(r[mask]),
        p95_pair_rmse=float(np.quantile(a[:, 1], 0.95)),
    ), a


def inspect(p, x):
    e = p.score(x)
    return dict(all=fit.evaluate(p, x), contact=per_domain(p, e, p.v[:, 1] <= 5)[0])


def primary(root):
    book = read(root / "records/lock.json", PRIMARY)
    require(
        digest(root / "evidence/contact.md") == SPEC and book["program"] == digest(fit.__file__),
        "Different proposal",
    )
    table = read(root / "records/table.json", book["model"])
    a = vdw.decode(table["parameters"])
    support = np.array([table["support"][k] for k in vdw.NAMES])
    return (np.log(a / vdw.INITIAL) / fit.LIMIT).ravel(), support


def contact_weights(p, scale):
    w = p.weight / (1 + (np.maximum(0, p.v[:, 1]) / scale) ** 4)
    require(np.isfinite(w).all() and np.min(w) > 0, "Invalid weights")
    return w / w.sum()


def run(root, data):
    initial, support = primary(root)
    p, d = (fit.Problem(pairs.dataset(root, data, fit.DOMAIN, s)) for s in ("fit", "dev"))
    pre = read(
        root / "records/verified.json", read(root / "records/lock.json", PRIMARY)["preflight"]
    )
    zero = np.zeros_like(initial)
    # Recheck the only change to the proven objective, nonuniform positive weights.
    test = contact_weights(p, 3.0)
    h = 1e-5
    objective = fit.objective(p.A, p.y, test, zero, 0.25)
    value, grad = objective(zero)
    step = np.cos(np.arange(len(zero)))
    fd = (objective(h * step)[0] - objective(-h * step)[0]) / (2 * h)
    require(
        abs(fd - grad @ step) < 1e-7 and objective(-0.2 * grad)[0] < value, "Weighted loss parity"
    )
    settings = dict(
        program=digest(__file__), prior=PRIMARY, calibration=pre["config"], grid=GRID, spec=SPEC
    )
    checked = save(
        root / "records/contact-check.json",
        dict(
            settings=settings,
            error=abs(fd - grad @ step),
            gradient=np.linalg.norm(grad),
            minimum_weight=test.min(),
            maximum_weight=test.max(),
        ),
    )
    metrics = [inspect(d, x) for x in (zero, initial)]
    solutions = [zero, initial]
    bnd = fit.bounds(support)
    for scale, width, lam in GRID:
        weight = contact_weights(p, scale)
        reg = (
            lam
            * np.repeat(np.maximum(1.0, np.sqrt(110 / np.maximum(support, 1))), 2)
            / len(support)
        )
        fun = fit.objective(p.A, p.y, weight, reg, width)
        result = fit.solve(fun, zero, bnd, steps=512)
        require(result.success and result.fun < fun(zero)[0], "Contact objective failed")
        solutions.append(result.x)
        row = inspect(d, result.x)
        row.update(scale=scale, width=width, penalty=lam, steps=result.nit, value=result.fun)
        print(scale, width, lam, fit.decision(row["contact"]), fit.decision(row["all"]), flush=True)
        metrics.append(row)

    def eligible(i):
        m, a = metrics[i]["all"], metrics[0]["all"]
        return i == 0 or (
            m["pair_mae"] < a["pair_mae"]
            and m["pair_rmse"] < a["pair_rmse"]
            and m["whole"]["max"] < a["whole"]["max"]
        )

    j = min(
        filter(eligible, range(len(metrics))), key=lambda i: fit.decision(metrics[i]["contact"])
    )
    selected = solutions[j]
    geom, delta = projection(p, selected)
    tables = {
        k: dict(zip(vdw.NAMES, fit.parameters(x).tolist(), strict=True))
        for k, x in [("arithmetic", selected), ("geometric", geom)]
    }
    for t in tables.values():
        vdw.decode(t)
    model = save(
        root / "records/contact.json",
        dict(
            tables=tables,
            support=dict(zip(vdw.NAMES, support.tolist(), strict=True)),
            types=digest(vdw.__file__),
            projection=delta,
            primary=PRIMARY,
            verified=checked,
            method=j,
            cut_kcal=5.0,
            program=digest(__file__),
        ),
    )
    print(j, metrics[j], delta, model, flush=True)
    print(
        save(
            root / "records/contact-lock.json",
            dict(settings=settings, model=model, metrics=metrics, selected=j, verified=checked),
        )
    )


def evaluate(root, data, seal):
    primary_x, _ = primary(root)
    proof = read(root / "records/contact-lock.json", seal)
    model = read(root / "records/contact.json", proof["model"])
    require(digest(__file__) == model["program"], "Changed analysis")
    methods = {
        "initial": (np.zeros_like(primary_x), "arithmetic"),
        "full": (primary_x, "arithmetic"),
    }
    for k, t in model["tables"].items():
        x = (np.log(vdw.decode(t) / vdw.INITIAL) / fit.LIMIT).ravel()
        methods[k] = (x, k)
        if k == "arithmetic":
            methods["unadjusted"] = (x, "geometric")
    result = {}
    for split in ("test", "fig"):
        raw = pairs.dataset(root, data, fit.DOMAIN, split)
        if split == "fig":
            # Several FIG systems share a canonical fragment pair. Join their frame sets.
            A, v, ptr, records, _ = raw
            groups = {}
            for i, r in enumerate(records):
                groups.setdefault(r["pair"], []).append(i)
            indices = [
                np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in cells])
                for cells in groups.values()
            ]
            order = np.concatenate(indices)
            require(len(np.unique(order)) == len(order) == len(v), "Merged FIG coverage")
            newptr = np.r_[0, np.cumsum([len(v) for v in indices])]
            raw = A[order], v[order], newptr, [records[t[0]] for t in groups.values()], []
        p = fit.Problem(raw)
        novel = np.repeat([r["novel"] for r in p.rows], np.diff(p.ptr))
        masks = dict(
            all=np.ones(len(p.v), bool),
            contact=p.v[:, 1] <= 5,
            repulsive=p.v[:, 1] > 20,
            novel=novel,
            novel_contact=novel & (p.v[:, 1] <= 5),
        )
        result[split] = {}
        predictions = {key: p.score(x, rule) for key, (x, rule) in methods.items()}
        for name, mask in masks.items():
            if not mask.any():
                continue
            cells = {key: per_domain(p, r, mask) for key, r in predictions.items()}
            changes = {}
            for a, b in [
                ("full", "initial"),
                ("arithmetic", "initial"),
                ("arithmetic", "full"),
                ("geometric", "arithmetic"),
                ("geometric", "unadjusted"),
            ]:
                v = cells[a][1] - cells[b][1]
                rng = np.random.default_rng(141)
                vals = np.concatenate(
                    [v[rng.integers(len(v), size=(64, len(v)))].mean(1) for _ in range(64)]
                )
                changes[a + "-" + b] = dict(
                    mean=v.mean(0).tolist(), ci=np.quantile(vals, [0.025, 0.975], axis=0).tolist()
                )
            result[split][name] = dict(
                measurements={k: v[0] for k, v in cells.items()}, changes=changes
            )
            print(
                split,
                name,
                {k: np.round(v[1].mean(0), 4).tolist() for k, v in cells.items()},
                flush=True,
            )
    print(
        save(
            root / "records/assessment.json",
            dict(seal=seal, results=result, program=digest(__file__)),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--seal")
    a = p.parse_args()
    if a.seal:
        evaluate(a.root, a.data, a.seal)
    else:
        run(a.root, a.data)
