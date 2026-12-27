"""Two constrained parameters for each unsupported type in neutral dimer contacts."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import molpy as mp
import numpy as np
from scipy.optimize import minimize

from bonded_profiles import contact_labels as labels
from bonded_profiles import contact_panel as panel
from bonded_profiles import physics, vdw
from field_response.common import digest, read, require, save

CHOICE = "4ed84f63f768acd16037762559e71fd473c0bd0c7dea7f994367b0dcfb00805f"
LIMIT = np.array([0.095, 0.85])
GRID = tuple(product((0.25, 0.75, 3.0), (0.0, 0.003, 0.02, 0.1)))
STARTS = np.array(list(product((-0.75, 0.0, 0.75), repeat=2)))
ZERO = np.zeros(2)


def inputs(root, table):
    doc = labels.registered(root)
    require(digest(root / "evidence/selection.md") == CHOICE, "Different selection rule")
    base = read(table, doc["proof"]["table"])
    require(
        {k for k, n in base["support"].items() if n == 0} == set(panel.SETS), "Changed coverage"
    )
    fixed = base["tables"]["arithmetic"]
    vdw.decode(fixed)
    for k in panel.SETS:
        np.testing.assert_array_equal(vdw.ANCHORS[k], fixed[k])
    return doc["molecules"], doc["rows"], fixed


def coefficients(kind, x):
    return np.asarray(vdw.ANCHORS[kind]) * np.exp(x * LIMIT)


def direct(mols, row, fixed, x, far=0.0):
    """Independent validation of a prediction, never an input to the fit."""
    a, b = [mols[row[key]] for key in ("target", "probe")]
    item = panel.place(mols, row)
    n = item["n"]
    xyz = np.asarray(item["xyz"])
    if far:
        shift = np.asarray(row["shift"], dtype=float)
        _, length = mp.op.normalize_vectors(shift)
        xyz[n:] += shift * (far / length)
    pairs = np.array(list(product(range(n), range(n, len(xyz)))), dtype=int)
    i, j = pairs.T
    val = dict(fixed)
    val[row["kind"]] = coefficients(row["kind"], x)
    sigma, epsilon = np.asarray([val[k] for k in a["types"] + b["types"]]).T
    q = np.asarray(a["q"] + b["q"])
    # The signed force audit uses an independent contraction. Check the native
    # distance for every pair, then preserve that audit's order of summation.
    delta = xyz[None, i] - xyz[None, j]
    audit = np.sqrt(np.einsum("...i,...i->...", delta, delta))
    native = mp.op.vector_lengths(delta)
    require(
        np.allclose(audit, native, atol=0, rtol=4 * np.finfo(float).eps),
        "Contact distance disagrees with independent force audit",
    )
    e, f = physics.pair_terms(
        xyz[None],
        pairs,
        delta,
        audit,
        q[i] * q[j],
        (sigma[i] + sigma[j]) / 2,
        np.sqrt(epsilon[i] * epsilon[j]),
    )
    net, torque = mp.op.force_resultants(xyz, f[0])
    require(
        np.max(abs(net)) < 1e-8 and np.max(abs(torque)) < 1e-8,
        "Translation or rotation imbalance",
    )
    return float(e.sum()), f[0]


class Design:
    """Cache the electrostatic and unchanged LJ terms, leaving only probe contacts."""

    def __init__(self, mols, rows, fixed):
        self.rows = rows
        self.kind = rows[0]["kind"]
        self.offset = np.zeros(len(rows))
        self.distance = np.ones((len(rows), max(len(mols[r["probe"]]["z"]) for r in rows)))
        self.size = np.zeros_like(self.distance)
        self.amplitude = np.zeros_like(self.distance)
        for i, r in enumerate(rows):
            a, b = (mols[r[key]] for key in ("target", "probe"))
            center = a["center"]
            require(
                r["kind"] == self.kind == a["types"][center]
                and sum(t in panel.SETS for t in a["types"] + b["types"]) == 1,
                "Mixed unknowns",
            )
            item = panel.place(mols, r)
            x, y = np.split(np.asarray(item["xyz"]), [item["n"]])
            d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, y)
            sa, ea = np.array([fixed[t] for t in a["types"]]).T
            sb, eb = np.array([fixed[t] for t in b["types"]]).T
            sixth = (np.add.outer(sa, sb) / (2 * d)) ** 6
            lj = 4 * np.sqrt(np.outer(ea, eb)) * sixth * (sixth - 1)
            lj[center] = 0
            self.offset[i] = (vdw.COULOMB * np.outer(a["q"], b["q"]) / d + lj).sum()
            n = len(y)
            self.distance[i, :n] = d[center]
            self.size[i, :n] = sb
            self.amplitude[i, :n] = 4 * np.sqrt(eb)

    def evaluate(self, x):
        size, well = coefficients(self.kind, x)
        s = size + self.size
        u = (s / (2 * self.distance)) ** 6
        pref = self.amplitude * np.sqrt(well)
        lj = (pref * u * (u - 1)).sum(1)
        radius = (pref * 6 * u * (2 * u - 1) * size / s).sum(1)
        jac = np.column_stack((radius, 0.5 * lj)) * LIMIT
        return self.offset + lj, jac


def scale(y):
    return 1 + np.maximum(y, 0.0) / 5


def objective(design, y, width, penalty):
    denom = scale(y)

    def fun(x):
        pred, jac = design.evaluate(x)
        r = (pred - y) / denom
        length = np.hypot(r, width)
        value = width * np.mean(r**2 / (length + width)) + 0.5 * penalty * np.dot(x, x)
        grad = width * (jac.T @ (r / (denom * length))) / len(y) + penalty * x
        return float(value), grad

    return fun


def minimize_start(fun, start):
    """Allow one fresh curvature history if L-BFGS-B stopped away from stationarity."""
    x = start
    for attempt in range(2):
        res = minimize(
            fun,
            x,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * 2,
            options=dict(ftol=1e-15, gtol=1e-11, maxiter=500, maxls=50),
        )
        require(
            np.isfinite(res.fun)
            and np.isfinite(res.x).all()
            and np.isfinite(res.jac).all()
            and np.all(abs(res.x) <= 1.0),
            "Fit did not converge: invalid result",
        )
        pg = float(np.max(abs(res.x - np.clip(res.x - res.jac, -1, 1))))
        if pg < 1e-6:
            return float(res.fun), res.x.copy(), pg, attempt
        x = res.x
    raise ValueError("Fit did not converge after restart")


def solve(design, y, width, penalty):
    fun = objective(design, y, width, penalty)
    runs = [minimize_start(fun, x) for x in STARTS]
    restarts = sum(r[3] for r in runs)
    value, x, pg, _ = min(runs, key=lambda z: z[0])
    jac = design.evaluate(x)[1] / scale(y)[:, None]
    singular = np.linalg.svd(jac, compute_uv=False)
    return x, dict(
        loss=value,
        gradient=pg,
        active=(abs(x) > 1 - 1e-7).tolist(),
        singular=singular.tolist(),
        starts=len(runs),
        **({"restarts": restarts} if restarts else {}),
        spread=max(t[0] for t in runs) - value,
    )


def metrics(e, y):
    err = e - y
    a = np.abs(err)
    return dict(
        n=len(y),
        score=float((a / scale(y)).mean()),
        mae=float(a.mean()),
        rmse=float(np.sqrt(np.mean(err**2))),
        bias=float(err.mean()),
        p95=float(np.quantile(a, 0.95)),
        worst=float(a.max()),
        above=int((err > 0).sum()),
        below=int((err < 0).sum()),
    )


def short(rows, pred, y):
    groups = {
        "all": np.ones(len(rows), bool),
        "opposite": np.array([r["arm"] == 1 for r in rows]),
        "far": np.array([r["point"] == 3 for r in rows]),
    }
    return {k: metrics(pred[v], y[v]) for k, v in groups.items()}


def gates(base, trial, factor=0.98):
    return dict(
        score=trial["all"]["score"] <= factor * base["all"]["score"],
        mae=trial["all"]["mae"] <= base["all"]["mae"],
        opposite=trial["opposite"]["mae"] <= base["opposite"]["mae"] + 0.03,
        far=trial["far"]["mae"] <= base["far"]["mae"] + 0.03,
    )


def validate(mols, rows, fixed):
    out = {}
    truth = np.array([-0.44, 0.37])
    at = np.array([0.38, -0.61])
    for k in panel.SETS:
        data = Design(mols, [r for r in rows if r["kind"] == k and r["split"] == "fit"], fixed)
        y = data.evaluate(truth)[0]
        energy, jac = data.evaluate(at)
        raw = np.array([direct(mols, r, fixed, at)[0] for r in data.rows])
        value_error = float(abs(energy - raw).max())
        identity = objective(data, y, 0.75, 0.003)
        grad = identity(at)[1]
        fd = []
        gd = []
        for dx in np.eye(2) * 1e-5:
            fd.append((data.evaluate(at + dx)[0] - data.evaluate(at - dx)[0]) / 2e-5)
            gd.append((identity(at + dx)[0] - identity(at - dx)[0]) / 2e-5)
        df = float(np.max(abs(np.array(fd).T - jac)))
        dg = float(np.max(abs(np.array(gd) - grad)))
        x, details = solve(data, y, 0.75, 0)
        recovery = float(np.max(abs(x - truth)))
        require(
            value_error < 1e-10 and df < 1e-7 and dg < 1e-7 and recovery < 1e-5,
            "Numerical test " + k,
        )
        out[k] = dict(
            direct=value_error, derivative=df, gradient=dg, recovery=recovery, fit=details
        )
    return out


def preflight(root, table):
    mols, rows, fixed = inputs(root, table)
    return dict(
        program=digest(__file__),
        physics=digest(physics.__file__),
        labels=digest(labels.__file__),
        panel=labels.panel_key(root),
        selection=CHOICE,
        table=digest(table),
        tests=validate(mols, rows, fixed),
    )


def verify_preflight(root, table, key):
    """Recompute every numerical check, including the original synthetic fits."""
    saved = read(root / "records/checks.json", key)
    actual = preflight(root, table)
    if actual["panel"] in labels.ARCHIVED:
        frozen = labels.archived_lock(root, actual["panel"])
        require(key == frozen["preflight"], "Wrong historical preflight")
        replay = frozen["replay"]
        # Producer identities are authenticated by the registered panel and lock.
        # Recompute the numerical tests and check every other field exactly.
        for previous in (saved, replay):
            require(
                previous["physics"] == labels.ARCHIVED[actual["panel"]].physics
                and dict(
                    previous,
                    program=actual["program"],
                    labels=actual["labels"],
                    physics=actual["physics"],
                )
                == actual,
                "Changed historical validations",
            )
        return replay
    require(saved == actual, "Changed validations")
    return actual


def select(train, dev, values):
    a, b = (np.asarray([values[r["uid"]] for r in d.rows]) for d in (train, dev))
    require(len(a) == 96 and len(b) == 32, "Incorrect split")
    control = short(dev.rows, dev.evaluate(ZERO)[0], b)
    candidates = []
    for i, (width, penalty) in enumerate(GRID):
        x, details = solve(train, a, width, penalty)
        pred = short(dev.rows, dev.evaluate(x)[0], b)
        gates_dev = gates(control, pred)
        candidates.append(
            dict(
                index=i,
                width=width,
                penalty=penalty,
                x=x.tolist(),
                fit=details,
                train=metrics(train.evaluate(x)[0], a),
                dev=pred,
                checks=gates_dev,
                passed=all(gates_dev.values()),
                norm=float(np.linalg.norm(x)),
            )
        )
    best = min(
        candidates,
        key=lambda r: (not r["passed"], r["dev"]["all"]["score"], r["norm"], r["index"]),
    )
    x = np.array(best["x"])
    selected = dict(
        index=best["index"],
        development_passed=best["passed"],
        x=best["x"],
        candidate=coefficients(train.kind, x).tolist(),
        original=coefficients(train.kind, ZERO).tolist(),
    )
    return selected, dict(control=control, candidates=candidates)


def forecasts(mols, rows, fixed, profiles):
    pred = {}
    delta = 0.0
    for kind in panel.SETS:
        data = Design(mols, [r for r in rows if r["kind"] == kind], fixed)
        for name, x in [("original", ZERO), ("candidate", np.asarray(profiles[kind]["x"]))]:
            np.testing.assert_array_equal(coefficients(kind, x), profiles[kind][name])
            require(np.max(abs(x)) <= 1.0, "Outside domain")
            for row, e in zip(data.rows, data.evaluate(x)[0], strict=True):
                old = direct(mols, row, fixed, x)[0]
                delta = max(delta, abs(e - old))
                pred.setdefault(row["uid"], {})[name] = float(e)
    require(len(pred) == len(rows) == 576 and delta < 1e-9, "Mismatch in complete energy sums")
    return pred, delta


def store(path, obj):
    if path.exists():
        require(read(path) == obj, "Conflicting receipt " + str(path))
        return digest(path)
    return save(path, obj)


def fit(root, table, check):
    require(labels.panel_key(root) == labels.PANEL, "Historical panels are read-only")
    rec = root / "records"
    require(
        not (rec / "lock.json").exists() and not labels.report(root, True).exists(),
        "Already fitted",
    )
    replay = verify_preflight(root, table, check)
    mols, rows, fixed = inputs(root, table)
    values = {r["uid"]: v["total"] for r, v in labels.references(root, False)}
    require(set(values) == {r["uid"] for r in rows if r["split"] != "held"}, "Wrong targets")
    profiles = {}
    stats = {}
    for k in panel.SETS:
        parts = [
            Design(mols, [r for r in rows if r["kind"] == k and r["split"] == split], fixed)
            for split in ("fit", "dev")
        ]
        profiles[k], stats[k] = select(*parts, values)
        print(k, profiles[k], flush=True)
    pred, delta = forecasts(mols, rows, fixed, profiles)
    held = {r["uid"]: pred[r["uid"]] for r in rows if r["split"] == "held"}
    require(len(held) == 192, "Held-out coverage")
    selected = store(rec / "selected.json", dict(profiles=profiles, details=stats))
    proof = dict(
        panel=labels.panel_key(root),
        labels=digest(labels.__file__),
        selection=CHOICE,
        table=digest(table),
        program=digest(__file__),
        preflight=check,
        replay=replay,
        geometry=digest(panel.__file__),
        types=digest(vdw.__file__),
        direct_error=delta,
        development=digest(labels.report(root, False)),
        parameters=selected,
        predictions=held,
    )
    token = save(rec / "lock.json", proof)
    require(labels.lock(root, labels.roster(root, True)[1]) == token, "Incomplete lock")
    print(token, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("table", type=Path)
    cli.add_argument("--checks")
    a = cli.parse_args()
    if a.checks:
        fit(a.root, a.table, a.checks)
    else:
        result = preflight(a.root, a.table)
        print(result["tests"], flush=True)
        print(store(a.root / "records/checks.json", result), flush=True)
