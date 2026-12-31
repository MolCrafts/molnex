"""Jointly balance static central and ligand moments. The coordinate rule is unchanged."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from scipy.optimize import lsq_linear

import reference as ref
from axis_balance import labels, static
from field_response.common import digest, read, require, save
from recorded_sources import sources_for
from three_axis import forecast, moments

PROTOCOL = "ab42dceb346842779a0a124774fce719d1834010f410164f233d1a815d383091"
SCALE = np.array([0.50, 0.25, 0.18, 0.35, 0.25])
UNITS = np.array([0.15, 1.0, 0.5])
TRANSFER = {"PCl3": "PBr3", "NBr3": "NCl3"}


def predict(graph, x, points):
    q = np.asarray(graph["q"])
    mu, theta = moments.lab(graph, torch.tensor(x, dtype=torch.float64))
    mu, theta = mu.numpy(), theta.numpy()
    return (
        mp.ff.charge.molecular_dipoles(x, q, mu) * ref.DEBYE,
        *(forecast.esp(v, x, q, mu, theta) for v in points),
    )


def outputs(row, graph):
    return predict(graph, np.array(row["x"]), [labels.points(row, s) for s in forecast.RADII])


def load(root, held):
    d = labels.panel(root)
    folder = root / "records"
    receipt = folder / ("held.json" if held else "development.json")
    manifest = read(receipt)
    require(
        manifest["panel"] == labels.PANEL
        and manifest["program"] == sources_for(receipt)(labels.__file__),
        "Changed labels",
    )
    records = {}
    for row in d["rows"]:
        if (row["split"] == "held") != held:
            continue
        path = root / "qm" / (row["uid"] + "_base.npz")
        require(labels.verify(path, row) == manifest["rows"][row["uid"]], "Changed calculation")
        with np.load(path, allow_pickle=False) as f:
            truth = (ref.DEBYE * f["dipole"], f["1.6"], f["2.0"])
        records.setdefault(row["band"], []).append((row, truth))
    return d["graphs"], records


def system(graph, rows):
    x0 = static.extract(graph)
    design = []
    for row, truth in rows:
        x = np.asarray(row["x"])
        grids = [labels.points(row, s) for s in forecast.RADII]
        old = predict(graph, x, grids)
        columns = [predict(static.write(graph, x0 + step), x, grids) for step in np.diag(SCALE)]
        result = []
        for i, (base, target) in enumerate(zip(old, truth, strict=True)):
            mat = np.stack([c[i] - base for c in columns], axis=1)
            factor = 1 / (UNITS[i] * (1 if i == 0 else np.sqrt(len(target))))
            result.append((mat * factor, (target - base) * factor))
        design.append(result)
    return design


def solve(design, prior, scale, penalty):
    blocks = [
        (mat * w, rhs * w)
        for row in design
        for (mat, rhs), w in zip(row, (np.sqrt(scale), 1.0, 1.0), strict=True)
    ]
    a, b = map(np.concatenate, zip(*blocks, strict=True))
    a = np.vstack([a, np.eye(len(prior)) * np.sqrt(len(design) * penalty)])
    b = np.r_[b, np.zeros(len(prior))]
    bound = static.BOUNDS
    res = lsq_linear(
        a,
        b,
        bounds=((-bound - prior) / SCALE, (bound - prior) / SCALE),
        method="bvls",
        tol=1e-12,
    )
    require(res.success and res.optimality < 1e-6, "Unconverged static fit")
    return np.clip(prior + res.x * SCALE, -bound, bound)


def measure(outputs, truth):
    d = [
        float(np.linalg.norm(outputs[0] - truth[0])),
        *(
            float(np.sqrt(np.mean((e - q) ** 2)))
            for e, q in zip(outputs[1:], truth[1:], strict=True)
        ),
    ]
    large = np.linalg.norm(truth[0]) > 0.001
    response = np.linalg.norm(outputs[0]) > 0.001
    return [
        *d,
        int(large and response and outputs[0] @ truth[0] < 0),
        int(large and not response),
    ]


def summary(values):
    d = np.asarray(values)
    require(d.ndim == 2 and d.shape[1] == 5 and np.isfinite(d).all(), "Invalid scores")
    return dict(
        n=len(d),
        mean=d[:, :3].mean(0).tolist(),
        p95=np.quantile(d[:, :3], 0.95, axis=0).tolist(),
        worst=d[:, :3].max(0).tolist(),
        reversed=int(d[:, 3].sum()),
        missing=int(d[:, 4].sum()),
    )


def evaluate(graph, rows):
    return summary([measure(outputs(r, graph), y) for r, y in rows])


def objective(old, new):
    targets = ("NF3", "PF3")
    signals = sum(new[k]["reversed"] + new[k]["missing"] for k in targets)
    failures = sum(int((np.array(new[k]["mean"]) >= old[k]["mean"]).sum()) for k in targets)
    overall = float(np.sum([v["mean"] / UNITS for v in new.values()]))
    return (signals, failures, overall)


def fingerprint(code=digest):
    return {
        Path(m).name: code(m)
        for m in (
            __file__,
            labels.__file__,
            static.__file__,
            moments.__file__,
            forecast.__file__,
        )
    }


def forecast_hash(panel, graphs, selected):
    sha = hashlib.sha256()
    for row in panel["rows"]:
        if row["split"] == "held":
            graph = graphs[row["band"]]
            for m in (graph, static.correct(graph, selected)):
                for values in outputs(row, m):
                    sha.update(np.asarray(values, dtype="<f8").tobytes())
    return sha.hexdigest()


def train(root):
    torch.set_num_threads(1)
    require(digest(root / "evidence/fit.md") == PROTOCOL, "Different fit")
    graphs, pairs = load(root, False)
    require(len(pairs) == 6 and not set(pairs).intersection(TRANSFER), "Unseen species")
    dev = {k: [item for item in rows if item[0]["split"] == "dev"] for k, rows in pairs.items()}
    systems = {
        k: system(graphs[k], [item for item in rows if item[0]["split"] == "fit"])
        for k, rows in pairs.items()
    }
    require(
        all(len(v) == 8 and len(systems[k]) == 18 for k, v in dev.items()), "Missing samples"
    )
    prior = {k: static.extract(g) for k, g in graphs.items()}
    before = {k: evaluate(graphs[k], rows) for k, rows in dev.items()}
    best = None
    attempts = []
    for weight in (0.25, 0.5, 1, 2, 4, 8, 16):
        for reg in (0.001, 0.01, 0.1, 1, 4):
            candidate = {k: solve(v, prior[k], weight, reg) for k, v in systems.items()}
            after = {
                k: evaluate(static.write(graphs[k], candidate[k]), rows)
                for k, rows in dev.items()
            }
            score = objective(before, after)
            attempts.append(dict(weight=weight, regularization=reg, score=score))
            if best is None or score < best[0]:
                best = (score, candidate, after, attempts[-1])
    _, chosen, after, choice = best
    for k, v in TRANSFER.items():
        chosen[k] = np.clip(prior[k] + chosen[v] - prior[v], -static.BOUNDS, static.BOUNDS)
    settings = {
        k: dict(prior=prior[k].tolist(), parameters=t.tolist(), donor=TRANSFER.get(k))
        for k, t in chosen.items()
    }
    for k in systems:
        new = static.correct(graphs[k], settings)
        np.testing.assert_allclose(static.extract(new), chosen[k], atol=1.0e-10, rtol=0)
        print(
            k,
            np.round(before[k]["mean"], 4),
            np.round(after[k]["mean"], 4),
            after[k]["reversed"],
            after[k]["missing"],
        )
    data = labels.panel(root)
    folder = root / "records"
    params = save(folder / "selected.json", settings)
    fit = save(
        folder / "fit.json",
        dict(
            protocol=PROTOCOL,
            labels=digest(folder / "development.json"),
            before=before,
            after=after,
            choice=choice,
            trials=attempts,
        ),
    )
    print(
        choice,
        save(
            folder / "lock.json",
            dict(
                panel=labels.PANEL,
                coefficients=params,
                fit=fit,
                programs=fingerprint(),
                predictions=forecast_hash(data, graphs, settings),
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    train(p.parse_args().root)
