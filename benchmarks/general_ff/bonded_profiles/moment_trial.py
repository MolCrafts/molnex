"""Select a single graph rule and a single paired-conformer rule on development only."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np
import torch

from bonded_profiles import bond_moments as bm
from bonded_profiles import form_loss, models, moment_data, moment_fit
from bonded_profiles import moment_projection as mp
from bonded_profiles import physics as h
from bonded_profiles import projection as p
from bonded_profiles import representability as rep
from field_response.common import digest, read, require, save


def quadrature():
    points, weights = np.polynomial.hermite.hermgauss(48)
    worst = 0.0
    for a, d, m, v in product((1.55, 2.31), (35.0, 140.0), (-0.09, 0.0, 0.11), (0.0004, 0.004)):
        delta = np.sqrt(2 * v) * points
        z = np.exp(-a * (m + delta))
        f = 2 * d * a * (z - z * z)
        k, b = mp.gaussian(a, d, m, v)
        err = f - b - 2 * k * delta
        worst = max(worst, abs(weights @ err), abs(weights @ (err * delta)))
    require(worst < 1.0e-10, "Incorrect Gaussian force projection")
    return float(worst)


def setup(a):
    run = read(a.root / "records/fit.json")
    require(run["identity"] == moment_fit.identity(a), "Weights do not match training protocol")
    estimate = bm.restore(a.root / "models/moments.pt", run["weights"])
    nets, locks, table, alt = form_loss.branches(a)
    return (
        estimate,
        nets,
        table,
        alt,
        dict(
            program=digest(__file__),
            method=digest(mp.__file__),
            models=locks,
            weights=run["weights"],
            source=digest(a.root / "records/fit.json"),
            plan=moment_data.SPEC,
        ),
    )


def samples(a, split, nets, table, estimate):
    data = moment_data.Coordinates(a.spice, a.base, split).load()
    require(split in ("dev", "confirmation"), "Unexpected split")
    ids = rep.sample(data.rows, 192) if split == "dev" else rep.sample(data.rows, 384)[128:]
    names = [data.rows[i]["smiles"] for i in ids]
    for i, (_, g) in zip(ids, models.graphs(names, a.weights, table), strict=True):
        require(np.array_equal(g.z, data.rows[i]["z"]), "Incorrect map")
        x = data[i]
        require(len(x) >= 4, "Not enough distinct frames")
        coeff = {k: models.predict(n, g) for k, (n, _) in nets.items()}
        yield g, x, estimate.estimate(g), coeff


def only_bonds(g, x, profile, y, ref, changes, check):
    """Vectorized changes against the initial target field, with the same energy centering."""
    e, f = h.evaluate(g, x, y, profile)
    count = 2 * g.bond.count
    delta = np.array(changes) - y[:count]
    # Only the bond columns can change in these two stages.
    u, z = h.design(g, x, profile)
    energy = h.centered(u[:, :count] @ delta.T + (e.sum(1) - ref[0].sum(1))[:, None])
    df = z.reshape(-1, len(y))[:, :count] @ delta.T + (f - ref[1]).reshape(-1, 1)
    result = np.sqrt(np.mean(energy**2, axis=0) + np.mean(df**2, axis=0))
    if check:
        for j in (0, len(changes) - 1):
            c = y.copy()
            c[:count] = changes[j]
            np.testing.assert_allclose(
                result[j], p.metrics(ref, h.evaluate(g, x, c, profile))[-1], atol=1e-9, rtol=0
            )
    return result


def stage(rows, nets, alt, options, mode):
    outcomes = []
    for j, (g, x, model, coeff) in enumerate(rows):
        observed = bm.measure(g, x[::2]) if mode != "graph" else None
        costs = []
        for tag, source in coeff.items():
            e, f = h.evaluate(g, x, source)
            ref = (e[1::2], f[1::2])
            for key in rep.PROFILES:
                profile = h.PROFILES[key]
                settings = p.Settings(**nets[tag][1][key])
                v, y, _ = p.project(g, source, profile, alt, settings)
                rule = mp.BondProjection.from_source(g, source, profile, y, settings)
                if mode == "refine":
                    values = []
                    for opt in options:
                        c = rule.adapt(
                            v, profile, y, model, observed, opt, x[::2], (e[::2], f[::2])
                        )
                        values.append(p.metrics(ref, h.evaluate(v, x[1::2], c, profile))[-1])
                else:
                    changes = [rule.coefficients(model, observed, opt).ravel() for opt in options]
                    values = only_bonds(v, x[1::2], profile, y, ref, changes, j < 3)
                costs.append(values)
        outcomes.append(costs)
        if j % 48 == 0:
            print(mode, j, flush=True)
    matrix = np.asarray(outcomes)
    require(matrix.shape == (192, 4, len(options)) and np.isfinite(matrix).all(), "Missing trial")
    summary = matrix.mean(axis=0)
    best = int(np.argmin(summary.mean(axis=0)))
    print(mode, asdict(options[best]), summary[:, best], flush=True)
    return options[best], dict(
        choices=[asdict(opt) for opt in options], means=summary.tolist(), selected=best
    )


def select(a):
    torch.set_num_threads(1)
    check = quadrature()
    net, nets, table, alt, source = setup(a)
    rows = list(samples(a, "dev", nets, table, net))
    grid = [mp.Method(m, v) for m, v in product((0, 0.1, 0.25), (0, 0.5, 1))]
    graph, trial = stage(rows, nets, alt, grid, "graph")
    grid = [
        replace(graph, mean_graph=m, variance_graph=v)
        for m, v in product((0, 0.25, 0.5, 0.75, 1), (0, 0.5, 1))
    ]
    calib, trial2 = stage(rows, nets, alt, grid, "calibration")
    grid = [replace(calib, strength=s) for s in (0, 0.05, 0.25, 1)]
    final, trial3 = stage(rows, nets, alt, grid, "refine")
    np.testing.assert_allclose(
        np.array(trial2["means"])[:, trial2["selected"]],
        np.array(trial3["means"])[:, 0],
        atol=1e-9,
        rtol=0,
    )
    config = dict(graph=asdict(graph), calibrated=asdict(final))
    print(
        save(
            a.root / "records/lock.json",
            dict(
                source=source,
                rules=config,
                quadrature=check,
                development=len(rows),
                order=[k + "-" + p for k in nets for p in rep.PROFILES],
                trials=[trial, trial2, trial3],
            ),
        )
    )


def load(a):
    net, nets, table, alt, proof = setup(a)
    path = a.root / "records/lock.json"
    lock = read(path)
    require(
        lock["source"] == proof
        and lock["development"] == 192
        and lock["quadrature"] < 1e-10
        and lock["rules"]
        == {
            k: t["choices"][t["selected"]]
            for k, t in zip(
                ("graph", "calibrated"), (lock["trials"][0], lock["trials"][2]), strict=True
            )
        },
        "Unverified projection selection",
    )
    return net, nets, table, alt, lock["rules"], digest(path)


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    for k in ("root", "spice", "scan", "joint", "base", "weights"):
        cli.add_argument(k, type=Path)
    return cli


if __name__ == "__main__":
    select(parser(__doc__).parse_args())
