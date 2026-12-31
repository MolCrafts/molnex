"""Fit local vector response first, then redistribute site moments at fixed molecular dipole."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import reference as ref
from axis_balance import fit, motion, panel, response_panel, species_fit, umbrella_overlay
from axis_balance import umbrella as u
from axis_balance import umbrella_panel as plan
from axis_balance import umbrella_qm as qm
from deformation import response
from field_response.common import digest, read, require, save
from recorded_sources import sources_for
from three_axis import forecast, moments

PREVIOUS = "59ffadd73824a8cba771092039cc298ac2b91983aca0673a4e4b1f7c461c5e87"
CHOICE = "da5838302e5cc1e773e6bd22e33397ae47dc0f88bccd21c4e41d7a41f439e65d"
VERIFIED = "d10ccbeb4e492c3c069fc31a32eede63fad9220498ba75d26e8280465414b708"
REG = tuple(10.0 ** (-j) for j in range(8, 1, -1))
METHODS = ("original", "specific", "umbrella")


def arguments(doc):
    cli = argparse.ArgumentParser(description=doc)
    for k in ("root", "source", "response", "previous"):
        cli.add_argument(k, type=Path)
    return cli


def identity(a, code=digest):
    proof = read(a.root / "records/basis.json", VERIFIED)
    require(
        digest(a.root / "evidence/spec.md") == plan.PLAN
        and digest(a.root / "evidence/choice.md") == CHOICE
        and digest(a.previous / "records/lock.json") == PREVIOUS
        and proof["header"] == digest(umbrella_overlay.HEADER)
        and proof["implementation"] == digest(u.__file__)
        and proof["panel"] == qm.PANEL
        and proof["derivatives"] == 5832
        and proof["transforms"] == 324
        and max(proof["errors"].values()) < 1e-8,
        "Unverified basis or changed fit inputs",
    )
    return dict(
        program=code(__file__),
        check=VERIFIED,
        parent=PREVIOUS,
        choice=CHOICE,
        panels=qm.PANEL,
        data=digest(a.root / "records/development.json"),
        impl={
            Path(m.__file__).name: code(m.__file__)
            for m in (u, qm, plan, fit, motion, species_fit, response_panel)
        },
    )


def controls(a):
    require(digest(a.previous / "records/lock.json") == PREVIOUS, "Changed 151 control")
    models, parameters, _ = species_fit.frozen(a.previous, a.source, a.response)
    return models[0], parameters


def predict(row, graphs, base, coefficients, grids=None):
    """Evaluate both new and frozen potentials directly, without the fitted design matrix."""
    if grids is None:
        grids = response_panel.grid(row)
    original = graphs[row["band"]]
    x = np.asarray(row["x"])
    old, table = motion.apply(original, base)
    q = np.asarray(old["q"])
    xt = torch.from_numpy(x)
    mu, theta = moments.lab(old, xt)
    previous = mu.numpy() + response.corrections(table, x[None])[0]
    final = previous + u.delta(old, xt, coefficients).numpy()
    trial = (
        mp.ff.charge.molecular_dipoles(x, q, final) * ref.DEBYE,
        *(forecast.esp(g, x, q, final, theta.numpy()) for g in grids),
    )
    return dict(
        original=fit.predict(original, x, grids),
        specific=motion.signals(old, table, x, grids),
        umbrella=trial,
    )


def signature(row, forecasts):
    sha = hashlib.sha256()
    for value in [*response_panel.grid(row), *(v for name in METHODS for v in forecasts[name])]:
        require(np.isfinite(value).all(), "Invalid forecast")
        sha.update(np.asarray(value, dtype="<f8").tobytes())
    return sha.hexdigest()


def solve(a, b, n, reg):
    """Use the augmented design rather than normal equations for the thin SVD."""
    scale = np.sqrt(n * reg) / 0.1
    width = a.shape[1]
    mat = np.vstack([a, np.eye(width) * scale])
    target = np.r_[b, np.zeros(width)]
    coeff, _, rank, _ = np.linalg.lstsq(mat, target, rcond=None)
    grad = mat.T @ (mat @ coeff - target)
    require(
        rank == width
        and np.isfinite(coeff).all()
        and np.max(abs(grad)) / (1 + np.max(abs(mat.T @ target))) < 1e-8,
        "Ridge stationarity",
    )
    return coeff


class Dataset:
    def __init__(self, samples, graph, base):
        self.samples = samples
        self.count = len(samples)
        name = samples[0][0]["band"]
        self.radius = panel.SPECIES[name][-1]
        active = motion.apply(graph, base)
        x = np.stack([np.asarray(row["x"]) for row, _ in samples])
        total, site = u.basis(torch.from_numpy(x[:, 1:] - x[:, 0:1]), self.radius)
        self.total = total.numpy()
        self.site = site.numpy()
        self.layers = []
        self.actual = np.stack([truth[0] for _, truth in samples])
        baseline = []
        for xyz, (row, truth) in zip(x, samples, strict=True):
            require(row["band"] == name and row["z"] == graph["z"], "Molecular identity")
            points = response_panel.grid(row)
            fixed = motion.signals(*active, xyz, points)
            baseline.append(fixed[0])
            fields = []
            for j, grid in enumerate(points, 1):
                v = grid[:, None] - xyz[None]
                field = ref.COULOMB * v / np.linalg.norm(v, axis=-1, keepdims=True) ** 3
                fields.append((field[:, 0], field[:, 1:] - field[:, 0:1], fixed[j], truth[j]))
            self.layers.append(fields)
        self.base = np.asarray(baseline)

    def displacement(self, w):
        raw = self.total @ w
        return u.cap(torch.from_numpy(raw), 0.45).numpy()

    def metrics(self, w):
        pred = self.base + ref.DEBYE * self.displacement(w)
        actual_size = np.linalg.norm(self.actual, axis=1)
        large = np.linalg.norm(pred, axis=1) > 0.001
        reversed_count = np.sum(
            (actual_size > 0.001) & large & ((pred * self.actual).sum(1) < 0)
        )
        missing = np.sum((actual_size > 0.001) & ~large)
        err = np.linalg.norm(pred - self.actual, axis=1)
        return int(reversed_count + missing), float(err.mean()), float(np.quantile(err, 0.95))

    def electrostatic(self, w, z):
        shift = self.displacement(w)
        outer = u.cap(torch.from_numpy(self.site @ z), 0.18).numpy()
        results = []
        for i, pair in enumerate(self.layers):
            row = []
            for local, gradient, base, truth in pair:
                diff = (
                    base - truth + local @ shift[i] + np.einsum("paj,aj->p", gradient, outer[i])
                )
                row.append(np.sqrt(np.mean(diff**2)))
            results.append(row)
        return np.mean(results, axis=0)

    def fit_dipoles(self):
        a = (self.total * ref.DEBYE / fit.UNITS[0]).reshape(-1, u.TOTAL)
        b = ((self.actual - self.base) / fit.UNITS[0]).ravel()
        yield np.zeros(u.TOTAL), None
        for power in (0, 1, 2):
            mag = np.maximum(0.005, np.linalg.norm(self.actual, axis=1))
            scale = np.sqrt(np.repeat(np.clip((0.2 / mag) ** power, 0.25, 128), 3))
            for reg in REG:
                w = solve(a * scale[:, None], b * scale, self.count, reg)
                if abs(w).max() <= 50:
                    yield w, dict(power=power, ridge=reg)

    def fit_sites(self, w):
        shift = self.displacement(w)
        blocks = []
        for i, pair in enumerate(self.layers):
            for j, (local, gradient, base, truth) in enumerate(pair, 1):
                value = truth - base - local @ shift[i]
                mat = np.einsum("paj,ajk->pk", gradient, self.site[i])
                blocks.append(
                    np.column_stack((mat, value)) / (np.sqrt(len(value)) * fit.UNITS[j])
                )
        design = np.vstack(blocks)
        yield np.zeros(u.SITES), None
        for reg in REG:
            z = solve(design[:, :-1], design[:, -1], self.count, reg)
            if abs(z).max() <= 50:
                yield z, reg


def select(samples, graphs, base):
    name = samples[0][0]["band"]

    def part(split):
        return Dataset([s for s in samples if s[0]["split"] == split], graphs[name], base)

    train, dev = part("fit"), part("dev")
    require((train.count, dev.count) == (192, 48), "Wrong development size")
    total = [(dev.metrics(w), w, r) for w, r in train.fit_dipoles()]
    dip, w, choice = min(total, key=lambda entry: entry[0])
    baseline = dev.electrostatic(np.zeros(u.TOTAL), np.zeros(u.SITES))

    def rank(esp):
        return int((esp > baseline + 1e-10).sum()), float((esp / fit.UNITS[1:]).sum())

    sites = [(dev.electrostatic(w, z), z, r) for z, r in train.fit_sites(w)]
    esp, z, ridge = min(sites, key=lambda entry: rank(entry[0]))
    selected = dict(radius=train.radius, coefficients=np.r_[w, z].tolist())
    u.coefficients(selected)
    errors = defaultdict(list)
    for row, y in dev.samples:
        predictions = predict(row, graphs, base, {name: selected})
        for k in METHODS:
            errors[k].append(fit.measure(predictions[k], y))
    results = {k: fit.summary(v) for k, v in errors.items()}
    check = results["umbrella"]
    np.testing.assert_allclose(check["mean"], [dip[1], *esp], rtol=0, atol=1e-10)
    np.testing.assert_allclose(check["p95"][0], dip[2], rtol=0, atol=1e-10)
    np.testing.assert_allclose(results["specific"]["mean"][1:], baseline, rtol=0, atol=1e-10)
    require(check["reversed"] + check["missing"] == dip[0], "Direction mismatch")
    print(name, choice, ridge, check["mean"], dip[0], flush=True)
    return selected, dict(
        dipole=choice, esp=ridge, sizes=[len(total), len(sites)], development=results
    )


def train(a):
    torch.set_num_threads(1)
    proof = identity(a)
    graphs, base = controls(a)
    samples = defaultdict(list)
    for row, y in qm.references(a.root, False):
        samples[row["band"]].append((row, y))
    require(set(samples) == set(plan.SPECIES), "Missing stars")
    coefficients, decisions = {}, {}
    for name in plan.SPECIES:
        coefficients[name], decisions[name] = select(samples[name], graphs, base)
    records = a.root / "records"
    file = records / "selected.json"
    selected = save(file, coefficients)
    params = read(file, selected)
    require(params == coefficients, "Lost numerical precision")
    forecast_hash = {
        r["uid"]: signature(r, predict(r, graphs, base, params)) for r in qm.rows(a.root, True)
    }
    require(len(forecast_hash) == 480, "Missing held predictions")
    fitted = save(
        records / "fit.json", dict(proof=proof, selected=selected, decisions=decisions)
    )
    print(
        save(
            records / "lock.json",
            dict(
                fit=fitted,
                selected=selected,
                choice=CHOICE,
                panel=qm.PANEL,
                labels=digest(qm.__file__),
                predictions=forecast_hash,
            ),
        )
    )


def frozen(a):
    records = a.root / "records"
    token = qm.seal(a.root, qm.rows(a.root, True))
    lock = read(records / "lock.json", token)
    fit_state = read(records / "fit.json", lock["fit"])
    require(
        fit_state["proof"] == identity(a, sources_for(records / "fit.json"))
        and fit_state["selected"] == lock["selected"],
        "Changed fit",
    )
    params = read(records / "selected.json", lock["selected"])
    graphs, base = controls(a)
    require(
        set(params) == set(plan.SPECIES)
        and all(params[k]["radius"] == panel.SPECIES[k][-1] for k in params),
        "Invalid scope",
    )
    return graphs, base, params, lock


if __name__ == "__main__":
    train(arguments(__doc__).parse_args())
