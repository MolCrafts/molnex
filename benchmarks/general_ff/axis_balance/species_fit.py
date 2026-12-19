"""Direction-sensitive, bounded per-species fits with strictly disjoint holdout geometries."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import lsq_linear

from axis_balance import (
    fit,
    motion,
    panel,
    response_fit,
    response_panel,
    species_labels,
    species_panel,
)
from field_response.common import digest, read, require, save
from recorded_sources import sources_for

CHOICE = "f1d8e2a3af40fef89005cdd05cb7f7929d6ddae332a34466e067a753edd4c9d9"
METHODS = ("original", "balanced", "response", "specific")


def fingerprint(code=digest):
    return dict(
        program=code(__file__),
        panel=species_labels.PANEL,
        labels=code(species_labels.__file__),
        choice=CHOICE,
        method=response_fit.fingerprint(code),
        prior=code(response_panel.__file__),
        solver=code(response_fit.__file__),
        score=code(fit.__file__),
    )


def scales(samples, power):
    size = np.array([np.linalg.norm(y[0]) for _, y in samples])
    return np.clip((0.2 / np.maximum(size, 0.005)) ** power, 0.25, 256)


def solve(prior, dip, pot, multiplier, reg):
    # QR above this function preserves the least-squares minimizer even for active bounds.
    regterm = np.column_stack((np.eye(9) * np.sqrt(48 * reg), np.zeros(9)))
    mat = np.vstack((np.sqrt(multiplier) * dip, pot, regterm))
    lower = (-motion.BOUNDS - prior) / response_fit.SCALE
    upper = (motion.BOUNDS - prior) / response_fit.SCALE
    candidate = lsq_linear(
        mat[:, :-1], mat[:, -1], bounds=(lower, upper), method="bvls", tol=1e-12
    )
    require(candidate.success and candidate.optimality < 1e-5, "Unconverged species solution")
    return np.clip(prior + response_fit.SCALE * candidate.x, -motion.BOUNDS, motion.BOUNDS)


def rank(record, controls):
    y = np.asarray(record["mean"])
    return (
        record["reversed"] + record["missing"],
        int((y >= controls["original"]["mean"]).sum()),
        int((y > np.asarray(controls["response"]["mean"]) + 1e-10).sum()),
        int((y > np.asarray(controls["balanced"]["mean"]) + 1e-10).sum()),
        float((y / fit.UNITS).sum()),
    )


def predictions(row, models, params):
    values = response_panel.predictions(row, models)
    g = models[0][row["band"]]
    values["specific"] = motion.signals(
        *motion.apply(g, params), np.asarray(row["x"]), response_panel.grid(row)
    )
    return values


def summary(samples, models, params):
    scores = defaultdict(list)
    for row, y in samples:
        for key, pred in predictions(row, models, params).items():
            scores[key].append(fit.measure(pred, y))
    return {k: fit.summary(v) for k, v in scores.items()}


def train_species(name, models, records):
    g = models[0][name]
    radius = panel.SPECIES[name][2]
    prior = response_fit.origin(g)
    train = [s for s in records if s[0]["split"] == "fit"]
    dev = [s for s in records if s[0]["split"] == "dev"]
    require((len(train), len(dev)) == (48, 16), "Development size")
    verified = response_fit.preflight(g, radius, train[0])
    control = summary(dev, models, models[2])
    require(control["response"] == control["specific"], "Baseline drift")
    selected = models[2][name]
    best = control["response"]
    best_rank = rank(best, control)
    pick = None
    trials = 0
    for cosine in motion.COSINES:
        design = response_fit.design(g, radius, cosine, train)
        valid = response_fit.design(g, radius, cosine, dev)
        dip, pot = response_fit.objective(design)
        compact = np.linalg.qr(pot, mode="r")
        np.testing.assert_allclose(compact.T @ compact, pot.T @ pot, atol=1e-8, rtol=1e-11)
        for power in (0, 1, 2):
            weighted = dip * np.sqrt(np.repeat(scales(train, power), 3))[:, None]
            for w, reg in product((1, 4, 16, 64, 256), response_fit.REG):
                params = solve(prior, weighted, compact, w, reg)
                if trials == 0:
                    raw = solve(prior, weighted, pot, w, reg)
                    np.testing.assert_allclose(params, raw, atol=1.0e-8, rtol=0)
                    verified["qr"] = float(np.abs(params - raw).max())
                score = response_fit.summary(valid, (params - prior) / response_fit.SCALE)
                quality = rank(score, control)
                trials += 1
                if quality < best_rank:
                    selected = dict(
                        parameters=params.tolist(),
                        prior=prior[:5].tolist(),
                        radius=radius,
                        cosine=cosine,
                        donor=None,
                    )
                    best = score
                    best_rank = quality
                    pick = dict(weight=w, exponent=power, reg=reg)
    require(trials == 240, "Search incomplete")
    actual = summary(dev, models, {name: selected})
    new = actual["specific"]
    np.testing.assert_allclose(new["mean"], best["mean"], rtol=0, atol=1e-10)
    require(rank(new, control)[:-1] == best_rank[:-1], "Incorrect directions")
    print(name, pick, np.round(new["mean"], 5), best_rank[:4], flush=True)
    return selected, dict(preflight=verified, choice=pick, development=actual, trials=trials)


def hash_row(row, values):
    sha = hashlib.sha256()
    for v in [*response_panel.grid(row), *(a for k in METHODS for a in values[k])]:
        require(np.isfinite(v).all(), "Invalid forecast")
        sha.update(np.array(v, dtype="<f8").tobytes())
    return sha.hexdigest()


def train(root, source, response):
    torch.set_num_threads(1)
    require(digest(root / "evidence/choice.md") == CHOICE, "Changed selection rule")
    controls = response_panel.frozen(response, source)
    data = defaultdict(list)
    for row, y in species_labels.references(root, False):
        data[row["band"]].append((row, y))
    require(set(data) == set(species_panel.TRAIN), "Unexpected species")
    chosen = controls[2].copy()
    result = {}
    for name in species_panel.TRAIN:
        chosen[name], result[name] = train_species(name, controls, data[name])
    held = species_labels.rows(root, True)
    stamps = {row["uid"]: hash_row(row, predictions(row, controls, chosen)) for row in held}
    require(len(stamps) == 256, "Missing forecasts")
    paths = root / "records"
    options = save(paths / "selected.json", chosen)
    receipt = save(
        paths / "fit.json",
        dict(
            choices=result,
            source=fingerprint(),
            prediction=options,
            labels=digest(paths / "development.json"),
        ),
    )
    print(
        save(
            paths / "lock.json",
            dict(
                fit=receipt,
                selected=options,
                predictions=stamps,
                panel=species_labels.PANEL,
                labels=digest(species_labels.__file__),
            ),
        )
    )


def frozen(root, source, response):
    records = root / "records"
    lock = read(records / "lock.json")
    proof = read(records / "fit.json", lock["fit"])
    require(
        proof["source"] == fingerprint(sources_for(records / "fit.json"))
        and proof["labels"] == digest(records / "development.json")
        and proof["prediction"] == lock["selected"]
        and lock["panel"] == species_labels.PANEL
        and lock["labels"] == sources_for(records / "lock.json")(species_labels.__file__),
        "Changed program",
    )
    chosen = read(records / "selected.json", lock["selected"])
    models = response_panel.frozen(response, source)
    require(
        chosen.keys() == models[0].keys()
        and all(chosen[k] == models[2][k] for k in chosen if k not in species_panel.TRAIN),
        "Unplanned updates",
    )
    return models, chosen, lock


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "response"):
        args.add_argument(k, type=Path)
    train(**vars(args.parse_args()))
