"""Score independent geometries and separately replay historical direction checks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import reference
from axis_balance import (
    fit,
    motion,
    response_assess,
    response_labels,
    species_panel,
)
from axis_balance import species_fit as trial
from axis_balance import species_labels as labels
from field_response.common import digest, read, require, save
from recorded_sources import forecasts_match, sources_for


def compare(samples):
    result = {k: fit.summary([r[k] for r in samples]) for k in trial.METHODS}
    new = result["specific"]
    diff = {k: (np.asarray(new["mean"]) - result[k]["mean"]).tolist() for k in trial.METHODS[:-1]}
    success = new["missing"] + new["reversed"] == 0 and max(diff["original"]) < 0
    strict = success and all(max(diff[k]) <= 1e-10 for k in ("balanced", "response"))
    return dict(**result, delta=diff, passes=success, competitive=strict)


def independent(root, models, chosen, lock):
    groups = defaultdict(list)
    stamps = {}
    for row, truth in labels.references(root, True):
        values = trial.predictions(row, models, chosen)
        stamps[row["uid"]] = trial.hash_row(row, values)
        errors = {k: fit.measure(v, truth) for k, v in values.items()}
        groups[row["band"]].append((row["distorted"], errors))
    require(
        forecasts_match(root / "records/lock.json", lock["predictions"], stamps),
        "Changed predictions",
    )
    require(groups.keys() == models[0].keys(), "Incomplete independent set")
    report = {}
    for name, entries in groups.items():
        results = {}
        for k, distortion in (("all", None), ("symmetric", False), ("distorted", True)):
            records = [r for d, r in entries if distortion is None or d == distortion]
            require(len(records) == (32 if distortion is None else 16), "Imbalanced groups")
            results[k] = compare(records)
        report[name] = dict(
            updated=chosen[name] != models[2][name], refit=name in species_panel.TRAIN, **results
        )
        row = results["all"]
        print(
            name,
            np.round(row["response"]["mean"], 5),
            np.round(row["specific"]["mean"], 5),
            row["specific"]["reversed"],
            row["specific"]["missing"],
            row["passes"],
            row["competitive"],
            flush=True,
        )
    return report


def historical(source, response, history, models, chosen):
    original = response_assess.retrospective(history, models)
    extended = response_assess.retrospective(history, (*models[:2], chosen))
    for k in ("legacy", "strict_dipoles"):
        for name, t in original[k].items():
            t["specific"] = extended[k][name]["response"]
    _, static = fit.load(source, True)
    newer = defaultdict(list)
    manifest = read(response / "records/labels.json")
    for row in response_labels.load(response)["rows"]:
        path = response / "qm" / (row["uid"] + "_base.npz")
        require(
            response_labels.verify(path, row) == manifest["rows"][row["uid"]],
            "Response label changed",
        )
        with np.load(path, allow_pickle=False) as sample:
            truth = (reference.DEBYE * sample["dipole"], sample["1.6"], sample["2.0"])
        newer[row["band"]].append((row, truth))
    for key, sets, count in (("static", static, 12), ("motion", newer, 16)):
        scores = {}
        for name, subset in sets.items():
            require(len(subset) == count, "Missing historical data")
            scores[name] = trial.summary(subset, models, chosen)
        original[key] = scores
    return original


def run(root, source, response, history):
    torch.set_num_threads(1)
    models, params, lock = trial.frozen(root, source, response)
    records = root / "records"
    native = read(records / "native.json")
    require(
        native["lock"] == digest(records / "lock.json")
        and native["frames"] == 3096
        and native["implementation"] == sources_for(records / "native.json")(motion.__file__),
        "Missing engine validation",
    )
    results = independent(root, models, params, lock)
    review = historical(source, response, history, models, params)
    print(
        save(
            records / "assessment.json",
            dict(
                lock=native["lock"],
                native=digest(records / "native.json"),
                references=digest(records / "held.json"),
                program=digest(__file__),
                fields=["dipole_D", "esp16", "esp20"],
                results=results,
                history=review,
            ),
        )
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "response", "history"):
        args.add_argument(k, type=Path)
    run(**vars(args.parse_args()))
