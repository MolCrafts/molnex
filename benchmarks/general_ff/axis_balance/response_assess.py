"""Check sealed response forecasts, with separate historical and transfer controls."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import reference as ref
from axis_balance import assess, fit, motion
from axis_balance import response_labels as labels
from axis_balance import response_panel as panel
from field_response.common import digest, read, require, save
from recorded_sources import forecasts_match, sources_for
from three_axis import forecast
from three_axis import labels as legacy

METHODS = ("original", "balanced", "response")


def compare(scores):
    result = {k: fit.summary([row[k] for row in scores]) for k in METHODS}
    new = result["response"]
    delta = {k: (np.array(new["mean"]) - result[k]["mean"]).tolist() for k in METHODS[:2]}
    passes = not (new["missing"] + new["reversed"]) and max(delta["original"]) < 0
    return dict(
        **result,
        delta=delta,
        passes=passes,
        competitive=passes and max(delta["balanced"]) <= 1.0e-10,
    )


def confirmation(root, proof, models):
    rows = proof["rows"]
    require(
        forecasts_match(
            root / "records/lock.json", proof["predictions"], panel.fingerprints(rows, models)
        ),
        "Changed prediction or grids",
    )
    manifest = read(root / "records/labels.json")
    require(
        manifest["source"] == labels.LOCK
        and manifest["program"] == sources_for(root / "records/labels.json")(labels.__file__)
        and set(manifest["rows"]) == set(proof["predictions"]),
        "Changed reference table",
    )
    parts = defaultdict(list)
    for row in rows:
        uid = row["uid"]
        path = root / "qm" / (uid + "_base.npz")
        require(labels.verify(path, row) == manifest["rows"][uid], "Changed label")
        with np.load(path, allow_pickle=False) as data:
            truth = (ref.DEBYE * data["dipole"], data["1.6"], data["2.0"])
        scores = {k: fit.measure(x, truth) for k, x in panel.predictions(row, models).items()}
        parts[row["band"]].append((row["distorted"], scores))
    require(set(parts) == set(models[0]), "Missing species")
    result = {}
    for name, samples in sorted(parts.items()):
        item = dict(transfer=fit.TRANSFER.get(name))
        for band, flag in (("all", None), ("symmetric", False), ("distorted", True)):
            selected = [x for d, x in samples if flag is None or d == flag]
            require(len(selected) == (16 if flag is None else 8), "Missing shapes")
            item[band] = compare(selected)
        result[name] = item
        t = item["all"]
        print(
            name,
            *(np.round(t[k]["mean"], 5) for k in METHODS),
            t["response"]["reversed"],
            t["response"]["missing"],
            t["passes"],
            t["competitive"],
        )
    return result


def retrospective(history, models):
    graphs, baseline, settings = models
    result = assess.historical(history, graphs, baseline)
    protocol, rows = legacy.load(history)
    strict = read(history / "records/strict.json", assess.STRICT)
    old = read(history / "evidence/predictions.json", protocol["predictions"])["graphs"]
    full, precise = defaultdict(list), defaultdict(list)
    with np.load(history / "evidence/points.npz", allow_pickle=False) as grids:
        for row in rows:
            name, uid = row["band"], row["uid"]
            points = [grids[uid + "_base_" + str(k)] for k in forecast.RADII]
            value = motion.signals(
                *motion.apply(old[name], settings), np.asarray(row["x"]), points
            )
            path = history / "qm" / (uid + "_base.npz")
            legacy.verify(path, row, protocol)
            with np.load(path, allow_pickle=False) as data:
                truth = (ref.DEBYE * data["dipole"], data["1.6"], data["2.0"])
            full[name].append(fit.measure(value, truth))
            if uid in strict["files"]:
                d = read(history / "strict" / (uid + ".json"), strict["files"][uid])
                require(d["uid"] == uid and d["source"] == legacy.LOCK, "Changed strict dipole")
                precise[name].append(
                    fit.measure(value, (ref.DEBYE * np.asarray(d["dipole"]), *truth[1:]))
                )
    require(len(full) == len(precise) == 4, "Missing history")
    for name, values in full.items():
        require(len(values) == 13 and len(precise[name]) == 7, "Unbalanced history")
        result["legacy"][name]["response"] = fit.summary(values)
        # 'passes' and 'delta' in the older receipt refer to the static pair only.
        for key in ("passes", "delta"):
            del result["legacy"][name][key]
        data = fit.summary(precise[name])
        result["strict_dipoles"][name]["response"] = dict(
            n=data["n"],
            mean=data["mean"][0],
            worst=data["worst"][0],
            reversed=data["reversed"],
            missing=data["missing"],
        )
    return result


def main(root, source, history):
    proof = labels.load(root)
    models = panel.frozen(root, source)
    records = root / "records"
    results = confirmation(root, proof, models)
    review = retrospective(history, models)
    native = read(records / "native.json")
    require(
        native["lock"] == labels.LOCK and native["frames"] == 3096, "Missing native results"
    )
    print(
        save(
            records / "assessment.json",
            dict(
                lock=labels.LOCK,
                labels=digest(records / "labels.json"),
                program=digest(__file__),
                native=digest(records / "native.json"),
                historical=legacy.LOCK,
                strict=assess.STRICT,
                fields=["dipole_D", "esp16", "esp20"],
                results=results,
                **review,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "history"):
        p.add_argument(key, type=Path)
    main(**vars(p.parse_args()))
