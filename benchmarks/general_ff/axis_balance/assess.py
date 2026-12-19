"""Frozen, species-resolved comparison with legacy and newly computed references."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import reference as ref
from axis_balance import fit, labels, static
from field_response.common import digest, read, require, save
from recorded_sources import forecasts_match, sources_for
from three_axis import forecast
from three_axis import labels as legacy

STRICT = "10c34dd0a167e22f2b33daba4778bf6805099947511b427833970a4848be93b1"


def frozen(root):
    torch.set_num_threads(1)
    folder = root / "records"
    proof = read(folder / "lock.json")
    panel = labels.panel(root)
    selected = read(folder / "selected.json", proof["coefficients"])
    summary = read(folder / "fit.json", proof["fit"])
    require(
        proof["panel"] == labels.PANEL
        and set(selected) == set(panel["graphs"])
        and proof["programs"] == fit.fingerprint(sources_for(folder / "lock.json"))
        and summary["protocol"] == fit.PROTOCOL
        and summary["labels"] == digest(folder / "development.json")
        and forecasts_match(
            folder / "lock.json",
            proof["predictions"],
            fit.forecast_hash(panel, panel["graphs"], selected),
        ),
        "Prediction mismatch",
    )
    return panel["graphs"], selected


def comparison(old, new):
    x, y = fit.summary(old), fit.summary(new)
    delta = np.array(y["mean"]) - x["mean"]
    return dict(
        original=x,
        balanced=y,
        delta=delta.tolist(),
        passes=bool(max(delta) < 0 and not (y["reversed"] + y["missing"])),
    )


def historical(source, graphs, selected):
    protocol, rows = legacy.load(source)
    strict = read(source / "records/strict.json", STRICT)
    prev = read(source / "evidence/predictions.json", protocol["predictions"])["graphs"]
    series = defaultdict(lambda: [[], []])
    fine = defaultdict(lambda: [[], []])
    with np.load(source / "evidence/points.npz", allow_pickle=False) as points:
        for row in rows:
            k, uid = row["band"], row["uid"]
            x = np.array(row["x"])
            grids = [points[uid + "_base_" + str(s)] for s in forecast.RADII]
            np.testing.assert_allclose(
                static.extract(prev[k]), static.extract(graphs[k]), atol=1e-10, rtol=0
            )
            path = source / "qm" / (uid + "_base.npz")
            legacy.verify(path, row, protocol)
            with np.load(path, allow_pickle=False) as sample:
                truth = (sample["dipole"] * ref.DEBYE, sample["1.6"], sample["2.0"])
            for j, g in enumerate([prev[k], static.correct(prev[k], selected)]):
                value = fit.predict(g, x, grids)
                if j == 0:
                    np.testing.assert_allclose(
                        value[0], np.array(row["dipoles"][1]) * ref.DEBYE, atol=1e-10, rtol=0
                    )
                    for pred, s in zip(value[1:], forecast.RADII, strict=True):
                        np.testing.assert_allclose(
                            pred, row["potentials"][str(s)][1], atol=1e-10, rtol=0
                        )
                series[k][j].append(fit.measure(value, truth))
                if uid in strict["files"]:
                    d = read(source / "strict" / (uid + ".json"), strict["files"][uid])
                    require(
                        d["uid"] == uid and d["source"] == legacy.LOCK, "Changed strict point"
                    )
                    m = fit.measure(value, (np.array(d["dipole"]) * ref.DEBYE, *truth[1:]))
                    fine[k][j].append([m[0], m[3], m[4]])
    require(sum(len(a) for a, _ in fine.values()) == 28, "Missing strict points")

    def dip(rows):
        v = np.array(rows)
        return dict(
            n=len(v),
            mean=float(v[:, 0].mean()),
            worst=float(v[:, 0].max()),
            reversed=int(v[:, 1].sum()),
            missing=int(v[:, 2].sum()),
        )

    return dict(
        legacy={k: comparison(*rows) for k, rows in series.items()},
        strict_dipoles={
            k: dict(original=dip(a), balanced=dip(b)) for k, (a, b) in fine.items()
        },
    )


def assess(root, source):
    graphs, selected = frozen(root)
    original, panel = fit.load(root, True)
    require(original == graphs and set(panel) == set(graphs), "Missing species")
    results = {}
    for name, samples in panel.items():
        g = graphs[name]
        corrected = static.correct(g, selected)
        record = {}
        for band, idx in [("all", None), ("symmetric", False), ("distorted", True)]:
            subset = [r for r in samples if idx is None or r[0]["distorted"] == idx]
            require(len(subset) == (12 if idx is None else 6), "Unbalanced species")
            record[band] = comparison(
                *[
                    [fit.measure(fit.outputs(r, model), y) for r, y in subset]
                    for model in (g, corrected)
                ]
            )
        results[name] = dict(transfer=fit.TRANSFER.get(name), **record)
        s = record["all"]
        print(
            name,
            np.round(s["original"]["mean"], 5),
            np.round(s["balanced"]["mean"], 5),
            s["original"]["reversed"],
            s["balanced"]["reversed"],
            s["balanced"]["missing"],
            s["passes"],
        )
    summary = historical(source, graphs, selected)
    folder = root / "records"
    print(
        save(
            folder / "assessment.json",
            dict(
                lock=digest(folder / "lock.json"),
                verification=digest(folder / "held.json"),
                program=digest(__file__),
                fields=["dipole_D", "esp16", "esp20"],
                results=results,
                **summary,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    assess(a.root, a.source)
