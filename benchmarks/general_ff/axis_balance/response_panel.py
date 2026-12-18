"""Seal new, geometry-disjoint probes and three predictions per probe."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import reference
from axis_balance import assess, fit, labels, motion, panel, response_fit, static
from field_response.common import digest, read, require, save
from recorded_sources import sources_for
from three_axis import forecast, moments
from three_axis import labels as legacy

TRAINED = "f816ec804f21e067d2038139aba514491cbbfcc26280fa00be8fcd0c9ca6b5b2"
HEIGHTS = (0.004, -0.032, 0.089, -0.153, 0.227, -0.283, 0.351, -0.439)


def frozen(root, source):
    trial = read(root / "records/fit.json", TRAINED)
    require(
        trial["programs"] == response_fit.fingerprint(sources_for(root / "records/fit.json"))
        and trial["source"] == response_fit.PRIOR
        and digest(source / "records/lock.json") == trial["source"]
        and trial["spec"] == digest(root / "evidence/spec.md") == response_fit.SPEC
        and trial["labels"] == digest(source / "records/development.json"),
        "Unexpected model",
    )
    graphs, baseline = assess.frozen(source)
    chosen = read(root / "records/selected.json", trial["parameters"])
    require(set(chosen) == set(graphs), "Incomplete forecast")
    return graphs, baseline, chosen


def coordinates(name, distorted):
    rng = np.random.default_rng([148, list(panel.SPECIES).index(name), int(distorted)])
    r = panel.SPECIES[name][-1]
    for i, h in enumerate(HEIGHTS):
        if not distorted:
            x = forecast.shape(r * (1 + rng.uniform(-0.045, 0.045)), h)
        else:
            t = np.deg2rad([0, 120, 240]) + rng.uniform(-0.15, 0.15, 3)
            z = -h + rng.uniform(-0.075, 0.075, 3)
            b = r * (1 + rng.uniform(-0.06, 0.06, 3))
            x = forecast.ligands(b, z, t)
        yield i, x


def grid(row):
    return [labels.points(row, v) for v in forecast.RADII]


def predictions(row, models):
    graphs, baseline, chosen = models
    g = graphs[row["band"]]
    x = np.array(row["x"])
    p = grid(row)
    return dict(
        original=fit.predict(g, x, p),
        balanced=fit.predict(static.correct(g, baseline), x, p),
        response=motion.signals(*motion.apply(g, chosen), x, p),
    )


def fingerprints(rows, models):
    result = {}
    for r in rows:
        t = hashlib.sha256()
        for arr in grid(r):
            t.update(np.asarray(arr, dtype="<f8").tobytes())
        for values in predictions(r, models).values():
            for arr in values:
                require(np.isfinite(arr).all(), "Nonfinite predictions")
                t.update(np.asarray(arr, dtype="<f8").tobytes())
        result[r["uid"]] = t.hexdigest()
    return result


def seal(root, source, history):
    models = frozen(root, source)
    older = labels.panel(source)
    _, originals = legacy.load(history)
    records = []
    for name, g in models[0].items():
        seen = {
            panel.signature(np.array(r["x"]))
            for r in older["rows"] + originals
            if r["band"] == name
        }
        for distorted in (False, True):
            for i, x in coordinates(name, distorted):
                key = panel.signature(x)
                require(key not in seen, "Duplicate coordinates")
                seen.add(key)
                mu, _ = moments.lab(g, torch.from_numpy(x))
                row = dict(
                    band=name,
                    distorted=distorted,
                    net=0,
                    z=g["z"],
                    x=x.tolist(),
                    reference=dict(q=g["q"], mu=mu.tolist()),
                    uid=f"v148_{name}_{int(distorted)}_{i}",
                )
                row.update(
                    points={str(k): len(v) for k, v in zip(forecast.RADII, grid(row), strict=True)}
                )
                records.append(row)
    proof = fingerprints(records, models)
    require(len(proof) == len(records) == 128, "Wrong sample")
    print(
        save(
            root / "records/lock.json",
            dict(
                fit=TRAINED,
                program=digest(__file__),
                panel=labels.PANEL,
                calculator=older["calculator"],
                reference=digest(reference.__file__),
                predictions=proof,
                rows=records,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "history"):
        parser.add_argument(k, type=Path)
    seal(**vars(parser.parse_args()))
