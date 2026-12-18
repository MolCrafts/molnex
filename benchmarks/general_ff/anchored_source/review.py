"""Retrospective frozen-source field, response and permanent energy validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from anchored_source import basis as m
from anchored_source import fit
from field_response import common as c
from field_response.common import require

FORECAST = "02e49d89240c13389d895307530f32aee646443f11b1e9de6bcbf364136cad31"
REVIEW = "72de7d9e07ea8eca2cec5b7a0b535e21abb4cd44418323a13ec62838b6e71de7"


def evaluate(root, prior, table):
    trained = c.read(root / "records/table.json", table)
    require(
        trained["code"] == c.digest(fit.__file__)
        and trained["operator"] == c.digest(m.__file__)
        and trained["spec"] == m.SPEC
        and trained["training"] == m.core.DATA
        and set(trained["templates"]) == set(m.LABELS),
        "Changed fit",
    )
    old = c.read(prior / "records/validation.json", REVIEW)
    design = c.read(prior / "records/forecast.json", FORECAST)
    require(
        trained["origin"] == design["origin"]
        and old["forecast"] == FORECAST
        and old["radii"] == [2.85, 3.15, 3.65, 5.5]
        and len(old["seeds"]) == 4,
        "Wrong rigid graph or placement",
    )
    x = np.array(trained["origin"])
    scores = {}
    for seed, stamp in zip(old["seeds"], old["labels"], strict=True):
        data = c.read(prior / f"qm/{seed}/labels.json", stamp)
        require(data["seed"] == seed and data["forecast"] == FORECAST, "Unknown label version")
        blocks = [
            c.read(prior / f"qm/{seed}/{i}.json", token) for i, token in enumerate(data["cases"])
        ]
        require(
            [b["distance"] for b in blocks] == old["radii"]
            and [b["sources"] for b in blocks] == design["sets"][str(seed)]["sources"],
            "Mismatched directions",
        )
        truth = m.refs(blocks)
        poses = [np.array(b["sources"]) for b in blocks]
        scores[seed] = {}
        for arm in m.LABELS:
            t = trained["templates"][arm]
            pred = m.field(t, x, poses)
            scores[seed][arm] = m.measure(pred, truth)
            if arm == "B":
                np.testing.assert_allclose(
                    [v["relative"] for v in scores[seed][arm]["response"]],
                    [v["all"] for v in old["results"][str(seed)]["base"]],
                    atol=1e-10,
                    rtol=0.0,
                )
    summary = {}
    for arm in m.LABELS:
        means = {}
        for key in ("U", "T", "response", "coulomb"):
            metric = "mae" if key == "coulomb" else "relative"
            values = np.asarray([[v[metric] for v in s[arm][key]] for s in scores.values()])
            means[key] = dict(
                measure=metric,
                all=float(values.mean()),
                by_distance=values.mean(0).tolist(),
                seeds=values.mean(1).tolist(),
            )
        summary[arm] = means
        print(arm, {k: round(v["all"], 5) for k, v in means.items()})
    print(
        c.save(
            root / "records/review.json",
            dict(
                source=c.digest(__file__),
                table=table,
                design=FORECAST,
                labels=REVIEW,
                details=scores,
                summary=summary,
                radii=old["radii"],
                seeds=old["seeds"],
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("table")
    evaluate(**vars(p.parse_args()))
