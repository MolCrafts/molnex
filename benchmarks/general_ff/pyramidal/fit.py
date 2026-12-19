"""Train once per fixed study and seal the graph scalar before reading held labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from pyramidal import metrics, pilot, readout
from pyramidal import observations as o

PILOT = "877b07c42c092570f258accf1c00390fd49f3e15d506fc3028345aabbf2ca1d6"


def signature():
    return dict(
        **o.signature(),
        training=c.digest(__file__),
        readout=c.digest(readout.__file__),
        pilot=PILOT,
        scoring=c.digest(metrics.__file__),
        families=list(readout.FAMILIES),
        methods=list(metrics.METHODS),
        columns=list(metrics.NAMES),
        limit=readout.LIMIT,
        seed=metrics.SEED,
    )


def fit(root, path, sha):
    test = c.read(root / "records/pilot.json", PILOT)
    c.require(
        test["program"] == c.digest(pilot.__file__)
        and test["readout"] == c.digest(readout.__file__)
        and test["tiny"]["rank"] == 18
        and test["shape"]["derivative"] < 1.0e-8
        and test["tiny"]["fd"] < 1.0e-9,
        "Failed pilot",
    )
    data = readout.load(root, path, sha, "train")
    cv, stats = readout.solve(data, ~data.dev)
    chosen, report = readout.evaluate(data, cv, data.dev)
    c.require(sum(r["n"] for r in report[chosen]["groups"].values()) >= 30, "No development rows")
    final, full = readout.solve(data, np.ones(len(data.t), dtype=bool))
    print(chosen, {k: round(v["score"], 6) for k, v in report.items()})
    print(final["A"], final["B"], full)
    c.require(max(stats["error"], full["error"]) < 1.0e-9, "Unreliable graph solution")
    return dict(
        **signature(),
        train=sha,
        graphs=len(data.rows),
        sites=len(data.t),
        held_scored=False,
        dev=report,
        inner=stats,
        full=full,
        chosen=chosen,
        weights=final,
        production=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("sha")
    a = p.parse_args()
    print(c.save(a.root / "records/lock.json", fit(a.root, a.path, a.sha)))
