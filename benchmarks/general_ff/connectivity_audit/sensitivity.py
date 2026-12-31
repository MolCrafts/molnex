"""Preserve the sealed metrics and quantify dependence on flagged training geometries."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from connectivity_audit import scan
from field_response import common as c
from pyramidal import coverage, metrics, readout, score

SCAN = "01450e0fe906200e1bb029a3c9d028fd8b8b4e8dc247452c8e32337cf7da5a85"


def retain(data, rejected):
    keep = np.asarray([r["uid"] not in rejected for r in data.rows])
    return keep, keep[data.owner]


def scores(data, models):
    results = metrics.by_family(data, models, "C")
    return {
        k: {v: r["all"][v] for v in ("signal", "transfer", "n", "mean", "p95", "paired")}
        for k, r in results.items()
    }


def run(study, root):
    mark = c.read(root / "records/scan.json", SCAN)
    c.require(
        mark["program"] == c.digest(scan.__file__)
        and mark["spec"] == scan.SPEC == c.digest(root / "evidence/spec.md"),
        "Different scan",
    )
    proof = c.read(study / "evidence/train/proof.json", score.TRAIN)
    prior = proof["rejected"]
    c.require(prior.keys() <= mark["train"]["rows"].keys(), "Unaccounted original rejects")
    train = readout.load(study, study / "evidence/train", score.TRAIN, "train")
    _, held = coverage.entries(study)
    params = coverage.checked(study)["weights"]
    original, _ = readout.solve(train, np.ones_like(train.t, dtype=bool))
    np.testing.assert_allclose(original["C"], params["C"], rtol=0, atol=1.0e-12)
    graphs, mask = retain(train, mark["train"]["rows"])
    keep, sites = retain(held, mark["held"]["rows"])
    sub = readout.assemble([r for i, r in enumerate(held.rows) if keep[i]], held.state[sites])
    new, linear = readout.solve(train, mask)
    revised = dict(params, C=new["C"])

    def gamma(d, weights):
        return readout.infer(weights["C"], "C", d.family, d.state)

    changes = np.abs(gamma(held, params) - gamma(held, revised))
    full = c.read(study / "records/results.json", coverage.RESULT)["results"]
    report = {}
    flags = []
    idx = metrics.METHODS.index("C")
    for tag, data in (("all", held), ("screened", sub)):
        before = scores(data, params)
        after = scores(data, revised)
        for k in before:
            r = before[k]
            s = after[k]
            if tag == "all":
                for key in ("mean", "p95"):
                    np.testing.assert_allclose(r[key], full[k]["all"][key], rtol=0, atol=1.0e-12)
            for key in ("signal", "transfer"):
                if r[key] != s[key] or r[key] != full[k]["all"][key]:
                    flags.append((tag, k, key))
            print(
                tag,
                k,
                r["n"],
                s["signal"],
                s["transfer"],
                np.round(np.subtract(s["mean"][idx], r["mean"][idx]), 7),
                np.round(np.subtract(s["p95"][idx], r["p95"][idx]), 7),
            )
        report[tag] = dict(before=before, after=after)
    worst = int(np.argmax(changes))
    delta = dict(
        maximum=float(changes[worst]),
        p95=float(np.quantile(changes, 0.95)),
        median=float(np.median(changes)),
        group=held.rows[int(held.owner[worst])]["group"],
    )
    print("changed criteria", flags, "coefficients", delta)
    print(
        c.save(
            root / "records/sensitivity.json",
            dict(
                program=c.digest(__file__),
                source=SCAN,
                held=coverage.RESULT,
                omitted_before=len(prior),
                omitted_now=int((~graphs).sum()),
                training=int(graphs.sum()),
                sites=int(mask.sum()),
                held_count=len(held.rows),
                screened=len(sub.rows),
                decision_changes=flags,
                coefficient=delta,
                maximum_weight_shift=float(np.abs(np.subtract(params["C"], revised["C"])).max()),
                linear=linear,
                weights_deployed=False,
                results=report,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "root"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.study, a.root)
