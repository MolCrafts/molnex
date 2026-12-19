"""Score only after the two pre-existing reports have been verified. No model selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from charge_projection import challenge
from deformation_check import additional as extra
from deformation_check import score
from field_response.common import require
from nonbonded.identity import digest, read, save

FORECAST = "ceb19ccd2fc78e1e39f4509116f23fb3b36474e9b7441cd9ec2903944986331c"
SUPP = "671dc9a7b8c9bf78995de8f935dbe2491d57ac7175313caf8d23bff03a8a5186"
COMPARE = (
    ("shared_calibrated", "shared_all"),
    ("r1_calibrated", "all"),
    ("shared_calibrated", "r1_calibrated"),
    ("shared_calibrated", "r1"),
    ("shared_calibrated", "prior"),
)


def inputs(a):
    info, rows = score.labels.load(a.panel)
    base = info["methods"]
    more, small = extra.load(a.compact, extra.COMPACT, rows, base)
    names, both = extra.load(a.root, FORECAST, rows, base + more)
    desc = read(a.root / "records/predictions.json", FORECAST)
    require(
        desc["source"]["code"] == digest(challenge.__file__)
        and digest(extra.__file__) == SUPP
        and names == ["shared_calibrated", "r1_calibrated"],
        "Different forecasts",
    )
    return rows, base + more + names, [small, both]


def run(a):
    rows, methods, frozen = inputs(a)
    print(len(rows), len(methods))
    if a.verify_only:
        return
    require(a.scored, "Missing previous report")
    d = a.panel / "records"
    aux = read(d / "additional.json", a.scored)
    primary = read(d / "scores.json", aux["primary"])
    require(
        aux["arrays"] == digest(d / "additional.npz")
        and aux["program"] == SUPP
        and primary["program"] == digest(score.__file__) == extra.SCORE
        and primary["lock"] == extra.supplement.PARENT
        and primary["arrays"] == digest(d / "scores.npz"),
        "Score versions",
    )
    receipt = read(d / "qm.json", primary["labels"])
    panel = score.forecast.panel(a.panel)
    net = np.array([r["net"] for r in panel])
    values = []
    for i, t in enumerate(panel):
        frames = []
        for j in (i * 2, i * 2 + 1):
            r = rows[j]
            path = a.panel / "qm" / (r["uid"] + "_base.npz")
            require(
                receipt["checks"][j]["file"] == digest(path) and r["parent"] == t["uid"],
                "Wrong label order",
            )
            frames.append(extra.frame(a.panel, r, j, frozen))
        y, p, esp = zip(*frames, strict=True)
        x = np.array((t["x"], t["alternate"]))
        values.append(score.errors(x, np.array(t["z"]), np.array(y), np.array(p), esp))
    raw = np.stack(values)
    with np.load(d / "additional.npz", allow_pickle=False) as f:
        prior = [aux["methods"].index(k) for k in methods[:-2]]
        np.testing.assert_array_equal(f["net"], net)
        np.testing.assert_allclose(raw[:, :-2], f["values"][:, prior], rtol=1e-11, atol=1e-11)
    names = ["r1", "prior", "all", "shared_all", *methods[-2:]]
    y = raw[:, [methods.index(k) for k in names]]
    report = score.report(y, net, names)
    paired = {"all": extra.contrast(y, net, names, COMPARE)}
    for k in (-1, 0, 1):
        mask = net == k
        paired[str(k)] = extra.contrast(y[mask], net[mask], names, COMPARE)
    out = a.root / "records/challenge_scores.npz"
    np.savez(out, values=y, net=net)
    print(
        save(
            out.with_suffix(".json"),
            dict(
                program=digest(__file__),
                arrays=digest(out),
                forecast=FORECAST,
                historical_report=a.scored,
                methods=names,
                columns=score.METRICS,
                reps=score.REPS,
                seed=score.SEED,
                paired=paired,
                **report,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "compact"):
        p.add_argument(key, type=Path)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--scored")
    run(p.parse_args())
