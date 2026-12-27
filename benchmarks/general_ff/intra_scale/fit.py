"""One constrained least-squares coefficient, strictly on the five 80 scans."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from intra_scale import plan
from torsion_scan import common as c
from torsion_scan import score as old


def columns(row):
    e = np.asarray(row["energy"])[:24]
    t = np.asarray(row["torque"])[:24].reshape(24)
    return np.stack((e - e.mean(), t / 3.0), axis=1)


def solve(items):
    residual, slope = np.stack(items, axis=1)
    rss = float(np.sum(slope**2))
    rhs = float(-np.sum(slope * residual))
    w = rhs / rss if rss else plan.BASE
    s = float(np.clip(w, 0.0, 1.0))
    return dict(s=s, unconstrained=w, norm2=rss, rhs=rhs, points=int(slope.size // 2))


def quality(items, s):
    residual, slope = np.stack(items, axis=1)
    diff = residual + s * slope
    return dict(
        loss=float(np.mean(np.sum(diff**2, axis=-1))),
        energy_mae=float(np.mean(abs(diff[..., 0]))),
        torque_mae=float(3 * np.mean(abs(diff[..., 1]))),
    )


def prepare(root, previous, design, native):
    plan.test_data(root, design)
    systems, fields = plan.load_dev(previous)
    scores = c.read(previous / "records/scores.json", plan.SCORES)
    raw = c.read(previous / "records/native.json", plan.OBSERVED)["records"]
    refs, qc, _ = old.reference(previous, systems, scores["workers"])
    h = c.read(root / "records/native-fit.json", native)
    c.require(
        h["spec"] == plan.SPEC
        and h["design"] == plan.PREVIOUS
        and not h["selection"]
        and set(h["records"]) == set(plan.cases(True))
        and h["source"] == c.digest(Path(__file__).with_name("audit.py")),
        "Native fitting set changed",
    )
    items = {}
    linear = {k: 0.0 for k in ("energy", "torque", "force", "layers")}
    for key in plan.DEV:
        n = key.split("-")[0]
        base, z, o = [h["records"][n + "-" + v]["cases"][key] for v in plan.TRIAL]
        for k in linear:
            y = np.asarray(base[k])
            np.testing.assert_array_equal(
                y, np.asarray(raw[n + "-P2"]["cases"][key][k]).reshape(y.shape)
            )
            delta = (1.0 - plan.BASE) * np.asarray(z[k]) + plan.BASE * np.asarray(o[k]) - y
            linear[k] = max(linear[k], float(np.max(abs(delta))))
        for k, row in (("P2", base), ("qm", refs[key])):
            np.testing.assert_allclose(columns(row), columns(fields[key][k]), atol=1e-10, rtol=0.0)
        items[key] = (columns(z) - columns(refs[key]), columns(o) - columns(z))
    c.require(max(linear.values()) < 1e-7, "Native potential nonlinear")
    kept = [v for k, v in items.items() if not k.startswith("ethanol-")]
    solution = solve(list(items.values()))
    summary = {}
    for k, v in dict(base=plan.BASE, half=0.5, fit=solution["s"]).items():
        summary[k] = dict(
            all=quality(list(items.values()), v),
            scans={key: quality([item], v) for key, item in items.items()},
        )
    c.require(
        summary["fit"]["all"]["loss"] <= summary["base"]["all"]["loss"] + 1e-12,
        "Worse least squares",
    )
    doc = dict(
        design=design,
        spec=plan.SPEC,
        source=c.digest(__file__),
        prior=plan.SCORES,
        native=native,
        quantum=qc,
        linear_residual=linear,
        without_ethanol=solve(kept),
        estimates={k: solve([item]) for k, item in items.items()},
        summary=summary,
        **solution,
    )
    print(solution, doc["without_ethanol"], linear, flush=True)
    print(c.save(root / "records/fit.json", doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("design")
    p.add_argument("native")
    prepare(**vars(p.parse_args()))
