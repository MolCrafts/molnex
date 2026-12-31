"""Conditional training sensitivity with changed pair set, then changed feature transform."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from geometry_audit import panel as qa
from medium_contacts import panel
from nonbonded.identity import digest, read, save
from split_readout import (
    assemble,
    features,
    fit,
    labels,
    linear,
    metrics,
    pilot,
    predict,
    revisit,
    score,
)
from split_readout import kernel as k
from split_readout.kernel import checked

GEOMETRY = "159a6031194557b078c0ef2ceb2c3a21fff3f717a245daffa5bbbfbf65a883d6"
LOCK = "6e356ca41ccc7203109cc06823e2e1a9cc6b2774f252fd64e1c3bea563d9e81e"
WEIGHTS = "4574e93090d291401d86bf0cfabc9035f9a33ddf6c24a3ac80bf18db09a6b40d"
TRAIN = "83bdfb87bed70e2eb4273a822f2b0c9060a3e50933e8d3ed9e4e97c3b076b3ef"
CONFIRM = "a7009a07401f9653e6203edac2fd956a8b94a1f656e9e898ab24839c84f2d542"
RELEASE = {
    "dev": "00ec5016b7a3c5036a047bfad30cdfabc00fed5dfad5ee72b391278e16458fc5",
    "confirm": "23c73d6a8b4cb59caee56dda517359f541a5eaaeccdd07c0b4c49df07285b91d",
}


def inclusion(d, y, qa):
    retired = list(qa["quarantine"])
    checked(
        retired and all(qa["records"][name]["split"] == "fit" for name in retired),
        "Do not alter validation",
    )
    excluded = np.isin(d["ids"], retired)
    sites = np.repeat(excluded, d["count"])
    affected = np.any(np.isin(d["names"], retired), axis=1)
    checked(
        set(d["indices"][affected].tolist())
        == {i for names in qa["quarantine"].values() for i in names},
        "Different source",
    )
    rows = np.repeat(affected, 3)
    np.testing.assert_array_equal(rows, sites[d["slices"][:, 0]] | sites[d["slices"][:, 2]])
    active = ~rows[y["indices"]]
    checked(
        not np.any(rows & d["dev"])
        and not np.any(sites & d["site_dev"])
        and np.all(np.diff(active.reshape(-1, 3), axis=1) == 0),
        "Graph split error",
    )
    return (
        active,
        sites,
        dict(
            retired=retired,
            removed_pairs=int(affected.sum()),
            removed_frames=int(rows.sum()),
            removed_sites=int(sites.sum()),
            used_graphs=int(
                (~d["site_dev"][np.r_[0, np.cumsum(d["count"])[:-1]]] & ~excluded).sum()
            ),
            used_frames=int(active.sum()),
        ),
    )


def dense(d, site, select):
    x = np.concatenate(list(features.blocks(d, site, select)))
    checked(x.shape == (len(select), 4, k.FEATURES) and np.isfinite(x).all(), "Wrong matrix")
    return x


def fit_all(a, qa_record):
    old, projection, _ = fit.load(a.history, WEIGHTS, controls=True)
    d = pilot.load(a.history)
    data = labels.load(a.history, "fit", TRAIN)
    book = assemble.load(a.history, fit.DESIGN)
    for key in projection:
        np.testing.assert_array_equal(projection[key], book[key])
    fit.validate_pose_labels(d, data, "fit")
    selected, removed, audit = inclusion(d, data, qa_record)
    idx = data["indices"]
    y = fit.stack(d, data)
    x = book["x"][idx]
    repeated, _ = linear.solve(x, y)
    maximum = float(abs(repeated - old).max())
    checked(maximum < 1.0e-9, "Not the original fit")
    print("replayed", maximum, audit)
    # Remove *all* sites of retired graphs before computing environmental directions.
    proj, z = features.descriptors(dict(d, site_dev=d["site_dev"] | removed))
    initial = linear.baseline(d)[idx][selected]
    train = idx[selected]
    xt = dense(d, z, train)
    ix = np.arange(0, len(train), 197)
    parity = features.compare(d, z, train[ix], xt[ix])
    solutions = {}
    tests = {}
    for name, design in (("fixed", x[selected]), ("filtered", xt)):
        t = perf_counter()
        w, num = linear.solve(design, y[selected])
        seconds = perf_counter() - t
        _, _, err = linear.predict(design, w, initial)
        null = linear.null_test(design, w, initial)
        tests[name] = dict(milliseconds=1.0e3 * seconds, numeric=num, identity=err, null=null)
        solutions[name] = w
    return (
        old,
        solutions,
        proj,
        dense(d, z, np.flatnonzero(d["dev"])),
        dict(selection=audit, replay=maximum, parity=parity, tests=tests),
    )


def evaluate(a, phase, old, solutions, proj, dev):
    prior, ids, meta = predict.sealed(a.history, LOCK, phase)
    before, base_x, original = predict.read_data(a.history, phase)
    checked(meta["weights"] == WEIGHTS, "Wrong model")
    for name in ids:
        np.testing.assert_array_equal(ids[name], original[name])
    test, _ = metrics.predictions(before, base_x, old)
    for name in test:
        np.testing.assert_allclose(test[name], prior[name], rtol=0, atol=1.0e-9)
    if phase == "confirm":
        doc = panel.inputs(a.contacts)
        rows = panel.selected(doc, phase, 384)
        _, site, offsets, _ = revisit.sitebook(
            rows, doc, a.large, a.static, a.joint, a.weights, proj
        )
        np.testing.assert_array_equal(
            np.repeat([[*offsets[r["left"]], *offsets[r["right"]]] for _, r in rows], 3, axis=0),
            before["slices"],
        )
        matrix = dense(before, site, np.arange(1152))
    else:
        matrix = dev
    target, j, token = score.targets(
        a.history,
        a.previous,
        a.forces,
        a.joint,
        phase,
        ids,
        LOCK,
        CONFIRM if phase == "confirm" else None,
    )
    reference = read(a.history / "eval" / (phase + ".json"), RELEASE[phase])
    checked(reference["labels"] == token and reference["lock"] == LOCK, "Changed historical scores")
    for label, err in metrics.errors(prior, target, j).items():
        np.testing.assert_allclose(
            metrics.summary(err)["mae"],
            reference["groups"]["all"]["metrics"][label]["mae"],
            rtol=0,
            atol=1.0e-10,
        )
    result = {}
    for label, w in solutions.items():
        pred, err = metrics.predictions(before, base_x if label == "fixed" else matrix, w)
        outcome = metrics.describe(pred, target, j, ids["names"], ids["category"], ids["face"])
        movement = {
            key: metrics.summary(pred[key] - prior[key]) for key in ("j88", "rp88", "s88", "p88")
        }
        result[label] = dict(**outcome, identity=err, change=movement)
        print(
            phase,
            label,
            outcome["component_check"],
            *[outcome["groups"]["all"]["metrics"][k]["mae"] for k in movement],
        )
    return result


def main(a):
    checked(digest(a.root / "evidence/spec.md") == qa.SPEC, "Changed spec")
    geometry = read(a.root / "records/geometry.json", GEOMETRY)
    out = a.root / "records/sensitivity.json"
    parameters = a.root / "records/coefficients.npz"
    checked(not out.exists() and not parameters.exists(), "Existing solution")
    old, solutions, proj, dev, audit = fit_all(a, geometry)
    evaluations = {p: evaluate(a, p, old, solutions, proj, dev) for p in ("dev", "confirm")}
    np.savez(parameters, **solutions, **proj)
    print(
        save(
            out,
            dict(
                spec=qa.SPEC,
                geometry=GEOMETRY,
                history=LOCK,
                scores=RELEASE,
                fit=audit,
                results=evaluations,
                weights=digest(parameters),
                source=digest(__file__),
                upstream_frozen=True,
                deploy=False,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "root",
        "history",
        "contacts",
        "static",
        "large",
        "joint",
        "previous",
        "forces",
        "weights",
    ):
        p.add_argument(name, type=Path)
    torch.set_num_threads(1)
    main(p.parse_args())
