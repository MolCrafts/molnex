"""Compare frozen contact predictions by held-out monomer, approach and distance."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bonded_profiles import contact_fit as fit
from bonded_profiles import contact_labels as labels
from bonded_profiles import contact_panel as panel
from field_response.common import digest, read, require, save


def summary(rows, old, new, y):
    results = {}
    for name, pred in (("original", old), ("trial", new)):
        info = fit.metrics(pred, y)
        i = int(np.argmax(abs(pred - y)))
        results[name] = dict(
            **info,
            worst_id=rows[i]["uid"],
            reference=float(y[i]),
            estimate=float(pred[i]),
            sign_errors=int((pred * y < 0).sum()),
        )
    change = abs(new - y) - abs(old - y)
    return dict(
        **results,
        mae_change=float(change.mean()),
        score_change=float(np.mean(change / fit.scale(y))),
        wins=int((change < 0).sum()),
        losses=int((change > 0).sum()),
    )


def report(rows, old, new, y, profile):
    require(len(rows) == 64 and all(np.isfinite(x).all() for x in (old, new, y)), "Incorrect group")
    subsets = {}
    for name, keys in (
        ("target", [r["target"] for r in rows]),
        ("probe", [r["probe"] for r in rows]),
        ("arm", [r["arm"] for r in rows]),
        ("scale", [r["scale"] for r in rows]),
        ("pair", [r["pair"] for r in rows]),
        ("energy", ["above5" if v > 5 else "up_to5" for v in y]),
    ):
        group = {}
        for key in sorted(set(keys)):
            index = np.array([v == key for v in keys], bool)
            selected = [r for r, keep in zip(rows, index, strict=True) if keep]
            group[str(key)] = summary(selected, old[index], new[index], y[index])
        subsets[name] = group
    require(
        len(subsets["target"]) == 2
        and len(subsets["pair"]) == 8
        and all(t["trial"]["n"] == 8 for t in subsets["pair"].values()),
        "Dependent panel",
    )
    a, b = [fit.short(rows, p, y) for p in (old, new)]
    checks = fit.gates(a, b, 0.95)
    checks.update(
        development=profile["development_passed"],
        both_targets=all(s["score_change"] < 0 for s in subsets["target"].values()),
    )
    return dict(
        original=profile["original"],
        candidate=profile["candidate"],
        all=summary(rows, old, new, y),
        subsets=subsets,
        checks=checks,
        eligible=all(checks.values()),
        pair_wins=sum(v["score_change"] < 0 for v in subsets["pair"].values()),
    )


def checks(root, table, key):
    folder = root / "records"
    lock = read(folder / "lock.json", key)
    mols, all_rows, fixed = fit.inputs(root, table)
    selected = read(folder / "selected.json", lock["parameters"])
    require(
        labels.lock(root, labels.roster(root, True)[1]) == key
        and fit.verify_preflight(root, table, lock["preflight"]) == lock["replay"]
        and labels.type_source(lock["panel"]) == lock["types"]
        and digest(table) == lock["table"],
        "Calculation no longer matches lock",
    )
    pred, delta = fit.forecasts(mols, all_rows, fixed, selected["profiles"])
    held = [r for r in all_rows if r["split"] == "held"]
    require(
        {r["uid"]: pred[r["uid"]] for r in held} == lock["predictions"]
        and abs(delta - lock["direct_error"]) < 1e-11,
        "Forecast replay failed",
    )
    # Repeat the entire fit without using held labels. All selected values must reproduce.
    values = {r["uid"]: v["total"] for r, v in labels.references(root, False)}
    for kind in panel.SETS:
        inputs = [
            fit.Design(mols, [r for r in all_rows if r["kind"] == kind and r["split"] == s], fixed)
            for s in ("fit", "dev")
        ]
        profile, details = fit.select(*inputs, values)
        require(
            profile == selected["profiles"][kind] and details == selected["details"][kind],
            "Different fit replay",
        )
    return mols, held, fixed, selected["profiles"], lock["predictions"]


def tails(mols, held, fixed, profiles):
    values = []
    for row in held:
        if row["point"] != 3:
            continue
        x = np.asarray(profiles[row["kind"]]["x"])
        for params in (fit.ZERO, x):
            e, f = fit.direct(mols, row, fixed, params, far=1000.0)
            values.append((abs(e), np.abs(f).max()))
    require(len(values) == 96, "Missing tail samples")
    peak = np.max(values, axis=0)
    require(peak[0] < 1e-5 and peak[1] < 1e-5, "Nonzero limit")
    return dict(n=len(values), extra_A=1000, max_abs_E=float(peak[0]), max_abs_F=float(peak[1]))


def numerical(root):
    dataset = [v for held in (False, True) for _, v in labels.references(root, held)]
    parts = [p for v in dataset for p in v["parts"].values()]
    require(
        len(dataset) == 576 and len(parts) == 1728 and all(p["converged"] for p in parts),
        "Missing SCF",
    )

    def bounds(k):
        return [min(v[k] for v in dataset), max(v[k] for v in dataset)]

    return dict(
        total=len(dataset),
        scf=len(parts),
        retry=sum(p["retry"] for p in parts),
        max_number_error=max(p["number_error"] for p in parts),
        max_overlap=max(p["overlap"] for p in parts),
        cycles=max(p["cycles"] for p in parts),
        nao=bounds("nao"),
        naux=bounds("naux"),
        grid=bounds("grid"),
        seconds=sum(v["seconds"] for v in dataset),
        durations=bounds("seconds"),
    )


def assess(root, table, key):
    folder = root / "records"
    dest = folder / "comparison.json"
    require(not dest.exists(), "Already assessed")
    mols, held, fixed, profiles, pred = checks(root, table, key)
    far = tails(mols, held, fixed, profiles)
    y = {r["uid"]: v["total"] for r, v in labels.references(root, True)}
    results = {}
    for kind in panel.SETS:
        rows = [r for r in held if r["kind"] == kind]
        old, new = [
            np.asarray([pred[r["uid"]][k] for r in rows]) for k in ("original", "candidate")
        ]
        truth = np.asarray([y[r["uid"]] for r in rows])
        out = report(rows, old, new, truth, profiles[kind])
        results[kind] = out
        print(kind, out["all"], out["checks"], flush=True)
    print(
        save(
            dest,
            dict(
                program=digest(__file__),
                lock=key,
                held=digest(labels.report(root, True)),
                numerical=numerical(root),
                tail=far,
                results=results,
                eligible=[k for k, v in results.items() if v["eligible"]],
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("--lock", required=True)
    a = p.parse_args()
    assess(a.root, a.table, a.lock)
