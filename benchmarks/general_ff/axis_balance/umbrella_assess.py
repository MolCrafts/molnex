"""Compare the sealed 153 forecasts with new references and replay the old controls."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import reference as ref
from axis_balance import (
    assess,
    fit,
    response_labels,
    species_labels,
    static,
    umbrella,
    umbrella_codec,
    umbrella_overlay,
)
from axis_balance import umbrella_fit as trial
from axis_balance import umbrella_qm as qm
from axis_balance.umbrella_panel import SPECIES
from field_response.common import digest, read, require, save
from recorded_sources import forecasts_match, sources_for
from three_axis import forecast
from three_axis import labels as legacy

BUILD = "5ab19a3cc140b8e091ca2f151395ef459dc7a06cd774b11e796a074ee80ae672"
PRIOR = "48e90ad0e443270338779c2f547c7c23402dd5fc6408a625d2cf149991ccad51"
METHODS = trial.METHODS


def score(values, y):
    return {k: fit.measure(values[k], y) for k in METHODS}


def stats(rows):
    return {k: fit.summary([v[k] for v in rows]) for k in METHODS}


def compare(data):
    results = stats([e for d, e in data])
    new = results["umbrella"]
    deltas = {k: np.subtract(new["mean"], results[k]["mean"]).tolist() for k in METHODS[:-1]}
    passed = (
        not (new["reversed"] + new["missing"])
        and max(deltas["original"]) < 0
        and deltas["specific"][0] < 0
    )
    # Descriptive within-species uncertainty only. Preserve both shape counts.
    rng = np.random.default_rng(153)
    totals = np.zeros((4096, 3))
    wins = np.zeros(3, dtype=int)
    for flag in (False, True):
        sample = [
            np.subtract(e["umbrella"][:3], e["specific"][:3]) for d, e in data if d == flag
        ]
        if not sample:
            continue
        mat = np.stack(sample)
        n = len(mat)
        wins += (mat < 0).sum(axis=0)
        totals += mat[rng.integers(n, size=(4096, n))].sum(axis=1)
    ci = np.quantile(totals / len(data), [0.025, 0.975], axis=0).T
    return dict(
        **results,
        delta=deltas,
        passes=passed,
        strict=passed and max(deltas["specific"]) <= 1e-10,
        vs_specific=dict(wins=wins.tolist(), interval=ci.tolist()),
    )


def confirmation(a, graphs, base, params, lock):
    sets = defaultdict(list)
    issues = []
    norms = defaultdict(list)
    stamps = {}
    for r, truth in qm.references(a.root, True):
        name = r["band"]
        pred = trial.predict(r, graphs, base, params)
        stamps[r["uid"]] = trial.signature(r, pred)
        errors = score(pred, truth)
        sets[name].append((r["distorted"], errors))
        magnitude = float(np.linalg.norm(truth[0]))
        norms[name].append(magnitude)
        if any(sum(errors[k][3:]) for k in ("specific", "umbrella")):
            xyz = np.asarray(r["x"])
            edges = xyz[1:] - xyz[0]
            _, height = mp.op.pyramidal_projection(edges)
            h = abs(float(height))
            detail = {}
            for k in ("specific", "umbrella"):
                v = pred[k][0]
                size = float(np.linalg.norm(v))
                detail[k] = dict(
                    size=size,
                    cosine=float(v @ truth[0] / (magnitude * size))
                    if size > 0 and magnitude > 0
                    else None,
                    reversed=bool(errors[k][3]),
                    missing=bool(errors[k][4]),
                )
            issues.append(
                dict(
                    uid=r["uid"],
                    reference_D=magnitude,
                    height=h,
                    distorted=r["distorted"],
                    **detail,
                )
            )
    require(
        forecasts_match(a.root / "records/lock.json", lock["predictions"], stamps),
        "Unsealed forecast or grid",
    )
    require(set(sets) == set(SPECIES), "Missing species")
    all_rows = []
    results = {}
    for name, items in sets.items():
        by_shape = {}
        for k, val in (("all", None), ("symmetric", False), ("distorted", True)):
            sub = [(d, e) for d, e in items if val is None or d == val]
            require(len(sub) == (80 if val is None else 40), "Wrong group size")
            by_shape[k] = compare(sub)
        vals = np.array(norms[name])
        results[name] = dict(
            **by_shape,
            reference_min_D=float(vals.min()),
            below_threshold=int((vals <= 0.001).sum()),
            below_005_D=int((vals <= 0.05).sum()),
        )
        row = by_shape["all"]
        all_rows.extend(e for _, e in items)
        print(
            name,
            *(np.round(row[k]["mean"], 5) for k in METHODS),
            row["umbrella"]["reversed"],
            row["umbrella"]["missing"],
            row["passes"],
            row["strict"],
            flush=True,
        )
    return results, stats(all_rows), issues


def legacy_review(history, graphs, base, params):
    protocol, rows = legacy.load(history)
    strict = read(history / "records/strict.json", assess.STRICT)
    old = read(history / "evidence/predictions.json", protocol["predictions"])["graphs"]
    sets, precise = defaultdict(list), defaultdict(list)
    with np.load(history / "evidence/points.npz", allow_pickle=False) as grids:
        for row in rows:
            uid, name = row["uid"], row["band"]
            np.testing.assert_allclose(
                static.extract(old[name]), static.extract(graphs[name]), atol=1e-10, rtol=0
            )
            points = [grids[uid + "_base_" + str(s)] for s in forecast.RADII]
            v = trial.predict(row, old, base, params, points)
            path = history / "qm" / (uid + "_base.npz")
            legacy.verify(path, row, protocol)
            with np.load(path, allow_pickle=False) as d:
                truth = (ref.DEBYE * d["dipole"], d["1.6"], d["2.0"])
            sets[name].append(score(v, truth))
            if uid in strict["files"]:
                d = read(history / "strict" / (uid + ".json"), strict["files"][uid])
                require(
                    d["uid"] == uid and d["source"] == legacy.LOCK, "Changed strict reference"
                )
                precise[name].append(score(v, (ref.DEBYE * np.array(d["dipole"]), *truth[1:])))
    require(len(sets) == len(precise) == 4, "Legacy panel incomplete")
    results = {}
    for name, items in precise.items():
        require(len(items) == 7 and len(sets[name]) == 13, "Incorrect historical size")
        # Only dipoles were recomputed at high accuracy.
        results[name] = {
            k: dict(
                n=t["n"],
                mean=t["mean"][0],
                worst=t["worst"][0],
                reversed=t["reversed"],
                missing=t["missing"],
            )
            for k, t in stats(items).items()
        }
    return dict(legacy={k: stats(v) for k, v in sets.items()}, strict_dipoles=results)


def historical(a, graphs, base, params):
    out = legacy_review(a.history, graphs, base, params)
    reference = read(a.previous / "records/assessment.json", PRIOR)
    control, static_data = fit.load(a.source, True)
    require(control == graphs, "Changed R1 source")
    dynamic = defaultdict(list)
    meta = read(a.response / "records/labels.json")
    require(
        meta["program"]
        == sources_for(a.response / "records/labels.json")(response_labels.__file__)
        and meta["source"] == response_labels.LOCK,
        "Changed 148",
    )
    for row in response_labels.load(a.response)["rows"]:
        uid = row["uid"]
        path = a.response / "qm" / (uid + "_base.npz")
        require(
            response_labels.verify(path, row) == meta["rows"][uid], "Newer reference changed"
        )
        with np.load(path, allow_pickle=False) as d:
            truth = (ref.DEBYE * d["dipole"], d["1.6"], d["2.0"])
        dynamic[row["band"]].append((row, truth))
    previous = defaultdict(list)
    for row, truth in species_labels.references(a.previous, True):
        previous[row["band"]].append((row, truth))
    for tag, source, n in (
        ("static", static_data, 12),
        ("motion", dynamic, 16),
        ("specific", previous, 32),
    ):
        out[tag] = {}
        require(set(source) == set(graphs), "Incomplete source")
        for name, items in source.items():
            require(len(items) == n, "Incorrect source size")
            values = [score(trial.predict(r, graphs, base, params), y) for r, y in items]
            out[tag][name] = stats(values)
    worst = 0.0
    for tag, cases in out.items():
        for name, observed in cases.items():
            expected = (
                reference["results"][name]["all"]
                if tag == "specific"
                else reference["history"][tag][name]
            )
            for k in ("original", "specific"):
                for field, value in observed[k].items():
                    prior = expected[k][field]
                    np.testing.assert_allclose(value, prior, atol=1e-10, rtol=0)
                    worst = max(worst, float(np.max(np.abs(np.subtract(value, prior)))))
            if name not in SPECIES:
                require(observed["umbrella"] == observed["specific"], "Changed hydride")
    return out, worst


def verify_native(a):
    records = a.root / "records"
    build = read(records / "build.json", BUILD)
    probe = read(records / "native-synthetic.json", build["check"])
    real = read(records / "native.json")
    require(
        real["lock"] == digest(records / "lock.json")
        and not real["synthetic"]
        and probe["synthetic"]
        and real["codec"] == sources_for(records / "native.json")(umbrella_codec.__file__)
        and real["header"] == digest(umbrella_overlay.HEADER)
        and real["implementation"] == digest(umbrella.__file__)
        and real["engine"] == build["binary"] == digest(a.root / "resources/lmp-umbrella")
        and all(
            real[k] == probe[k]
            for k in (
                "engine",
                "source",
                "parent",
                "program",
                "overlay",
                "header",
                "implementation",
                "codec",
                "validation",
                "totals",
            )
        ),
        "Unconfirmed native implementation",
    )
    return real["lock"]


def run(a):
    torch.set_num_threads(1)
    token = verify_native(a)
    g, base, params, lock = trial.frozen(a)
    results, aggregate, incidents = confirmation(a, g, base, params, lock)
    history, agreement = historical(a, g, base, params)
    r = a.root / "records"
    print(
        aggregate,
        "control",
        agreement,
        save(
            r / "assessment.json",
            dict(
                program=digest(__file__),
                lock=token,
                labels=digest(r / "held.json"),
                native=digest(r / "native.json"),
                build=BUILD,
                controls=PRIOR,
                control_max_error=agreement,
                fields=["dipole_D", "esp16", "esp20"],
                threshold_D=0.001,
                results=results,
                aggregate=aggregate,
                incidents=incidents,
                history=history,
                paired_draws=4096,
                seed=153,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    cli = trial.arguments(__doc__)
    cli.add_argument("history", type=Path)
    run(cli.parse_args())
