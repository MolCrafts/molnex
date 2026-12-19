"""Evaluate the locked joint readout. Reproduce old controls and score new scans once."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import torch

from bonded_profiles import (
    balanced,
    balanced_select,
    comparison,
    frozen,
    mixture,
    models,
    projection,
    scans,
    targets,
)
from bonded_profiles import physics as h
from bonded_profiles import representability as rep
from field_response.common import digest, read, require, save

PREFLIGHT = "caadbc3b4902f613e8cce9bba91eca54b7882d925b43a0d4a3eca6cd078d556a"
FRESH = "2dc599376c454c518bb2df01b5a61932b9fd3b394cc6c5663431884baceec858"
CONTROLS = {
    "spice": "aa0af3146da11f9a550a3703d8c424753e8c4f7ff12e3576dc9f414131d5c9e0",
    "scan": "b17970443c336e4578615eedaf9058f33d1956211042905ca2703ec4e9b94ef6",
}


def setup(a):
    nets, seals = comparison.setup(a)
    folder = a.experiment / "records"
    params = a.experiment / "models"
    start = read(folder / "preflight.json", PREFLIGHT)
    lock = read(folder / "lock.json", a.lock)
    table = read(params / "settings.json", lock["table"])
    require(
        start["identity"]["program"] == digest(balanced.__file__)
        and start["identity"]["plan"] == balanced.PLAN == digest(a.experiment / "evidence/spec.md")
        and start["identity"]["selection"]
        == balanced.CHOICE
        == digest(a.experiment / "evidence/selection.md")
        and lock["preflight"] == PREFLIGHT
        and lock["program"] == digest(balanced_select.__file__)
        and lock["mixture"] == digest(mixture.__file__)
        and lock["parent"] == seals["144"] == balanced.PARENT
        and lock["lj"] == digest(params / "contact.json") == digest(a.spice / "models/contact.json")
        and table == {k: lock[k] for k in ("fractions", "models", "settings")}
        and table["fractions"] == lock["development"]["selected"]["fractions"]
        and table["settings"] == nets["144"][1]
        and all(lock["candidates"][k] == v for k, v in table["models"].items()),
        "Unverified selection",
    )
    nets["152"] = (mixture.networks(params, table), table["settings"])
    return nets, seals, lock["passed"]


def enrolled(a, stack, seals):
    if a.data == "fresh":
        fresh = read(a.experiment / "records/fresh-panel.json", FRESH)
        prov = fresh["provenance"]
        require(
            frozen.historical(prov, "balanced_panel.py")
            and prov["definitions"] == frozen.PROGRAM["scans.py"]
            and prov["plan"] == balanced.PLAN
            and prov["source"] == scans.FILES[46][0] == digest(a.source)
            and fresh["counts"]["frames"] == 45728
            and len(fresh["rows"]) == 2048,
            "Changed fresh panel",
        )
        db = stack.enter_context(h5py.File(a.source, "r", rdcc_nbytes=64 * 1024**2))
        rows = fresh["rows"]
        return rows, (scans.label(db[r["uid"]], r) for r in rows), FRESH, None
    old = read(a.scan / "records" / (a.data + "-comparison.json"), CONTROLS[a.data])
    spice = a.data == "spice"
    root = a.spice if spice else a.scan
    stamp = digest(
        root
        / ("records/confirmation-target.json" if spice else "records/confirmation-targets.json")
    )
    require(
        old["targets"] == stamp
        and old["methods"] == seals
        and old["program"] == frozen.PROGRAM["comparison.py"],
        "Control inputs changed",
    )
    source = (targets.Targets if spice else scans.Scans)(root, a.source, "confirmation")
    return source.rows, (source[i] for i in range(len(source.rows))), stamp, old


def reproduce(old, result, flags, unfitted):
    require(
        old["flagged_frames"] == flags
        and old["unfitted_lj_graphs"] == unfitted
        and all(old["full"][k] == result[k] for k in ("graphs", "frames")),
        "Control coverage",
    )
    worst = 0.0
    for k in comparison.KEYS:
        expected = old["full"]["metrics"][k]
        actual = result["metrics"][k]
        for name in ("mean", "median", "p95", "worst"):
            np.testing.assert_allclose(actual[name], expected[name], atol=2e-9, rtol=0)
            worst = max(worst, float(np.max(np.abs(np.subtract(actual[name], expected[name])))))
        require(actual["worst_ids"] == expected["worst_ids"], "Different worst control")
    return worst


def score(a):
    torch.set_num_threads(1)
    output = a.experiment / "records" / (a.data + "-comparison.json")
    require(not output.exists(), "Scores already written")
    nets, seals, admitted = setup(a)
    tables = models.pair_tables(a.experiment / "models/contact.json")
    rows = []
    flags = unfitted = 0
    with ExitStack() as stack:
        records, labels, stamp, old = enrolled(a, stack, seals)
        require(
            len(records) == len({r["group"] for r in records}) == len({r["uid"] for r in records}),
            "Dependent rows",
        )
        graphs = models.graphs([r["smiles"] for r in records], a.weights, tables[0])
        for i, (row, (x, e, f), (_, g)) in enumerate(zip(records, labels, graphs, strict=True)):
            require(
                np.array_equal(row["z"], g.z) and row["frames"] == len(e), "Wrong label mapping"
            )
            flags += int((~h.label_quality(x, f)).sum())
            unfitted += int(any(not tables[2][models.vdw.NAMES[t]] for t in g.types))
            val = {"prior": comparison.errors(e, f, h.evaluate(g, x, h.prior(g)))}
            for tag, (branches, settings) in nets.items():
                c = models.predict(branches, g)
                val[tag] = comparison.errors(e, f, h.evaluate(g, x, c))
                for name in rep.PROFILES:
                    p = h.PROFILES[name]
                    v, y, _ = projection.project(
                        g, c, p, tables[1], projection.Settings(**settings[name])
                    )
                    val[tag + "-" + name] = comparison.errors(e, f, h.evaluate(v, x, y, p))
            rows.append((row["uid"], len(e), val))
            if not (i + 1) % 256:
                print(a.data, i + 1, flags, flush=True)
    require(
        sum(r[1] for r in rows) == (45728 if old is None else old["full"]["frames"]),
        "Missing frames",
    )
    methods = [*comparison.KEYS, "152", *("152-" + p for p in rep.PROFILES)]
    pairs = [("152", "144"), ("152", "140"), ("152", "prior")]
    for p in rep.PROFILES:
        pairs.extend([("152-" + p, k + "-" + p) for k in ("144", "140")])
        pairs.append(("152-" + p, "152"))
    result = comparison.summary(rows, methods, pairs)
    control_error = reproduce(old, result, flags, unfitted) if old is not None else None
    print(
        save(
            output,
            dict(
                full=result,
                fields=comparison.FIELDS,
                methods={**seals, "152": a.lock},
                program=digest(__file__),
                source=a.data,
                targets=stamp,
                development_passed=admitted,
                retrospective=old is not None,
                control=CONTROLS.get(a.data),
                control_max_error=control_error,
                flagged_frames=flags,
                unfitted_lj_graphs=unfitted,
                resamples=4096,
                seed=143,
                scoring=digest(comparison.__file__),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("spice", "scan", "joint", "experiment", "weights", "source"):
        cli.add_argument(key, type=Path)
    cli.add_argument("data", choices=(*CONTROLS, "fresh"))
    cli.add_argument("--lock", required=True)
    score(cli.parse_args())
