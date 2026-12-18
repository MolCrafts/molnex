"""Freeze the extra predictions before scoring the shared sample, keeping 92 untouched."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from allowed_response import contrast as t
from field_response import common as c
from field_response.common import require
from water_triples import metrics, score, static
from water_triples import registry as reg

LOCK = "b71b1e0beaa76f630fb791219a438d3110fe734633915b9fb18209eb293c4552"
DRIVER = "3d16655ea29713fcb8b022574b65bc67c5bda0448e698bd9962b2a4f719ec4d5"
PROBE = "a72f3915ae31f867bc6e07f66954debc3378bbc7867dfae2052449d5ac9b926a"
PARAMS = "e17375292d327635a5f6951aff0607a16714e957405089a262283af4b74aecfd"
CONTRASTS = (
    ("allowed", "joint"),
    ("allowed", "base"),
    ("separate", "joint"),
    ("cross", "joint"),
    ("allowed", "separate"),
    ("allowed", "cross"),
)


def signature(root, full):
    require(
        c.digest(reg.__file__) == "1ced6f4eea1c7af916f6701d18675dae60399683173a80d5de43e9e373d7f275"
        and c.digest(t.__file__)
        == "4684cc2dc44372bf4dda539b14db8045b34ea26499dd1699610bd2641654a60e"
        and len(full) == 64,
        "Protocol changed",
    )
    return dict(
        plan=t.signature(root),
        calibration=PARAMS,
        original=LOCK,
        analysis=c.digest(__file__),
        pilot=PROBE,
        replay=full,
        driver=DRIVER,
        comparisons=[list(v) for v in CONTRASTS],
        primary=["joint", "base"],
        endpoints=list(metrics.OUTCOMES),
    )


def read(root, parent, full):
    rows = reg.locked(parent, LOCK)
    keys = [z["key"] for z in rows]
    initial = c.read(root / "records/native-probe.json", PROBE)
    replay = c.read(root / "records/native-full.json", full)
    run = replay["signature"]
    require(
        initial["signature"] == run
        and run["params"] == PARAMS
        and run["plan"] == t.SPEC
        and run["source"] == LOCK
        and run["program"] == DRIVER
        and run["original"]["code"] == reg.DRIVER
        and run["original"]["static"] == reg.STATIC
        and replay["approval"] == PROBE
        and initial["approval"] is None
        and initial["per_frame"] == initial["steps"] == replay["per_frame"] == replay["steps"] == 0
        and all(replay["proofs"][k] == v for k, v in initial["proofs"].items())
        and all(replay["predictions"][k] == v for k, v in initial["predictions"].items())
        and len(initial["proofs"]) == 36
        and len(replay["proofs"]) == 576
        and set(replay["proofs"])
        == {f"{i}/{m}/{s}" for i in keys for m in t.NEW for s in static.SUBSETS}
        and set(replay["predictions"]) == set(keys)
        and all(set(item) == set(t.NEW) for item in replay["predictions"].values())
        and max(replay["maxima"].values()) < 5e-5
        and replay["minimum"] > 0,
        "Invalid native replay",
    )
    return rows, replay


def seal(root, parent, driver, work, full):
    require(
        not (parent / "records/results.json").exists() and c.digest(driver) == DRIVER,
        "Cannot seal after scores",
    )
    models = t.load(root, PARAMS)
    rows, run = read(root, parent, full)
    for row in rows:
        key = row["key"]
        for m, table in models.items():
            blocks = {}
            for sub in static.SUBSETS:
                rel = f"{key}/{m}/{sub}"
                folder = work / rel
                entry = c.read(folder / "result.json", run["proofs"][rel])
                inp = folder / "input"
                engine = folder / "engine"
                params = c.read(inp / "parameters.json", entry["parameters"])
                tables, xyz = static.setup(row["xyz"], table, sub)
                require(
                    entry["protocol"] == run["signature"]
                    and params["molecules"] == tables
                    and params["initial"] == xyz.tolist()
                    and params["readout"] == PARAMS
                    and entry["output"]["log"] == c.digest(engine / "log.lammps")
                    and entry["output"]["dump"] == c.digest(engine / "frames.dump")
                    and all(
                        c.digest(inp / k) == c.digest(engine / k) == v
                        for k, v in entry["files"].items()
                    ),
                    "Modified native record",
                )
                blocks[sub] = entry
            require(static.cluster(blocks) == run["predictions"][key][m], "Changed cluster summary")
    print(
        c.save(
            root / "records/lock.json",
            dict(
                signature=signature(root, full),
                rows=[r["key"] for r in rows],
                labels=False,
                count=len(run["proofs"]),
            ),
        )
    )


def compare(y, v):
    require(
        set(v) == {"base", "joint", *t.NEW}
        and all(m.shape == y.shape == (48, 2) for m in v.values()),
        "Unpaired arity",
    )
    errors = {k: m - y for k, m in v.items()}
    stats = {k: metrics.summary(e) for k, e in errors.items()}
    rng = np.random.default_rng(metrics.RNG)
    draws = rng.integers(
        0, len(metrics.STEPS), size=(metrics.DRAWS, len(metrics.SEEDS), len(metrics.STEPS))
    )
    contrasts = {
        a + "-" + b: metrics.difference(abs(errors[a]) - abs(errors[b]), draws)
        for a, b in CONTRASTS
    }
    gates = {b: metrics.decision(contrasts["allowed-" + b], stats[b]) for b in ("joint", "base")}
    # The two marginal effects include both levels of the other switch.
    joint, separate, cross, allowed = [abs(errors[k]) for k in t.ALL]
    masked = 0.5 * ((separate - joint) + (allowed - cross))
    no_diag = 0.5 * ((cross - joint) + (allowed - separate))
    np.testing.assert_allclose(masked + no_diag, allowed - joint, rtol=0, atol=1e-11)
    factors = {
        key: metrics.difference(z, draws)
        for key, z in (
            ("exclude", masked),
            ("off_diagonal", no_diag),
            ("interaction", allowed - cross - separate + joint),
        )
    }
    return dict(
        scores=stats,
        contrasts=contrasts,
        gates=gates,
        passed=all(m["passed"] for m in gates.values()),
        factors=factors,
        names=list(metrics.OUTCOMES),
        units="kcal/mol",
    )


def grade(root, parent, pin, reference):
    sealed = c.read(root / "records/lock.json", pin)
    full = sealed["signature"]["replay"]
    require(
        len(pin) == len(reference) == 64
        and sealed["signature"] == signature(root, full)
        and sealed["count"] == 576
        and not sealed["labels"],
        "Not the predeclared prediction",
    )
    rows, replay = read(root, parent, full)
    old = c.read(parent / "records/results.json", reference)
    require(
        old["lock"] == LOCK and [r["key"] for r in rows] == sealed["rows"], "Reference mismatch"
    )
    y, audit = score.gather(parent, rows, LOCK, old["pilot"], old["pieces"])
    require(y.tolist() == old["reference"] and audit == old["provenance"], "Changed 92 evidence")
    v = {}
    for pred, keys in (
        (reg.predictions(parent)["predictions"], ("base", "joint")),
        (replay["predictions"], t.NEW),
    ):
        for k in keys:
            v[k] = np.array([[pred[r["key"]][k][name] for name in metrics.OUTCOMES] for r in rows])
    result = compare(y, v)
    require(
        all(result["scores"][k] == old["scores"][k] for k in ("joint", "base")),
        "Different endpoint definition",
    )
    print(result["gates"])
    for k, m in result["scores"].items():
        print(k, m["mae"])
    print(c.save(root / "records/results.json", dict(lock=pin, original=reference, **result)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    cmd = parser.add_subparsers(dest="command", required=True)
    freeze = cmd.add_parser("seal")
    freeze.add_argument("driver", type=Path)
    freeze.add_argument("work", type=Path)
    freeze.add_argument("full")
    evaluate = cmd.add_parser("grade")
    evaluate.add_argument("pin")
    evaluate.add_argument("reference")
    options = vars(parser.parse_args())
    action = options.pop("command")
    (seal if action == "seal" else grade)(**options)
