"""Audit the complete original engine artifacts before comparing to the two 92 references."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from field_response.common import require
from offsite_response import fit, static
from water_triples import metrics, registry, score
from water_triples.static import cluster

LOCK = "b71b1e0beaa76f630fb791219a438d3110fe734633915b9fb18209eb293c4552"
TABLE = "2f41d79025db08aa1401cc0fc4e155a5f163d2683f9ce36e48b02dc31c536ac5"
PRIOR = "05a741501ba1eee9366e839e3ace805fd81cf336b6b9cf8e19c9eb9003362127"
FULL = "d3a8ec0d6e79b39cf82b7409806ab925bb58c290dceeb6f85c2639f2b40dce3a"
PILOT = "bab20afc09fccfabdf1f11ba69dd6156e06150c4878b39cb71ee214d2a9ff76f"


def audit(root, work, checks):
    fit.load(root, TABLE)
    r = c.read(root / "records/native-full.json", FULL)
    pilot = c.read(root / "records/native-probe.json", PILOT)
    sig = r["signature"]
    require(
        pilot["signature"] == sig
        and r["approval"] == PILOT
        and sig["params"] == TABLE
        and sig["source"] == LOCK
        and sig["static"] == c.digest(static.__file__)
        and sig["program"] == c.digest(checks / "native_five_site.py")
        and len(r["proofs"]) == 192
        and r["minimum"] > 0
        and len(pilot["proofs"]) == 12
        and all(r["proofs"][k] == v for k, v in pilot["proofs"].items())
        and r["steps"] == r["per_frame"] == 0,
        "Invalid records",
    )
    for k, v in r["predictions"].items():
        verified = {}
        for group in static.SUBSETS:
            name = f"{k}/virtual/{group}"
            folder = work / name
            data = c.read(folder / "result.json", r["proofs"][name])
            params = c.read(folder / "input/parameters.json", data["parameters"])
            require(
                params["files"] == data["files"]
                and params["readout"] == TABLE
                and data["protocol"] == sig
                and data["errors"]["energy"] < 1.0e-5
                and data["errors"]["force"] < 1.0e-4
                and all(
                    c.digest(folder / "input" / p) == c.digest(folder / "engine" / p) == h
                    for p, h in data["files"].items()
                )
                and c.digest(folder / "engine/log.lammps") == data["output"]["log"]
                and c.digest(folder / "engine/frames.dump") == data["output"]["dump"],
                "Changed engine evidence",
            )
            verified[group] = data
        require(v["virtual"] == cluster(verified), "Changed nonadditivity")
    return r


def run(root, prior, work, checks):
    current = audit(root, work, checks)
    old = c.read(prior / "records/results.json", PRIOR)
    rows = registry.locked(prior, LOCK)
    ref, evidence = score.gather(prior, rows, LOCK, old["pilot"], old["pieces"])
    require(
        ref.tolist() == old["reference"] and evidence == old["provenance"] and old["lock"] == LOCK,
        "Changed reference",
    )
    prev = registry.predictions(prior)
    errors = {}
    for arm, results in (("base", prev), ("joint", prev), ("virtual", current)):
        pred = np.asarray(
            [
                [results["predictions"][row["key"]][arm][name] for name in metrics.OUTCOMES]
                for row in rows
            ]
        )
        errors[arm] = pred - ref
    stats = {key: metrics.summary(val) for key, val in errors.items()}
    require(all(stats[k] == old["scores"][k] for k in ("base", "joint")), "Scoring convention")
    draws = np.random.default_rng(metrics.RNG).integers(
        0, len(metrics.STEPS), size=(metrics.DRAWS, len(metrics.SEEDS), len(metrics.STEPS))
    )
    change = {
        k: metrics.difference(abs(errors["virtual"]) - abs(errors[k]), draws)
        for k in ("joint", "base")
    }
    tests = {k: metrics.decision(v, stats[k]) for k, v in change.items()}
    for tag, v in stats.items():
        print(tag, v["mae"], v["p95"])
    print(
        c.save(
            root / "records/triples.json",
            dict(
                driver=c.digest(__file__),
                native=FULL,
                prior=PRIOR,
                metrics=c.digest(metrics.__file__),
                names=list(metrics.OUTCOMES),
                scores=stats,
                differences=change,
                criteria=tests,
                passed=all(z["passed"] for z in tests.values()),
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "work", "checks"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
