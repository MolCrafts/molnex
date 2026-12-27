"""Validate a complete QM manifest before model release, without decoding any target file."""

from __future__ import annotations

import argparse
from pathlib import Path

from nonbonded.identity import digest, read, save
from rank_validation import panel

PLAN = "1b627c95eb9889ef9abe7bf060d4cb701ceb45843b50e05150739b2e6b0f0b43"
LIMITS = dict(net=0.002, energy=0.001, force=0.005)


def validate(meta, plan, keys):
    records = meta["records"]
    if (
        meta["design"] != panel.DESIGN
        or meta["plan"] != PLAN
        or meta["total"] != 1536
        or meta["source"] != plan["program"]
        or plan["input"] != panel.DESIGN
        or plan["limits"] != LIMITS
        or set(records) != set(keys)
        or len(records) != 512
        or len(meta["repeats"]) != 6
        or not 0 <= meta["reused"] <= 512
        or not 0.0 < meta["seconds"] <= 7200
    ):
        raise ValueError("Incomplete or changed quantum reference manifest")
    repeats = meta["repeats"]
    for r in repeats:
        if any(not 0 <= r[k] <= LIMITS[k] for k in ("energy", "force")):
            raise ValueError("Repeat disagreement")
    if meta["pilot"] != max(r["force"] for r in repeats):
        raise ValueError("Incorrect repeat envelope")
    for v in records.values():
        if (
            not 1 <= v["cycles"] <= 80
            or not 0 <= v["charge"] <= 1.0e-7
            or not 0 <= v["net"] <= LIMITS["net"]
            or not 0 <= v["restarts"] <= 3
            or not 0 <= v["peak"] <= 22 * 2**30
            or len(v["file"]) != 64
        ):
            raise ValueError("Calibration or SCF limit exceeded")
    return dict(
        peak={k: max(r[k] for r in records.values()) for k in ("cycles", "charge", "net", "peak")},
        restarts=sum(r["restarts"] for r in records.values()),
        reused=meta["reused"],
        discrepancy={k: max(r[k] for r in repeats) for k in ("energy", "force")},
        calibration=plan["discrepancy"],
        seconds=meta["seconds"],
        pairs=len(records),
        frames=meta["total"],
    )


def check(root, stamp):
    design, _ = panel.inputs(root)
    plan = read(root / "evidence/plan.json", PLAN)
    here = Path(__file__).resolve().parent
    staged = root / "src/rank_validation"
    for file, key in [("batch.py", "program"), ("quantum.py", "solver")]:
        if digest(staged / file) != plan[key] or digest(here / file) != plan[key]:
            raise ValueError("Source changed")
    if any(digest(root / ("evidence/" + s + ".json")) != plan[s] for s in ("cpu", "gpu")):
        raise ValueError("Calibration metadata mismatch")
    meta = read(root / "qm/manifest.json", stamp)
    keys = [p["key"] for p in design["records"]]
    report = validate(meta, plan, keys)
    if {p.stem for p in (root / "qm").glob("*.json")} != set(keys) | {"manifest"}:
        raise ValueError("Incorrect set of target files")
    for k in keys:
        if digest(root / "qm" / (k + ".json")) != meta["records"][k]["file"]:
            raise ValueError("Stale result")
    return dict(
        **report, manifest=stamp, plan=PLAN, design=panel.DESIGN, source=digest(Path(__file__))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    a = p.parse_args()
    report = check(a.root, a.stamp)
    print(report, save(a.root / "evidence/quality.json", report))
