"""Expand the engine check to every SHEF row a finite single point can represent."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from contact_check import decks, panel
from native_release import finite
from native_tables import schema
from nonbonded import pair_export
from nonbonded.identity import digest, read, save

EXTRA = "0f2b0076053090d20c15d2070dad834a81b5722340fad8f9439b89055d461b07"
PREVIOUS = "4d9017a4550bcdbdd32f8fe29cf5c2306b13dfaa7dbce77c1fc61c1b3198a361"


def code():
    return {p.__name__: digest(Path(p.__file__)) for p in (finite, schema, pair_export, panel)}


def build(root, base):
    if digest(root / "evidence/inertia.md") != EXTRA:
        raise ValueError("Unknown revision")
    records = list(panel.samples(base))
    selected, prior = {}, read(root / "records/decks.json", PREVIOUS)
    if len(records) != 514 or len(set(d["number"] for d in records)) != 514:
        raise ValueError("Incomplete SHEF set")
    for key, row, req in decks.cases(root):
        if {k: v for k, v in row.items() if k != "why"} != records[row["row"]]:
            raise ValueError("Modified selected row")
        selected[key] = prior["files"][key]
    if set(selected) != set(prior["files"]):
        raise ValueError("Previous selection lost")
    reasons = Counter(r["reason"] or "accepted" for r in records)
    print(reasons)
    subset = [r for r in records if not r["reason"]]
    rejected_dynamics = {}
    for r in subset:
        try:
            finite.decode(dict(r["request"], steps=1))
        except ValueError as exc:
            rejected_dynamics[r["file"]] = str(exc)
    print(Counter(rejected_dynamics.values()))
    if "158.xyz" not in rejected_dynamics:
        raise ValueError("Regression in inertia check")
    print(
        save(
            root / "records/full.json",
            dict(
                code=code(),
                protocol=EXTRA,
                earlier=PREVIOUS,
                stamps=selected,
                records=records,
                rejected_dynamics=rejected_dynamics,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    build(**vars(p.parse_args()))
