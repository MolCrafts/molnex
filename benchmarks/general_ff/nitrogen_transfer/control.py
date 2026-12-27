"""Repeat the exceptional pair with an independent integration and no density fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

from field_response import common as c
from nitrogen_transfer import labels
from three_axis import strict

SOURCE = "47748ef0cc7d2173b436c6d7f1bad71c1616d0a867cb9bbf383222867e8c757a"
DESIGN = "121f620f3b583c4cd34c975dde466f6672e9adfbb959633bc567949cab0b75c3"
SOLVER = "e0377fd42e20568a200e9b1d17dcfff72077eba95f5e637e6ba7d0b1b7fdfb7f"


def inputs(root):
    c.require(
        c.digest(root / "evidence/CONTROL.md")
        == c.digest(Path(__file__).with_name("CONTROL.md"))
        == DESIGN
        and c.digest(strict.__file__) == SOLVER,
        "Unsealed diagnostic",
    )
    info = c.read(root / "records/results.json", SOURCE)
    c.require(
        info["lock"] == labels.PREDICTIONS and len(info["observations"]) == 98, "Panel changed"
    )
    _, rows = labels.load(root)
    bad = [
        d["parent"]
        for d in info["observations"]
        if d["reversal"] and d["reversal"][1][0] > d["reversal"][0][0]
    ]
    cases = {r["view"]: r for r in rows if r["parent"] in bad}
    c.require(len(bad) == 1 and set(cases) == {"original", "inverted"}, "Unexpected exceptions")
    return info, rows, cases


def run(root, view):
    _, _, cases = inputs(root)
    row = cases[view]
    print("Starting", view, len(row["z"]), flush=True)
    result = strict.solve(row)
    # The reused numerical worker has its own study metadata. Preserve only
    # intrinsic quantities, then identify this study and the exact worker.
    d = {k: result[k] for k in ("energy", "dipole", "electron_error", "version", "seconds")}
    c.require(
        result["uid"] == row["uid"] and result["program"] == SOLVER and d["version"] == "2.15.1",
        "Bad solver",
    )
    d.update(source=SOURCE, plan=DESIGN, worker=SOLVER, program=c.digest(__file__), uid=row["uid"])
    print("Finished", view, d["seconds"], c.save(root / "strict" / (view + ".json"), d))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("view", choices=["original", "inverted"])
    args = p.parse_args()
    run(args.root, args.view)
