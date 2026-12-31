"""Check the three independent calculator probes and bound CPU work."""

from __future__ import annotations

import argparse
from pathlib import Path

from deformation_check import labels
from field_response import common as c


def approve(root):
    info, rows = labels.load(root)
    samples = labels.samples(rows, info)
    records = {
        r["uid"]: labels.verify(root / "qm" / (r["uid"] + "_base.npz"), r, info) for r in samples
    }
    seconds = [a["elapsed"] for a in records.values()]
    ok = (
        len(records) == 3
        and {r["net"] for r in samples} == {-1, 0, 1}
        and max(seconds) < 1800
        and min(seconds) > 0.0
        and all(r["electrons_error"] < 1.0e-6 for r in records.values())
    )
    c.require(ok, "Recheck convergence and cost")
    print(seconds)
    return dict(
        source=labels.PREDICTIONS,
        program=c.digest(labels.__file__),
        calibration=c.digest(__file__),
        count=len(records),
        good=ok,
        subset=records,
        remaining=len(rows) - len(records),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(c.save(a.root / "records/pilot.json", approve(a.root)))
