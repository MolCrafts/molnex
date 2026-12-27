"""Select neutral calibration geometries from the sealed DES fit split before DFT checks."""

from __future__ import annotations

import argparse
from pathlib import Path

from nonbonded.identity import digest, read, save
from nonbonded.packing import MANIFEST
from nonbonded.sources import groups, inventory


def prepare(root, base):
    expected = (3621, 1021, 607, 1067, 1798, 171, 137)
    _, cat = inventory(base)
    fit = set(read(base / "cache/fitting.json", MANIFEST)["records"])
    rows = {}
    for m, x, y in groups(base, "des", choose={"fit"}, labels=True):
        if m["record"] not in expected:
            continue
        if m["pair"] not in fit:
            raise ValueError("Not in the DES training data")
        a, b = [cat[m[k]] for k in ("left", "right")]
        if a["net"] or b["net"]:
            raise ValueError("Neutral only")
        for j, i in enumerate([0, len(x) // 2, -1]):
            rows[m["record"], j] = dict(
                z=a["z"] + b["z"],
                n=len(a["z"]),
                x=x[i].tolist(),
                net=0,
                source=m["record"],
                pair=m["pair"],
                row=i % len(x),
                ref=float(y["total"][i]),
            )
    data = dict(
        records=[rows[k, j] for j in range(3) for k in expected],
        program=digest(Path(__file__)),
        source=MANIFEST,
    )
    print(save(root / "records/pilot.json", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    prepare(a.root, a.base)
