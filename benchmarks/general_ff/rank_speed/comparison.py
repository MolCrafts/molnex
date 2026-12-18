"""Re-read the two 48 timing series without pooling any timings from the interrupted round."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save
from rank_speed import audit, series

ROUNDS = (
    "a2fa8b4b0d4182f85757ecad92354b3d1bf42721534f3e5156fa33327d2249c2",
    "e02b9cca557f7e4fb4bba553a853ded4d386982ddeda78aa22de8b5f6478803e",
)


def compare(root, store):
    tables = []
    for i, token in enumerate(ROUNDS, 1):
        tag = f"time{i}"
        report = read(root / "evidence" / (tag + ".json"), token)
        src = store / tag
        index = read(src / "index.json", report["index"])
        records = index["records"]
        if (
            len(records) != 24
            or report["audit"] != digest(Path(audit.__file__))
            or report["series"] != digest(Path(series.__file__))
            or report["passed"] != (i == 2)
        ):
            raise ValueError("Unrecognized experiment")
        table = {}
        for name, r in records.items():
            if not r["passed"]:
                if i != 1 or name != "r2-P-1137-np4-36-gear":
                    raise ValueError("Unexpected failure")
                continue
            folder = src / name
            files = dict(r["inputs"], **{"frames.dump": r["dump"], "log.lammps": r["log"]})
            if any(digest(folder / f) != sig for f, sig in files.items()):
                raise ValueError("Changed output")
            values = audit.readout(folder, r["trial"])
            if values[2]["cpu"] != report["records"][name]["cpu"]:
                raise ValueError("Changed statistics")
            table[name] = (r, values)
        tables.append(table)
    a, b = tables
    common = sorted(set(a) & set(b))
    if len(a) != 23 or len(b) != 24 or len(common) != 21:
        raise ValueError("Changed coverage")
    overlap = {}
    for name in common:
        (x, v), (y, w) = a[name], b[name]
        if x["inputs"] != y["inputs"] or x["trial"] != y["trial"]:
            raise ValueError("Different trial")
        check = audit.comparison(v, w)
        if not check["passed"]:
            raise ValueError("Failed replay")
        overlap[name] = dict(
            inputs=x["inputs"],
            equal_dump=x["dump"] == y["dump"],
            errors=check["errors"],
            thermo=float(np.max(np.abs(v[1] - w[1]))),
        )
    print(
        len(common),
        sum(t["equal_dump"] for t in overlap.values()),
        max(max(t["errors"].values()) for t in overlap.values()),
        max(t["thermo"] for t in overlap.values()),
    )
    print(
        save(
            root / "evidence/comparison.json",
            dict(rounds=ROUNDS, records=overlap, source=digest(Path(__file__))),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("store", type=Path)
    compare(**vars(p.parse_args()))
