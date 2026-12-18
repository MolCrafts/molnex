"""Make a self-contained viewer from the signed confirmation file only."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

from directional_release.attach55 import digest, read
from directional_release.inputs import RESULTS

HERE = Path(__file__).resolve().parent


def produce(source, dest):
    record = read(source / "report.json", RESULTS)
    path = source / "energies.csv"
    if digest(path) != record["csv"]:
        raise ValueError("Changed report")
    with path.open() as f:
        csvrows = list(csv.DictReader(f))
    numbers = ("angle", "distance", "quantum", "p2", "element_4", "ff26")
    rows = []
    cases = []
    for r in csvrows:
        data = {k: float(r[k]) for k in numbers}
        if not all(math.isfinite(v) for v in data.values()):
            raise ValueError("Missing confirmation value")
        q = data["quantum"]
        rows.append(dict(key=r["key"], grid=r["grid"], **data))
        if q * data["element_4"] < 0 and r["grid"] != "stencil":
            cases.append(r)
    if (
        len(rows) != 624
        or Counter(t["grid"] for t in cases) != {"old": 7, "new": 31}
        or set(t["key"] for t in rows) != set(record["ids"])
    ):
        raise ValueError("Incomplete sign breakdown")
    dest.mkdir()
    with (dest / "sign-errors.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csvrows[0]))
        w.writeheader()
        w.writerows(cases)
    html = (HERE / "viewer.html.in").read_text().replace("@@SHA@@", record["csv"])
    data = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = html.replace("@@SCRIPT@@", (HERE / "viewer.js").read_text()).replace("@@DATA@@", data)
    target = dest / "general-ff-55.html"
    target.write_text(page)
    print(digest(target))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    produce(**vars(p.parse_args()))
