"""Audit the complete analytical panel and publish only native values backed by actual runs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from contact_check import story
from native_rank import contact
from nonbonded.identity import digest, read, save

GAS = "889dd7ff6eae028340851af26f70d305ce944aeaf72ac63b3b460fa9d59d39f4"
SWITCH = "1462952ca27913246272712043c10d6c90590058db23cf9f202e5db39aee7bc0"


def make(root, contacts, release, out):
    ordered, _ = story.rows(release, contacts)
    diagnostics = read(root / "evidence/shef.json", contact.STUDY)
    evidence = read(root / "evidence/series3.json", GAS)
    windows = read(root / "evidence/window.json", SWITCH)
    if evidence["index"] != windows["after"] or windows["check"] != GAS:
        raise ValueError("Unexpected native statements")
    path = root / "records/shef.npz"
    if digest(path) != diagnostics["arrays"]:
        raise ValueError("Changed reference")
    with np.load(path) as a:
        data = {k: a[k] for k in a.files}
    rows = []
    for i, case in enumerate(ordered):
        if data["number"][i] != case["number"] or data["total"][i] != case["total"]:
            raise ValueError("Different alignment")
        record = {
            k: case[k]
            for k in (
                "number",
                "label",
                "donor",
                "acceptor",
                "seen",
                "nearest",
                "farthest",
                "total",
                "coulomb",
                "s27",
                "p27",
                "ff",
                "pol",
            )
        }
        for field, value in record.items():
            if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
                raise ValueError(("Unsafe CSV", field))
        record.update(
            graph_diameter=int(data["diameter"][i]), native_eligible=int(data["representable"][i])
        )
        for rank in range(3):
            for k in "abc":
                record[k + str(rank)] = float(data[k + str(rank)][i])
            for k in "bc":
                record[k + str(rank) + "_static"] = (
                    record[k + str(rank)] + data["rep"][i] + data["disp"][i]
                )
            for k in contact.MODES:
                kind = k + str(rank)
                trial = windows["rows"].get(str(case["number"]) + "-" + kind)
                if (trial is not None) != bool(record["native_eligible"]):
                    raise ValueError("Missing trial")
                record["lmp_" + kind] = trial["gas"] if trial else None
                record["default_" + kind] = trial["default"] if trial else None
        rows.append(record)
    groups = {}
    for name, subset in (
        ("all", rows),
        ("common", [r for r in rows if r["pol"] is not None]),
        ("native", [r for r in rows if r["native_eligible"]]),
        ("joint", [r for r in rows if r["native_eligible"] and r["pol"] is not None]),
    ):
        fields = ["s27", "p27", "ff", "pol", "b0_static", "b1_static", "b2_static"] + [
            "lmp_" + k + str(i) for k in "sp" for i in range(3)
        ]
        stats = {}
        for k in fields:
            if any(v[k] is None for v in subset):
                continue
            difference = np.array([v[k] - v["total"] for v in subset])
            stats[k] = dict(
                mae=float(np.mean(abs(difference))),
                bias=float(np.mean(difference)),
                n=len(subset),
                sign=sum(int(v[k] >= 0) for v in subset),
            )
        groups[name] = stats
        print(name, len(subset), {k: round(v["mae"], 4) for k, v in stats.items()})
    if [x["s27"]["n"] for x in groups.values()] != [514, 296, 68, 32]:
        raise ValueError("Unexpected coverage")
    for key, stats in groups["native"].items():
        if (
            key.startswith("lmp_")
            and abs(stats["mae"] - evidence["stats"]["all"][key[4:]]["mae"]) > 1e-10
        ):
            raise ValueError(key)
    with out.open("x", encoding="utf-8-sig", newline="") as stream:
        write = csv.DictWriter(stream, fieldnames=rows[0])
        write.writeheader()
        write.writerows(rows)
    print(
        save(
            root / "evidence/summary.json",
            dict(
                program=digest(Path(__file__)),
                native=GAS,
                window=SWITCH,
                panel=contact.STUDY,
                csv=digest(out),
                groups=groups,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "contacts", "release", "out"):
        p.add_argument(n, type=Path)
    make(**vars(p.parse_args()))
