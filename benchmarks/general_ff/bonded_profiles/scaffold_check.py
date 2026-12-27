"""Check MolPy grouping across every frozen valence panel without opening labels."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from bonded_profiles import frozen
from chemistry import group_key, mapped_mol, numbers
from field_response.common import digest, read, require, save

SOURCE = {
    "spice": "cc683641ee9053b2374c7ae40e78e8f1b1878f5f82cd91cb0d59bc9a8d7cf986",
    "scan42": frozen.SCAN_PANELS[42],
    "scan46": frozen.SCAN_PANELS[46],
    "extra152": "2dc599376c454c518bb2df01b5a61932b9fd3b394cc6c5663431884baceec858",
    "extra156": "fa02ef4ba4a0e031fcd922fdc93ac1645b463548c9b6b06d506333f56e63bbe3",
}


def panels(spice, scan, pilot, experiment):
    for name, folder, filename in (
        ("spice", spice, "census.json"),
        ("scan42", scan, "scans-42.json"),
        ("scan46", scan, "scans-46.json"),
    ):
        record = read(folder / "records" / filename, SOURCE[name])
        for split, rows in record["records"].items():
            yield name + "/" + split, rows
    base = read(pilot / "records/fresh-panel.json", SOURCE["extra152"])
    yield "152/scan", base["rows"]
    final = read(experiment / "records/fresh-panel.json", SOURCE["extra156"])
    for kind in ("spice", "scan"):
        yield "156/" + kind, final[kind]["rows"]


def groups(panels):
    """Keep the original identities. Flag every member of a merged group."""
    sizes = Counter()
    assigned = defaultdict(list)
    seen = set()
    stream = hashlib.sha256()
    for split, rows in panels:
        for row in rows:
            group = row["group"]
            require(group not in seen, "Duplicate historical scaffold")
            seen.add(group)
            mol = mapped_mol(row["smiles"])
            edges = sorted(sorted(p) for p in mol.topology().bonds().tolist())
            require(
                numbers(mol) == row["z"] and edges == sorted(sorted(p) for p in row["bonds"]),
                "Changed atom order or connectivity " + row["uid"],
            )
            native = group_key(mol)
            entry = dict(panel=split, uid=row["uid"], historical=group)
            assigned[native].append(entry)
            stream.update(f"{split}\t{row['uid']}\t{group}\t{native}\n".encode("utf-8"))
            sizes[split] += 1
    merged = {key: members for key, members in assigned.items() if len(members) > 1}
    excluded = Counter(r["panel"] for members in merged.values() for r in members)
    return dict(
        count=sum(sizes.values()),
        original=len(seen),
        native=len(assigned),
        panels=sizes,
        merged=merged,
        excluded=excluded,
        distinct=sizes - excluded,
        sequence=stream.hexdigest(),
    )


def run(args):
    report = groups(panels(args.spice, args.scan, args.pilot, args.experiment))
    require(report["count"] == 28889, "Incomplete registration")
    print(report["panels"], report["native"], len(report["merged"]), report["excluded"])
    print(
        save(
            args.out,
            dict(
                program=digest(__file__),
                inputs=SOURCE,
                preprocessing=frozen.native(),
                **report,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("spice", "scan", "pilot", "experiment", "out"):
        parser.add_argument(field, type=Path)
    run(parser.parse_args())
