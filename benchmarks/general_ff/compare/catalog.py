"""Build a label-free input catalog for the two official implementations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spherical import SITES

from medium.validate_reference import checked, digest, read
from production.assessment import cases
from production.panel_tables import inventory

REFERENCES = "0abfecd35651951d128896f9a75dfa6b15785286f5383f953ecaf8cd418f308a"
SCORES = "4231c03e3ef4ac3f26a9e730f1d1e01196c1bf7aca1d60ae5aa170a0a48ad009"


def args():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "run", "conditioned", "route", "challenge", "contacts"):
        p.add_argument(k, type=Path)
    return p


def panel(a):
    checked(a.run / "cpu/references.json", REFERENCES)
    checked(a.run / "analysis/records.json", SCORES)
    books, _ = inventory(a.run, a.conditioned, a.route, a.challenge)
    return cases(books, a.run, a.conditioned, False)


def catalog(a):
    items = {}
    for name, _, _, row, key, x, _, _ in panel(a):
        uid = row["uid"]
        base = dict(smiles=row["smiles"], net=row["net"], z=row["z"], bonds=row["graph"]["pairs"])
        if uid not in items:
            items[uid] = dict(**base, frames={})
        o = items[uid]
        fid = name + "/" + key
        if any(o[k] != v for k, v in base.items()) or fid in o["frames"]:
            raise ValueError(f"Changed graph in {fid}")
        o["frames"][fid] = x
    if len(items) != 2864 or sum(len(o["frames"]) for o in items.values()) != 3248:
        raise ValueError("Different graph inventory")
    source = read(checked(a.contacts / "analysis/sites.json", SITES))["tables"]
    for family, group in source.items():
        for mol, info in group.items():
            uid = family + "/" + mol
            if uid in items:
                raise ValueError(uid)
            items[uid] = dict(frames={}, **{k: info[k] for k in ("z", "net", "smiles", "bonds")})
    if len(items) != 3210:
        raise ValueError("Unexpected number of templates")
    return items


if __name__ == "__main__":
    options = args().parse_args()
    data = catalog(options)
    path = options.root / "records/catalog.json"
    path.write_text(json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False))
    print(len(data), digest(path))
