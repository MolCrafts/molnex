"""Recover all five SAPT components for the three matched mixed-box pairs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from splinter_prepare import KINDS, TEMPLATES, digest, fields, load, records, save

MATCHED = {476: ("CCO", "CCO", 164), 508: ("CCO", "CCxdOXyOmY", 160), 562: ("CCO", "COC", 116)}
ARCHIVE = "3f7937bcb0b91266ab46587f580d0edca3080227e51b481a6f2817b2797c6657"


def subset(root, archive):
    folder = root / "source"
    audit = load(folder / "archive-3.json")
    templates = load(folder / "templates.json", TEMPLATES)["monomers"]
    if audit["source"] != ARCHIVE or digest(archive) != ARCHIVE:
        raise ValueError("Wrong Splinter v1 file")
    book = {}
    for k, (a, b, n) in MATCHED.items():
        row = audit["blocks"][k]
        if (
            row["pair"] != f"{a}_{b}"
            or row["n"] != n
            or digest(folder / f"blocks/{k}.npz") != row["sha256"]
        ):
            raise ValueError("Unexpected monomer pair")
        book[row["pair"]] = []
    for idx, (pair, kind, name, raw, prefix) in enumerate(records(archive, Counter())):
        if pair not in book:
            continue
        if prefix != "dimerpairs":
            raise ValueError("Unexpected archive")
        charge, symbols, xyz, aug, jun, error = fields(name, raw)
        head = raw.splitlines()[1].split(b",")
        components = list(map(float, head[4:24]))
        if not np.isfinite(components).all() or error > 1e-7:
            raise ValueError("Component discrepancy")
        book[pair].append(
            (
                idx,
                name,
                KINDS.index(kind),
                np.array(xyz).reshape(-1, 3),
                [x.decode() for x in symbols],
                charge,
                aug,
                jun,
                components,
            )
        )
    meta = {
        "source": ARCHIVE,
        "layout": ["jun", "jun_scaled", "aug", "aug_scaled"],
        "columns": ["total", "electrostatic", "exchange", "induction", "dispersion"],
        "blocks": {},
    }
    for k, (a, b, n) in MATCHED.items():
        u = templates["prot"][a]
        v = templates["lig"][b]
        expected = u["symbols"] + v["symbols"]
        group = book[f"{a}_{b}"]
        if len(group) != n:
            raise ValueError("Unexpected geometry count")
        with np.load(folder / f"blocks/{k}.npz") as ref:
            for j, (idx, name, kind, x, symbols, charge, aug, jun, _) in enumerate(group):
                if (
                    symbols != expected
                    or charge != (u["net"], v["net"], len(u["z"]))
                    or name != ref["names"][j].decode()
                ):
                    raise ValueError("Identity or symbol mismatch")
                np.testing.assert_array_equal(ref["coords"][j], x)
                np.testing.assert_array_equal(ref["meta"][j], [idx, kind, aug, jun])
        meta["blocks"][str(k)] = [s[-1] for s in group]
        print(k, n, flush=True)
    save(meta, folder / "components.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    subset(args.root, args.archive)
