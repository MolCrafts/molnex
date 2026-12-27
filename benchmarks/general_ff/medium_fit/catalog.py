"""Prepare a geometry-only transfer to the independently installed ByteFF environment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from medium_contacts import panel
from medium_fit import reference
from nonbonded.identity import digest, read, save

PARENT = "762a2d3fdc7af75aa3c541d2fdeb81f91172d7abe83776f78de1dab8733ccb78"
BASELINE = "158102e0497d306ea71e5dbd153680202c9e0da2a0e28c042fab7fc6a391ae2d"
SENTINELS = 8


def prepare(root, contacts, prior):
    d, rows, ids = reference.roster(root, contacts, "confirm")
    proof = read(root / "records/baseline-confirm.json", BASELINE)
    if (
        proof["source"] != panel.DESIGN
        or proof["indices"] != [i for i, _ in rows]
        or proof["pairs"] != [p["pair"] for i, p in rows]
    ):
        raise ValueError("Wrong confirmation order")
    src = prior / "records"
    meta = read(src / "active-official.meta.json", PARENT)
    old = read(src / "active.json", meta["catalog"])
    controls = {k: old[k] for k in sorted(old)[:SENTINELS]}
    catalog = {
        k: dict({f: d["monomers"][k][f] for f in ("smiles", "z", "key", "bonds")}, net=0, frames={})
        for k in ids
    }
    if len(catalog) != 128 or set(catalog) & set(controls):
        raise ValueError("Incorrect coverage")
    target = root / "records"
    output = target / "official-input.npz"
    if output.exists():
        raise FileExistsError(output)
    pairs = [panel.pair_data(d, i, j) for j, (i, _) in enumerate(rows)]
    np.savez(
        output,
        **{f"x{j}": row["x"] for j, row in enumerate(pairs)},
        keys=np.array([r["key"] for r in pairs]),
        names=np.array([[r["left"], r["right"]] for r in pairs]),
        nearest=np.array([r["nearest"] for r in pairs]),
    )
    catalog_digest = save(target / "active.json", dict(catalog, **controls))
    print(
        catalog_digest,
        save(
            output.with_suffix(".json"),
            dict(
                catalog=catalog_digest,
                arrays=digest(output),
                parent=PARENT,
                baseline=BASELINE,
                controls=list(controls),
                graphs=len(ids),
                pairs=len(pairs),
                source=digest(Path(__file__)),
                protocol=proof["protocol"],
                design=panel.DESIGN,
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "prior"):
        p.add_argument(k, type=Path)
    prepare(**vars(p.parse_args()))
