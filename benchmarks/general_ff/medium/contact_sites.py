"""Produce the Medium point and valence tables once for each dimer fragment."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pair_panel import digest, read, write
from penetration_sites import compact
from spherical import GRID, SITES

from chemistry import features, mapped_mol
from medium.shards import load
from medium.static_tables import inspect
from predict import graph
from reference import ELEMENTS


def site(record, model):
    z = record["z"]
    mol = mapped_mol(record["smiles"])
    if [a["atomic_number"] for a in mol.atoms] != z:
        raise ValueError("Invalid atom map")
    g = graph(z, features(mol))
    if g["pairs"].tolist() != record["bonds"]:
        raise ValueError("Unexpected bond order")
    out = model(g, reference=True)
    drift = inspect(out, record, g)
    d = out["physical"]
    value = compact(
        z, d["charge"].numpy(), d["shell_population"].numpy(), d["shell_inverse_width"].numpy()
    )
    value.update(
        effective=out["effective"].tolist(), z=z, net=record["net"], smiles=record["smiles"]
    )
    return value, drift


@torch.inference_mode()
def generate(source, weights, stamp):
    full, meta = load(weights, ELEMENTS, "joint", expected_hash=stamp)
    by_elements = defaultdict(list)
    result = {}
    for family, table in source.items():
        result[family] = {}
        for name, record in table.items():
            by_elements[tuple(sorted(set(record["z"])))].append((family, name))
    max_error = 0.0
    max_drift = 0.0
    for elements, rows in sorted(by_elements.items()):
        reduced, _ = load(weights, elements, "joint", expected_hash=stamp)
        for family, name in rows:
            m = source[family][name]
            value, drift = site(m, reduced)
            oracle, d2 = site(m, full)
            max_drift = max(max_drift, drift, d2)
            for k in ("effective", "core", "q", "pop", "k", "grid"):
                delta = float(np.max(np.abs(np.asarray(value[k]) - oracle[k])))
                if not 0 <= delta < 1e-10 or (k == "grid" and delta):
                    raise ValueError("Changed deployment output")
                max_error = max(delta, max_error)
            result[family][name] = value
    return dict(
        tables=result,
        source=meta["source"],
        parent=SITES,
        manifest=stamp,
        grid=GRID,
        combinations=len(by_elements),
        charge_error=max_drift,
        subset_error=max_error,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    reference = read(args.previous / "analysis/sites.json", SITES)["tables"]
    summary = read(args.root / "analysis/frozen.json")
    data = generate(reference, args.root / "shards/b8m", summary["manifest"])
    if data["source"] != summary["source"] or [
        len(data["tables"][k]) for k in ("scan", "prot", "lig")
    ] != [13, 29, 304]:
        raise ValueError("Model or fragment coverage")
    target = args.root / "contacts/sites.json"
    target.parent.mkdir(exist_ok=True)
    write(target, data)
    print(digest(target), {k: v for k, v in data.items() if k != "tables"})
