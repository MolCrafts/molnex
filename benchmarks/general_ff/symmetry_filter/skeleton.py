"""Post hoc check for terminal methyl rotations in the unexplained cases.

Do not use this diagnostic to reclassify the predeclared all-atom point-group test.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from molecular_anchor import data
from symmetry_filter import calibrate, census
from symmetry_filter import symmetry as sym


def reduced(parent, x, eq):
    removed = []
    adj = [[] for _ in eq]
    z = parent["z"]
    for i, j in parent["bonds"]:
        adj[i].append(j)
        adj[j].append(i)
    for i, b in enumerate(adj):
        h = [j for j in b if z[j] == 1]
        if z[i] == 6 and len(h) == 3 and len(b) == 4 and len(set(eq[h])) == 1:
            removed.extend(h)
    idx = [i for i in range(len(x)) if i not in removed]
    lookup = {j: i for i, j in enumerate(idx)}
    require(len(removed) == 6, "Unexpected environment")
    row = dict(
        z=[z[i] for i in idx],
        recipe=[
            [parent["recipe"][i][0], *(lookup[j] for j in parent["recipe"][i][1:])] for i in idx
        ],
        bonds=[[lookup[i], lookup[j]] for i, j in parent["bonds"] if i in lookup and j in lookup],
    )
    return row, x[idx], eq[idx]


def run(root, parent, contacts, prior):
    d = c.read(root / "records/symmetry.json", calibrate.CENSUS)
    sources, _, stats, _, _ = census.load(root, parent, contacts, prior)
    out = {}
    for tag, row in d["diagnostics"].items():
        if not row["weak"] or row["loose"]["coverage"] > 0.99:
            continue
        p, x, _, eq = sources[tag]
        a = data.build(sources[tag], stats).a
        ops = sym.operations(*reduced(p, x, eq))
        f, record = sym.allowed(ops, sym.LOOSE)
        u, _, _ = np.linalg.svd(sym.COLUMN.T @ a, full_matrices=False)
        overlap = float(np.linalg.norm(f.T @ u[:, -row["weak"] :]) ** 2 / row["weak"])
        scale = float(np.linalg.norm(f.T @ sym.COLUMN.T @ a) / np.linalg.norm(a))
        out[tag] = dict(**record, weak=row["weak"], overlap=overlap, leak=scale)
        print(tag, out[tag])
    require(len(out) == 2, "Changed exception set")
    print(
        c.save(
            root / "records/skeleton.json",
            dict(census=calibrate.CENSUS, program=c.digest(__file__), posthoc=True, results=out),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "contacts", "prior"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
