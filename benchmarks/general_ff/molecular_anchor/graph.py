"""One frozen R1 evaluation per graph. The export path consumes no reference targets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from medium_contacts import panel
from native_quadrupole import compile_sites, projection
from rank_coulomb import selection
from split_readout.kernel import ELEMENTS

SPEC = "1501b978927f529da203056ef01343188b96b78cf53b526b91171ef03f864ddc"
TRAIN = "62447b98a0e9fa5b1b57f0f752558f6586bf1aed8faee3257b9f5c52e7749eb6"
PROBE = "87a17569a9595e659eba63f52e1efc8e6c4c8ca6ed35b4cf9e97d263cd5a9312"
PARENT = "7065e7c020ca93b5f3503596d5ce1bf7665bb9827b71ed04669e4d6df20afd45"
GEOMETRY = "159a6031194557b078c0ef2ceb2c3a21fff3f717a245daffa5bbbfbf65a883d6"
COUNT = {"fit": 319, "dev": 64, "confirm": 128}


def loader(weights, elements):
    info = selection.plan(weights, sorted(set(elements)), 2)
    require(info["arm"] == "r2_k_joint" and info["step"] == 2048, "Wrong upstream checkpoint")
    return selection.load(weights, info)


@torch.inference_mode()
def encode(smiles, loaded):
    view, w, transform, rank = loaded
    require(rank == 2, "Require rank 2")
    elements = tuple(sorted(set(selection.graph(smiles)["z"])))
    info, g, ties, result, hidden = selection.inference.evaluate_graph(smiles, view(elements))
    base = selection.inference.describe(smiles, info, ties, result, hidden)[0]
    table = selection.sites.parameters(base, hidden, transform, w, False)
    axes = selection.recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
    coeff = result["physical"]["coefficients"].numpy()
    table.update(bonds=info["bonds"], recipe=axes.tolist(), coeff=coeff.tolist())
    n = len(table["z"])
    require(
        table["net"] == 0
        and abs(sum(table["q"])) < 1e-10
        and coeff.shape == (n, 5)
        and np.isfinite(hidden).all()
        and hidden.shape == (n, 512)
        and np.isfinite(coeff).all()
        and np.min(table["grid"]) > 0,
        "Unexpected anchor inputs",
    )
    require(np.array_equal(g["equivalent"].numpy(), ties), "Equivalence changed")
    return table, hidden.astype(float), np.asarray(ties)


def admissible(row):
    # An unsupported component is never produced, even at a small coefficient.
    coeff = np.array(row["coeff"], float)
    for i, recipe in enumerate(row["recipe"]):
        kind = recipe[0]
        require(kind in projection.NATIVE, "Unsupported permanent axis")
        if kind in projection.DROP:
            coeff[i, projection.DROP[kind]] = 0.0
    return dict(row, coeff=coeff.tolist())


def signature(code=c.digest):
    return dict(
        program=code(__file__),
        spec=SPEC,
        design=panel.DESIGN if hasattr(panel, "DESIGN") else None,
        geometry=GEOMETRY,
        parent=PARENT,
        model=selection.SIGNED,
        r1=selection.base.R1,
        encoder=code(selection.inference.__file__),
        projection=code(projection.__file__),
        rank=code(selection.__file__),
    )


def frozen(contacts, prior):
    doc = panel.inputs(contacts)
    tables, info = compile_sites.load(prior, PARENT)
    require(
        len(tables) == sum(COUNT.values())
        and all(info[k]["split"] == doc["monomers"][k]["split"] for k in tables),
        "Mismatched graph panel",
    )
    return doc, tables


def run(root, weights, contacts, prior, guard):
    require(c.digest(root / "evidence/spec.md") == SPEC, "Wrong protocol")
    doc, tables = frozen(contacts, prior)
    skip = c.read(guard / "records/geometry.json", GEOMETRY)["quarantine"]
    require(set(doc["monomers"]) - set(skip) == set(tables), "Unexpected graph")
    generator = loader(weights, ELEMENTS)
    hidden = []
    ties = []
    data = {}
    calls = set()
    position = 0
    for tag, row in sorted(tables.items()):
        mol = doc["monomers"][tag]
        require(mol["smiles"] not in calls, "Repeated graph")
        parent, h, eq = encode(mol["smiles"], generator)
        calls.add(mol["smiles"])
        require(
            row["parent"] == parent and row["reduced"] == admissible(parent)["coeff"],
            "Changed baseline",
        )
        data[tag] = dict(start=position, n=len(h), phase=mol["split"])
        hidden.append(h)
        ties.append(eq)
        position += len(h)
        if len(data) % 64 == 0:
            print(len(data), position, flush=True)
    require(
        all(sum(v["phase"] == phase for v in data.values()) == n for phase, n in COUNT.items()),
        "Missing graphs",
    )
    path = root / "records/graphs.npz"
    require(not path.exists(), "Cannot replace archive")
    np.savez(path, hidden=np.vstack(hidden), groups=np.concatenate(ties))
    print(
        c.save(
            path.with_suffix(".json"),
            dict(
                signature=signature(),
                graph_calls=len(calls),
                atoms=position,
                index=data,
                arrays=c.digest(path),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "weights", "contacts", "prior", "guard"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
