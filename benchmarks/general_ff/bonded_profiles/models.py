"""Graph-only inference. Each frozen parameter set is authenticated before it is read."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from bonded_profiles import charges, graph, readout, vdw
from chemistry import mapped_mol
from field_response.common import digest, read, require


def pair_tables(path):
    data = read(path, graph.LJ_DIGEST)
    a, b = [vdw.decode(data["tables"][k]) for k in ("arithmetic", "geometric")]
    require(np.array_equal(a[:, 1], b[:, 1]), "Inconsistent LJ mixing")
    return a, b, data["support"]


def network(path, expected):
    require(digest(path) == expected, "Unexpected readout")
    row = torch.load(path, map_location="cpu", weights_only=True)
    net = readout.Readout(row["config"]["width"])
    net.load_state_dict(row["network"], strict=True)
    net.eval().requires_grad_(False)
    require(all(torch.isfinite(t).all() for t in net.parameters()), "Damaged readout")
    return net


def predict(nets, g):
    require(len(nets) > 0, "Missing readout")
    y = np.mean([readout.infer(m, g) for m in nets], axis=0)
    require(y.shape == (g.width,) and np.isfinite(y).all(), "Invalid prediction")
    return y


def parse(smiles):
    mol = mapped_mol(smiles)
    reason = graph.domain(mol)
    require(reason is None, f"Outside the neutral explicit-H domain ({reason})")
    return mol


def graphs(smiles, weights: Path, table):
    """Stream graphs in input order, slicing element-specific weights exactly once."""
    mols = [parse(s) for s in smiles]
    elements = sorted({z for m in mols for z in m.atomic_numbers().tolist()})
    require(elements, "No molecular graph")
    model = charges.load(weights, elements)
    features = charges.encode(model, (charges.topology(m) for m in mols))
    for mol, state in zip(mols, features, strict=True):
        g = graph.build(mol, state, table)
        require(np.max(abs(g.charge)) < 3 and abs(g.charge.sum()) < 1e-9, "Unphysical charge")
        yield mol, g
