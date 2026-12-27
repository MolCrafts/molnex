"""Export per-atom tables for a graph pair, materializing only the requested blocks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cross_domain.context import basis, hidden, symmetrize
from cross_domain.freeze import B8M as MANIFEST
from cross_domain.freeze import LOCK, OUT, require
from medium.shards import load
from nonbonded.descriptors import LIMITS
from nonbonded.identity import parse, read
from nonbonded.pair_export import NAMES, common_row, emit_deck


def selected(rows, model, mode, weights, projection):
    if mode not in ("static", "mutual"):
        raise ValueError(mode)
    prepared = {}
    for r in rows:
        key = r["smiles"]
        if key not in prepared:
            tab, x = hidden(r, model)
            c, even = symmetrize(tab, x)
            prepared[key] = (tab, c, even)
    left, right = [prepared[r["smiles"]] for r in rows]
    output = {}
    for k, (t, c, even), other in zip(NAMES, (left, right), (right, left), strict=True):
        use = np.unique(other[1])
        features, prior = basis(t, even, projection)
        raw = features[:, use] @ weights
        fields = prior[:, None, :] * np.exp(np.tanh(raw) * np.asarray(LIMITS))
        data = common_row(t, mode == "mutual")
        data.update(category=c.tolist(), abcd=fields.tolist(), blocks=use.tolist())
        output[k] = data
    return output


def infer(root, production, request, dest):
    raw = read(request)
    if set(raw) != {"mode", "steps", "molecules"} or len(raw["molecules"]) != 2:
        raise ValueError("Expected a finite dimer")
    mode = raw["mode"]
    if mode not in ("static", "mutual"):
        raise ValueError("No trained table for mode")
    weights, projection = require(root, mode)
    instances = raw["molecules"]
    if any(set(v) != {"xyz", "smiles"} for v in instances):
        raise ValueError("Expected mapped explicit-H SMILES and coordinates in angstrom")
    rows = [parse(v["smiles"]) for v in instances]
    domain = sorted({z for t in rows for z in t["z"]})
    model, _ = load(production / "shards/b8m", domain, "joint", expected_hash=MANIFEST)
    tables = selected(rows, model, mode, weights, projection)
    arrays = [np.asarray(v["xyz"], float) for v in instances]
    if any(x.shape != (len(t["z"]), 3) for x, t in zip(arrays, rows, strict=True)):
        raise ValueError("Incorrect coordinates per monomer")
    emit_deck(dest, tables, np.concatenate(arrays), raw["steps"], LOCK, OUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "production", "request", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    infer(a.root, a.production, a.request, a.out)
