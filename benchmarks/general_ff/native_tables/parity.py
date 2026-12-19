"""Compare one physical slice against the signed R1 graph-only cache and full context."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cross_domain.context import hidden, parameters
from cross_domain.freeze import B8M, require
from medium.shards import load as full_graph
from native_tables.inference import copy_selection, inspect, load, materialize, observe
from nonbonded.identity import read, save
from reference import ELEMENTS

CACHE = "4a452c94d122d04f04e1fdf67766a166ad643cb45866f7054206ca053efd54b3"


def check(root, cache):
    signed = read(cache, CACHE)
    if signed["manifest"] != B8M or len(signed["tables"]) != 344:
        raise ValueError("Not the registered graph cache")
    graphs = signed["tables"].values()
    elements = sorted({z for s in graphs for z in s["z"]})
    plan = inspect(root, elements, "static")
    reference, _ = full_graph(root / "b8m", ELEMENTS, "joint", expected_hash=B8M)
    delta = {}

    def same(key, a, b):
        err = float(np.abs(np.asarray(a) - np.asarray(b)).max())
        if not 0 <= err <= 1e-10:
            raise ValueError((key, err))
        delta[key] = max(delta.get(key, 0.0), err)

    cases = 0
    with TemporaryDirectory() as temp:
        small = Path(temp) / "only"
        copy_selection(root, small, plan)
        if sorted(str(p.relative_to(small)) for p in small.rglob("*") if p.is_file()) != sorted(
            plan["files"]
        ):
            raise ValueError("Extra file")
        reduced, w, t, info = load(small, elements, "static")
        if plan != info:
            raise ValueError("Different selection")
        other, t2 = require(root, "mutual")
        for k in t:
            np.testing.assert_array_equal(t[k], t2[k])
        for row in graphs:
            r = observe(row["smiles"], reduced)
            for k in ("q", "effective", "core", "grid"):
                same(k, r[0][k], row[k])
            _, x = hidden(row, reference)
            for mode, weights in (("static", w), ("mutual", other)):
                cat, expected = parameters(row, x, t, weights)
                same("category", r[1], cat)
                if len(cat) >= 3:
                    blocks = np.arange(8)
                    sub = materialize(r, blocks, mode, weights, t)
                    same(mode, sub["abcd"], expected)
                    same(
                        "subset_" + mode,
                        materialize(r, blocks[1::2], mode, weights, t)["abcd"],
                        expected[:, 1::2],
                    )
                    cases += 1
    return dict(graphs=len(graphs), readouts=cases, max_abs=delta, plan=plan, cache=CACHE)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "cache", "report"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = check(args.weights, args.cache)
    print(save(args.report, result), result["max_abs"], result["readouts"])
