"""Validate each compact readout against full R1 and dense partner-channel evaluation."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from cross_domain import context
from cross_domain.freeze import B8M
from generalization import channels
from medium.shards import load
from native_release import weights
from native_tables import examples, inference
from native_tables.parity import CACHE
from nonbonded.identity import digest, read, save
from reference import ELEMENTS

SPEC = "c359300e8238bbec46b4b39774209e1ba11c00e60ccc7a6cb524b24af377ad94"


def selected(root, version, mode, elements):
    meta = weights.plan(root, version, mode, elements)
    with tempfile.TemporaryDirectory() as temp:
        case = Path(temp) / "subset"
        inference.copy_selection(root, case, meta)
        if sorted(meta["files"]) != sorted(
            str(p.relative_to(case)) for p in case.rglob("*") if p.is_file()
        ):
            raise ValueError("Unexpected files in sliced model")
        graph, w, p = weights.load(case, meta)
    return graph, w, p, meta


def check(root, catalog, version):
    if digest(root / "evidence/acceptance.md") != SPEC:
        raise ValueError("Wrong acceptance criteria")
    h = read(catalog, CACHE)
    if h["manifest"] != B8M:
        raise ValueError("Different base")
    tables = {r["smiles"]: r for r in h["tables"].values()}
    for item in examples.mixture()["templates"]:
        tables.setdefault(item["smiles"], None)
    path = root / "weights"
    full, _ = load(path / "b8m", ELEMENTS, "joint", expected_hash=B8M)
    elements = sorted({z for r in h["tables"].values() for z in r["z"]})
    model, w, transform, meta = selected(path, version, "static", elements)
    twin, v, t2, other = selected(path, version, "mutual", elements)
    for key, val in transform.items():
        np.testing.assert_array_equal(val, t2[key])
    del twin
    seed = np.random.default_rng(137)
    coarse = seed.standard_normal((512, 4)) * 0.02
    fine = seed.standard_normal((1024, 4)) * 0.02
    embedded = np.vstack([coarse, np.zeros_like(coarse)])
    maximum = {}
    charges = set()
    count = 0

    def same(k, x, y, rtol=0.0):
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=rtol, equal_nan=False)
        maximum[k] = max(maximum.get(k, 0.0), float(abs(np.asarray(x) - y).max()))

    for s, ref in tables.items():
        actual = inference.observe(s, model)
        table, hidden = context.hidden(dict(smiles=s), full)
        for key in ("q", "effective", "core", "grid"):
            same(key, actual[0][key], table[key])
            if ref is not None:
                same("old_" + key, table[key], ref[key])
        charges.add(table["net"])
        if len(table["z"]) < 3:
            continue
        count += 1
        for name, mode, matrix in (
            ("static", "static", w),
            ("mutual", "mutual", v),
            ("synthetic", "static", fine),
            ("nested", "static", embedded),
        ):
            cat, dense = channels.parameters(table, hidden, transform, matrix)
            if name == "nested":
                old, lower = channels.parameters(table, hidden, transform, coarse)
                same("parent", channels.PARENT[cat], old)
                same("zero_extension", dense, lower[:, channels.PARENT], 1.0e-12)
            same("category", cat, weights.classify(actual, len(matrix)))
            for use in (np.arange(dense.shape[1]), np.arange(1, dense.shape[1], 2), np.unique(cat)):
                t = weights.materialize(actual, use, mode, matrix, transform)
                if (
                    ("alpha" in t) != (mode == "mutual")
                    or t["blocks"] != use.tolist()
                    or t["category"] != cat.tolist()
                ):
                    raise ValueError("Inactive physics or wrong block")
                same(name, t["abcd"], dense[:, use], 1.0e-12)
        if count % 64 == 0:
            print(count, "max", max(maximum.values()), flush=True)
    if count < 100 or not {-1, 0, 1} <= charges or elements != sorted(weights.MASS):
        raise ValueError("Insufficient chemical coverage")
    result = dict(
        code=digest(Path(__file__)),
        criteria=SPEC,
        selection=meta["signed"],
        cache=CACHE,
        elements=elements,
        net=sorted(charges),
        graphs=len(tables),
        tested=count,
        static=meta,
        mutual=other,
        errors=maximum,
    )
    print(count, maximum, flush=True)
    print(save(root / "evidence" / ("parity-" + version + ".json"), result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("catalog", type=Path)
    p.add_argument("version")
    torch.set_num_threads(1)
    check(**vars(p.parse_args()))
