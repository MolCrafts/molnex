"""Numerical comparison on all supported Atlas geometries via the upstream models."""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from byteff2.data.data import ClusterData, collate_data
from official import MODELS, load, provenance
from official_pairs import COLS, DATA, params, reduced
from solver_precision import pair

from cross_domain.frames import EXTERNAL, RESERVE, blocks, roster
from nonbonded.identity import adj, digest, read, save


def run(item):
    indices, meta, x = item
    pol, checks = pair((meta, x, False))
    labels = meta["left"], meta["right"]
    first, second = [DATA["catalog"][k] for k in labels]
    n, m = len(first["z"]), len(second["z"])
    g = collate_data(
        [
            ClusterData(
                "atlas",
                [first["smiles"], second["smiles"]],
                confdata={"coords": x[:1]},
                float_dtype=torch.float64,
                max_n_confs=1,
            )
        ]
    )
    if (
        (g.node_features[:, 0] + 1).tolist() != first["z"] + second["z"]
        or g.get_count("node", idx=None).tolist() != [n, m]
        or adj(g.inc_node_bond.tolist())
        != adj(first["bonds"] + [[a + n, b + n] for a, b in second["bonds"]])
    ):
        raise ValueError("Graph mismatch")
    ff = MODELS["ff"][0].models[0].ff_block.ff_layers["LJEs"]
    g.coords = torch.from_numpy(x).transpose(0, 1).contiguous()
    g.confmask = g.coords.new_ones(2, len(x))
    g.confmask_cluster = g.coords.new_ones(1, len(x))
    values, force = reduced(ff, g, params("ff", labels))
    return indices, np.column_stack((values, pol)), np.r_[force, checks[:3]]


def main(root, workers):
    if not 1 <= workers <= 12:
        raise ValueError("Worker count")
    src = root / "records"
    flags = read(
        src / "catalog-official.meta.json",
        "8d110e3b38f1bb68293878fb16f0ef56ba38bb5f5f1066976d54078e203343ef",
    )
    origin = provenance(root)
    if any(
        flags[k] != origin[k] for k in ("commit", "release", "assets", "torch", "rdkit", "numpy")
    ):
        raise ValueError("Changed upstream version")
    reserved, catalog, records, batch = roster(root)
    DATA.update(catalog=catalog, tables=read(src / "catalog-official.json", EXTERNAL))
    if (
        flags["catalog"] != reserved["catalog"]
        or flags["records"] != EXTERNAL
        or set(catalog) != set(DATA["tables"])
    ):
        raise ValueError("Different molecular support")
    print(load(), flush=True)
    target = root / "evaluation"
    target.mkdir(exist_ok=True)
    y = np.full((len(records), len(COLS)), np.nan)
    expected = np.array(
        [
            all("params" in DATA["tables"][r[key]]["pol"] for key in ("left", "right"))
            for r in records
        ]
    )
    checks = np.zeros(4)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, (indices, values, diagnostics) in enumerate(
            pool.map(run, blocks(catalog, records, batch), chunksize=4), 1
        ):
            if not np.isnan(y[indices]).all():
                raise ValueError("Duplicate predictions")
            y[indices] = values
            checks = np.maximum(checks, diagnostics)
            if not i % 500:
                print(i, checks, flush=True)
    if (
        not np.isfinite(y[:, 0]).all()
        or not np.isfinite(y[expected]).all()
        or not np.isnan(y[~expected, 1:]).all()
    ):
        raise ValueError("Missing predictions")
    file = target / "atlas-official.npz"
    np.savez(file, **dict(zip(COLS, y.T, strict=True)))
    report = dict(
        reserve=RESERVE,
        tables=EXTERNAL,
        source=digest(Path(__file__)),
        arrays=digest(file),
        ff=len(records),
        pol=int(expected.sum()),
        diagnostics=checks.tolist(),
    )
    print(report, save(file.with_suffix(".json"), report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(1)
    main(a.root, a.workers)
