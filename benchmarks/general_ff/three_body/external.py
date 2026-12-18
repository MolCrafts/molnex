"""Use ByteFF-26 and ByteFF-Pol-25 as released on fixed monomers and clusters."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from byteff2.data.data import ClusterData, collate_data
from official import MODELS, load, one, provenance
from official_pairs import COLS, DATA, params
from solver_precision import run_kernel

from nonbonded.identity import adj, digest, save
from three_body import samples

INPUT = "1e414301dbf17fdbcc9451eab9c97e5fbfd7c2eecbedc10746e672e773edc7a4"


def cluster(names, x):
    records = [DATA["catalog"][k] for k in names]
    g = collate_data(
        [
            ClusterData(
                "subset",
                [r["smiles"] for r in records],
                confdata={"coords": x[None]},
                max_n_confs=1,
                float_dtype=torch.float64,
            )
        ]
    )
    count = [len(r["z"]) for r in records]
    bonds = []
    for r, start in zip(records, np.cumsum([0] + count[:-1]), strict=True):
        bonds.extend([[i + start, j + start] for i, j in r["bonds"]])
    if (
        (g.node_features[:, 0] + 1).tolist() != sum((r["z"] for r in records), [])
        or g.get_count("node", idx=None).tolist() != count
        or adj(g.inc_node_bond.tolist()) != adj(bonds)
    ):
        raise ValueError("Atom order or mapping changed")
    ff = MODELS["ff"][0].models[0].ff_block.ff_layers["LJEs"]
    pol = MODELS["pol"][0].ff_block.ff_layers["Exp6Pol"]
    g.coords = torch.from_numpy(x).unsqueeze(1).contiguous()
    g.confmask = g.coords.new_ones(len(names), 1)
    g.confmask_cluster = g.coords.new_ones(1, 1)
    w = params("ff", names)
    mono, _ = ff(g, None, None, w, cluster=False)
    all_sites, _ = ff(g, None, None, w, cluster=True)
    if mono.shape != (len(names), 1) or all_sites.shape != (1, 1):
        raise ValueError(("Unsupported graph count", mono.shape, all_sites.shape))
    y = [float((all_sites[0] - mono.sum(0)).detach().item())]
    g.coords = g.coords.float()
    g.confmask = g.confmask.float()
    g.confmask_cluster = g.confmask_cluster.float()
    q = {k: v.float() for k, v in params("pol", names).items()}
    u, residual = run_kernel(g, q, pol)
    return np.array(y + u[0].tolist()), residual


def run(root, comparison):
    source = samples.load(root, INPUT)
    report = provenance(comparison)
    report["models"] = load()
    DATA.update(catalog=source["catalog"], tables=dict(map(one, source["catalog"].items())))
    if set(DATA["tables"]) != set(DATA["catalog"]):
        raise ValueError("Incomplete catalog")
    missing = {
        k: v for k, v in DATA["tables"].items() if not all("params" in v[a] for a in ("ff", "pol"))
    }
    record = root / "models/external.json"
    h = save(record, DATA["tables"])
    print("graphs", len(DATA["tables"]), "missing", list(missing), h, flush=True)
    if missing:
        raise ValueError("Incomplete domain, inspect coverage")
    cases = {}
    worst = np.zeros(3)
    criteria = np.zeros(4)
    for item in source["entries"]:
        arrays = []
        for reverse in (False, True):
            rows = []
            for _, names, x in samples.subsets(item, DATA["catalog"], reverse):
                y, err = cluster(names, x)
                worst = np.maximum(worst, err)
                rows.append(y)
            arrays.append(rows)
        a = np.array(arrays)
        if a.shape != (2, 4, len(COLS)) or not np.isfinite(a).all():
            raise ValueError("Invalid cluster energy")
        diff = a[:, 0] - a[:, 1:].sum(1)
        constraints = [
            abs(diff[:, 0]).max(),
            abs(diff[:, [2, 4, 5, 6]]).max(),
            abs(diff[:, 1] - diff[:, 3]).max(),
            abs(diff[0] - diff[1]).max(),
        ]
        criteria = np.maximum(criteria, constraints)
        cases[item["tag"]] = dict(
            difference=diff[0].tolist(), reverse=diff[1].tolist(), raw=a[0].tolist()
        )
    passed = bool(criteria[0] < 1e-6 and criteria[1:].max() < 0.002)
    info = dict(
        code=digest(Path(__file__)),
        upstream=report,
        inputs=INPUT,
        schema=COLS,
        parameters=h,
        missing=missing,
        residual=worst.tolist(),
        criteria=criteria.tolist(),
        passed=passed,
        cases=cases,
    )
    print("worst", worst, "checks", criteria, "passed", passed)
    print(save(root / "validation/external.json", info))
    if not passed:
        raise ValueError("External non-additivity checks failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("comparison", type=Path)
    run(**vars(p.parse_args()))
