"""Score the sealed external panels with the official kernels and the original Fig. 2a graph.

This command runs only under the separate byteff2 environment. It cannot be used
by the optimizer. Both the isolated-monomer and the cluster calculation use the
same input coordinates. An unsupported method is explicitly absent.
"""

from __future__ import annotations

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from byteff2.data import IMDataset, collate_data
from byteff2.data.data import ClusterData
from official import MODELS, load, provenance
from official_pairs import COLS, DATA, params, reduced

from nonbonded.identity import adj, digest, read, save
from nonbonded.panel_fig import SOURCE
from nonbonded.sealed import EXTERNAL, LOCK, require
from nonbonded.sources import groups, inventory

CONFIG = "cda0c8f7c909d9440755466c2a2d879c5b2fd43a0c81a261fc2f08b4541996c3"


def case(task):
    item, x = task
    labels = (item["left"], item["right"])
    rows = [DATA["catalog"][u] for u in labels]
    n, m = [len(v["z"]) for v in rows]
    scores = np.full((len(x), len(COLS)), np.nan)
    flags = [all("params" in DATA["tables"][k][name] for k in labels) for name in ("ff", "pol")]
    force = discrepancy = 0.0
    if not any(flags):
        return item["record"], scores, force, discrepancy
    g = collate_data(
        [
            ClusterData(
                str(item["record"]),
                [r["smiles"] for r in rows],
                confdata={"coords": x[:1]},
                max_n_confs=1,
                float_dtype=torch.float64,
            )
        ]
    )
    if (
        (g.node_features[:, 0] + 1).tolist() != rows[0]["z"] + rows[1]["z"]
        or g.get_count("node", idx=None).tolist() != [n, m]
        or adj(g.inc_node_bond.tolist())
        != adj(rows[0]["bonds"] + [[i + n, j + n] for i, j in rows[1]["bonds"]])
    ):
        raise ValueError("Different topology")
    block = min(192, max(8, 200000 // (n + m) ** 2))
    for i in range(0, len(x), block):
        batch = x[i : i + block]
        g.coords = torch.from_numpy(batch).transpose(0, 1).contiguous()
        g.confmask = g.coords.new_ones(2, len(batch))
        g.confmask_cluster = g.coords.new_ones(1, len(batch))
        if flags[0]:
            ff = MODELS["ff"][0].models[0].ff_block.ff_layers["LJEs"]
            y, df = reduced(ff, g, params("ff", labels))
            scores[i : i + block, 0] = y
            force = max(force, df)
        if flags[1]:
            pol = MODELS["pol"][0].ff_block.ff_layers["Exp6Pol"]
            w = params("pol", labels)
            y, df = reduced(pol, g, w)
            terms = np.column_stack([w[k][0].detach().numpy() for k in COLS[2:]])
            scores[i : i + block, 1] = y
            scores[i : i + block, 2:] = terms
            discrepancy = max(discrepancy, float(np.abs(y - terms.sum(1)).max()))
            force = max(force, df)
    if discrepancy >= 1.0e-7 or not np.array_equal(
        np.isfinite(scores),
        np.broadcast_to([flags[0]] + [flags[1]] * (len(COLS) - 1), scores.shape),
    ):
        raise ValueError("Nonfinite or incomplete output")
    return item["record"], scores, force, discrepancy


def figure(base):
    path = base / "data/validation"
    cfg = path / "dataset_config.yaml"
    if digest(cfg) != CONFIG or digest(path / "processed_data_shard0.pkl") != SOURCE:
        raise ValueError("Wrong source")
    model = MODELS["pol"][0]
    original = IMDataset(str(cfg))
    if len(original) != 3799:
        raise ValueError("Wrong dataset")
    parts = []
    for i in range(0, len(original), 100):
        batch = collate_data([original[j] for j in range(i, min(i + 100, len(original)))])
        pred = model(batch, cluster=True)
        # Every cluster was independently checked to contain two monomers.
        total = pred["energy_cluster"]
        singles = pred["energy"].reshape(len(total), 2, -1).sum(1)
        keep = batch.confmask_cluster > 0.5
        delta = (total - singles)[keep].detach().double().numpy()
        label = batch.total_int_energy[keep].detach().double().numpy()
        if not np.isfinite(delta).all():
            raise ValueError(i)
        parts.append(np.column_stack((label, delta)))
        if not i % 500:
            print("direct", i, flush=True)
    return np.concatenate(parts)


def main(a):
    start = time.monotonic()
    root = a.root
    require(root)
    folder = root / "external"
    folder.mkdir(exist_ok=True)
    _, cat = inventory(root)
    meta = read(root / "records/catalog-official.meta.json")
    origin = provenance(root)
    if any(
        meta[k] != origin[k] for k in ("commit", "release", "assets", "torch", "rdkit", "numpy")
    ):
        raise ValueError("Changed comparator")
    DATA.update(tables=read(root / "records/catalog-official.json", EXTERNAL), catalog=cat)
    load()
    if a.name == "direct":
        result = figure(a.model)
        target = folder / "direct.npy"
        np.save(target, result)
        print(result.shape, digest(target))
        return
    items = [
        (r, x) for r, x, _ in groups(root, a.name, choose={"test"} if a.name == "des" else {"fig"})
    ]
    collected = []
    err = force = 0.0
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for j, (index, values, f, d) in enumerate(pool.map(case, items, chunksize=8)):
            group = items[j][0]
            if index != group["record"] or values.shape != (group["n"], len(COLS)):
                raise ValueError("Reordered dimer")
            collected.append(values)
            err = max(err, d)
            force = max(force, f)
            if not j % 500:
                print(j, index, round(time.monotonic() - start, 1), flush=True)
    data = np.concatenate(collected)
    file = folder / (a.name + ".npz")
    np.savez(file, values=data, records=np.asarray([v["record"] for v, _ in items]))
    info = dict(
        force=force,
        additivity=err,
        columns=COLS,
        shape=list(data.shape),
        valid=np.isfinite(data[:, :2]).sum(0).tolist(),
        file=digest(file),
        source=EXTERNAL,
        lock=LOCK,
        code=digest(Path(__file__)),
    )
    print(save(file.with_suffix(".json"), info), info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("name", choices=["fig", "des", "direct"])
    p.add_argument("--workers", type=int, default=5)
    main(p.parse_args())
