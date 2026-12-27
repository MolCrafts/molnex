"""External byteff2 kernels on signed dimer coordinates. No bonded parameters needed."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from byteff2.data.data import ClusterData, collate_data

from official import FIELDS, MODELS, digest, load, provenance

INDEX = "d5e8187148f5059ab2e3622a495d5833a042435878dfadccb41611ca37d3d691"
COLS = ("ff_total", "pol_total", "ELEC", "POLARIZATION", "DISP", "PAULI", "CHARGE_TRANSFER")
DATA = {}


def params(name, labels):
    data = DATA["tables"]
    result = {}
    for key, attr in FIELDS[name].items():
        t = torch.tensor(
            [v for label in labels for v in data[label][name]["params"][key]], dtype=torch.float64
        )
        result[attr] = t if key == "pol_damping" else t[:, None]
    return result


def reduced(model, g, w):
    # The internal energies are evaluated at the exact dimer coordinates.
    mono, forces = model(g, None, None, w, cluster=False)
    whole, forces_ab = model(g, None, None, w, cluster=True)
    energy = whole[0] - mono.sum(0)
    df = (forces_ab - forces).sum(0)
    check = float(df.detach().abs().max())
    if not check < 1e-6 or not torch.isfinite(energy).all():
        raise ValueError(f"Nonfinite energy or force imbalance {check}")
    return energy.detach().numpy(), check


def calculate(item):
    i = item["index"]
    k = item["block"]
    path = (DATA["cache"] / str(i) if i >= 0 else DATA["root"] / "records/scan") / f"{k}.npz"
    if digest(path) != item["sha256"]:
        raise ValueError(path)
    with np.load(path) as f:
        x = f["coords"]
    labels = (item["left"], item["right"])
    rows = [DATA["catalog"][s] for s in labels]
    n = sum(len(r["z"]) for r in rows)
    if x.shape != (item["n"], n, 3):
        raise ValueError(path)
    g = ClusterData(
        str(k),
        [o["smiles"] for o in rows],
        confdata={"coords": x[:1]},
        max_n_confs=1,
        float_dtype=torch.float64,
    )
    g = collate_data([g])
    if (g.node_features[:, 0] + 1).tolist() != rows[0]["z"] + rows[1]["z"] or g.get_count(
        "node", idx=None
    ).tolist() != [len(r["z"]) for r in rows]:
        raise ValueError("Wrong dimer mapping")
    for j, o in enumerate(rows):
        start = 0 if j == 0 else len(rows[0]["z"])
        pairs = [
            sorted((a - start, b - start))
            for a, b in g.inc_node_bond.tolist()
            if start <= a < start + len(o["z"])
        ]
        if sorted(pairs) != sorted(sorted(p) for p in o["bonds"]):
            raise ValueError("Bond mapping")
    values = []
    ff = MODELS["ff"][0].models[0].ff_block.ff_layers["LJEs"]
    pol = MODELS["pol"][0].ff_block.ff_layers["Exp6Pol"]
    block = min(192, max(8, 200000 // n**2))
    force = delta = 0.0
    for j in range(0, len(x), block):
        part = x[j : j + block]
        g.coords = torch.from_numpy(part).transpose(0, 1).contiguous()
        if g.coords.dtype != torch.float64:
            raise ValueError("Different coordinate precision")
        g.confmask = g.coords.new_ones(2, len(part))
        g.confmask_cluster = g.coords.new_ones(1, len(part))
        y, df = reduced(ff, g, params("ff", labels))
        batch = [y]
        force = max(force, df)
        if item["pol"]:
            w = params("pol", labels)
            pred, df = reduced(pol, g, w)
            force = max(force, df)
            terms = [w[key][0].detach().numpy() for key in COLS[2:]]
            err = float(abs(sum(terms) - pred).max())
            if not err < 1e-7:
                raise ValueError(f"Different Exp6Pol decomposition {err}")
            delta = max(err, delta)
            batch.extend([pred, *terms])
        values.append(np.stack(batch, axis=-1))
    data = np.concatenate(values)
    if not np.isfinite(data).all() or len(data) != len(x):
        raise ValueError("Incomplete batch")
    return item, data, force, delta


def save(a, i, out, pairs, drift, delta):
    name = "scan" if i < 0 else str(i)
    file = a.root / f"clusters/{name}.npz"
    mask = np.isfinite(out[:, 1])
    if (
        np.sum(mask) != sum(p["n"] for p in pairs if p["pol"])
        or not np.isfinite(out[:, 0]).all()
        or not np.isfinite(out[mask]).all()
        or not np.isnan(out[~mask, 1:]).all()
    ):
        raise ValueError(i)
    tmp = file.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, scores=out, pol=mask)
    tmp.replace(file)
    result = dict(
        rows=len(out),
        pairs=len(pairs),
        pol=int(mask.sum()),
        columns=COLS,
        force_residual=drift,
        additivity=delta,
        sha256=digest(file),
        inputs=INDEX,
        script=digest(Path(__file__)),
    )
    file.with_suffix(".json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(i, result, flush=True)


def main(a):
    start = time.monotonic()
    if not 1 <= a.workers <= 24:
        raise ValueError("Invalid worker budget")
    root = a.root / "records"
    path = root / "pairs.json"
    if digest(path) != INDEX:
        raise ValueError("Changed roster")
    book = json.loads(path.read_bytes())
    if (
        digest(root / "catalog.json") != book["catalog"]
        or digest(root / "catalog-official.json") != book["tables"]
    ):
        raise ValueError("Parameters changed")
    meta = json.loads((root / "catalog-official.meta.json").read_bytes())
    origin = provenance(a.root)
    if any(
        meta[k] != origin[k] for k in ("commit", "release", "assets", "torch", "rdkit", "numpy")
    ):
        raise ValueError("Different release")
    DATA.update(
        root=a.root,
        cache=a.cache,
        catalog=json.loads((root / "catalog.json").read_bytes()),
        tables=json.loads((root / "catalog-official.json").read_bytes()),
    )
    print(load(), flush=True)
    (a.root / "clusters").mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for i in a.indices:
            rows = [p for p in book["pairs"] if p["index"] == i]
            out = np.full((sum(v["n"] for v in rows), len(COLS)), np.nan)
            force = delta = 0.0
            for j, (p, d, f, h) in enumerate(pool.map(calculate, rows, chunksize=2), 1):
                if rows[j - 1] != p:
                    raise ValueError(j)
                out[p["start"] : p["stop"], : d.shape[1]] = d
                force = max(f, force)
                delta = max(h, delta)
                if j % 128 == 0 or j == len(rows):
                    print(i, j, round(time.monotonic() - start, 1), flush=True)
            save(a, i, out, rows, force, delta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--indices", nargs="+", type=int, default=list(range(-1, 9)))
    main(p.parse_args())
