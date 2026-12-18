"""Quantify the dtype dependence of the released induction kernel on the frozen panels.

Use the unmodified model and validation precision for the comparison. Double precision
with the original code is retained as a sensitivity analysis. Disabling the mathematical
self coupling is exclusively a diagnostic, never a comparator or training target.
"""

from __future__ import annotations

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from byteff2.data import GraphData, collate_data
from byteff2.data.data import ClusterData

from nonbonded.identity import adj, digest, read, save
from nonbonded.sealed import EXTERNAL, require
from nonbonded.sources import groups, inventory
from official import MODELS, load, provenance
from official_pairs import COLS, DATA, INDEX, params

DIRECT = "74f4cfd0053a9a180f4911c94f0292c76ce5efccc8b0121917f9fc35a54b6843"
FIELDS = COLS[1:]


def run_kernel(g, w, op):
    mono, f = op(g, None, None, w, cluster=False)
    ab, gf = op(g, None, None, w, cluster=True)
    e = (ab[0] - mono.sum(0)).detach().double().numpy()
    df = (gf - f).detach().double()
    force = df.sum(0).abs()
    scale = gf.detach().double().abs().sum(0) + f.detach().double().abs().sum(0)
    norm = float((force / (1.0 + scale)).max())
    vals = np.column_stack([e, *[w[k][0].detach().double().numpy() for k in FIELDS[1:]]])
    err = float(np.abs(e - vals[:, 1:].sum(1)).max())
    if not np.isfinite(vals).all() or not norm < 1e-5 or not err < 1e-3:
        raise ValueError(("Non-finite or inconsistent decomposition", norm, err))
    return vals, np.array([float(force.max()), norm, err])


def pair(inputs):
    item, x, diagnose = inputs
    if x is None:
        file = (
            DATA["cache"] / str(item["index"])
            if item["index"] >= 0
            else DATA["base"] / "records/scan"
        ) / f"{item['block']}.npz"
        if digest(file) != item["sha256"]:
            raise ValueError("Modified SPLINTER positions")
        with np.load(file) as f:
            x = f["coords"]
    names = [item[k] for k in ("left", "right")]
    rows = [DATA["catalog"][k] for k in names]
    n, m = [len(t["z"]) for t in rows]
    if x.shape != (item["n"], n + m, 3) or not np.isfinite(x).all():
        raise ValueError("Frame mismatch")
    out = np.full((len(x), len(FIELDS)), np.nan)
    stats = np.zeros(6)
    if not all("params" in DATA["tables"][k]["pol"] for k in names):
        return out, stats
    y = ClusterData(
        "audit",
        [t["smiles"] for t in rows],
        confdata={"coords": x[:1]},
        max_n_confs=1,
        float_dtype=torch.float32,
    )
    g = collate_data([y])
    if (
        (g.node_features[:, 0] + 1).tolist() != rows[0]["z"] + rows[1]["z"]
        or g.get_count("node", idx=None).tolist() != [n, m]
        or adj(g.inc_node_bond.tolist())
        != adj(rows[0]["bonds"] + [[i + n, j + n] for i, j in rows[1]["bonds"]])
    ):
        raise ValueError("Different topology")
    model = MODELS["pol"][0]
    op = model.ff_block.ff_layers["Exp6Pol"]
    block = min(192, max(8, 200000 // (n + m) ** 2))
    p = params("pol", names)
    f32 = {k: v.float() for k, v in p.items()}
    for pos in range(0, len(x), block):
        v = torch.from_numpy(x[pos : pos + block]).transpose(0, 1).contiguous()
        g.coords = v.float()
        g.confmask = g.coords.new_ones(2, v.shape[1])
        g.confmask_cluster = g.coords.new_ones(1, v.shape[1])
        scores, errors = run_kernel(g, dict(f32), op)
        out[pos : pos + len(scores)] = scores
        stats[:3] = np.maximum(stats[:3], errors)
        if diagnose and pos == 0:
            # Repeat the same rounded coordinates in double. The diagonal
            # contributes [1-exp(-a r_min^3 / damping)] / r_min^3 to A_ii.
            g.coords = g.coords.double()
            g.confmask = g.confmask.double()
            g.confmask_cluster = g.confmask_cluster.double()
            double, _ = run_kernel(g, dict(p), op)
            a = op.dipole_solver.a
            damp = p["PreExp6Pol.pol_damping"].reshape(-1, 1)
            alpha = p["PreExp6Pol.alpha"]
            alias = (1 - torch.exp(-a * 1.0e-9 / damp)) / 1.0e-9
            alias32 = (1 - torch.exp(-a * 1.0e-9 / damp.float())).double() / 1.0e-9
            # Leave the damping argument unchanged. Subtract the analytic
            # diagonal increment from the inverse polarizability in this
            # diagnostic only. No changes to upstream source or weights.
            fixed = dict(p)
            fixed["PreExp6Pol.alpha"] = 1 / (1 / alpha - alias + alias32)
            corrected, _ = run_kernel(g, fixed, op)
            stats[3:] = [
                np.max(abs(scores[:, 0] - double[:, 0])),
                np.max(abs(scores[:, 0] - corrected[:, 0])),
                float(alias32.abs().max()),
            ]
    return out, stats


def single(uid):
    source = DATA["catalog"][uid]
    table = DATA["tables"][uid]["pol"]
    if "params" not in table or not source["frames"]:
        return uid, None
    g = GraphData(uid, source["smiles"], record_nonbonded_all=False, confdata=None, max_n_confs=1)
    g.coords = (
        torch.tensor(list(source["frames"].values()), dtype=torch.float32)
        .transpose(0, 1)
        .contiguous()
    )
    op = MODELS["pol"][0].ff_block.ff_layers["Exp6Pol"]
    p = {k: torch.tensor(v, dtype=torch.float32) for k, v in table["params"].items()}
    _, mu, e, _, _, _, _ = op.calc_induction(g, p["q"], p["alpha"], pol_damping=p["pol_damping"])
    if not torch.isfinite(mu).all() or not torch.isfinite(e).all():
        raise ValueError(uid)
    return uid, dict(
        induced=dict(zip(source["frames"], mu.detach().transpose(0, 1).tolist(), strict=True)),
        energy=dict(zip(source["frames"], e.detach().flatten().tolist(), strict=True)),
    )


def prepare(root, host, cache):
    origin = provenance(host)
    source = host / "records"
    meta = read(source / "catalog-official.meta.json")
    if any(
        origin[k] != meta[k] for k in ("commit", "release", "assets", "torch", "rdkit", "numpy")
    ):
        raise ValueError("Different external release")
    if host == root:
        _, cat = inventory(root)
        key = EXTERNAL
        info = None
    else:
        info = read(source / "pairs.json", INDEX)
        cat = read(source / "catalog.json", info["catalog"])
        key = info["tables"]
    DATA.update(
        catalog=cat, tables=read(source / "catalog-official.json", key), base=host, cache=cache
    )
    if meta["records"] != key or set(cat) != set(DATA["tables"]):
        raise ValueError("Changed templates")
    return info, key


def run(a):
    require(a.root)
    start = time.monotonic()
    target = a.root / "precision"
    target.mkdir(exist_ok=True)
    load()
    for host, names in ((a.root, ("fig", "des")), (a.base, ("molecular", "scan", "splinter"))):
        active = [k for k in names if k in a.panels]
        if not active:
            continue
        info, source = prepare(a.root, host, a.cache)
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            for name in active:
                if name == "molecular":
                    rows = {k: v for k, v in pool.map(single, DATA["catalog"], chunksize=8) if v}
                    print(
                        name,
                        len(rows),
                        save(
                            target / "molecular.json",
                            dict(source=source, tables=rows, program=digest(Path(__file__))),
                        ),
                        flush=True,
                    )
                    continue
                if name in ("fig", "des"):
                    items = [
                        (r, x, j % 41 == 0)
                        for j, (r, x, _) in enumerate(
                            groups(a.root, name, choose={"fig"} if name == "fig" else {"test"})
                        )
                    ]
                else:
                    items = [
                        (v, None, v["j"] % 53 == 0)
                        for v in info["pairs"]
                        if (v["index"] < 0) == (name == "scan")
                    ]
                values = []
                stats = []
                for j, (row, diag) in enumerate(pool.map(pair, items, chunksize=4)):
                    if row.shape != (items[j][0]["n"], len(FIELDS)):
                        raise ValueError("Frame count mismatch")
                    values.append(row)
                    stats.append(diag)
                    if j % 1000 == 0:
                        print(name, j, round(time.monotonic() - start, 1), flush=True)
                matrix = np.concatenate(values)
                target_file = target / (name + ".npz")
                np.savez(
                    target_file,
                    values=matrix,
                    tests=np.stack(stats),
                    counts=np.array([v[0]["n"] for v in items]),
                )
                report = dict(
                    source=source,
                    program=digest(Path(__file__)),
                    file=digest(target_file),
                    columns=FIELDS,
                    rows=len(matrix),
                    supported=int(np.isfinite(matrix[:, 0]).sum()),
                    stats=np.max(stats, axis=0).tolist(),
                    probes=sum(v[2] for v in items),
                )
                if name == "fig":
                    path = a.root / "external/direct.npy"
                    if digest(path) != DIRECT:
                        raise ValueError("Different official run")
                    delta = np.load(path)[:, 1] - matrix[:, 0]
                    rmse = float(np.sqrt(np.mean(delta**2)))
                    report.update(
                        direct=DIRECT,
                        rms=rmse,
                        mean_abs=float(np.abs(delta).mean()),
                        maximum=float(np.abs(delta).max()),
                    )
                    if not rmse < 1e-3:
                        raise ValueError(report)
                print(name, save(target_file.with_suffix(".json"), report), report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "cache"):
        p.add_argument(k, type=Path)
    p.add_argument("panels", nargs="+", choices=("des", "fig", "splinter", "scan", "molecular"))
    p.add_argument("--workers", type=int, default=8)
    run(p.parse_args())
