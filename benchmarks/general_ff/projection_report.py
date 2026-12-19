"""Score static, projected charges on held-out MBIS surfaces for every scaffold."""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from axes import moments
from density_report import verify_file
from packed import NATIVE_CACHE, offsets, sha
from permanent import DENSITY, NATIVE_DENSITY
from predict import static_density, surface_points
from reference import COULOMB, DEBYE, VDW, points
from report import compare, paired
from train import CACHE, SPLIT, read_json, save_json, training_inputs

# Forked read-only tensors. No accelerator is initialized by the report.
TABLES = {}


def init(root, arms, ids):
    for arm in ("e1", "e2", *arms):
        results = verify_file(root / "runs" / arm, ids)
        TABLES[arm] = results["tables"] if "tables" in results else results["q"]


def measure(x, z, eq, net, target, refq, choices, predictions):
    radii = x.new_tensor([VDW[k] for k in z.tolist()])
    probes = surface_points(x, radii, (1.4, 1.8))
    grid = mp.ff.charge.EspGrid(probes.numpy(), x.numpy(), coulomb=COULOMB)
    prior = refq + (net - refq.sum()) / len(refq)
    full = {"source": (prior, target)}
    full.update(predictions)
    charge = {"mbis": refq, **choices}
    for name, (q, params) in full.items():
        v = grid.density_potential(*static_density(params))
        projected = torch.from_numpy(
            grid.fit_charges(v, eq.tolist(), float(q.sum()), prior=q.numpy(), restraint=0.001)
        )
        if not torch.isfinite(projected).all() or abs(float(projected.sum() - net)) > 1e-10:
            raise ValueError(f"{name} projection failed")
        charge[name + "_project"] = projected
        if name != "source":
            charge[name + "_direct"] = q
    dip = refq @ x + target["dipole"].sum(0)
    values = {k: [float((q @ x - dip).norm() * DEBYE)] for k, q in charge.items()}
    for k, (q, params) in predictions.items():
        values[k + "_full"] = [float((q @ x + params["dipole"].sum(0) - dip).norm() * DEBYE)]
    for scale in (1.6, 2.0):
        p = points(z.tolist(), x.numpy(), (scale,), count=40, phase=0.521)
        check = mp.ff.charge.EspGrid(p, x.numpy(), coulomb=COULOMB)
        ref = check.density_potential(*static_density(target))

        def rmse(v):
            return float(np.sqrt(np.mean((v - ref) ** 2)))

        for k, q in charge.items():
            values[k].append(rmse(check.potential(q.numpy())))
        for k, (_, params) in predictions.items():
            values[k + "_full"].append(rmse(check.density_potential(*static_density(params))))
    return {k: [v[1], v[0], v[2]] for k, v in values.items()}


@torch.no_grad()
def evaluate(job):
    folder, name, start, raw_hash, axis_hash = job
    if sha(folder / "cache" / name) != raw_hash or sha(folder / "density" / name) != axis_hash:
        raise ValueError(name)
    d = torch.load(folder / "cache" / name, map_location="cpu", weights_only=True)
    local = torch.load(folder / "density" / name, map_location="cpu", weights_only=True)
    base = offsets(d["n"])
    rows = []
    for i in torch.where(d["holdout"])[0].tolist():
        count = int(d["n"][i])
        sl = slice(int(base[i]), int(base[i]) + count)
        source = dict(
            core=d["z"][sl].double(),
            shell_population=d["pop"][sl],
            shell_inverse_width=d["width"][sl],
            dipole=d["mu"][sl],
            quadrupole=d["theta"][sl],
        )
        predictions = {}
        qs = {}
        for k, v in TABLES.items():
            if torch.is_tensor(v):
                qs[k] = v[start : start + count]
            else:
                p = {col: t[start : start + count] for col, t in v.items()}
                mu, theta = moments(
                    p["coefficients"], local["axes"][sl], local["frame_mask"][sl]
                )
                predictions[k] = (
                    p["charge"],
                    dict(
                        core=source["core"],
                        shell_population=p["shell_population"],
                        shell_inverse_width=p["shell_inverse_width"],
                        dipole=mu,
                        quadrupole=theta,
                    ),
                )
        net = int(d["net"][i])
        scores = measure(
            d["x"][sl],
            d["z"][sl],
            d["equivalent"][sl],
            net,
            source,
            d["q"][sl],
            qs,
            predictions,
        )
        rows.append(dict(uid=d["uid"][i], group=d["group"][i], net=net, scores=scores))
        start += count
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arms", nargs="+")
    p.add_argument("--stage", type=Path)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    root = args.root
    stage = args.stage or root
    torch.set_num_threads(1)
    parent = sha(stage / "cache/manifest.json")
    geometry = sha(stage / "density/manifest.json")
    if (parent, geometry) == (NATIVE_CACHE, NATIVE_DENSITY):
        training_inputs(root)
        split_name = "split-molpy.tsv"
        n_held = 12707
    elif (parent, geometry) == (CACHE, DENSITY) and sha(root / "split.tsv") == SPLIT:
        split_name = "split.tsv"
        n_held = 14450
    else:
        raise ValueError("Wrong cache")
    raw = read_json(stage / "cache/manifest.json")["blocks"]
    axes = read_json(stage / "density/manifest.json")["blocks"]
    split = [s.split() for s in (root / split_name).read_text().splitlines()]
    selected = [(i, r) for i, r in enumerate(split) if int(r[2])]
    ids = np.array([i for i, _ in selected])
    init(root, args.arms, ids)
    tasks = []
    start = 0
    for name, digest in raw.items():
        tasks.append((stage, name, start, digest, axes[name]))
        if sha(stage / "cache" / name) != digest:
            raise ValueError(f"Changed cache block {name}")
        t = torch.load(stage / "cache" / name, weights_only=True, map_location="cpu")
        start += int(t["n"][t["holdout"]].sum())
    if start != len(TABLES["e1"]):
        raise ValueError("Mismatched atom count")
    rows = []
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for j, block in enumerate(pool.imap(evaluate, tasks)):
            rows.extend(block)
            if j % 20 == 0:
                print("evaluated", len(rows), flush=True)
    if [r["uid"] for r in rows] != [r[0] for _, r in selected] or len(rows) != n_held:
        raise ValueError("Inconsistent IDs")
    dest = root / ("projection-" + "-".join(args.arms))
    with gzip.open(dest.with_suffix(".jsonl.gz"), "wt") as f:
        for r in rows:
            print(json.dumps(r, allow_nan=False), file=f)
    scores = {k: np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    groups = np.array([r["group"] for r in rows])
    out = compare(scores, groups, np.array([r["net"] for r in rows]))
    out["columns"] = ["esp_1.6", "dipole_D", "esp_2.0"]
    if "b5x" in args.arms and "b5" in args.arms:
        out["expanded_minus_base"] = {
            kind: paired(scores["b5x_" + kind] - scores["b5_" + kind], groups)
            for kind in ("full", "direct", "project")
        }
    save_json(out, dest.with_suffix(".json"))
    print({k: v["mean"] for k, v in out["all"]["metrics"].items()})


if __name__ == "__main__":
    main()
