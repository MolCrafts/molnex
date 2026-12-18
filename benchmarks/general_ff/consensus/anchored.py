"""Freeze the supplied-conformer prior without reading the evaluation conformer."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from chemistry import mapped_mol
from conditioned.registry import RELEASE
from conditioned.table import coordinates, load_model
from consensus.candidate import profile
from consensus.measure import FROZEN, PANELS
from consensus.prepare import FILES, read_inputs, read_receipt
from consensus.project import kkt, objective, solve
from export_system import B8M
from medium.charge_table import graph_for
from medium.validate_reference import checked, digest, read
from reference import ELEMENTS
from train import save_json

SPEC = "7430faa048137b3ce4d36f9c49e75daa384e5929f416fd7eb2ac22e54ea3c83f"
POOL = {}


@torch.inference_mode()
def predict(net, g, x, poses):
    if len(poses) != 8:
        raise ValueError("Eight auxiliary conformers required")
    h, q0 = net.features(g, True)
    eq = g["equivalent"].numpy()
    anchor = net.adapter(dict(g, x=x), h, q0).numpy()
    table = np.stack(
        [
            net.adapter(dict(g, x=torch.as_tensor(p, dtype=torch.double)), h, q0).numpy()
            for p in poses
        ]
    )
    stack = np.asarray(poses)
    q = solve(anchor, table, stack, eq)
    previous = solve(q0.numpy(), table, stack, eq)
    oracle = kkt(anchor, table, stack, eq)
    objective_now = objective(q, anchor, table, stack)
    if (
        objective_now
        > min(objective(a, anchor, table, stack) for a in (anchor, previous, table.mean(0))) + 1e-10
    ):
        raise ValueError("Anchored objective did not reach minimum")
    drift = float(abs(q.sum() - float(g["formal"].sum())))
    tie = float(np.abs(q[:, None] - q[None, :])[eq[:, None] == eq[None, :]].max())
    delta = float(abs(q - oracle).max())
    errors = dict(kkt=delta, tie=tie, drift=drift)
    charges = dict(c8a=q, single=anchor, c8=previous, mean8=table.mean(0), b8m=q0.numpy())
    return charges, errors


def one(task):
    s, x, positions, old = task
    mol = mapped_mol(s)
    q, errors = predict(POOL["model"], graph_for(mol), coordinates(x, mol), positions)
    errors["parent"] = max(float(abs(q[k] - old[k]).max()) for k in ("c8", "mean8", "b8m"))
    if max(errors.values()) > 1e-10:
        raise ValueError("Charge or prior discrepancy")
    return {k: v.tolist() for k, v in q.items()}, errors


def run(a):
    checked(a.root / "initial-spec.md", SPEC)
    source = read(checked(a.geometry / "probes/panel.json", PANELS["19"]))
    coordinates_by_id = {
        r["uid"]: r["x"] for r in source["records"] if r["band"].startswith("medium_")
    }
    seal = read_receipt(a.ensemble / "analysis/frozen.json", FROZEN, FILES)
    base = read(checked(a.ensemble / "analysis/charges.json", seal["charges"]))
    graphs, views = read_inputs(a.ensemble)
    tasks = {}
    for r in graphs:
        uid = r["uid"]
        if uid not in coordinates_by_id:
            continue
        valid = profile(views[uid])
        if not valid:
            continue
        tasks[uid] = (r["smiles"], coordinates_by_id[uid], [v["x"] for v in valid], base[uid])
    if len(coordinates_by_id) != 432 or len(tasks) != 423:
        raise ValueError("Wrong coverage")
    folder = a.root / "analysis"
    if (folder / "frozen.json").exists():
        raise FileExistsError("Already frozen")
    POOL["model"], _ = load_model(a.weights, ELEMENTS, B8M, *RELEASE)
    charges = {}
    errors = {}
    start = time.monotonic()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for k, (uid, (values, status)) in enumerate(
            zip(tasks, pool.imap(one, tasks.values()), strict=True), 1
        ):
            charges[uid] = values
            for name, v in status.items():
                errors[name] = max(errors.get(name, 0.0), v)
            if k % 100 == 0:
                print(k, round(time.monotonic() - start, 2), flush=True)
    save_json(charges, folder / "static.json")
    report = dict(
        protocol=SPEC,
        prior=FROZEN,
        model=RELEASE[0],
        sources=PANELS["19"],
        code=digest(Path(__file__)),
        charges=digest(folder / "static.json"),
        records=len(charges),
        errors=errors,
        workers=a.workers,
        seconds=time.monotonic() - start,
    )
    save_json(report, folder / "frozen.json")
    print(report, digest(folder / "frozen.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "geometry", "ensemble", "weights"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=8)
    torch.set_num_threads(1)
    run(p.parse_args())
