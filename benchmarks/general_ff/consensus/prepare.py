"""Check the numerical solve and cache all 672 fixed charge tables before scoring."""

from __future__ import annotations

import argparse
import multiprocessing
import time
from pathlib import Path

import numpy as np
import torch

import chemistry
from chemistry import mapped_mol
from conditioned.registry import RELEASE
from conditioned.table import load_model
from consensus.candidate import evaluate
from consensus.generate import PROTOCOL
from consensus.project import S, T
from export_system import B8M
from medium.charge_table import graph_for
from medium.validate_reference import checked, digest, read
from recorded_sources import sources_for
from reference import ELEMENTS
from train import load_weights, save_json

VIEWS = "a3adeffefdd549abc5a908dc5e077efbd3236ea8fc245ce06cb36cb851cd6862"
FIT = "935f9dc58214a9103996dd34f524cc4cf1f5259ab862de0bfe1f1d1af9dbfca3"
PREVIOUS = "ee5a9544d745ee76dd73efa4cdbc3e62410b9d6adf7a4737037a71847cffe570"
FILES = ("coordinates.py", "generate.py", "candidate.py", "project.py", "prepare.py")
MODEL = {}


def read_receipt(path, stamp, files, field="code"):
    """Verify the exact receipt and the complete set of programs that produced it."""
    result = read(checked(path, stamp))
    source = sources_for(path)
    if isinstance(files, str):
        expected = source(Path(__file__).with_name(files))
    else:
        expected = {k: source(Path(__file__).with_name(k)) for k in files}
    if result.get(field) != expected:
        raise ValueError(f"Wrong consensus sources in {path}")
    return result


def read_inputs(root):
    path = root / "analysis"
    checked(root / "initial-spec.md", PROTOCOL)
    result = read_receipt(
        path / "generation.json", VIEWS, ("generate.py", "coordinates.py"), "source"
    )
    rows = read(checked(path / "graphs.json", result["graphs"]))
    views = read(checked(path / "views.json", result["coordinates"]))
    if (
        len(rows) != 672
        or set(views) != {r["uid"] for r in rows}
        or any(set(r) != {"z", "net", "smiles", "group", "uid", "band", "source"} for r in rows)
    ):
        raise ValueError("Unexpected model input")
    return rows, views


def one(task):
    row, views = task
    mol = mapped_mol(row["smiles"])
    if row["z"] != [a["atomic_number"] for a in mol.atoms] or row["net"] != chemistry.net_charge(
        mol
    ):
        raise ValueError("Changed molecule")
    q, entry = evaluate(MODEL["net"], graph_for(mol), views, verify=True)
    return {k: v.tolist() for k, v in q.items()}, entry


def run(a):
    folder = a.root / "analysis"
    if (folder / "frozen.json").exists():
        raise FileExistsError("Already frozen")
    rows, views = read_inputs(a.root)
    parent = read(checked(a.geometry / "runs/b8mg/complete.json", FIT))
    if RELEASE != (parent["weights_sha256"], parent["key"], parent["step"]) or (S, T) != (
        parent["train"]["val"][3],
        parent["train"]["val"][1],
    ):
        raise ValueError("Changed prior or model")
    MODEL["net"], _ = load_model(a.weights, ELEMENTS, B8M, *RELEASE)
    start = time.monotonic()
    output = {}
    checks = {}
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        for k, (row, res) in enumerate(
            zip(rows, pool.imap(one, ((r, views[r["uid"]]) for r in rows)), strict=True), 1
        ):
            values, details = res
            output[row["uid"]] = values
            checks[row["uid"]] = details
            if k % 100 == 0:
                print(k, round(time.monotonic() - start, 2), flush=True)
    duration = time.monotonic() - start
    reference = load_weights(checked(a.geometry / "analysis/tables.pt", PREVIOUS), "cpu")
    common = []
    for r in rows:
        if r["source"] == "09":
            continue
        uid = r["uid"]
        known = reference[uid]
        common.append(float(abs(np.subtract(output[uid]["b8m"], known["b8m"].numpy())).max()))
        if r["source"] == "19" and checks[uid]["fallback"] != ("generated" not in known):
            raise ValueError("Report differing success coverage separately")
    if len(common) != 624 or max(common) > 1e-10:
        raise ValueError("B8-M mismatch")
    stats = {
        key: max(v[key] for v in checks.values())
        for key in ("drift", "tied", "feature_error", "kkt_error")
    }
    stats.update(parent_error=max(common))
    save_json(output, folder / "charges.json")
    save_json(checks, folder / "checks.json")
    report = dict(
        model=RELEASE[0],
        baseline=PREVIOUS,
        source=VIEWS,
        training=FIT,
        protocol=PROTOCOL,
        code={k: digest(Path(__file__).with_name(k)) for k in FILES},
        records=len(rows),
        teachers=sum(v["views"] for v in checks.values()),
        fallback=sum(v["fallback"] for v in checks.values()),
        parameters=[S, T],
        errors=stats,
        workers=a.workers,
        seconds_with_checks=duration,
        charges=digest(folder / "charges.json"),
        checks=digest(folder / "checks.json"),
    )
    save_json(report, folder / "frozen.json")
    print(
        report["records"],
        report["teachers"],
        report["fallback"],
        stats,
        digest(folder / "frozen.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "geometry", "weights"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", default=8, type=int)
    torch.set_num_threads(1)
    run(p.parse_args())
