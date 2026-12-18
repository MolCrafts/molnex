"""Freeze the graph-only and geometry inputs once 24A is signed, then build static tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from chemistry import features, mapped_mol
from conformers.data import DATA, inputs
from medium.batch import infer
from medium.shards import load
from medium.static_tables import charge_checks
from multiframe import freeze, latent, tables
from nonbonded.identity import digest, read, save
from predict import graph

PERMANENT = "fb393e95ae01655b7b6233ecbc1c60beda788da5860b023effa01b5858035da3"
SITES = ("b8m", "r1")
PUBLIC = ("uid", "smiles", "z", "net", "bonds", "offset", "frames", "start")


def features_only(records):
    rows = []
    for r in records:
        mol = mapped_mol(r["smiles"])
        f = features(mol)
        if f["pairs"].tolist() != r["bonds"] or [a["atomic_number"] for a in mol.atoms] != r["z"]:
            raise ValueError("Changed mapping")
        rows.append(dict(uid=r["uid"], z=r["z"], net=r["net"], graph=f))
    return rows


def require(root, work):
    freeze.require(work)
    if digest(root / "evidence/permanent.md") != PERMANENT:
        raise ValueError("Unsigned dipole diagnosis")


def stripped(root, work):
    require(root, work)
    h, a = inputs(root)
    dst = root / "external"
    x = dst / "coords.npy"
    np.save(x, a["coords"], allow_pickle=False)
    rows = [{k: r[k] for k in PUBLIC} for r in h["records"]]
    print(
        save(
            dst / "graphs.json",
            dict(
                data=DATA,
                release=freeze.OUT,
                code=digest(Path(__file__)),
                records=rows,
                coords=digest(x),
            ),
        )
    )


@torch.inference_mode()
def moments(rows, base, manifest):
    elements = sorted({z for r in rows for z in r["z"]})
    model, info = load(base / "shards/b8m", elements, "dipole", expected_hash=manifest)
    graphs = [graph(r["z"], r["graph"]) for r in rows]
    out = []
    worst = 0.0
    for group, result in infer(model, graphs):
        for g, v in zip(group, result, strict=True):
            r = rows[len(out)]
            p = v["physical"]
            if (
                set(v) != {"physical"}
                or set(p) != {"charge", "coefficients"}
                or p["coefficients"].shape != (len(r["z"]), 2)
            ):
                raise ValueError("Wrong permanent branch")
            worst = max(worst, charge_checks(p["charge"], r, g))
            t = torch.column_stack((p["charge"], p["coefficients"])).numpy().copy()
            if not np.isfinite(t).all():
                raise ValueError("Nonfinite permanent coefficients")
            out.append(t)
    if len(out) != len(rows):
        raise ValueError("Missing profile")
    return np.concatenate(out), dict(
        manifest=manifest, parameters=info["retained"], graphs=len(rows), error=worst
    )


def ours(root, work, source, b8m, r1):
    require(root, work)
    h = read(root / "external/graphs.json", source)
    if h["data"] != DATA or h["release"] != freeze.OUT or h["code"] != digest(Path(__file__)):
        raise ValueError("Changed graph source")
    rows = features_only(h["records"])
    dst = root / "evaluation"
    effective = tables.write(dst / "effective.npz", rows, source, b8m, r1, work)
    arrays = {}
    audits = {}
    for k, base in (("b8m", b8m), ("r1", r1)):
        arrays[k], audits[k] = moments(rows, base, latent.MODELS[k])
        print("permanent", k, audits[k], flush=True)
    np.savez(dst / "permanent.npz", **arrays)
    print(
        save(
            dst / "models.json",
            dict(
                release=freeze.OUT,
                source=source,
                data=DATA,
                effective=effective,
                code=digest(Path(__file__)),
                arrays=digest(dst / "permanent.npz"),
                diagnostic=PERMANENT,
                checks=audits,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    q = p.add_subparsers(dest="mode", required=True)
    q.add_parser("stripped")
    sub = q.add_parser("ours")
    sub.add_argument("source")
    sub.add_argument("b8m", type=Path)
    sub.add_argument("r1", type=Path)
    a = vars(p.parse_args())
    (stripped if a.pop("mode") == "stripped" else ours)(**a)
