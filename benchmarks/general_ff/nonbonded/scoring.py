"""Evaluate frozen pair tables. The external parameter files are never inputs to our scores."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from spherical import cross_distances

from compare.energies import ALIAS, MM
from nonbonded.baseline import static, tables
from nonbonded.descriptors import interaction, parameters
from nonbonded.identity import digest, read, save
from nonbonded.induction import solve
from nonbonded.sealed import EXTERNAL, LOCK, require
from nonbonded.sources import groups, inventory

FIELDS = (
    "cp",
    "point",
    "vdw",
    "static",
    "mutual",
    "induced",
    "external_field",
    "nonmutual_field",
    "static_rep",
    "static_disp",
    "mutual_rep",
    "mutual_disp",
    "pivot",
    "residual",
)
PROPOSALS = ("static", "mutual")


def prepare(row, weights):
    return dict(
        row, profiles={k: parameters(row, np.asarray(weights[k]["weights"])) for k in PROPOSALS}
    )


def scores(task):
    a, b, x, verify = task
    if a is None or b is None:
        return {k: np.full(len(x), np.nan) for k in FIELDS}
    d = cross_distances(x, len(a["z"]))
    pol = solve(a, b, x, "element", verify)
    cp, point, vdw = static(a, b, d)
    values = dict(
        cp=cp,
        point=point,
        vdw=vdw,
        induced=pol[:, 0],
        external_field=pol[:, 1],
        nonmutual_field=pol[:, 2],
        pivot=pol[:, 3],
        residual=pol[:, 4],
    )
    for method in PROPOSALS:
        ca = a["profiles"][method]
        cb = b["profiles"][method]
        rep, disp = interaction(ca, cb, d)
        values[method + "_rep"] = rep.sum((1, 2))
        values[method + "_disp"] = disp.sum((1, 2))
        energy = cp + values[method + "_rep"] + values[method + "_disp"]
        if method == "mutual":
            energy += pol[:, 0]
        values[method] = energy
    if set(values) != set(FIELDS) or any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Invalid energy")
    return values


def combine(data):
    data["gaff"] = data["cp"] + data["vdw"]
    data["gaff_point"] = data["point"] + data["vdw"]
    data["induction_only"] = data["gaff"] + data["induced"]
    data["static_plus"] = data["static"] + data["induced"]
    data["mutual_off"] = data["mutual"] - data["induced"]
    data["static_point"] = data["static"] - data["cp"] + data["point"]
    return data


def reference(root, name, items):
    file = root / "external" / (name + ".npz")
    base = read(file.with_suffix(".json"))
    if (
        base["lock"] != LOCK
        or base["source"] != EXTERNAL
        or base["file"] != digest(file)
        or tuple(base["columns"]) != MM
        or base["code"] != digest(Path(__file__).with_name("external.py"))
    ):
        raise ValueError("Comparator mismatch")
    with np.load(file) as f:
        np.testing.assert_array_equal(f["records"], [r["record"] for r, _, _ in items])
        v = f["values"]
    if not np.array_equal(np.isfinite(v[:, :2]).sum(0), base["valid"]):
        raise ValueError("Comparator coverage")
    return dict(zip(ALIAS, v.T, strict=True)), base["file"]


def evaluate(root, name, workers):
    choices = require(root)
    book, cat = inventory(root)
    tbl = {k: prepare(v, choices) for k, v in tables(root).items()}
    modes = {"test"} if name == "des" else {"fig"}
    raw = list(groups(root, name, choose=modes, labels=True, unsealed=True))
    comp, ref = reference(root, name, raw)
    fit_fragments = {
        m
        for g in book["rosters"]["des"]
        if g["split"] == "fit"
        for m in book["labels"][g["pair"]].split("\n")
    }
    exclude = {}
    jobs = []
    descriptors = []
    for i, (g, x, lab) in enumerate(raw):
        l, u = g["left"], g["right"]
        n = len(cat[l]["z"])
        m = len(cat[u]["z"])
        net = np.array([cat[l]["net"], cat[u]["net"]])
        flag = l in tbl and u in tbl
        if not flag:
            for k in (l, u):
                if k not in tbl:
                    exclude[k] = cat[k]["smiles"]
        jobs.append((tbl.get(l), tbl.get(u), x, i % 8 == 0))
        keys = book["labels"][g["pair"]].split("\n")
        descriptors.append(
            dict(
                pair=np.full(len(x), g["pair"]),
                record=np.full(len(x), g["record"]),
                good=np.full(len(x), flag),
                nearest=cross_distances(x, n).min((1, 2)),
                ions=np.full(len(x), np.count_nonzero(net)),
                product=np.full(len(x), net.prod()),
                mono=np.full(len(x), min(m, n) == 1),
                unseen=np.full(len(x), len(set(keys) - fit_fragments)),
                **lab,
            )
        )
    blocks = []
    with ProcessPoolExecutor(workers) as pool:
        for i, y in enumerate(pool.map(scores, jobs, chunksize=8)):
            blocks.append(y)
            if not i % 800:
                print(i, flush=True)
    own = {k: np.concatenate([v[k] for v in blocks]) for k in FIELDS}
    info = {k: np.concatenate([v[k] for v in descriptors]) for k in descriptors[0]}
    combined = combine({**info, **comp, **own})
    if len(info["total"]) != (27199 if name == "des" else 75951):
        raise ValueError("Incomplete evaluation")
    if not np.array_equal(info["good"], np.isfinite(combined["static"])) or not np.array_equal(
        info["good"], np.isfinite(comp["ff_total"])
    ):
        raise ValueError("Unexpected support")
    folder = root / "evaluation"
    folder.mkdir(exist_ok=True)
    target = folder / (name + ".npz")
    np.savez(target, **combined)
    meta = dict(
        file=digest(target),
        excluded=exclude,
        lock=LOCK,
        external=ref,
        pivot=float(np.nanmin(own["pivot"])),
        residual=float(np.nanmax(own["residual"])),
        rows=len(info["total"]),
        records=len(raw),
        code=digest(Path(__file__)),
    )
    print(save(target.with_suffix(".json"), meta), meta, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name", choices=["des", "fig"])
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    evaluate(a.root, a.name, a.workers)
