"""Electrostatic component tables and independent interaction checks for 35."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from native_moments import program
from response_native import write_data, write_prm

from chemistry import features, mapped_mol
from cross_domain.freeze import B8M
from medium.shards import load
from nonbonded import induction
from nonbonded.identity import digest, save
from predict import graph
from three_body import samples

INPUT = "1e414301dbf17fdbcc9451eab9c97e5fbfd7c2eecbedc10746e672e773edc7a4"
FIELDS = ("p", "external_field", "direct")
FILES = ("system.in", "system.prm", "system.key", "system.data")


@torch.inference_mode()
def export(catalog, production):
    net, plan = load(production / "shards/b8m", (1, 6, 7, 8), "point", expected_hash=B8M)
    out = {}
    for uid, r in catalog.items():
        molecule = mapped_mol(r["smiles"])
        f = features(molecule)
        g = graph(r["z"], f)
        if [a["atomic_number"] for a in molecule.atoms] != r["z"] or g["pairs"].tolist() != r[
            "bonds"
        ]:
            raise ValueError("Atom mapping changed")
        q = net(g, reference=True)["physical"]["charge"].numpy()
        ties = f["equivalent"]
        if (
            abs(q.sum()) > 1e-10
            or r["net"] != 0
            or not np.isfinite(q).all()
            or any(np.ptp(q[ties == j]) > 1e-10 for j in np.unique(ties))
        ):
            raise ValueError("Invalid atomic charge")
        out[uid] = dict(
            r,
            q_e=q.tolist(),
            alpha_A3=induction.alpha(r, "element").tolist(),
            thole=induction.THOLE,
        )
    return out, plan


def masks(rows):
    n = [len(r["z"]) for r in rows]
    ids = np.repeat(np.arange(len(rows)), n)
    direct = ids[:, None] != ids[None, :]
    energy = direct.copy()
    for i, r in enumerate(rows):
        positions = np.flatnonzero(ids == i)
        energy[np.ix_(positions, positions)] = ~induction.exclusions(r)
    return direct, energy


def component(rows, x):
    q = np.concatenate([r["q_e"] for r in rows])
    pol = np.concatenate([r["alpha_A3"] for r in rows])
    d, e = masks(rows)
    values = induction.dense(x[None], q, pol, d, e)[0]
    error = np.max(abs(values[:3] - induction.mutual_reference(x, q, pol, d, e)))
    if error >= 1e-8 or values[4] >= 1e-10 or values[3] <= 0.0 or not np.isfinite(values).all():
        raise ValueError("Inconsistent induced field")
    return values[:3], dict(
        pivot=float(values[3]), residual=float(values[4]), error=float(error)
    )


def deck(dst, tables, names, x):
    dst.mkdir(parents=True, exist_ok=True)
    rows = {n: tables[n] for n in names}
    if mp.Box(mp.core.Cell.undefined()).pair_distance_bounds(x)[1] >= 22.0:
        raise ValueError("Inside taper")
    prm = write_prm(rows)
    if prm.count("mpole-14-scale 0") != 1 or prm.count("polar-14-intra 0") != 1:
        raise ValueError("Different AMOEBA parameters")
    prm = prm.replace("mpole-14-scale 0", "mpole-14-scale 0\nmpole-15-scale 0").replace(
        "polar-14-intra 0", "polar-14-intra 0\npolar-15-intra 0"
    )
    data = write_data([dict(species=k) for k in names], rows, x, True)
    key = "cutoff 24\ntaper 22\npolarization MUTUAL\npolar-iter 250\npolar-eps 1e-10\n"
    script = program(True, True).replace("run 5\n", "run 0\n")
    if not script.endswith("run 0\n"):
        raise ValueError("Only single points are requested")
    for file, body in zip(FILES, (script, prm, key, data), strict=True):
        (dst / file).write_text(body)
    return {file: digest(dst / file) for file in FILES}


def generate(root, production):
    data = samples.load(root, INPUT)
    tables, plan = export(data["catalog"], production)
    stamp = save(root / "models/local.json", tables)
    results = {}
    for item in data["entries"]:
        chunks = {}
        arr = []
        for k, names, x in samples.subsets(item, data["catalog"]):
            vals, numerics = component([tables[n] for n in names], x)
            files = deck(root / "inputs" / item["tag"] / k, tables, names, x)
            chunks[k] = dict(energies=vals.tolist(), checks=numerics, files=files)
            arr.append(vals)
        diff = arr[0] - np.sum(arr[1:], axis=0)
        results[item["tag"]] = dict(difference=diff.tolist(), subsets=chunks)
    tests = [z["checks"] for r in results.values() for z in r["subsets"].values()]
    limits = {k: (min if k == "pivot" else max)(r[k] for r in tests) for k in tests[0]}
    print("charges", stamp, "cases", len(tests), "checks", limits, flush=True)
    print(
        save(
            root / "validation/local.json",
            dict(
                input=INPUT,
                parameters=stamp,
                code=digest(Path(__file__)),
                model=plan,
                induction=digest(Path(induction.__file__)),
                fields=FIELDS,
                checks=limits,
                cases=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("production", type=Path)
    torch.set_num_threads(1)
    generate(**vars(p.parse_args()))
