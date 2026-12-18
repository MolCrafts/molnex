"""Vectorized vacuum intermolecular electrostatics from static tables.

The optimized, perturbed and random configurations of a given monomer always
share the same SDF-indexed charge vector. No network is imported here.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
from pathlib import Path

import molpy as mp
import numpy as np

from splinter_prepare import TEMPLATES, digest, load, save

AUDIT = "adf2c799c2abefdc446186bd98ab93c20e8e79cfe70f70e61f84fa3d4d3a2487"
MODELS = ("b5x_direct", "b5all_direct", "b5x_body", "b5all_body", "b7s", "b7e")
COULOMB = 332.0637132991921
DTYPE = np.dtype(
    [
        ("index", "i4"),
        ("pair", "i2"),
        ("kind", "i1"),
        ("min_r", "f8"),
        ("aug", "f8"),
        ("jun", "f8"),
        ("energy", "f8", (len(MODELS),)),
    ]
)


def scalar(x, left, right):
    """Independent evaluation in plain Python, including the Coulomb constant."""
    n = len(left[0])
    if len(x) != n + len(right[0]):
        raise ValueError("Wrong geometry length")
    dist = [[math.dist(a, b) for b in x[n:]] for a in x[:n]]
    v = [
        math.fsum(COULOMB * a * b / dist[i][j] for i, a in enumerate(q) for j, b in enumerate(p))
        for q, p in zip(left, right, strict=True)
    ]
    return min(min(r) for r in dist), v


def compute(x, left, right):
    if (
        left.ndim != 2
        or right.ndim != 2
        or left.shape[0] != right.shape[0]
        or x.ndim != 3
        or x.shape[1:] != (left.shape[1] + right.shape[1], 3)
    ):
        raise ValueError("Wrong dimensions")
    n = left.shape[1]
    xyz = np.asarray(x, dtype=np.float64)
    d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(xyz[:, :n], xyz[:, n:])
    if not np.isfinite(d).all() or (d <= 0).any():
        raise ValueError("Invalid intermolecular distances")
    packed = (left[:, :, None] * right[:, None, :]).reshape(len(left), -1)
    v = (COULOMB / d.reshape(len(x), -1)) @ packed.T
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite predictions")
    return d.min((1, 2)), v


def pair_info(a, b):
    la, lb = a["net"], b["net"]
    if la * lb:
        charge = "like" if la * lb > 0 else "opposite"
    else:
        charge = "one" if (la or lb) else "neutral"
    return dict(
        left=a["name"],
        right=b["name"],
        single=a["single"] or b["single"],
        charge=charge,
        net=[la, lb],
        trained=(a["overlap"] == "trained") + (b["overlap"] == "trained"),
    )


def checked(q, m):
    x = np.array([q[k] for k in MODELS], dtype=np.float64)
    if x.shape != (len(MODELS), len(m["z"])) or not np.isfinite(x).all():
        raise ValueError("Invalid charges")
    np.testing.assert_allclose(x.sum(1), m["net"], rtol=0, atol=1e-10)
    return x


def process(args):
    folder, cache, index, signature = args
    result = folder / "analysis"
    audit = load(folder / "audit.json", AUDIT)
    file = f"archive-{index}.json"
    plan = load(folder / "audit" / file, audit["files"][file])
    template = load(folder / "templates.json", TEMPLATES)["monomers"]
    book = load(result / "charges.json", signature)
    if (
        book["source"] != TEMPLATES
        or book["coulomb"] != COULOMB
        or tuple(book["methods"]) != MODELS
    ):
        raise ValueError("Wrong monomer contract")
    data = np.empty(plan["eligible"], dtype=DTYPE)
    offset = 0
    pairs = []
    examples = []
    err = 0.0
    names_hash = {}
    samples = np.random.default_rng(137 + index).choice(len(plan["blocks"]), 32, replace=False)
    for j, block in enumerate(plan["blocks"]):
        l_name, r_name = block["pair"].split("_")
        a, b = template["prot"][l_name], template["lig"][r_name]
        left = checked(book["tables"]["prot"][l_name], a)
        right = checked(book["tables"]["lig"][r_name], b)
        path = cache / str(index) / f"{block['block']}.npz"
        if digest(path) != block["sha256"]:
            raise ValueError("Wrong geometry cache")
        with np.load(path) as raw:
            x = raw["coords"]
            meta = raw["meta"]
            names = raw["names"]
        n = block["n"]
        if n != len(x) or n != len(names) or meta.shape != (n, 4):
            raise ValueError("Wrong population")
        out = data[offset : offset + n]
        out["index"], out["kind"], out["aug"], out["jun"] = meta.T
        out["pair"] = j
        out["min_r"], out["energy"] = compute(x, left, right)
        for k in sorted({0, n - 1, int(out["min_r"].argmin())}):
            dist, v = scalar(x[k].tolist(), left.tolist(), right.tolist())
            error = max(abs(dist - out["min_r"][k]), max(abs(np.asarray(v) - out["energy"][k])))
            err = max(err, float(error))
            if error > 1e-9:
                raise ValueError("Static energy cross-check failed")
        pairs.append(dict(**pair_info(a, b), block=block["block"], n=n))
        closest = int(out["min_r"].argmin())
        if j in samples:
            examples.append(
                dict(offset=offset + closest, name=names[closest].decode(), xyz=x[closest].tolist())
            )
        for k in range(len(MODELS)):
            bad = int(np.argmax(abs(out["energy"][:, k] - out["aug"])))
            names_hash[str(offset + bad)] = names[bad].decode()
        offset += n
    if (
        offset != len(data)
        or (np.diff(data["index"]) <= 0).any()
        or len(pairs) != len(plan["blocks"])
    ):
        raise ValueError("Incorrect order or counts")
    target = result / "energies" / f"{index}.npz"
    target.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(target, rows=data)
    info = dict(
        pairs=pairs,
        examples=examples,
        audit=AUDIT,
        table=signature,
        error=err,
        records=len(data),
        file=digest(target),
        worst_names=names_hash,
    )
    meta = result / "energies" / f"{index}.json"
    save(info, meta)
    print(index, len(data), err, flush=True)
    return digest(meta)


def evaluate(folder, cache, workers):
    result = folder / "analysis"
    signature = digest(result / "charges.json")
    args = [(folder, cache, i, signature) for i in range(10)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        markers = pool.map(process, args)
    save(
        dict(
            audit=AUDIT,
            charges=signature,
            methods=MODELS,
            archives=markers,
            code=digest(Path(__file__)),
        ),
        result / "manifest.json",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    evaluate(args.folder, args.cache, args.workers)
