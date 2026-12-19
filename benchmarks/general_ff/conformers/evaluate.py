"""Compare identical SPICE geometries with one static graph export per parameterization."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import axes
from conformers import bound, capacity, export, external
from conformers.data import DATA, frame, inputs
from multiframe import confirm, freeze, tables
from nonbonded.identity import digest, read, save

DOMAINS = {"ff": (1, 6, 7, 8, 9, 15, 16, 17, 35, 53), "pol": (1, 3, 6, 7, 8, 9, 15, 16, 17)}
COLUMNS = ("mean", "rms", "p95", "max")


def errors(pred, truth):
    if pred.shape != truth.shape or not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("Wrong dipole arrays")
    d = np.linalg.norm(pred - truth, axis=-1)
    return [
        float(d.mean()),
        float(np.sqrt(np.mean(d**2))),
        float(np.quantile(d, 0.95)),
        float(d.max()),
    ]


def comparison(root, work, reference, ours, other):
    export.require(root, work)
    h, a = inputs(root)
    out = root / "evaluation"
    folder = root / "external"
    internal = read(out / "models.json", ours)
    official = read(folder / "models.json", other)
    known = read(reference / "records/catalog-official.meta.json", confirm.OTHER)
    graph_hash = internal["source"]
    graphs = read(folder / "graphs.json", graph_hash)
    if (
        official["graphs"] != graph_hash
        or graphs["release"] != internal["release"]
        or internal["release"] != freeze.OUT
        or official["release24"] != freeze.OUT
        or official["origin"] != DATA
        or internal["data"] != DATA
        or internal["code"] != digest(Path(export.__file__))
        or internal["diagnostic"] != export.PERMANENT
        or graphs["data"] != DATA
        or graphs["code"] != internal["code"]
        or internal["arrays"] != digest(out / "permanent.npz")
        or official["adapter"] != digest(Path(external.__file__))
        or official["solver"]
        != digest(Path(__file__).resolve().parents[1] / "compare/solver_precision.py")
        or official["moments"] != digest(folder / "induction.npy")
        or graphs["coords"] != digest(folder / "coords.npy")
        or any(
            official[k] != known[k]
            for k in ("commit", "release", "code", "assets", "torch", "rdkit", "numpy", "induction")
        )
        or official["induction"] != "torch.float32"
        or any(tuple(official["models"][k]["elements"]) != v for k, v in DOMAINS.items())
    ):
        raise ValueError("Different source, permanent export or official version")
    records = h["records"]
    if graphs["records"] != [{k: r[k] for k in export.PUBLIC} for r in records]:
        raise ValueError("Graph order")
    coords = np.load(folder / "coords.npy", allow_pickle=False, mmap_mode="r")
    np.testing.assert_array_equal(coords, a["coords"])
    public = read(folder / "tables.json", official["tables"])
    induced = np.load(folder / "induction.npy", allow_pickle=False, mmap_mode="r")
    rows = export.features_only(records)
    local, info = tables.open_tables(out / "effective.npz", rows, internal["effective"])
    if (
        info["input"] != graph_hash
        or set(public) != set(local)
        or induced.shape != coords.shape
        or induced.dtype != np.float32
    ):
        raise ValueError("Misaligned inputs")
    with np.load(out / "permanent.npz", allow_pickle=False) as f:
        permanent = dict(f)
    n = sum(len(r["z"]) for r in records)
    if set(permanent) != set(export.SITES) or any(
        v.shape != (n, 3) or not np.isfinite(v).all() for v in permanent.values()
    ):
        raise ValueError("Incomplete local coefficients")
    offset = 0
    results = []
    for i, (r, g, qa) in enumerate(zip(records, rows, h["quality"], strict=True)):
        uid = r["uid"]
        x, mu = frame(a, r)
        f = g["graph"]
        n = len(r["z"])
        recipe = axes.recipes(np.asarray(r["z"]), f["pairs"], f["equivalent"], f["node"])
        ez, ex = capacity.local(x, recipe)
        pred = {k: bound.dipole(x, q) for k, q in local[uid].items()}
        for k, v in permanent.items():
            q, cx, cz = v[offset : offset + n].T
            if abs(q.sum() - r["net"]) > 1e-10:
                raise ValueError("Unconserved physical charge")
            pred[k + "_q"] = bound.dipole(x, q)
            pred[k + "_mu"] = bound.dipole(x, q, ex * cx[:, None] + ez * cz[:, None])
        offset += n
        position = r["offset"]
        atom_mu = induced[position : position + n * len(x)].reshape(x.shape)
        for k, z in DOMAINS.items():
            t = public[uid][k]
            missing = sorted(set(r["z"]) - set(z))
            if missing:
                if t != {"missing": missing} or (k == "pol" and not np.isnan(atom_mu).all()):
                    raise ValueError("External graph missing")
                continue
            q = np.asarray(t["params"]["q"])
            if abs(q.sum() - r["net"]) > 1e-5:
                raise ValueError("External charge mismatch")
            if k == "pol":
                pred["pol_q"] = bound.dipole(x, q)
                pred[k] = bound.dipole(x, q, atom_mu.astype(float))
            else:
                pred[k] = bound.dipole(x, q)
        scores = {k: errors(p, mu) for k, p in pred.items()}
        if any(
            scores[k][1] + 1e-8 < qa["bound"]["rms"] for k in (*tables.PROFILES, "r1_q", "b8m_q")
        ):
            raise ValueError("Incompatible point projection")
        results.append(
            dict(
                uid=uid,
                group=r["group"],
                net=r["net"],
                frames=r["frames"],
                n=n,
                previous=r["previous"],
                elements=sorted(set(r["z"])),
                subset=r["subset"],
                scores=scores,
            )
        )
        if (i + 1) % 512 == 0:
            print(i + 1, flush=True)
    if any(sum(k in r["scores"] for r in results) != official["coverage"][k] for k in DOMAINS):
        raise ValueError("Wrong coverage")
    doc = dict(
        source=digest(Path(__file__)),
        input=DATA,
        release=freeze.OUT,
        ours=ours,
        official=other,
        columns=COLUMNS,
        results=results,
    )
    print(save(out / "scores.json", doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "reference"):
        p.add_argument(k, type=Path)
    p.add_argument("ours")
    p.add_argument("other")
    comparison(**vars(p.parse_args()))
