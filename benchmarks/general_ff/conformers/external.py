"""Official parameters and FP32 intramolecular polarization in the ByteFF environment.

The input contains graphs and coordinates only. The reference dipoles never
enter the worker. All frames of a graph receive the same static charge table.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save

STATE = {}


def one_graph(r):
    from official import one
    from solver_precision import DATA, single

    uid = r["uid"]
    source = dict(r, frames={})
    _, result = one((uid, source))
    for label, element in STATE["models"].items():
        t = result[label]
        if ("params" in t) != (set(r["z"]) <= set(element["elements"])):
            raise ValueError((uid, label, t.get("error")))
    size = len(r["z"]) * r["frames"]
    if "params" not in result["pol"]:
        return uid, result, None
    pos = r["offset"]
    x = STATE["coords"][pos : pos + size].reshape(r["frames"], -1, 3)
    source["frames"] = dict(enumerate(x.tolist()))
    DATA.update(catalog={uid: source}, tables={uid: result})
    key, terms = single(uid)
    if uid != key or list(terms["induced"]) != list(range(len(x))):
        raise ValueError("Frame mapping")
    mu = np.asarray(list(terms["induced"].values()), dtype=np.float32)
    if mu.shape != x.shape or not np.isfinite(mu).all():
        raise ValueError("Induction shape")
    return uid, result, mu.reshape(size, 3)


def generate(root, work, source, workers):
    import solver_precision
    from official import load, provenance

    data = root / "external"
    h = read(data / "graphs.json", source)
    if not h["release"] or not 1 <= workers <= 10:
        raise ValueError("Unsigned graph panel")
    record = read(work / "release/manifest.json", h["release"])
    if record["task"] != "24A" or digest(work / "evidence/freeze.md") != record["freeze"]:
        raise ValueError("24A not signed")
    rows = h["records"]
    if (
        len(rows) != 5397
        or sum(r["frames"] for r in rows) != 269621
        or len({r["uid"] for r in rows}) != len(rows)
    ):
        raise ValueError("Wrong population")
    if digest(data / "coords.npy") != h["coords"]:
        raise ValueError("Geometry mismatch")
    x = np.load(data / "coords.npy", allow_pickle=False, mmap_mode="r")
    meta = provenance(root)
    models = load()
    STATE.update(models=models, coords=x)
    mu = np.full(x.shape, np.nan, dtype=np.float32)
    tables = {}
    coverage = Counter()
    offset = 0
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for i, (uid, t, v) in enumerate(pool.map(one_graph, rows, chunksize=4)):
            r = rows[i]
            m = len(r["z"]) * r["frames"]
            if (
                uid != r["uid"]
                or r["offset"] != offset
                or ("params" in t["pol"]) != (v is not None)
            ):
                raise ValueError("Graph or induction misalignment")
            if v is not None:
                mu[offset : offset + m] = v
            for k in models:
                coverage[k] += int("params" in t[k])
            tables[uid] = t
            offset += m
            if (i + 1) % 256 == 0:
                print(i + 1, coverage, flush=True)
    if offset != len(x):
        raise ValueError("Wrong number of atoms")
    np.save(data / "induction.npy", mu, allow_pickle=False)
    meta.update(
        graphs=source,
        release24=h["release"],
        origin=h["data"],
        models=models,
        coverage=coverage,
        moments=digest(data / "induction.npy"),
        tables=save(data / "tables.json", tables),
        adapter=digest(Path(__file__)),
        solver=digest(Path(solver_precision.__file__)),
        induction="torch.float32",
    )
    print(coverage, save(data / "models.json", meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("source")
    p.add_argument("--workers", type=int, default=6)
    generate(**vars(p.parse_args()))
