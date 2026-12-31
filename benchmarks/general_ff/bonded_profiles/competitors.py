"""Isolated external force fields. Store only one error vector per eligible molecule."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from compare import official
from field_response.common import digest, read, require, save
from torsion_scan import external


def errors(x, e, f, y, z):
    require(e.shape == y.shape and x.shape == f.shape == z.shape, "Wrong array shapes")
    require(np.isfinite(y).all() and np.isfinite(z).all(), "Nonfinite external result")
    de = y - e
    return [
        float(de.std()),
        float(np.sqrt(((f - z) ** 2).mean())),
        float(abs(np.ptp(y) - np.ptp(e))),
    ]


def scores(row, x, e, f):
    graph = None
    entries = {}
    for k, name in official.VERSIONS.items():
        if not set(row["z"]).issubset(official.MODELS[k][1]):
            entries[name] = "elements"
            continue
        if graph is None:
            graph = external.graph(row["uid"], dict(row, net=0), x)
        y, z = external.predict(graph, k, x)["full"]
        entries[name] = errors(x, e, f, y, z)
    return entries


class Inputs:
    """Read authenticated numerical arrays without importing internal model code."""

    def __init__(self, a):
        root = a.root / "records"
        spice = a.data == "spice"
        held = a.split == "confirmation"
        proof = read(root / (a.split + ("-target.json" if spice else "-targets.json")))
        token = proof["census" if spice else "panel"]
        if held:
            lock = read(root / "lock.json")
            require(
                lock["models"] and lock["census" if spice else "held"] == token, "Unsealed targets"
            )
        filename = "census.json" if spice else ("scans-46.json" if held else "scans-42.json")
        self.rows = read(root / filename, token)["records"][a.split]
        folder = a.base / a.split
        require(all(digest(folder / k) == v for k, v in proof["arrays"].items()), "Changed targets")
        self.x, self.e, self.f = (
            np.load(folder / (k + ".npy"), mmap_mode="r", allow_pickle=False)
            for k in ("x", "e", "f")
        )
        self.frames = np.cumsum([0] + [r["frames"] for r in self.rows])
        self.atoms = np.cumsum([0] + [r["frames"] * len(r["z"]) for r in self.rows])

    def __getitem__(self, i):
        lo, hi = self.atoms[i : i + 2]
        a, b = self.frames[i : i + 2]
        return (
            self.x[lo:hi].reshape(b - a, -1, 3).copy(),
            self.e[a:b],
            self.f[lo:hi].reshape(b - a, -1, 3),
        )


def run(a):
    info = external.models(a.reference, a.reference)
    data = Inputs(a)
    target = (
        a.root / "records" / (a.split + ("-target.json" if a.data == "spice" else "-targets.json"))
    )
    ids = list(range(len(data.rows[: a.limit])))
    require(0 <= a.part < a.parts <= len(ids) and a.chunk > 0, "Invalid slice")
    ids = ids[a.part :: a.parts]
    result = {}
    status = {k: Counter() for k in official.VERSIONS.values()}
    identity = dict(
        program=digest(__file__),
        inference=digest(external.__file__),
        official=digest(official.__file__),
        reference=info,
        data=a.data,
        targets=digest(target),
        split=a.split,
        fields=["relative_energy", "force_component", "barrier"],
        part=a.part,
        parts=a.parts,
        limit=a.limit,
    )
    for start in range(0, len(ids), a.chunk):
        indices = ids[start : start + a.chunk]
        path = a.out.parent / (a.out.name + f".{start}.part")
        if path.exists():
            doc = read(path)
            require(all(doc[k] == v for k, v in identity.items()), "Stale external predictions")
            rows = doc["rows"]
        else:
            rows = {data.rows[i]["uid"]: scores(data.rows[i], *data[i]) for i in indices}
            blob = dict(**identity, rows=rows)
            path.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
                json.dump(blob, f, sort_keys=True, allow_nan=False)
            Path(f.name).replace(path)
        require(
            set(rows) == {data.rows[i]["uid"] for i in indices}
            and len(rows) == len(indices)
            and not (rows.keys() & result.keys()),
            "External coverage",
        )
        for values in rows.values():
            require(set(values) == set(status), "Missing external method")
            for key, v in values.items():
                status[key][v if isinstance(v, str) else "scored"] += 1
        result.update(rows)
        if start % (4 * a.chunk) == 0:
            print(a.data, a.split, a.part, len(result), len(ids), status, flush=True)
    record = dict(**identity, status=status, rows=result)
    if a.out.exists():
        require(read(a.out) == record, "Changed external results")
        token = digest(a.out)
    else:
        token = save(a.out, record)
    print(status, token, flush=True)
    for start in range(0, len(ids), a.chunk):
        path = a.out.parent / (a.out.name + f".{start}.part")
        path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "base", "reference", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("data", choices=("spice", "scan"))
    parser.add_argument("split", choices=("dev", "confirmation"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=32)
    run(parser.parse_args())
