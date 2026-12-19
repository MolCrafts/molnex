"""Write the verified geometry index used by both scoring environments."""

from __future__ import annotations

from collections import Counter

import numpy as np
from splinter_prepare import digest, load, save
from splinter_score import AUDIT

from compare.components import cli, geometries
from medium.contacts import prior


def index(a):
    data = load(a.root / "records/catalog.json")
    preds = load(a.root / "records/catalog-official.json")
    aux = a.root / "records/scan"
    aux.mkdir(exist_ok=True)
    audit = load(a.base / "audit.json", AUDIT)
    result = []
    for i in range(-1, 9):
        old, info = prior(a.earlier / "analysis", i)
        if i >= 0:
            name = f"archive-{i}.json"
            blocks = load(a.base / "audit" / name, audit["files"][name])["blocks"]
        for j, (sl, p, x, _, _) in enumerate(geometries(a, i, info["pairs"], old)):
            left = ("scan/" if i < 0 else "prot/") + p["left"]
            right = ("scan/" if i < 0 else "lig/") + p["right"]
            ff = all("params" in preds[k]["ff"] for k in (left, right))
            pol = all("params" in preds[k]["pol"] for k in (left, right))
            if i < 0:
                k = j
                path = aux / f"{k}.npz"
                np.savez(path, coords=x)
                sig = digest(path)
            else:
                k = p["block"]
                sig = blocks[k]["sha256"]
            n = len(data[left]["z"])
            if x.shape != (p["n"], n + len(data[right]["z"]), 3) or not ff:
                raise ValueError((left, right))
            result.append(
                dict(
                    index=i,
                    block=k,
                    j=j,
                    left=left,
                    right=right,
                    n=p["n"],
                    start=sl.start,
                    stop=sl.stop,
                    sha256=sig,
                    pol=pol,
                    net=[data[left]["net"], data[right]["net"]],
                )
            )
    if len(result) != 8884 or len({(p["left"], p["right"]) for p in result}) != len(result):
        raise ValueError("Duplicate dimer")
    path = a.root / "records/pairs.json"
    save(
        dict(
            pairs=result,
            tables=digest(a.root / "records/catalog-official.json"),
            catalog=digest(a.root / "records/catalog.json"),
            audit=AUDIT,
        ),
        path,
    )
    print(
        digest(path),
        Counter(p["pol"] for p in result),
        sum(p["n"] for p in result if p["pol"]),
        flush=True,
    )


if __name__ == "__main__":
    index(cli().parse_args())
