"""Re-evaluate the frozen SPLINTER diagnostic archive with the locked short-range forms."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from compare.contact_stats import INDEX
from compare.energies import GAFF, PAIRS
from nonbonded.identity import digest, read, save
from nonbonded.scoring import FIELDS, prepare, scores
from nonbonded.sealed import LOCK, require
from nonbonded.tables import R1

SITES = "1195d37d077f18cd95e5410e236aef5cc4d9b46b81d9a393b4e2b001f0265f5f"


def one(job):
    table_a, table_b, row, file = job
    if digest(file) != row["sha256"]:
        raise ValueError(file)
    with np.load(file) as f:
        x = f["coords"]
    if len(x) != row["n"]:
        raise ValueError(file)
    result = scores((table_a, table_b, x, row["j"] % 50 == 0))
    return row["start"], row["stop"], result


def run(a):
    t = time.monotonic()
    selected = require(a.root)
    static = read(a.production / "contacts/sites.json", SITES)
    old = read(a.base / "energies/index.json", INDEX)
    roster = read(a.base / "records/pairs.json", PAIRS)
    g = read(a.base / "records/gaff.json", GAFF)["tables"]
    if static["source"] != R1 or old["inputs"] != PAIRS or old["gaff"] != GAFF:
        raise ValueError("Different run")
    table = {}
    for uid, v in g.items():
        family, k = uid.split("/", 1)
        table[uid] = prepare(dict(**static["tables"][family][k], **v), selected)
    out = a.root / "evaluation/legacy"
    out.mkdir(exist_ok=True, parents=True)
    manifest = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for i in range(9):
            group = [v for v in roster["pairs"] if v["index"] == i]
            path = a.base / f"energies/{i}.npz"
            if digest(path) != old["archives"][str(i)]["hash"]:
                raise ValueError("Different reference")
            with np.load(path) as f:
                cp = f["r1_cloud"]
                point = f["r1"]
                vdw = f["gaff_lj"]
            jobs = [
                (table[r["left"]], table[r["right"]], r, a.cache / str(i) / f"{r['block']}.npz")
                for r in group
            ]
            data = {k: np.full(len(cp), np.nan) for k in FIELDS}
            for first, end, result in pool.map(one, jobs, chunksize=4):
                for k, r in result.items():
                    data[k][first:end] = r
            if not all(np.isfinite(v).all() for v in data.values()):
                raise ValueError(i)
            check = {}
            for k, prior in (("cp", cp), ("point", point), ("vdw", vdw)):
                check[k] = float(np.max(abs(data[k] - prior)))
                np.testing.assert_allclose(data[k], prior, atol=1.0e-9, rtol=1.0e-13)
            output = out / f"{i}.npz"
            np.savez(output, **data)
            manifest[str(i)] = dict(
                rows=len(cp),
                groups=len(group),
                max_error=check,
                pivot=float(data["pivot"].min()),
                residual=float(data["residual"].max()),
                file=digest(output),
            )
            print(i, len(cp), check, round(time.monotonic() - t, 1), flush=True)
    print(
        save(
            out / "index.json",
            dict(
                archives=manifest,
                reference=INDEX,
                sites=SITES,
                lock=LOCK,
                script=digest(Path(__file__)),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "production", "base", "cache"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(p.parse_args())
