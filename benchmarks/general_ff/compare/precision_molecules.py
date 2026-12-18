"""Repeat only the induced-moment column at the precision of the official example."""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from compare.catalog import SCORES, args, panel
from compare.molecular import DATA, score, validate_tables
from compare.molecular_stats import summary
from nonbonded.identity import digest, read, save

MOMENTS = "62b132f6670b20a8be3832b32c0a1b1dd44dd3398b349c15f247dad1c52077e9"


def main(a):
    torch.set_num_threads(1)
    cat, tables, meta = validate_tables(a.root)
    dest = a.audit / "precision"
    moments = read(dest / "molecular.json", MOMENTS)
    if moments["source"] != meta["records"]:
        raise ValueError("Mismatched source")
    required = {k for k, v in tables.items() if "induced" in v["pol"]}
    if set(moments["tables"]) != required:
        raise ValueError("Different coverage")
    for uid, cols in moments["tables"].items():
        if set(cols) != {"energy", "induced"} or set(cols["induced"]) != set(cat[uid]["frames"]):
            raise ValueError("Changed moment keys")
        tables[uid]["pol"].update(cols)
    info = read(a.run / "analysis/selected.json")
    file = a.run / "analysis/selected.pt"
    if digest(file) != info["tables"]:
        raise ValueError("Template fingerprint mismatch")
    r1 = torch.load(file, map_location="cpu", weights_only=True)
    old = read(a.run / "analysis/records.json", SCORES)
    prior = read(
        a.root / "records/molecular.json", read(a.root / "records/molecular.meta.json")["scores"]
    )
    cases = panel(a)
    DATA.update(cases=cases, catalog=cat, tables=tables, previous={r["key"]: r for r in old}, r1=r1)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        rows = list(pool.map(score, range(len(cases)), chunksize=8))
    if len(rows) != 3248 or max(r["external_check"] for r in rows) >= 1e-9:
        raise ValueError("Incomplete scores")
    for r, t in zip(rows, prior, strict=True):
        if r["key"] != t["key"] or r["scores"].keys() != t["scores"].keys():
            raise ValueError("Different comparison")
        for k, v in r["scores"].items():
            if k != "pol":
                np.testing.assert_allclose(v, t["scores"][k], rtol=0, atol=1e-10)
    stamp = save(dest / "single-scores.json", rows)
    result = summary(rows)
    print(
        save(
            dest / "single-results.json",
            dict(program=digest(Path(__file__)), source=MOMENTS, records=stamp, **result),
        )
    )
    for name in ("independent", "second", "matched", "both"):
        g = result["groups"][name]["common"]
        print(
            name, g["n"], {k: np.round(v["mean"][:2], 6).tolist() for k, v in g["metrics"].items()}
        )


if __name__ == "__main__":
    p = args()
    p.add_argument("audit", type=Path)
    p.add_argument("--workers", type=int, default=5)
    main(p.parse_args())
