"""Compute official graph tables and isolated FP32 induction without any reference fields.

Run in the separate ByteFF environment with the unmodified public code.
The input generator strips all observables and labels from the panel.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from nonbonded.identity import digest, read, save

CONFIRM = "780ae986da08d7809a101e2248645ae87a0c91a60f70373b57875d2298c1ce0e"


def catalogue(root):
    info = read(root / "panels.json", CONFIRM)
    result = {}
    for name, expected in (("independent", 768), ("alternate", 489)):
        h = read(root / name / "panel.json", info["panels"][name])
        if len(h["records"]) != expected or info["purpose"] != "confirm":
            raise ValueError("Wrong input catalogue")
        for row in h["records"]:
            key = row["uid"]
            if int(row["group"][:8], 16) / 2**32 < 0.8:
                raise ValueError("Expected held-out scaffold")
            base = dict(
                z=row["z"], bonds=row["graph"]["pairs"], net=row["net"], smiles=row["smiles"]
            )
            obj = result.setdefault(key, dict(base, frames={}))
            if any(obj[k] != v for k, v in base.items()) or name in obj["frames"]:
                raise ValueError("Inconsistent molecular identity")
            obj["frames"][name] = row["x"]
    if len(result) != 768 or any("independent" not in x["frames"] for x in result.values()):
        raise ValueError("Incorrect molecular count")
    return result


def generate(root, workers):
    from official import load, one, provenance
    from solver_precision import DATA, single

    meta = provenance(root)
    meta["models"] = load()
    catalog = catalogue(root)
    dst = root / "records"
    meta["catalog"] = save(dst / "catalog.json", catalog)
    meta.update(
        templates=len(catalog),
        induction="torch.float32",
        origin=CONFIRM,
        adapter=digest(Path(__file__)),
    )
    inputs = [(uid, dict(r, frames={})) for uid, r in catalog.items()]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        tables = dict(pool.map(one, inputs, chunksize=6))
    if tables.keys() != catalog.keys():
        raise ValueError("Different catalogue")
    DATA.update(catalog=catalog, tables=tables)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for uid, terms in pool.map(single, catalog, chunksize=6):
            if terms is not None:
                if set(terms["induced"]) != set(catalog[uid]["frames"]):
                    raise ValueError("Missing induced moment")
                tables[uid]["pol"].update(terms)
    for name, entry in meta["models"].items():
        counter = Counter()
        for uid, r in catalog.items():
            supported = set(r["z"]) <= set(entry["elements"])
            result = tables[uid][name]
            if supported != ("params" in result) or (
                supported and name == "pol" and "induced" not in result
            ):
                raise ValueError(("Unexpected coverage", name, uid, result.get("error")))
            counter["ok" if supported else "missing"] += 1
        entry.update(
            coverage=counter,
            max_drift=max(t[name]["drift"] for t in tables.values() if "params" in t[name]),
        )
        print(name, counter, entry["max_drift"], flush=True)
    meta["records"] = save(dst / "catalog-official.json", tables)
    print(
        meta["catalog"], meta["records"], save(dst / "catalog-official.meta.json", meta), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=6)
    generate(**vars(p.parse_args()))
