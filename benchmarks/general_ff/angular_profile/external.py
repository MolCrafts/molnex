"""Run the upstream ByteFF-26 graph model and LJEs operator on eligible scans only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import official
import torch
from official_pairs import DATA

from angular_profile.samples import DESIGN, join
from angular_profile.samples import NATIVE as SPEC
from nonbonded.identity import digest, parse, save
from rigid_force import upstream


def evaluate(root, base, source, permit=None):
    book, rows = join(root, base, permit)
    torch.set_num_threads(1)
    env = official.provenance(source)
    print(official.load(), flush=True)
    names = sorted({r[k] for r in rows for k in ("left", "right")})
    if len(names) != (8 if permit else 16):
        raise ValueError("Wrong subset")
    catalog = {}
    for k in names:
        monomer = book["monomers"][k]
        g = parse(monomer["smiles"])
        if (
            g["net"]
            or g["z"] != monomer["z"]
            or g["bonds"] != monomer["bonds"]
            or g["key"] != monomer["key"]
        ):
            raise ValueError("Graph normalization")
        catalog[k] = g
    tables = dict(official.one(item) for item in catalog.items())
    if not all("params" in t["ff"] for t in tables.values()):
        raise ValueError("Incomplete ByteFF-26 support")
    DATA.update(catalog=catalog, tables=tables)
    out = {}
    residual = np.zeros(7)
    for r in rows:
        names = [r["left"], r["right"]]
        x = np.asarray([p["x"] for p in r["poses"]], float)
        values, check = upstream.evaluate(names, x)
        result = values[:, [0, 7, 8, 9]]
        if (
            result.shape != (len(x), 4)
            or not np.isfinite(result).all()
            or not np.isnan(values[:, 1]).all()
        ):
            raise ValueError("Wrong reference or unsupported domain")
        out[r["key"]] = dict(identity=r["identity"], role=r["role"], values=result.tolist())
        residual = np.maximum(residual, check)
    print("analytical comparison", residual)
    if not (residual < 1e-6).all():
        raise ValueError("Analytic mismatch")
    target = root / ("records/ff26-confirm.json" if permit else "records/ff26.json")
    if target.exists():
        raise FileExistsError(target)
    print(
        save(
            target,
            dict(
                design=DESIGN,
                spec=SPEC,
                permit=permit,
                source=env,
                program=digest(Path(__file__)),
                upstream=digest(Path(upstream.__file__)),
                comparison=residual.tolist(),
                records=out,
                tables={k: v["ff"] for k, v in tables.items()},
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "source"):
        p.add_argument(k, type=Path)
    p.add_argument("--permit")
    evaluate(**vars(p.parse_args()))
