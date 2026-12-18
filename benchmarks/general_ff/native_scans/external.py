"""Run the upstream ByteFF-26 graph model and LJEs operator on eligible scans only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import official
import torch
from official_pairs import DATA

from nonbonded.identity import digest, parse, read, save
from rigid_force import upstream

DESIGN = "95c53fece9cb7aba9f17f54f4c25c0bc77ad77e85c44463f3d03773c9fdf3d32"
SPEC = "ca0f0648c96632a5b282053bf54f350dcb31125bc2c23d7e31b0dd0a3412f739"


def evaluate(root, base, source):
    book = read(base / "records/design.json", DESIGN)
    if digest(root / "evidence/spec.md") != SPEC:
        raise ValueError("Different protocol")
    torch.set_num_threads(1)
    env = official.provenance(source)
    print(official.load(), flush=True)
    rows = [r for r in book["records"] if r["role"] in {"fit", "dev"}]
    names = sorted({r[k] for r in rows for k in ("left", "right")})
    if len(rows) != 48 or len(names) != 16:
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
            result.shape != (10, 4)
            or not np.isfinite(result).all()
            or not np.isnan(values[:, 1]).all()
        ):
            raise ValueError("Wrong reference or unsupported domain")
        out[r["key"]] = dict(identity=r["identity"], role=r["role"], values=result.tolist())
        residual = np.maximum(residual, check)
    print("analytical comparison", residual)
    if not (residual < 1e-6).all():
        raise ValueError("Analytic mismatch")
    target = root / "records/ff26.json"
    if target.exists():
        raise FileExistsError(target)
    print(
        save(
            target,
            dict(
                design=DESIGN,
                spec=SPEC,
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
    evaluate(**vars(p.parse_args()))
