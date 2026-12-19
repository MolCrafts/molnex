"""Build the alternative input using only the registered molecular graphs."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np
from scale_panel import alt_geometry

import scaffold_registry as registry
from chemistry import mapped_mol
from conditioned.train_adapter import SELECTION
from medium.validate_reference import checked, digest, read
from train import save_json


def coordinate_views(row, alternative):
    x = np.asarray(row["x"], dtype=np.float64)
    if x.shape != (len(row["z"]), 3) or not np.isfinite(x).all():
        raise ValueError("Invalid coordinates")
    key = hashlib.sha256(("general-ff-19|perturb|" + row["uid"]).encode()).digest()
    noise = np.random.default_rng(int.from_bytes(key[:8], "big")).standard_normal(x.shape)
    yield "matched", x
    for name, t in (("noise01", 0.01), ("noise05", 0.05)):
        yield name, x + t * noise
    if alternative["x"] is not None:
        other = np.asarray(alternative["x"], dtype=np.float64)
        if other.shape != x.shape or not np.isfinite(other).all():
            raise ValueError("Invalid alternative")
        yield "generated", other


def build(root):
    file = root / "analysis/conformers.json"
    if file.exists():
        raise FileExistsError(file)
    book = read(checked(root / "probes/selection.json", SELECTION))
    if len(book["records"]) != 528 or not registry.original(book):
        raise ValueError("Input mismatch")
    out = {}
    for r in book["records"]:
        if "x" in r or "reference" in r:
            raise ValueError("Coordinate or target in graph list")
        mol = mapped_mol(r["smiles"])
        if [a["atomic_number"] for a in mol.atoms] != r["z"]:
            raise ValueError("Atom order changed")
        try:
            alt, reason = alt_geometry(mol)
        except (ValueError, RuntimeError) as exc:
            alt, reason = None, type(exc).__name__
        if alt is not None:
            x = np.asarray(alt["x"])
            if x.shape != (len(r["z"]), 3) or not np.isfinite(x).all():
                raise ValueError("Bad alternative")
        out[r["uid"]] = dict(x=alt["x"] if alt else None, reason=reason, band=r["band"])
    groups = {}
    for label in ("small", "medium", "large"):
        groups[label] = dict(
            Counter(
                k["reason"] or "valid" for k in out.values() if k["band"].startswith(label + "_")
            )
        )
    data = dict(
        selection=SELECTION,
        code=digest(Path(__file__)),
        molpy=mp.__version__,
        seed=137,
        implementation=digest(Path(alt_geometry.__code__.co_filename)),
        groups=groups,
        records=out,
    )
    save_json(data, file)
    print(groups, digest(file))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
