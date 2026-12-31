"""Versioned PubChem vacuum roster for 32. No model output can enter selection."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import scaffold_registry as registry
import scaffold_spice as spice
from chemistry import features, mapped_mol
from conformers import bound
from multiframe.external import CONFIRM
from nonbonded.identity import digest, read, save
from reference import DEBYE

SOURCE = spice.SOURCE
SPEC = "b55a6fae2df0b2bdda335ad16bdfa67982d73211d724348d851d855588ecfbf9"
BOHR = 0.529177210903


def roster(f):
    seen, _, counts, skip = spice.scan(f)
    historical = spice.history(seen)
    items = []
    for identity, row in historical.items():
        item = dict(row, key=identity, subset=f[row["uid"]]["subset"].asstr()[0])
        items.append(item)
    total = sum(v for k, v in counts.items() if k.startswith("SPICE PubChem "))
    reasons = Counter(skip.values())
    reasons["training_side"] = len(seen) - len(items)
    if len(items) + sum(reasons.values()) != total:
        raise ValueError("Incomplete census")
    return items, dict(counts=counts, total=total, excluded=reasons, exceptions=skip)


def field(g, name, shape, unit):
    d = g[name]
    if d.shape != shape or d.attrs["units"] != unit:
        raise ValueError((name, d.shape, shape, d.attrs.get("units")))
    x = d[:].astype(float)
    if not np.isfinite(x).all():
        raise ValueError((g.name, name))
    return x


def record(g, r):
    k, n = r["frames"], len(r["z"])
    mu = field(g, "scf_dipole", (k, 3), "elementary_charge*bohr")
    x = field(g, "conformations", (k, n, 3), "bohr")
    _, center = mp.op.center_points(x)
    origin = mu - r["net"] * center
    metrics = {}
    if {"mbis_charges", "mbis_dipoles"} <= set(g):
        q = field(g, "mbis_charges", (k, n, 1), "elementary_charge")
        p = field(g, "mbis_dipoles", (k, n, 3), "elementary_charge*bohr")
        base = mp.ff.charge.molecular_dipoles(x, q[..., 0])
        pos = mp.ff.charge.molecular_dipoles(x, q[..., 0], p)
        factor = BOHR * DEBYE

        def diff(a, b):
            return mp.op.vector_lengths(a - b) * factor

        v = diff(pos, mu)
        alt = diff(mp.ff.charge.molecular_dipoles(x, q[..., 0], -p), mu)
        metrics = dict(
            error=float(v.mean()),
            maximum=float(v.max()),
            sign=float(alt.mean()),
            monopole=float(diff(base, mu).mean()),
            unshifted=float(diff(pos, origin).mean()),
            charge=float(abs(q.sum(1) - r["net"]).max()),
        )
    x = x * BOHR
    origin = origin * BOHR * DEBYE
    lengths = mp.Box(mp.core.Cell.undefined()).bond_lengths(x, r["bonds"])
    if not (0.4 <= lengths.min() and lengths.max() <= 4.0):
        raise ValueError((g.name, "Bond length", lengths.min(), lengths.max()))
    m = mapped_mol(r["smiles"])
    eq = features(m)["equivalent"]
    floor = bound.projection(x, origin, r["net"], eq)
    summary = dict(
        mbis=metrics,
        bonds=[float(lengths.min()), float(lengths.max())],
        bound=floor,
        mean_origin=float(mp.op.vector_lengths(center).mean()),
        unique=mp.core.AtomPartition(eq).n_classes,
    )
    return x, origin, summary


def run(root, source, confirm):
    if (
        digest(root / "evidence/acceptance.md") != SPEC
        or source.stat().st_size != 37479271148
        or digest(source) != SOURCE
    ):
        raise ValueError("Unverified source")
    if any((root / "records" / name).exists() for name in ("data.npz", "data.json")):
        raise ValueError("Keep the signed conformer data intact")
    panel = read(confirm / "panels.json", CONFIRM)
    frozen = read(confirm / "independent/panel.json", panel["panels"]["independent"])["records"]
    held = {v["group"] for v in frozen}
    if len(held) != 768:
        raise ValueError("Earlier holdout changed")
    held = registry.project(held)
    coords = []
    target = []
    audit = []
    cursor = off = 0
    with h5py.File(source, "r") as f:
        items, info = roster(f)
        print(len(items), info["excluded"], flush=True)
        for j, r in enumerate(items):
            x, y, m = record(f[r["uid"]], r)
            r.update(start=cursor, offset=off, previous=r["group"] in held)
            audit.append(m)
            coords.append(x.reshape(-1, 3))
            target.append(y)
            cursor += len(x)
            off += x.size // 3
            if (j + 1) % 512 == 0:
                print(j + 1, cursor, flush=True)
    counts = Counter(int(r["net"]) for r in items)
    print("coverage", counts, cursor, flush=True)
    path = root / "records/data.npz"
    np.savez(path, coords=np.concatenate(coords), dipoles=np.concatenate(target))
    source_data = dict(
        input=SOURCE,
        protocol=SPEC,
        confirm=CONFIRM,
        source=digest(Path(__file__)),
        projection=digest(Path(bound.__file__)),
        molpy=mp.__version__,
        numpy=np.__version__,
        arrays=digest(path),
        records=items,
        quality=audit,
        census=info,
        frames=cursor,
        charges=counts,
        groups=len({r["group"] for r in items}),
    )
    print(save(path.with_suffix(".json"), source_data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "confirm"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
