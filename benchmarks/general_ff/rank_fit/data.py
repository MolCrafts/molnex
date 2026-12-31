"""Restore the original 30A fit/dev roster and frozen R1 coefficients."""

from __future__ import annotations

from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from chemistry import mapped_mol
from generalization.contacts import cartesian, sources
from generalization.geometry import pull
from native_rank import selection
from nonbonded.baseline import tables
from nonbonded.identity import digest
from nonbonded.sources import PRIMARY, groups

PROTOCOL = "e7dbf6b934a25cb3d5db9de47ad16a2f914923856aa8f7361f5a569950c81fd5"
PARENT = "2052d37818c722b59b74c97ac7ae6463dec49607d94eea5b1aa6d5435a87ee51"
SCHEMA = "60A"


def geometry(des, base, records):
    """No holdout labels. DES coordinates use the checked per-record atom offsets."""
    catalog = tables(des)
    names = set(records[:2244])
    for g, x, _ in groups(des, "des", choose=PRIMARY, labels=False):
        if g["pair"] in names:
            yield False, g, x, catalog[g["left"]], catalog[g["right"]]
    poses, catalog = sources(base)
    for r in poses["records"]:
        if r["split"] in PRIMARY:
            yield (
                True,
                r,
                cartesian(poses["orientations"], r),
                catalog[r["left"]],
                catalog[r["right"]],
            )


def incoming(des, base, previous):
    meta, values = pull(previous / "cache", "fitting", PARENT)
    rows = list(geometry(des, base, meta["records"]))
    if (
        len(rows) != 6852
        or [r[1]["pair"] for r in rows] != meta["records"]
        or sum(bool(r[0]) for r in rows) != 4608
        or not np.array_equal(values["has_force"], values["domain"])
    ):
        raise ValueError("Missing fit/dev records or force labels")
    return rows, meta, values


def moments(weights, rows):
    items = {}
    elements = set()
    for *_, a, b in rows:
        for s in (a, b):
            items[s["smiles"]] = (s["smiles"], None)
            elements.update(s["z"])
    cfg = dict(permanent_rank=2, penetration=True, polarization=True, short_range="off")
    info = selection.plan(weights, cfg, sorted(elements))
    tables, count = selection.evaluate(items, selection.load(weights, info), info)
    err = 0.0
    for *_, a, b in rows:
        for s in (a, b):
            row = tables[s["smiles"]]
            if row["z"] != s["z"] or row["net"] != s["net"]:
                raise ValueError("Changed atom order or net charge")
            for k in ("q", "core", "grid"):
                u, v = np.asarray(row[k]), np.asarray(s[k])
                if u.shape != v.shape or not np.isfinite(u).all() or not np.isfinite(v).all():
                    raise ValueError("Invalid charge parameters")
                err = max(err, float(np.max(np.abs(u - v))))
    if err > 1.0e-10 or count != len(items):
        raise ValueError(("Changed R1", err))
    return tables, dict(
        shards=info["files"], graphs=count, elements=sorted(elements), r1_error=err
    )


def development(base):
    poses, catalog = sources(base)
    diameters = {
        k: int(chemistry.distance_matrix(mapped_mol(r["smiles"])).max())
        for k, r in catalog.items()
    }
    rows = []
    for g in poses["records"]:
        if g["split"] != "dev":
            continue
        a, b = (catalog[g[k]] for k in ("left", "right"))
        n = len(a["z"])
        x = cartesian(poses["orientations"], g)
        bounds = mp.Box(mp.core.Cell.undefined()).pair_distance_bounds(x)
        rows.append(
            dict(
                number=len(rows),
                pair=g["pair"],
                category=g["category"],
                x=x,
                n=n,
                molecules=(a["smiles"], b["smiles"]),
                diameter=max(diameters[g[k]] for k in ("left", "right")),
                diatomic=min(n, len(b["z"])) == 2,
                farthest=float(bounds[:, 1].max()),
            )
        )
    if len(rows) != 512:
        raise ValueError("Invalid development contact set")
    return rows


def pilot(rows):
    categories = {}
    for i, r in enumerate(rows):
        categories.setdefault(r["category"], i)
    return sorted(
        {
            0,
            len(rows) - 1,
            *categories.values(),
            *(max(rows, key=lambda r: r[k])["number"] for k in ("diameter", "farthest")),
            *[i for i, r in enumerate(rows) if r["diatomic"]][:1],
        }
    )


def verify(root):
    if digest(Path(root) / "evidence/training.md") != PROTOCOL:
        raise ValueError("Different rank-two training protocol")
