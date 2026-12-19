"""Prepare the larger training geometries using one frozen R1 pass per graph.

No 64 energies or force labels are opened here. Reconstruct the exact gas-phase
electrostatics and mutual response. The rank-two formulation is shared with 60.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from axes import recipes
from cluster_transfer import data
from generalization import channels
from medium_contacts import panel
from native_rank import selection
from native_release import weights
from native_tables import inference
from nonbonded.descriptors import interaction
from nonbonded.identity import digest, read, save
from nonbonded.induction import alpha
from rank_fit import terms
from rigid_force import radial

PROTOCOL = "5fbc30e5f70dc04c830f9b24fa08ab02148e7616ff634609367e2b75ab61bf0e"
PARENT = "f3512acf62769828f671d7d81384ec8d9ed251574334be1f8bbb3d0e0962ee75"
BASE = "433d13835d7072e299e15f43edb2c1fc0d7dded21f03df7a5d68bd9243fc8b82"
GEOMETRY = "476db6eead833b68451462a71e418c1090f52a91ed22cd2b1169181de2e9a3fe"
PARTS = {"fit": 2432, "dev": 320}
COLUMNS = (
    "atoms",
    "n",
    "r",
    "l",
    "u",
    "cp",
    "pol",
    "cp_force",
    "pol_force",
    "direction",
    "pair",
    "dev",
    "original",
    "rep0",
    "disp0",
)


def inputs(root, contacts):
    report = read(contacts / "records/geometry.json", GEOMETRY)
    if (
        digest(root / "evidence/training.md") != PROTOCOL
        or report["source"] != panel.DESIGN
        or report["code"] != digest(Path(panel.__file__))
        or selection.READOUTS["60A"] != BASE
    ):
        raise ValueError("Changed protocol or panel")
    doc = panel.inputs(contacts)
    rows = [r for part, count in PARTS.items() for r in panel.selected(doc, part, count)]
    if len(rows) != 2752 or len(set(r["pair"] for _, r in rows)) != 2752:
        raise ValueError("Invalid training geometry count")
    return doc, rows


def load(root, elements):
    p = selection.plan(root, data.setting("p60r2"), elements)
    s = selection.plan(root, data.setting("s60r2"), elements)
    net, w, t = selection.load(root, p)
    static, other = weights.readout(root, dict(s, version="60A"))
    if (
        p["short_range"] != s["short_range"]
        or p["short_range"] != BASE
        or static.shape != w.shape
        or any(not np.array_equal(v, other[k]) for k, v in t.items())
    ):
        raise ValueError("Mismatched head or projection")
    return net, t, np.stack((static, w), axis=1), dict(s=s, p=p)


@torch.inference_mode()
def encode(net, t, row):
    s = row["smiles"]
    info, g, ties, result, h = inference.evaluate_graph(s, net)
    table = inference.describe(s, info, ties, result, h)[0]
    category, values, prior = channels.basis(table, h, t)
    axis = recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
    coeff = result["physical"]["coefficients"].numpy()
    if (
        table["z"] != row["z"]
        or table["net"]
        or abs(sum(table["q"])) > 1e-9
        or coeff.shape != (len(row["z"]), 5)
        or not np.isfinite(coeff).all()
    ):
        raise ValueError("Invalid isolated R1 table")
    table.update(recipe=axis.tolist(), coeff=coeff.tolist(), alpha=alpha(table, "element").tolist())
    return table, category, values, prior


def tables(m, rows, root):
    ids = sorted({p[k] for _, p in rows for k in ("left", "right")})
    if len(ids) != 384 or any(m[k]["split"] not in PARTS for k in ids):
        raise ValueError("Graph coverage or training split")
    elements = sorted({z for k in ids for z in m[k]["z"]})
    net, proj, start, info = load(root, elements)
    atoms = {}
    descriptors = []
    cache = {}
    n = 0
    for k in ids:
        descriptor = encode(net, proj, m[k])
        cache[k] = descriptor[0]
        descriptors.append(descriptor[1:])
        atoms[k] = np.arange(n, n + len(m[k]["z"]), dtype=np.int32)
        n += len(m[k]["z"])
    kind, h, prior = [np.concatenate(v) for v in zip(*descriptors, strict=True)]
    print("encoder", len(cache), len(h), h.shape, flush=True)
    return dict(ids=ids, shards=info), cache, atoms, kind, h, prior, start


def compact(d, h, prior, kind):
    l, u = d["l"], d["u"]
    left = channels.NC * l + kind[u]
    right = channels.NC * u + kind[l]
    lookup, inv = np.unique(np.concatenate([left, right]), return_inverse=True)
    a, b = np.split(inv.astype(np.int32), 2)
    np.testing.assert_array_equal(lookup[a], left)
    np.testing.assert_array_equal(lookup[b], right)
    d.update(
        l=a,
        u=b,
        features=h.reshape(-1, channels.WIDTH)[lookup],
        prior=prior[lookup // channels.NC],
        kind=kind.astype(np.int32),
        lookup=lookup.astype(np.int64),
    )


def evaluate(doc, rows, cache, atoms, prior):
    checks = {}
    columns = {k: [] for k in COLUMNS}
    pivot = np.inf
    residual = 0.0
    zerr = np.zeros(2)
    first = next(j for j, (_, p) in enumerate(rows) if p["split"] == "dev")
    pilots = {u for u, _ in doc["probes"]}
    for num, (i, row) in enumerate(rows):
        x = panel.cartesian(doc, row, True)
        l, r = row["left"], row["right"]
        a, b = cache[l], cache[r]
        lo, up = atoms[l], atoms[r]
        d, dist = radial.displacement(x, len(lo))
        cloud, force = radial.charge(a, b, d, dist)
        full, qa = terms.fixed(a, b, x, force=True)
        pivot = min(pivot, qa["minimum_eigenvalue"])
        residual = max(residual, qa["residual"])
        if num in (0, len(rows) - 1, first, first - 1) or num % 97 == 0 or row["key"] in pilots:
            checks[num] = terms.check(a, b, x)
            orig, pf, _, _ = radial.induction(a, b, x)
            zerr = np.maximum(
                zerr,
                [np.max(abs(full["original"] - orig)), np.max(abs(full["original_force"] - pf))],
            )
        rep, disp = interaction(prior[lo], prior[up], dist)
        fields = dict(
            cp=cloud + full["delta"],
            cp_force=force + full["delta_force"],
            pol=full["polar"],
            pol_force=full["polar_force"],
            atoms=np.full(3, len(lo) + len(up), np.int32),
            n=np.full(3, len(lo) * len(up), np.int32),
            pair=np.full(3, num, np.int32),
            dev=np.full(3, row["split"] == "dev", bool),
            original=np.full(3, i, np.int32),
            direction=(d / dist[..., None]).reshape(-1, 3),
            r=dist.ravel(),
            l=np.broadcast_to(lo[None, :, None], dist.shape).ravel(),
            u=np.broadcast_to(up[None, None, :], dist.shape).ravel(),
            rep0=rep.sum((1, 2)),
            disp0=disp.sum((1, 2)),
        )
        for k, v in fields.items():
            columns[k].append(v)
        if (num + 1) % 256 == 0 or num == 0:
            print(num + 1, pivot, residual, zerr, flush=True)
    if not (pivot > 0 and residual < 1e-9 and np.max(zerr) < 1e-8):
        raise ValueError("Invalid polarization response")
    return {k: np.concatenate(v) for k, v in columns.items()}, dict(
        fd=checks, pivot=pivot, residual=residual, charge=zerr.tolist()
    )


def build(root, contacts, weights):
    torch.set_num_threads(1)
    t = time.monotonic()
    doc, rows = inputs(root, contacts)
    meta, cache, atoms, kind, h, prior, start = tables(doc["monomers"], rows, weights)
    d, qa = evaluate(doc, rows, cache, atoms, prior)
    compact(d, h, prior, kind)
    d["start"] = start
    if (
        len(d["n"]) != 8256
        or d["dev"].sum() != 960
        or d["n"].sum() != len(d["r"])
        or len(d["r"]) != len(d["direction"])
        or not all(np.isfinite(v).all() for v in d.values())
    ):
        raise ValueError("Incomplete packed geometry")
    out = root / "cache/geometry.npz"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    np.savez(out, **d)
    info = dict(
        **meta,
        checks=qa,
        protocol=PROTOCOL,
        source=GEOMETRY,
        initial=BASE,
        indices=[j for j, _ in rows],
        records=[p["pair"] for _, p in rows],
        arrays=digest(out),
        code=digest(Path(__file__)),
        seconds=time.monotonic() - t,
        terms=digest(Path(terms.__file__)),
        radial=digest(Path(radial.__file__)),
    )
    print(
        "checked",
        len(d["features"]),
        len(d["r"]),
        qa["charge"],
        info["seconds"],
        save(out.with_suffix(".json"), info),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "weights"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
