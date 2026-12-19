"""Label-free R1, 31B and two official static references on the same 384 dimers."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from spherical import cross_distances

from cloud_fit import sites
from compare.energies import OFFICIAL, point
from cross_domain.freeze import B8M, PROJECTION
from fixed_fit.contract import digest, read, require, save
from generalization.history import electrostatic
from medium import shards
from medium_contacts import panel
from medium_fit import predictions
from medium_fit import reference as larger
from native_rank import reference
from nonbonded.induction import ELECTRIC
from rank_coulomb import geometry, physics
from reference import DEBYE, ELEMENTS
from static_cloud import lookup

METHODS = ("r0", "r1", "r2", "cloud", "ff", "pol")


def trim(site, rank, q=None, k=None):
    require(type(rank) is int and rank in range(3), "Unsupported rank")
    out = {x: site[x] for x in ("smiles", "net", "z", "core")}
    out.update(
        q=site["q"] if q is None else q.tolist(), grid=site["grid"] if k is None else k.tolist()
    )
    if rank:
        out.update(
            recipe=site["recipe"], coeff=[v[: (2 if rank == 1 else 5)] for v in site["coeff"]]
        )
    return out


def orientations(doc, rows, ids):
    order = {}
    for _, r in rows:
        for p in r["poses"]:
            for u, v in (("left", "a"), ("right", "b")):
                k = p[v]
                require(doc["orientations"][k]["id"] == r[u], "Graph mismatch")
                order[r[u]] = min(order.get(r[u], k), k)
    require(
        set(ids) == set(order) and len(ids) == len(set(order.values())), "Dipole roster mismatch"
    )
    return [order[k] for k in ids]


def moment(table, x):
    q = np.asarray(table["q"])
    m = q @ x
    if "recipe" in table:
        y = torch.as_tensor(x, dtype=torch.double)[None]
        mu = reference.moments({"site": table}, y, True)[0]
        m = m + mu[0].sum(0).numpy()
    require(m.shape == (3,) and np.isfinite(m).all(), "Non-finite moment")
    return m * DEBYE


def energy(a, b, x, distance=None):
    n, m = len(a["z"]), len(b["z"])
    d = cross_distances(x, n) if distance is None else distance
    require(d.shape == (len(x), n, m) and d.min() > 0, "Geometry mismatch")
    e = electrostatic(a, b, d)
    if "recipe" in a or "recipe" in b:
        require("recipe" in a and "recipe" in b, "Mixed permanent ranks")
        y = torch.as_tensor(x, dtype=torch.double)
        q = y.new_tensor(a["q"] + b["q"])
        mu, t = reference.moments({"a": a, "b": b}, y, True)
        i = torch.arange(n).repeat_interleave(m)
        j = torch.arange(n, n + m).repeat(n)
        total = reference.permanent(y, q, mu, t, i, j)
        e = e + ELECTRIC * total.numpy() - point(a["q"], b["q"], d, ELECTRIC)
    return e


def official(large, ids, doc):
    path = large / "records"
    card = read(path / "byteff.json", predictions.BYTEFF)
    require(card["fields"][2] == "ELEC", "Unexpected Pol term order")
    record = read(path / "active-official.meta.json", card["metadata"])
    tables = read(path / "active-official.json", record["records"])
    catalog = read(path / "active.json", record["catalog"])
    result = {}
    for k in ids:
        n = len(doc["monomers"][k]["z"])
        require(
            all(catalog[k][c] == doc["monomers"][k][c] for c in ("smiles", "z", "bonds", "key")),
            "Unmatched official table",
        )
        for m in ("ff", "pol"):
            atom = tables[k][m]["params"]["q"]
            require(
                len(atom) == n and np.isfinite(atom).all() and abs(sum(atom)) < 1e-5,
                "Invalid official charges",
            )
            result.setdefault(k, {})[m] = dict(q=atom)
    return result, record["records"]


@torch.inference_mode()
def controls(root, large, contacts, weights):
    torch.set_num_threads(1)
    require(digest(root / "evidence/training.md") == geometry.SPEC, "Changed protocol")
    doc, rows, ids = larger.roster(large, contacts, "confirm")
    prior, original, external = predictions.external(large, contacts)
    uids = orientations(doc, rows, ids)
    tables, source = official(large, ids, doc)
    net, _ = shards.load(weights / "b8m", ELEMENTS, "joint", expected_hash=B8M)
    elements = sorted({z for k in ids for z in doc["monomers"][k]["z"]})
    loaded = lookup.load(weights, lookup.plan(weights, elements))
    require(PROJECTION == digest(weights / "31B/projection.npz"), "Projection mismatch")
    err = 0.0
    mu = []
    for k, uid in zip(ids, uids, strict=True):
        site = doc["monomers"][k]
        name = site["smiles"]
        raw, (h, f) = physics.encode(name, net, loaded[2])
        require(raw["z"] == site["z"] and raw["net"] == 0, "Atom order")
        active = tables[k]
        active.update({f"r{r}": trim(raw, r) for r in range(3)})
        active["cloud"], base = lookup.predict(name, loaded)
        q, v = sites.correct(h, f, loaded[1], True)
        for col, target in (("q", q), ("grid", v), ("core", f[:, 3])):
            err = max(err, float(abs(np.array(active["cloud"][col]) - target).max()))
        x = np.asarray(doc["orientations"][uid]["x"])
        mu.append(np.stack([moment(active[m], x) for m in METHODS]))
    require(err < 1e-10, ("Different static reference", err))
    values = []
    for j, (_, r) in enumerate(rows):
        a, b = tables[r["left"]], tables[r["right"]]
        x = panel.cartesian(doc, r, True)
        d = cross_distances(x, len(a["r0"]["z"]))
        terms = [energy(a[c], b[c], x, d) for c in METHODS[:4]]
        ff = point(a["ff"]["q"], b["ff"]["q"], d, OFFICIAL)
        # Pol-25 contributes its unmodified ELEC channel. We never attribute
        # polarization, dispersion or exchange to this geometry's Coulomb energy.
        pol = external["terms"][j, :, 0]
        values.append(np.column_stack((*terms, ff, pol)))
    m = np.stack(mu)
    y = np.concatenate(values)
    require(
        y.shape == (1152, 6)
        and m.shape == (128, 6, 3)
        and np.isfinite(y).all()
        and np.isfinite(m).all(),
        "Incomplete controls",
    )
    peak = float(abs(y[:, 2] - original["cp"]).max())
    require(peak < 2.0e-7, ("Full R1 mismatch", peak))
    dest = root / "records/control.npz"
    require(not dest.exists(), "Already sealed")
    np.savez(dest, moment=m, energy=y)
    note = dict(
        protocol=geometry.SPEC,
        design=panel.DESIGN,
        indices=prior["indices"],
        pairs=prior["pairs"],
        keys=prior["keys"],
        graphs=ids,
        orientations=uids,
        methods=METHODS,
        r1=B8M,
        external=predictions.BYTEFF,
        official=source,
        cloud=lookup.SIGNED,
        projection=PROJECTION,
        geometry=predictions.BASE,
        rank_error=peak,
        site_error=err,
        arrays=digest(dest),
        program=digest(Path(__file__)),
    )
    print("controls", len(ids), len(y), peak, err, save(dest.with_suffix(".json"), note))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "large", "contacts", "weights"):
        p.add_argument(k, type=Path)
    controls(**vars(p.parse_args()))
