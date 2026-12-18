"""Map the new polar vector once into stock AMOEBA rigid frames, without MD callbacks."""

from __future__ import annotations

import molpy as mp
import numpy as np
import torch

from field_response import common as c
from medium import shards
from native_rank import export, frames
from native_release import finite
from nonbonded import pair_export
from pyramidal import atoms, geometry, readout
from pyramidal import observations as o

PROFILES = ("point", "dipole", "quadrupole")
WATER = "[O:1]([H:2])[H:3]"
SHAPE = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.9266272, 0.0]])


def branch(rank, enabled, *, rigid=True, steps=0):
    c.require(
        type(rank) is int
        and rank in (0, 1, 2)
        and type(enabled) is bool
        and (rank > 0 or not enabled),
        "Invalid permanent rank",
    )
    c.require(rigid is True and type(steps) is int and steps == 0, "Only rigid single points")
    return dict(
        permanent_rank=rank,
        polarization=False,
        penetration=False,
        short_range="off",
        steps=0,
        profile="gas22",
    )


def table(g, rule, sites, pred, hidden, rank, mode=None, weights=None):
    """The optional parameter uses only hidden states. No coordinates or DFT values."""
    branch(rank, mode is not None)
    c.require(
        (mode is None) == (weights is None) and mode in (*readout.METHODS, None),
        "Unrequested parameter",
    )
    rec = dict(z=g["z"].tolist(), bonds=g["pairs"].tolist(), q=pred["charge"].tolist())
    c.require(
        abs(sum(rec["q"])) < 1.0e-10 and 0 < len(rec["z"]) <= 80 and not g["formal"].any(),
        "Unrecognized molecule",
    )
    if rank:
        coeff = pred["coefficients"]
        c.require(
            coeff.shape == (len(g["z"]), (0, 2, 5)[rank]) and torch.isfinite(coeff).all(),
            "Wrong rank or coefficients",
        )
        rec.update(recipe=rule.tolist(), coeff=coeff.tolist())
    else:
        c.require(set(pred) == {"charge"}, "Extra readout at rank zero")
    if mode is not None:
        c.require(sites and len({s.family for s in sites}) == 1, "Unsupported mixture of sites")
        ids = [s.nitrogen for s in sites]
        kinds = np.asarray([readout.FAMILIES.index(s.family) for s in sites])
        h = hidden[ids].numpy() if mode == "C" else None
        rec.update(
            sites=[list(s) for s in sites],
            gamma=readout.infer(weights, mode, kinds, h).tolist(),
        )
    return rec


def compile_one(net, smiles, rank, mode=None, weights=None):
    g, sites, rule = o.prepare(smiles)
    c.require(net.profile == PROFILES[rank], "Wrong profile")
    ((pred, h),) = o.predict(net, [g])
    return table(g, rule, sites, pred, h, rank, mode, weights)


def cut(weights, elements, rank):
    branch(rank, False)
    name = PROFILES[rank]
    model, info = shards.load(weights, elements, name, expected_hash=o.BASE)
    c.require(set(info["used"]) == set(shards.names(elements, name)), "Unrequested weights")
    return model, info


def lab(row, x):
    """Differentiable physical field on the supplied geometry for reference checks only."""
    mu, theta = frames.original(row, x)
    if "gamma" in row:
        c.require("recipe" in row and "sites" in row, "Missing dipole frame")
        basis = geometry.directions(x, row["sites"])
        mu = basis.apply(mu, x.new_tensor(row["gamma"]))
    return mu, theta


def place(row, x):
    x = np.asarray(x, dtype=float)
    c.require(x.shape == (len(row["z"]), 3) and np.isfinite(x).all(), "Geometry required")
    edges = np.asarray(row["bonds"])
    d = mp.Box(mp.core.Cell.undefined()).bond_lengths(x, edges)
    c.require(d.min() > 0.55 and d.max() < 2.8, "Wrong geometry")
    out = {k: row[k] for k in ("z", "q", "bonds")}
    if "recipe" in row:
        mu, theta = lab(row, torch.from_numpy(x))
        adj = frames.neighbors(row)
        out["frames"] = [
            frames.choose(x, adj, i, m, t)
            for i, (m, t) in enumerate(zip(mu.numpy(), theta.numpy(), strict=True))
        ]
    return out


def partner(x, site):
    """A water probe near the NH2, moved outward until the two fragments are disjoint."""
    direction = (
        geometry.directions(torch.as_tensor(x, dtype=torch.double), [site]).normal[0].numpy()
    )
    for height in np.arange(3.25, 14.0, 0.5):
        for s in (1.0, -1.0):
            y = SHAPE + x[site[1]] + s * height * direction
            d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, y)
            if d.min() > 1.9 and d.max() < 21.5:
                return y
    raise ValueError("Water probe is outside the supported window")


def deck(rows, coords, rank, dest):
    a, b = rows
    x, y = coords
    settings = branch(rank, "gamma" in a)
    c.require(b["z"] == [8, 1, 1], "Water probe required")
    width = (0, 2, 5)[rank]
    c.require(
        all((len(t["coeff"][0]) if "coeff" in t else 0) == width for t in rows), "Mixed ranks"
    )
    taper, cutoff = finite.gas_window(settings)
    xyz = np.concatenate([x, y])
    finite.check_distances(xyz, taper)
    c.require(
        mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, y).min() > 1.8,
        "Overlapping fragments",
    )
    text = export.program(settings, [])
    tables = {
        k: place(row, u) for k, row, u in zip(pair_export.NAMES, rows, coords, strict=True)
    }
    files = {"system.data": atoms.data(tables, xyz, rank > 0)}
    if rank:
        # 1–5 scaling does not cover long molecules. Discard *all* intramolecular
        # interactions in this isolated cross-energy experiment.
        text = text.replace(
            "neigh_modify every 1 delay 0 check yes\n",
            "neigh_modify every 1 delay 0 check yes exclude molecule/intra all\n",
        )
        files["system.prm"] = atoms.permanent(tables)
        files["system.key"] = (
            f"cutoff {cutoff:g}\ntaper {taper:g}\n"
            "polarization MUTUAL\npolar-iter 250\npolar-eps 1e-10\n"
        )
    c.require(
        "exclude molecule/intra all" in text and "run 0" in text and "polar/rspace" not in text,
        "Unexpected terms",
    )
    files["system.in"] = text
    if set(a["z"] + b["z"]) <= set(pair_export.MASS):
        c.require(
            files["system.data"]
            == pair_export.geometry(tables, xyz, rank > 0, names=tuple(tables))
            and (not rank or files["system.prm"] == export.parameters(tables)),
            "Changed common element file",
        )
    dest.mkdir()
    for name, content in files.items():
        (dest / name).write_text(content)
    return dict(
        molecules=tables,
        initial=xyz.tolist(),
        source=list(rows),
        profile="gas22",
        settings=settings,
        files={k: c.digest(dest / k) for k in files},
        network_calls_per_step=0,
        production=False,
    )
