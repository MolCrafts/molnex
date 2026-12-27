"""Opt-in scalar monopole probe. Keep the production effective and high-ranked tables untouched."""

from __future__ import annotations

import shutil

import molpy as mp
import numpy as np
import torch

from field_response import common as c
from medium import shards
from native_rank import export
from native_release import finite
from native_tables import frames
from nonbonded import pair_export
from planar_roles import encode, linear, roles, score
from planar_roles.measure import BASE
from reference import ELEMENTS

RESULT = "0820e90606feb8dc4cfd23fb88ece96ee67f0c8f2b56495ac52a7398d2c37bbe"


def subset(root, weights, elements, kind, dest):
    """Copy only the R1 physical monopole and the requested Q contrast."""
    checked = c.read(root / "records/score.json", RESULT)
    c.require(
        checked["lock"] == score.LOCK
        and not checked["production"]
        and kind in linear.TASKS
        and checked["decisions"][kind]["signal"],
        "Missing supervised contrast",
    )
    w = score.sealed(root)
    q = w[linear.TASKS.index(kind), :, 0]
    book = c.read(weights / "manifest.json", BASE)
    files = shards.names(elements, "point")
    c.require(
        all(file in {"shared.pt", "charge.pt"} or file.startswith("z") for file in files),
        "Unexpected head",
    )
    dest.mkdir()
    for file in [*files, "manifest.json", "manifest.sha256"]:
        if file in files:
            c.require(
                c.digest(weights / file) == book["files"][file]["sha256"], "Changed R1 shard"
            )
        shutil.copyfile(weights / file, dest / file)
    np.save(dest / "role.npy", q)
    return dict(
        kind=kind,
        elements=elements,
        contrast=linear.array_digest(q),
        source=score.LOCK,
        files={f.name: c.digest(f) for f in dest.iterdir()},
    )


class Probe:
    """All graph computation happens in template(). Copies only map the signed parameters."""

    def __init__(self, directory, proof):
        c.require(
            proof["source"] == score.LOCK
            and proof["kind"] in linear.TASKS
            and {p.name: c.digest(p) for p in directory.iterdir()} == proof["files"],
            "Changed subset",
        )
        self.net, self.info = shards.load(
            directory, proof["elements"], "point", expected_hash=BASE
        )
        self.weights = np.load(directory / "role.npy", allow_pickle=False)
        c.require(
            self.weights.shape == (linear.SIZE,)
            and np.isfinite(self.weights).all()
            and linear.array_digest(self.weights) == proof["contrast"],
            "Missing Q",
        )
        self.kind = proof["kind"]

    @torch.inference_mode()
    def template(self, smiles):
        g, sites = encode.prepare(smiles)
        numbers = g["z"].tolist()
        c.require(
            0 < len(numbers) <= 80
            and sites
            and all(t.family == self.kind and numbers[t.twins[0]] == 1 for t in sites),
            "Not a supported hydrogen pair",
        )
        captured = []
        hook = self.net.backbone.register_forward_hook(
            lambda layer, args, res: captured.append(res.numpy())
        )
        try:
            out = self.net(g, reference=True)
        finally:
            hook.remove()
        c.require(
            len(captured) == 1
            and set(out) == {"physical"}
            and set(out["physical"]) == {"charge"},
            "Wrong graph branch",
        )
        q = out["physical"]["charge"].numpy()
        h = encode.message(captured[0], sites)
        cap = linear.LIMITS[0]
        delta = np.clip(h @ self.weights / np.sqrt(linear.SIZE), -cap, cap)
        c.require(
            np.isfinite(q).all()
            and abs(q.sum()) < 1.0e-10
            and all(q[t.twins[0]] == q[t.twins[1]] for t in sites),
            "Bad base charge",
        )
        return dict(z=numbers, bonds=g["pairs"].tolist(), sites=sites, q=q, change=delta)


def place(template, coords, apply=True):
    x = np.asarray(coords, dtype=float)
    z = template["z"]
    c.require(x.shape == (len(z), 3) and np.isfinite(x).all(), "Bad point coordinates")
    edges = np.array(template["bonds"])
    lengths = mp.Box(mp.core.Cell.undefined()).bond_lengths(x, edges)
    c.require(lengths.min() > 0.55 and lengths.max() < 2.8, "Wrong bonded geometry")
    pairs = [roles.assignment(t, x)[0] for t in template["sites"]]
    change = roles.changes(len(z), pairs, template["change"])
    q = template["q"] + change if apply else template["q"].copy()
    c.require(abs(q.sum()) < 1.0e-10, "Monopole drift")
    return dict(z=z, bonds=template["bonds"], q=q.tolist(), mapping=pairs)


def geometry(tables, xyz):
    """Point charges need atom identities and masses, with no vdW or element-pair database."""
    elements = sorted({z for row in tables.values() for z in row["z"]})
    c.require(set(elements) <= set(ELEMENTS), "Outside B8-M")
    kinds = {z: k for k, z in enumerate(elements, 1)}
    parts = []
    for row in tables.values():
        ids = [kinds[z] for z in row["z"]]
        masses = [mp.Element.by_number(int(z)).mass for z in row["z"]]
        parts.append((ids, masses, row["q"], row["bonds"]))
    return frames.cluster(parts, xyz, amoeba=False, padding=20.0)


def deck(template, x, y, dest, apply=True):
    """Rigid gas22 diagnostic, two copies, cross electrostatics only. No integration."""
    t = {k: place(template, a, apply) for k, a in zip(pair_export.NAMES, (x, y), strict=True)}
    xyz = np.concatenate((x, y))
    finite.check_distances(xyz, 22.0)
    c.require(
        mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, y).min() >= 1.4,
        "Overlapping copies",
    )
    req = dict(
        permanent_rank=0,
        polarization=False,
        penetration=False,
        short_range="off",
        steps=0,
        profile="gas22",
    )
    text = export.program(req, [])
    c.require(
        "pair_style coul/cut" in text
        and "exclude molecule/intra all" in text
        and "run 0" in text,
        "Unexpected native terms",
    )
    data = geometry(t, xyz)
    dest.mkdir()
    (dest / "system.data").write_text(data)
    (dest / "system.in").write_text(text)
    return dict(
        molecules=t,
        initial=xyz.tolist(),
        files={k: c.digest(dest / k) for k in ("system.data", "system.in")},
        steps=0,
        network_calls_per_step=0,
        applied=apply,
        production=False,
    )
