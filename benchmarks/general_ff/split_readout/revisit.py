"""Reconstruct the already-scored 384 dimers, without new force supervision."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cloud_fit import sites
from coupled_fit import profiles
from medium_contacts import panel
from medium_fit import reference
from nonbonded.identity import digest, read, save
from rigid_force import radial
from split_readout import assemble, features, fit, metrics, source
from split_readout import kernel as k
from split_readout.kernel import checked

ORIGINAL = "1090d94c15557c126899c08c1dd1eff4fea128e73f3c7a7d39af5559340d5ef0"
STATIC = "e74085397535b9092382745c9de35587bc0e4464b1fc4a3bca4e7ccf1be8b86e"
SHARED = "ed2af28d1dd15b2f5978853616d0a05145aed746060f4577d7530e23201d537c"


def parent(path, pin):
    h = read(path.with_suffix(".json"), pin)
    checked(h["arrays"] == digest(path), "Changed baseline predictions")
    with np.load(path, allow_pickle=False) as f:
        return dict(f), h


def sitebook(rows, doc, large, static, joint, weights, projection):
    args = SimpleNamespace(
        weights=weights, root=joint, mode="joint", static=static, release=fit.STATIC, fitted=None
    )
    elements = sorted(
        {z for _, r in rows for key in ("left", "right") for z in doc["monomers"][r[key]]["z"]}
    )
    checked(tuple(elements) == k.ELEMENTS, "Unexpected chemical coverage")
    gen = profiles.Generator(args, elements)
    matrices = {("60_" + m): w for m, w in gen.original.items()}
    for n, folder in ((65, large), (78, joint)):
        for mode in ("static", "mutual"):
            matrices[str(n) + "_" + mode] = source.pair_weights(folder, n, mode)
    index = sorted({r[key] for _, r in rows for key in ("left", "right")})
    table = {}
    site = []
    offsets = {}
    pos = 0
    for name in index:
        mol = doc["monomers"][name]
        s = mol["smiles"]
        base, corrected, h = gen.isolated(s)
        matrix, fields = sites.table_input(base[0], h, gen.t)
        np.testing.assert_allclose(fields[:, 0], corrected["q"], rtol=0, atol=1e-11)
        checked(corrected["z"] == mol["z"] and mol["split"] == "confirm", "Unmatched graph")
        site.append(k.arrays(mol["z"], fields[:, 0], matrix, projection))
        table[name] = (gen.scalar(s, matrices), dict(corrected, grid=base[0]["grid"]))
        offsets[name] = (pos, len(mol["z"]))
        pos += len(mol["z"])
    checked(
        len(index) == 128 and len(gen.cache) == len({doc["monomers"][n]["smiles"] for n in index}),
        "Missing or repeated graph pass",
    )
    return table, np.concatenate(site), offsets, gen.info


def pair(r, doc, table, offsets):
    x = panel.cartesian(doc, r, True)
    a, b = r["left"], r["right"]
    (t, ua), (v, ub) = table[a], table[b]
    out, _ = reference.pair(t, v, x)
    d, dist = radial.displacement(x, len(ua["z"]))

    def charge(l, r):
        e, f = radial.charge(l, r, d, dist)
        return np.column_stack((e, f))

    cloud = np.column_stack((out["cp"], out["cp_force"]))
    delta = charge(ua, ub) - charge(t[0], v[0])
    ind = np.column_stack((out["pol"], out["pol_force"]))
    cols = dict(
        r1=cloud + delta,
        cloud=cloud,
        induced=ind,
        r=dist.ravel(),
        unit=(d / dist[..., None]).reshape(-1, 3),
        slices=np.repeat([[*offsets[a], *offsets[b]]], 3, axis=0),
        n=np.full(3, dist[0].size),
    )
    for head in ("60", "65", "78"):
        for mode in ("static", "mutual"):
            name = head + "_" + mode
            cols[mode[0] + head] = (
                np.column_stack((out[name], out["f_" + name]))
                - cloud
                - (ind if mode == "mutual" else 0)
            )
    return cols


def prior_check(d, large, joint, previous):
    old, m = parent(large / "evaluation/predictions.npz", SHARED)
    new, g = parent(joint / "evaluation/predictions.npz", ORIGINAL)
    electric, h = parent(previous / "evidence/predictions.npz", STATIC)
    checked(
        g["prior"] == SHARED
        and m["keys"] == g["keys"] == h["keys"] == d["keys"].tolist()
        and m["indices"] == g["indices"] == h["indices"] == d["indices"].tolist(),
        "Baseline order",
    )
    for z in (old, new, electric):
        for key in ("names", "keys", "nearest"):
            np.testing.assert_array_equal(z[key], d[key])
    prepared = metrics.baseline(d)
    peaks = {}
    for version in ("60", "65", "78"):
        for profile in ("s", "p"):
            model = profile + version
            label = model + "r2"
            raw = new if version == "78" else old
            original = np.column_stack((raw[label].reshape(-1), raw["f_" + label].reshape(-1, 3)))
            peaks[model] = float(np.max(abs(prepared[model] - original)))
    for code, key in (("r2", "r1"), ("r2_joint", "cloud")):
        idx = h["engine"].index(code)
        peaks[code] = float(np.max(abs(electric["native"][:, idx].reshape(-1) - d[key][:, 0])))
    checked(max(peaks.values()) < 1e-5, ("Reconstructed prior differs", peaks))
    return peaks


def generate(root, large, contacts, static, joint, previous, weights):
    target = root / "cache/revisit.npz"
    checked(not target.exists(), "Existing retrospective input")
    doc = panel.inputs(contacts)
    rows = panel.selected(doc, "confirm", 384)
    book = assemble.load(root, fit.DESIGN)
    tab, z, offsets, origin = sitebook(rows, doc, large, static, joint, weights, book)
    print("encoded", len(tab), flush=True)
    parts = [pair(r, doc, tab, offsets) for _, r in rows]
    d = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    d.update(
        names=np.array([[r["left"], r["right"]] for _, r in rows]),
        category=np.array([r["category"] for _, r in rows]),
        face=np.array([r["face"] for _, r in rows]),
        indices=np.array([i for i, _ in rows]),
        pairs=np.array([r["pair"] for _, r in rows]),
        keys=np.array([r["key"] for _, r in rows]),
        nearest=np.array([[p["nearest"] for p in r["poses"]] for _, r in rows]),
    )
    peaks = prior_check(d, large, joint, previous)
    print(peaks, flush=True)
    x = np.concatenate(list(features.blocks(d, z, np.arange(1152))))
    test = np.arange(0, 1152, 71)
    parity = features.compare(d, z, test, x[test])
    np.savez(target, **d, x=x, site=z)
    print(
        save(
            target.with_suffix(".json"),
            dict(
                arrays=digest(target),
                program=digest(Path(__file__)),
                design=fit.DESIGN,
                parents=[SHARED, ORIGINAL, STATIC],
                controls=peaks,
                call=origin,
                parity=parity,
                labels=False,
            ),
        )
    )


def load(root, pin):
    target = root / "cache/revisit.npz"
    doc = read(target.with_suffix(".json"), pin)
    checked(
        doc["program"] == digest(Path(__file__))
        and doc["design"] == fit.DESIGN
        and doc["parents"] == [SHARED, ORIGINAL, STATIC]
        and digest(target) == doc["arrays"]
        and not doc["labels"]
        and max(doc["controls"].values()) < 1e-5,
        "Unverified reconstructed predictions",
    )
    with np.load(target, allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "large", "contacts", "static", "joint", "previous", "weights"):
        p.add_argument(name, type=Path)
    generate(**vars(p.parse_args()))
