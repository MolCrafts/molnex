"""Enumerate unused rigid pairs without reading energies, forces or predictions."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cross_domain.reserve import skeleton, skeleton_id
from generalization import placement
from nonbonded.identity import hashtext, pair, read

POSES = "6f70472e006c7cf78fe26f100002ceeb428de383ffa6b9ffa5d7fd405bc341ba"
SEED = "general-ff-59|supplement|"


def eligible(root, parent, earlier, atlas):
    data = read(root / "data/poses.json", POSES)
    m = data["monomers"]
    for a in m.values():
        a["x"] = np.array(a["x"])
    deny = placement.excluded(
        SimpleNamespace(root=root, parent=parent, earlier=earlier, atlas=atlas)
    )
    prior = placement.prior_monomers(parent)
    fit = {
        m[r[t]]["key"] for r in data["records"] if r["split"] == "fit" for t in ("left", "right")
    } | prior
    forbidden = {
        m[r[t]]["key"] for r in data["records"] if r["split"] == "dev" for t in ("left", "right")
    }
    fit_skeletons = {skeleton(k) for k in fit}
    hold = {
        k
        for k, x in m.items()
        if data["role"][k] == "confirm"
        and x["key"] not in fit | forbidden
        and skeleton(x["key"]) not in fit_skeletons
    }
    active = sorted(k for k, x in m.items() if x["key"] in fit or k in hold)
    for r in data["records"]:
        deny.add(skeleton_id(pair(m[r["left"]]["key"], m[r["right"]]["key"])))
    out = []
    for l, r in combinations_with_replacement(active, 2):
        a, b = m[l], m[r]
        z = a["z"] + b["z"]
        basis = sum(placement.AOS[i] for i in z)
        if len(z) > 19 or basis > 400:
            continue
        name = pair(a["key"], b["key"])
        uid = hashtext(SEED + name)
        broad = skeleton_id(name)
        if broad in deny:
            continue
        p = dict(
            key=uid,
            pair=hashtext(name),
            left=l,
            right=r,
            basis=basis,
            category=placement.species(z),
            seen=2 - int(l in hold) - int(r in hold),
            skeleton=broad,
        )
        cache = {}
        p["poses"] = placement.poses(p, m, cache)
        if not cache.keys() <= data["orientations"].keys():
            continue
        for k, v in cache.items():
            np.testing.assert_array_equal(v["x"], data["orientations"][k]["x"])
        out.append(p)
    unique = {}
    for row in sorted(out, key=lambda r: r["key"]):
        unique.setdefault(row["skeleton"], row)
    return data, list(unique.values()), len(hold), len(deny)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for q in ("root", "parent", "earlier", "atlas"):
        p.add_argument(q, type=Path)
    data, rows, n, excluded = eligible(**vars(p.parse_args()))
    print(len(rows), n, excluded)
    print(Counter((r["seen"], r["category"]) for r in rows))
