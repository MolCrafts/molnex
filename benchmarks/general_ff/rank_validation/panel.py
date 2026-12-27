"""Identity, single-point geometry and graph catalog only. Never import raw QM values."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from nonbonded.identity import digest, explicit, read, save

COMPARISON = "d4955c17e0743d5077c24a35ba9c9825139cfc9f028a7193b062f212cf23fa6e"
DESIGN = "8653055bc964e87010598c15f189d7ee1f770cf8949a5ea4b89a634e52ea99ce"
POSES = "6f70472e006c7cf78fe26f100002ceeb428de383ffa6b9ffa5d7fd405bc341ba"
HISTORY = "db514ab94b1d7cb513b26caa72dbafb55a090d045312cb71d6546488cd99be95"
RANGES = ((0.59, 0.74), (0.8, 0.96), (1.0, 1.24))


def inputs(root):
    plan = read(root / "records/design.json", DESIGN)
    old = read(root / "base/data/poses.json", POSES)
    if (
        digest(root / "evidence/comparison.md") != COMPARISON
        or plan["source"] != POSES
        or len(plan["records"]) != 512
    ):
        raise ValueError("Unexpected protocol")
    return plan, old


def catalog(plan, old):
    active = sorted({r[k] for r in plan["records"] for k in ("left", "right")})
    if len(active) != 217:
        raise ValueError("Incorrect monomer coverage")
    return {
        s: dict(
            {k: old["monomers"][s][k] for k in ("smiles", "z", "bonds", "key")},
            net=0,
            frames={},
        )
        for s in active
    }


def pairs(root):
    """Construct all three rigid geometries in their original order."""
    plan, old = inputs(root)
    templates = catalog(plan, old)
    diam = {
        k: int(chemistry.distance_matrix(explicit(s["smiles"])).max())
        for k, s in templates.items()
    }
    orientations = old["orientations"]
    result = []
    probes = {q[0] for q in plan["probes"]}
    for j, r in enumerate(plan["records"]):
        u, v = r["left"], r["right"]
        a, b = templates[u], templates[v]
        n = len(a["z"])
        xyz = []
        for (lo, hi), p in zip(RANGES, r["poses"], strict=True):
            l, t = orientations[p["a"]], orientations[p["b"]]
            if (l["id"], t["id"]) != (u, v) or not lo <= p["ratio"] < hi:
                raise ValueError("Incorrect orientation or layer")
            xyz.append(
                np.concatenate(
                    (
                        np.asarray(l["x"]),
                        mp.op.transform_points(
                            np.asarray(t["x"], float), np.eye(3), p["shift"]
                        ),
                    )
                )
            )
        x = np.stack(xyz)
        d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, x)
        nearest = d[:, :n, n:].min((1, 2))
        np.testing.assert_allclose(
            nearest, [s["nearest"] for s in r["poses"]], atol=1.0e-10, rtol=0
        )
        if not (
            x.shape == (3, n + len(b["z"]), 3)
            and np.isfinite(x).all()
            and d.max() < 14.0
            and d[:, *np.triu_indices(x.shape[1], 1)].min() > 0.45
        ):
            raise ValueError("Incompatible gas14 snapshot")
        result.append(
            dict(
                number=j,
                pair=r["pair"],
                key=r["key"],
                left=u,
                right=v,
                category=r["category"],
                seen=r["seen"],
                basis=r["basis"],
                diameter=max(diam[u], diam[v]),
                probe=r["key"] in probes,
                n=n,
                x=x,
                nearest=nearest,
                farthest=float(d.max()),
                molecules=(a["smiles"], b["smiles"]),
                elements=sorted(set(a["z"] + b["z"])),
            )
        )
    if len({v["pair"] for v in result}) != 512 or sum(int(v["probe"]) for v in result) != 6:
        raise ValueError("Non-unique pairs or missing diagnostics")
    return result


def pilot(rows):
    ids = {0, len(rows) - 1}
    ids.update(r["number"] for r in rows if r["probe"])
    first = {}
    for j, r in enumerate(rows):
        first.setdefault((r["category"], r["seen"]), j)
    ids.update(first.values())
    ids.update(max(rows, key=lambda r: r[k])["number"] for k in ("diameter", "farthest"))
    return sorted(ids)


def prepare(root):
    plan, old = inputs(root)
    retained = catalog(plan, old)
    prior = root / "base/records"
    sig = read(prior / "panel-official.meta.json", HISTORY)
    templates = read(prior / "panel.json", sig["catalog"])
    common = templates.keys() & retained.keys()
    if len(common) != 202 or any(retained[k] != templates[k] for k in common):
        raise ValueError("Existing monomer identities changed")
    rows = pairs(root)
    path = root / "records/active.json"
    if path.exists():
        raise FileExistsError(path)
    print(
        len(rows),
        len(common),
        len(retained),
        max(r["farthest"] for r in rows),
        pilot(rows),
        flush=True,
    )
    print(save(path, retained))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    prepare(**vars(p.parse_args()))
