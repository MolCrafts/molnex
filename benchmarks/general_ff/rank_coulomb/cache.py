"""Bind fit and development frozen Coulomb labels to the graph and contact cache."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit.contract import digest, require, save
from medium_coulomb import ledger
from medium_fit import geometry as medium
from rank_coulomb import geometry

GEOMETRY = "3b6099d9422f1e05e3ca7d1e70c0422a265890abf73d0fc15ce901b2ed3d6ae1"
PARTS = ("fit", "dev")
PAIRS = ((1862, 4096, 2432), (225, 512, 320))
FRAMES = ((186908, 12288, 7296), (20750, 1536, 960))


def verify_catalog(ids, a):
    """DES and the first rigid panel intentionally keep separate atom offsets.

    Their 47 shared graphs have identical features. Only the rigid copies are
    dipole references. New medium graphs must be disjoint from both panels.
    """
    des, rigid, extra = (set(ids[i:j]) for i, j in ((0, 359), (359, 624), (624, 1008)))
    require(
        len(ids) == 1008
        and (len(des), len(rigid), len(extra)) == (359, 265, 384)
        and len(des & rigid) == 47
        and not (des | rigid) & extra
        and len(a["count"]) == len(a["net"]) == len(a["anchor"]) == 1008,
        "Wrong domain catalogues",
    )
    offsets = np.cumsum(np.r_[0, a["count"]], dtype=int)
    for name in sorted(des & rigid):
        i, j = ids.index(name), ids.index(name, 359)
        require(
            a["anchor"][i] == 0 and a["anchor"][j] == 1 and a["net"][i] == a["net"][j],
            "Ambiguous dipole reference or net charge",
        )
        for key in ("features", "fields"):
            np.testing.assert_array_equal(
                a[key][offsets[i] : offsets[i + 1]], a[key][offsets[j] : offsets[j + 1]]
            )


def balance(a):
    valid = a["valid"]
    mass = np.zeros(len(valid))
    stats = {}
    seen = set()
    for phase, part in enumerate(PARTS):
        for d, name in enumerate(geometry.PARTS):
            mask = (a["domain"] == d) & (a["dev"] == bool(phase)) & valid
            p = a["pair"][mask]
            n = np.bincount(p)
            groups = set(np.flatnonzero(n))
            require(
                len(groups) == PAIRS[phase][d] and len(p) == FRAMES[phase][d] and not groups & seen,
                "Split collision or incomplete label coverage",
            )
            seen |= groups
            mass[mask] = 1.0 / (len(groups) * n[p])
            np.testing.assert_allclose(mass[mask].sum(), 1.0, rtol=0, atol=1.0e-12)
            y = a["y"][mask]
            raw = a["mono"][mask]
            v = np.column_stack((raw, raw[:, None] + a["delta"][mask]))
            resid = abs(y[:, None] - v)
            stats[part + "_" + name] = dict(
                contacts=int(a["n"][mask].sum()),
                pairs=len(groups),
                frames=len(p),
                target=[float(y.min()), float(y.max())],
                mae=(resid * mass[mask, None]).sum(0).tolist(),
            )
    require(np.array_equal(mass > 0, valid), "Incorrect label mask")
    a["mass"] = mass
    return stats


def create(root, cloud, large, contacts, isolated, approval, fit, dev):
    meta, a = geometry.pull(root, "geometry", GEOMETRY)
    require(
        meta["program"] == digest(Path(geometry.__file__))
        and meta["coupling"] == digest(Path(geometry.physics.__file__))
        and meta["protocol"] == geometry.SPEC == digest(root / "evidence/training.md")
        and meta["cloud"] == geometry.CLOUD
        and meta["large"] == geometry.ADDED,
        "Wrong geometry",
    )
    old, x = geometry.pull(
        cloud, "fitting", geometry.CLOUD, ("mu", "y", "anchor", "valid", "mass", "cp")
    )
    doc, extra = medium.inputs(large, contacts)
    require(
        meta["indices"] == [i for i, _ in extra]
        and meta["records"] == [r["pair"] for _, r in extra],
        "Geometry order",
    )
    n = len(x["y"])
    m = len(x["mu"])
    np.testing.assert_array_equal(x["anchor"], a["anchor"][:m])
    np.testing.assert_array_equal(x["valid"], a["valid"][:n])
    np.testing.assert_allclose(x["cp"], a["mono"][:n], atol=1.0e-8, rtol=0)
    a["mu"] = np.full((len(a["count"]), 3), np.nan)
    a["mu"][:m] = x["mu"]
    a["y"] = np.full(len(a["valid"]), np.nan)
    a["y"][:n] = x["y"]
    ids = meta["book"]["ids"]
    anchors = meta["book"]["orientations"]
    verify_catalog(ids, a)
    require(m == 624 and set(ids[m:]) == set(anchors), "Wrong medium graphs")
    receipts = dict(fit=fit, dev=dev)
    refs = {}
    for phase, part in enumerate(PARTS):
        labels = ledger.extract(isolated, contacts, doc, part, receipts[part], approval)
        ix, y, dipoles, refs[part] = labels
        select = [i for i, r in extra if r["split"] == part]
        require(list(ix) == select, "Incorrect label ordering")
        mask = (a["domain"] == 2) & (a["dev"] == bool(phase))
        np.testing.assert_array_equal(
            a["pair"][mask],
            np.repeat(
                [len(old["records"]) + j for j, (_, r) in enumerate(extra) if r["split"] == part], 3
            ),
        )
        a["y"][mask] = y
        choices = {}
        for k in sorted(dipoles):
            choices.setdefault(doc["orientations"][k]["id"], k)
        for j, name in enumerate(ids[m:], m):
            if doc["monomers"][name]["split"] == part:
                require(
                    anchors[name] == choices[name] and a["anchor"][j] == 1 + phase,
                    "Dipole selection",
                )
                a["mu"][j] = dipoles[choices[name]]
    require(all(np.isfinite(v).all() for v in a.values()), "Missing labels")
    stats = balance(a)
    np.testing.assert_allclose(a["mass"][:n], 2 * x["mass"], rtol=0, atol=1.0e-12)
    dst = root / "cache/fitting.npz"
    np.savez(dst, **a)
    out = dict(
        protocol=geometry.SPEC,
        geom=GEOMETRY,
        arrays=digest(dst),
        units=old["units"],
        records=old["records"] + meta["records"],
        stats=stats,
        refs=refs,
        parts=receipts,
        approval=approval,
        program=digest(Path(__file__)),
        ledger=digest(Path(ledger.__file__)),
    )
    print(stats, refs)
    print(save(dst.with_suffix(".json"), out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root cloud large contacts isolated".split():
        p.add_argument(k, type=Path)
    for k in ("approval", *PARTS):
        p.add_argument(k)
    create(**vars(p.parse_args()))
