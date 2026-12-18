"""Precompute neutral-atom and molecular controls with no source other than frozen R1 and GAFF2."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from spherical import COULOMB, cross_distances, evaluate, valence_delta

from compare.energies import lj
from nonbonded.identity import digest, read, save
from nonbonded.sources import PRIMARY, SPLIT, groups, inventory

GAFF = "be1f373281f6c1bdb1fc80d0665124b730023bdde790ccfa42c39b3fd0588529"
R1 = "61828aabe626c90cafa350463192d723ee04450577cea41b9258f465a24694f6"


def tables(root):
    g = read(root / "records/gaff.json", GAFF)["tables"]
    r = read(root / "records/r1.json", R1)["tables"]
    if sorted(g) != sorted(r):
        raise ValueError("Table mismatch")
    out = {}
    for uid, s in g.items():
        v = r[uid]
        if "failed" in s or "failed" in v:
            if s.get("failed") != "element" or v.get("failed") != "element":
                raise ValueError(uid)
            continue
        out[uid] = dict(**s, **v)
    return out


def sites(a, left):
    def z(k):
        return np.asarray(a[k]).reshape(-1, 1) if left else np.asarray(a[k]).reshape(1, -1)

    return z("q"), z("effective"), (z("core"), z("core") - z("q"), z("grid"))


def static(a, b, d):
    qa, sa, va = sites(a, True)
    qb, sb, vb = sites(b, False)
    cloud = (qa * qb + valence_delta(d, va, vb)) * COULOMB / d
    point = sa * sb * COULOMB / d
    return cloud.sum((1, 2)), point.sum((1, 2)), lj(a, b, d)


def baseline(root):
    tbl = tables(root)
    _, cat = inventory(root)
    blocks = []
    n = Counter()
    records = []
    for g, x, labels in groups(root, "des", choose=PRIMARY, labels=True):
        l, u = g["left"], g["right"]
        if l not in tbl or u not in tbl:
            n["unsupported"] += g["n"]
            continue
        a, b = tbl[l], tbl[u]
        mol = all(len(z["z"]) > 1 for z in (a, b))
        n[g["split"] + ("_mol" if mol else "_mono")] += g["n"]
        d = cross_distances(x, len(a["z"]))
        cp, point, vdw = static(a, b, d)
        if len(blocks) % 21 == 0:
            ref = evaluate(d[:4], dict(a, b7s=a["effective"]), dict(b, b7s=b["effective"]))
            np.testing.assert_allclose(cp[:4], ref[:, 4], atol=1e-9, rtol=0)
            np.testing.assert_allclose(point[:4], ref[:, 1], atol=1e-9, rtol=0)
        sa = labels["sapt"]
        net = [cat[i]["net"] for i in (l, u)]
        payload = dict(
            **labels,
            cp=cp,
            point=point,
            vdw=vdw,
            nearest=d.min((1, 2)),
            id=np.full(g["n"], len(blocks)),
            ex=sa[:, 1],
            elec=sa[:, 0],
            disp=sa[:, 5:8].sum(1),
            ind=sa[:, 2:5].sum(1),
            mono=np.full(g["n"], not mol),
            dev=np.full(g["n"], g["split"] == "dev"),
            ions=np.full(g["n"], np.count_nonzero(net)),
            product=np.full(g["n"], np.prod(net)),
        )
        records.append(g)
        blocks.append(payload)
    arrays = {k: np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Invalid fields")
    return arrays, dict(pairs=records, counts=n, tables=[R1, GAFF], split=SPLIT)


def report(a):
    x, meta = baseline(a.root)
    print(meta["counts"])
    path = a.root / "records/baseline.npz"
    np.savez(path, **x)
    meta.update(arrays=digest(path))
    print(save(path.with_suffix(".json"), meta), flush=True)
    for z, s in (
        ("fit", ~x["dev"] & ~x["mono"]),
        ("dev", x["dev"] & ~x["mono"]),
        ("fit+mono", ~x["dev"] & x["mono"]),
    ):
        print(z, s.sum(), len(np.unique(x["id"][s])))
        for k in ("total", "nearest", "cp", "vdw", "ex", "disp", "ind", "elec"):
            valid = s & x["sapt_valid"] if k in ("ex", "disp", "ind", "elec") else s
            if valid.any():
                print(k, np.percentile(x[k][valid], [0, 1, 50, 90, 99, 100]).round(3))
        for group, ok in (
            ("all", s),
            ("ion", s & (x["ions"] > 0)),
            ("neutral", s & (x["ions"] == 0)),
            ("small", s & (x["nearest"] < 2)),
        ):
            good = ok & x["sapt_valid"]
            res = x["cp"] + x["vdw"] - x["total"]
            if ok.any():
                print(
                    group,
                    ok.sum(),
                    good.sum(),
                    [
                        round(float(v), 4)
                        for v in (
                            np.mean(abs(res[ok])),
                            np.sqrt(np.mean(res[ok] ** 2)),
                            np.mean(abs(x["point"][ok] + x["vdw"][ok] - x["total"][ok])),
                            *[
                                np.mean(abs(v[good]))
                                for v in (
                                    x["cp"] - x["elec"],
                                    x["vdw"] - x["ex"] - x["disp"],
                                    x["ind"],
                                )
                                if good.any()
                            ],
                        )
                    ],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args())
