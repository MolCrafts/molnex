"""Replay both short-range forms on the same geometries. Keep all row identifiers.

For existing panels only the radial terms change. Require numerical identity of
the previous radial terms and input ordering before reusing its exact induction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from spherical import COULOMB, cross_distances, valence_delta

from compare.precision_results import AUDITS, official, proxy
from cross_domain.context import hidden, interaction, parameters
from cross_domain.frames import RESERVE, TABLES, blocks, roster
from cross_domain.freeze import B8M, OUT, require
from medium.shards import load
from nonbonded.baseline import sites, tables
from nonbonded.descriptors import interaction as previous
from nonbonded.descriptors import parameters as parent
from nonbonded.identity import digest, read, save
from nonbonded.induction import solve
from nonbonded.legacy_stats import load as legacy
from nonbonded.sealed import require as older
from nonbonded.sources import groups
from nonbonded.transfer import SITES
from reference import ELEMENTS

ARMS = ("static", "mutual")


class Registry:
    def __init__(self, a):
        self.new = {k: require(a.root, k) for k in ARMS}
        self.old = older(a.base)
        self.model, _ = load(a.production / "shards/b8m", ELEMENTS, "joint", expected_hash=B8M)
        self.profiles = {}
        self.maxerr = 0.0

    def get(self, row):
        key = row["smiles"]
        if key not in self.profiles:
            t, x = hidden(row, self.model)
            f = {}
            for arm in ARMS:
                w, p = self.new[arm]
                f[arm] = parameters(t, x, p, w)
                f["old_" + arm] = parent(t, np.asarray(self.old[arm]["weights"]))
            self.profiles[key] = dict(t, profiles=f)
        t = self.profiles[key]
        err = max(
            float(np.max(abs(np.asarray(t[k]) - row[k])))
            for k in ("q", "core", "grid", "effective")
        )
        self.maxerr = max(err, self.maxerr)
        if err > 1e-10:
            raise ValueError(("R1 changed", key, err))
        return t


def radial(a, b, d, verify):
    out = {}
    for k, p in a["profiles"].items():
        q = b["profiles"][k]
        if k.startswith("old_"):
            r, v = previous(p, q, d)
            rep, disp = r.sum((1, 2)), v.sum((1, 2))
        else:
            rep, disp = interaction(p, q, d)
            if verify:
                swapped = interaction(q, p, d.transpose(0, 2, 1))
                np.testing.assert_allclose(swapped, (rep, disp), atol=1e-9, rtol=1e-12)
        out[k + "_rep"] = rep
        out[k + "_disp"] = disp
    return out


def total(d):
    for arm in ARMS:
        for key in [arm, "old_" + arm]:
            e = d["cp"] + d[key + "_rep"] + d[key + "_disp"]
            d[key] = e + d["induced"] if arm == "mutual" else e
    return d


def store(root, name, data, meta):
    folder = root / "evaluation"
    folder.mkdir(exist_ok=True)
    path = folder / (name + ".npz")
    np.savez(path, **data)
    meta.update(
        release=OUT, file=digest(path), program=digest(Path(__file__)), rows=len(data["mutual"])
    )
    print(name, save(path.with_suffix(".json"), meta), meta, flush=True)


def atlas(a, cache):
    res, cat, rows, batch = roster(a.root)
    catalog = read(a.root / "records/r1.json", TABLES)
    if catalog["manifest"] != B8M or catalog["input"] != RESERVE:
        raise ValueError("Wrong source")
    tables = {k: cache.get(t) for k, t in catalog["tables"].items()}
    out = {}
    for j, (ix, r, x) in enumerate(blocks(cat, rows, batch)):
        l, u = [tables[r[k]] for k in ("left", "right")]
        d = cross_distances(x, len(l["z"]))
        qa, ea, va = sites(l, True)
        qb, eb, vb = sites(u, False)
        cp = ((qa * qb + valence_delta(d, va, vb)) * COULOMB / d).sum((1, 2))
        point = (ea * eb * COULOMB / d).sum((1, 2))
        pol = solve(l, u, x, "element", True)
        chunk = radial(l, u, d, True)
        chunk.update(
            cp=cp,
            point=point,
            induced=pol[:, 0],
            pivot=pol[:, 3],
            residual=pol[:, 4],
            nearest=d.min((1, 2)),
        )
        if j == 0:
            out = {k: np.full(len(rows), np.nan) for k in chunk}
        for k, v in chunk.items():
            out[k][ix] = v
        if not (j + 1) % 500:
            print(j + 1, flush=True)
    total(out)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Incomplete scores")
    store(
        a.root,
        "atlas",
        out,
        dict(
            sites=TABLES,
            reserve=RESERVE,
            pivot=float(out["pivot"].min()),
            residual=float(out["residual"].max()),
            err=cache.maxerr,
        ),
    )


def legacy_groups(sets, desc, path):
    for r in desc:
        file = path / str(r["index"]) / (str(r["block"]) + ".npz")
        if digest(file) != r["sha256"]:
            raise ValueError("Modified coordinates")
        with np.load(file) as f:
            x = f["coords"]
        yield r, x, None


def reference(a, name):
    if name != "splinter":
        return official(a.base, name)[0], None, None
    d, x, desc = legacy(a.base, a.earlier)
    proxy(a.base, name, x, [v["n"] for v in desc])
    d["pol_total"] = x["pol_total"]
    return d, x, desc


def historical(a, name, cache):
    d, more, desc = reference(a, name)
    if name == "splinter":
        s = read(a.production / "contacts/sites.json", SITES)["tables"]
        registry = {f"{family}/{key}": v for family, t in s.items() for key, v in t.items()}
        items = legacy_groups(s, desc, a.coordinates)
        mask = np.ones_like(d["pid"], bool)
    else:
        registry = tables(a.base)
        items = groups(
            a.base, name, choose={"test"} if name == "des" else {"fig"}, labels=True, unsealed=True
        )
        mask = d["good"]
    out = {
        method + "_" + tag: np.full(len(mask), np.nan) for method in ARMS for tag in ("rep", "disp")
    }
    start = 0
    maxerr = 0.0
    for j, (r, x, y) in enumerate(items):
        end = start + r["n"]
        sl = slice(start, end)
        start = end
        if r["n"] != len(x):
            raise ValueError("Frame count")
        if name == "splinter":
            if not (d["pid"][sl] == j).all():
                raise ValueError("Old order")
        else:
            np.testing.assert_array_equal(d["total"][sl], y["total"])
            if not (d["record"][sl] == r["record"]).all():
                raise ValueError("Panel ordering")
        keys = r["left"], r["right"]
        if not mask[sl].all():
            if mask[sl].any() or all(k in registry for k in keys):
                raise ValueError("Changed support")
            continue
        l, u = [cache.get(registry[k]) for k in keys]
        distances = cross_distances(x, len(l["q"]))
        if name != "splinter":
            np.testing.assert_allclose(d["nearest"][sl], distances.min((1, 2)), rtol=0, atol=1e-12)
        values = radial(l, u, distances, j % 8 == 0)
        for k in out:
            err = abs(d[k][sl] - values["old_" + k])
            maxerr = max(maxerr, float(err.max()))
            np.testing.assert_allclose(d[k][sl], values["old_" + k], atol=1e-8, rtol=1e-11)
            out[k][sl] = values[k]
        if not (j + 1) % 1000:
            print(name, j + 1, len(cache.profiles), flush=True)
    if start != len(mask) or not all(np.array_equal(np.isfinite(v), mask) for v in out.values()):
        raise ValueError("Missing rows")
    for k in ARMS:
        out[k] = (
            d["cp"] + out[k + "_rep"] + out[k + "_disp"] + (d["induced"] if k == "mutual" else 0)
        )
    store(
        a.root,
        name,
        out,
        dict(audit=AUDITS[name], err=cache.maxerr, previous=maxerr, valid=int(mask.sum())),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "production", "earlier", "coordinates"):
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs="+", choices=("atlas", "fig", "des", "splinter"))
    a = p.parse_args()
    torch.set_num_threads(1)
    cache = Registry(a)
    for name in a.names:
        if name == "atlas":
            atlas(a, cache)
        else:
            historical(a, name, cache)
