"""Rebuild rank-specific Coulomb terms before opening new frozen-density labels."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cloud_fit import sites
from cross_domain.freeze import B8M, PROJECTION
from fixed_fit.contract import require
from generalization import history
from medium import shards
from medium_contacts import panel
from medium_fit import geometry as medium
from nonbonded.identity import digest, read, save
from rank_coulomb import physics
from rank_fit import data
from reference import DEBYE, ELEMENTS

SPEC = "e57de27e110141c418c8552f1ca197c5e3982aa879031d6c4dc893ebcef817e2"
CLOUD = "0b81a026fc67b10ac14252d4a3169ae88152e72d2e29a06a5e30b6f2af0cbbe3"
ADDED = "0a84684ae5b945de4de70fad798be843c997250e479043c5149a982fb4ed45a2"
ORIGINAL = medium.PARENT
PARTS = ("des", "organic", "medium")
ORIENTATIONS = 384


def pull(root, name, sig, keys=None):
    meta = read(root / "cache" / (name + ".json"), sig)
    p = root / "cache" / (name + ".npz")
    require(meta["arrays"] == digest(p), "Wrong source arrays")
    with np.load(p, allow_pickle=False) as f:
        return meta, {k: f[k] for k in keys or f.files}


def raw(a):
    require(digest(a.root / "evidence/training.md") == SPEC, "Changed static protocol")
    old, x = pull(a.cloud, "fitting", CLOUD)
    names = read(a.cloud / "cache/geometry.json", old["geom"])
    cols = ("n", "r", "cp", "pair", "dev", "atoms")
    prev, q = pull(a.rank, "fitting", ORIGINAL, cols)
    new, b = pull(a.large, "geometry", ADDED, (*cols, "l", "u", "lookup", "original"))
    require(
        names["projection"] == PROJECTION == digest(a.cloud / "release/projection.npz")
        and names["r1"] == B8M
        and old["records"] == names["records"] == prev["records"]
        and len(names["sites"]) == 624
        and len(x["cp"]) == 226882
        and len(b["cp"]) == 8256,
        "Changed roster",
    )
    for k in ("r", "n", "pair", "dev", "atoms"):
        np.testing.assert_array_equal(q[k], x[k])
    rows = list(data.geometry(a.des, a.base, old["records"]))
    doc, extra = medium.inputs(a.large, a.contacts)
    require(
        len(rows) == 6852
        and len(extra) == 2752
        and [i for i, _ in extra] == new["indices"]
        and [v["pair"] for _, v in extra] == new["records"]
        and not set(new["records"]) & set(old["records"]),
        "Wrong domain",
    )
    return names, x, q, new, b, rows, doc, extra


def sitebook(a, names, x, new, rows, doc, extra):
    model, _ = shards.load(a.weights / "b8m", ELEMENTS, "joint", expected_hash=B8M)
    with np.load(a.cloud / "release/projection.npz", allow_pickle=False) as f:
        transform = dict(f)
    catalog = {}
    for _, rec, _, u, v in rows:
        for k, site in zip(("left", "right"), (u, v), strict=True):
            prior = catalog.setdefault(rec[k], site)
            require(
                site["smiles"] == prior["smiles"] and site["z"] == prior["z"], "Ambiguous graph"
            )
    require(
        set(catalog) == set(names["sites"]) and not set(catalog) & set(new["ids"]),
        "Missing graph record",
    )
    ids = names["sites"] + new["ids"]
    start = 0
    memo = {}
    tables = []
    source = []
    counts = []
    gross = 0.0
    for j, name in enumerate(ids):
        original = (catalog if j < 624 else doc["monomers"])[name]
        s = original["smiles"]
        if s not in memo:
            memo[s] = physics.encode(s, model, transform)
        site, (h, f) = memo[s]
        n = len(site["z"])
        expected = x["net"][j] if j < 624 else 0
        require(site["z"] == original["z"] and site["net"] == expected, "Atom order")
        if j < 624:
            sl = slice(start, start + n)
            require(x["count"][j] == n and x["net"][j] == site["net"], "Wrong charge or size")
            gross = max(
                gross,
                float(abs(h - x["features"][sl]).max()),
                float(abs(f - x["fields"][sl]).max()),
            )
            start += n
        np.testing.assert_array_equal(sites.correct(h, f, np.zeros((256, 2)), False)[1], f[:, 2])
        source.append((h, f))
        counts.append(n)
        tables.append(site)
    require(
        gross < 1.0e-10 and start == len(x["features"]) and len(tables) == 624 + ORIENTATIONS,
        ("Graph replay", gross),
    )
    z = {}
    z["features"], z["fields"] = [np.concatenate(w) for w in zip(*source, strict=True)]
    z.update(
        count=np.asarray(counts, dtype=np.int32),
        net=np.asarray([s["net"] for s in tables], dtype=np.int32),
    )
    atom = np.cumsum([0, *counts], dtype=np.int64)
    anchor = np.zeros(len(tables), dtype=np.int32)
    anchor[:624] = x["anchor"]
    xyz = np.zeros((int(atom[-1]), 3))
    xyz[:start] = x["xyz"]
    choices = {}
    for _, row in extra:
        for p in row["poses"]:
            for k, side in (("left", "a"), ("right", "b")):
                uid = p[side]
                require(doc["orientations"][uid]["id"] == row[k], "Wrong orientation")
                choices[row[k]] = min(choices.get(row[k], uid), uid)
    local = np.zeros((len(tables), 3))
    for j, (name, site) in enumerate(zip(ids, tables, strict=True)):
        sl = slice(atom[j], atom[j + 1])
        if j >= 624:
            anchor[j] = 1 + int(doc["monomers"][name]["split"] == "dev")
            xyz[sl] = np.asarray(doc["orientations"][choices[name]]["x"]) * DEBYE
        if anchor[j]:
            local[j] = physics.dipole(site, xyz[sl] / DEBYE)
    z.update(anchor=anchor, xyz=xyz, local=local)
    print("graphs", len(memo), len(tables), atom[-1], gross, flush=True)
    return z, tables, atom, dict(ids=ids, orientations=choices, graphs=len(memo), parity=gross)


def angular(tables, atom, ids, groups, d, cp2, base):
    starts = atom if not base else atom[624:] - base
    owner = np.repeat(np.arange(len(starts) - 1, dtype=int), np.diff(starts))
    fixed = np.empty((len(d["n"]), 2))
    field = np.empty((len(d["r"]), 4))
    cp = np.empty(len(d["n"]))
    pos = off = 0
    qa = dict(distance=0.0, scalar=0.0, legacy=0.0, checks=0)
    for j, (meta, x) in enumerate(groups):
        sl = slice(pos, pos + len(x))
        count = int(d["n"][pos])
        loc = slice(off, off + len(x) * count)
        require(
            np.all(d["pair"][sl] == j)
            and np.all(d["n"][sl] == count)
            and np.all(d["dev"][sl] == (meta["split"] == "dev"))
            and meta["split"] in ("fit", "dev")
            and np.all(d["atoms"][sl] == x.shape[1]),
            "Bad frame ordering",
        )
        li, ri = int(owner[d["l"][off]]), int(owner[d["u"][off]])
        require(ids[li] == meta["left"] and ids[ri] == meta["right"], ("Changed site sequence", j))
        left, right = (np.arange(starts[k], starts[k + 1]) for k in (li, ri))
        np.testing.assert_array_equal(d["l"][loc], np.tile(np.repeat(left, len(right)), len(x)))
        np.testing.assert_array_equal(d["u"][loc], np.tile(right, len(x) * len(left)))
        u, v = [tables[k + (624 if base else 0)] for k in (li, ri)]
        r, coeff, delta = physics.tensors(u, v, x)
        err = float(np.max(abs(r.ravel() - d["r"][loc])))
        require(err < 1.0e-10, ("Distance mismatch", err))
        qa["distance"] = max(err, qa["distance"])
        mono = history.electrostatic(u, v, r.reshape(len(x), len(left), len(right)))
        second = float(abs(cp2[sl] - (mono + delta[:, 1])).max())
        require(second < 1.0e-8, ("Rank mismatch", j, second))
        qa["legacy"] = max(qa["legacy"], second)
        if not j % 64 or j == len(groups) - 1:
            qa["scalar"] = max(qa["scalar"], physics.verify(u, v, x, coeff, delta))
            qa["checks"] += 1
        cp[sl] = mono
        field[loc] = coeff.reshape(-1, 4)
        fixed[sl] = delta
        pos = sl.stop
        off = loc.stop
        if j == 0 or not (j + 1) % 1024:
            print("rank", j + 1, pos, off, qa, flush=True)
    require(pos == len(cp) and off == len(field), "Missing geometry")
    if not base:
        np.testing.assert_allclose(cp, d["cp"], rtol=0, atol=1.0e-8)
    return dict(mono=cp, delta=fixed, angular=field), qa


def run(a):
    t = perf_counter()
    torch.set_num_threads(1)
    names, x, q, new, b, rows, doc, extra = raw(a)
    z, tables, atom, book = sitebook(a, names, x, new, rows, doc, extra)
    old, prev = angular(
        tables, atom, names["sites"], [(d, y) for _, d, y, *_ in rows], x, q["cp"], 0
    )
    n = len(x["count"])
    offset = int(atom[n])
    for k in ("l", "u"):
        b[k] = (b["lookup"][b[k]] // 16).astype(np.int32)
    more, stats = angular(
        tables,
        atom,
        new["ids"],
        [(d, panel.cartesian(doc, d, True)) for _, d in extra],
        b,
        b["cp"],
        offset,
    )
    for k in old:
        z[k] = np.concatenate([old[k], more[k]])
    for k in ("n", "r", "atoms", "dev", "l", "u", "pair"):
        off = offset if k in ("l", "u") else len(rows) if k == "pair" else 0
        z[k] = np.concatenate([x[k], b[k] + off]) if off else np.concatenate([x[k], b[k]])
    z.update(
        domain=np.concatenate([x["domain"].astype(np.int32), np.full(len(b["cp"]), 2, np.int32)]),
        valid=np.concatenate([x["valid"], np.ones(len(b["cp"]), bool)]),
    )
    out = a.root / "cache/geometry.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez(out, **z)
    doc = dict(
        protocol=SPEC,
        cloud=CLOUD,
        rank=ORIGINAL,
        large=ADDED,
        projection=PROJECTION,
        r1=B8M,
        arrays=digest(out),
        program=digest(Path(__file__)),
        coupling=digest(Path(physics.__file__)),
        old=prev,
        new=stats,
        book=book,
        seconds=perf_counter() - t,
        indices=new["indices"],
        records=new["records"],
    )
    print(save(out.with_suffix(".json"), doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root cloud rank large contacts base des weights".split():
        p.add_argument(k, type=Path)
    run(p.parse_args())
