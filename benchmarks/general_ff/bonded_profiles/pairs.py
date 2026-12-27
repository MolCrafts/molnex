"""Whole neutral-pair partition, frozen point charges and radial sums for #141."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np
from scipy import sparse

import chemistry
from bonded_profiles import census, charges, vdw
from chemistry import mapped_mol
from field_response.common import digest, read, require, save
from nonbonded.identity import hashtext, key, pair, split_key
from recorded_sources import sources_for

SPEC = "a9a3b40a69c84c2813092b54cb1d92181f1fc560ce21a7e46198f5de9669b04f"
PANEL = {
    "des": "c5cc08a461fb8a6dca40f1794268fd5247320a3f6e46a4e9b23d09cad64330d8",
    "fig": "dd970db3c3ecccf163a78490a180f18e4b6a424bc2d37f7308fdd97489124ab4",
}
SDF = {
    "prot": "76380a0e347ae7b46283cd7736b8b2f704163be0a46801f459b68847e4ae9d1b",
    "lig": "82826c9daaa82e42dd0f0edcb5ba86cad45378f03bd138350338fecddca3edaa",
}
SIZE = len(vdw.NAMES)
I, J = np.triu_indices(SIZE)
LOOKUP = np.empty((SIZE, SIZE), int)
LOOKUP[I, J] = LOOKUP[J, I] = np.arange(len(I))
REF = (vdw.INITIAL[I, 0] + vdw.INITIAL[J, 0]) / 2


def prior_pairs(root):
    sets = []
    for name, h in SDF.items():
        path = root / (name + "_monomers.sdf")
        require(digest(path) == h, "Monomer census")
        monomers = [key(m) for m in chemistry.sdf_molecules(Path(str(path)))]
        sets.append(set(monomers))
    a, b = sets
    require((len(a), len(b)) == (29, 303), "Changed overlap list")
    return {pair(i, j) for i in a for j in b}


def census_pairs(data, splinter):
    cat = {}
    prior = prior_pairs(splinter)
    panels = {}
    for name in ("fig", "des"):
        info = read(data / (name + ".json"), PANEL[name])
        for uid, row in info["catalog"].items():
            require(cat.setdefault(uid, row) == row, "Graph conflict")
        records = []
        offset = 0
        for g in info["groups"]:
            a, b = (cat[g[k]] for k in ("left", "right"))
            sig = pair(a["key"], b["key"])
            entry = dict(
                g,
                split="fig" if name == "fig" else split_key(sig, prior),
                pair=hashtext(sig),
                atom=offset,
            )
            records.append(entry)
            offset += g["n"] * (len(a["z"]) + len(b["z"]))
            if name == "fig":
                prior.add(sig)
        require(offset == info["atoms"], "Geometry offset")
        panels[name] = records
    return cat, panels


def parameterize(cat, net):
    graphs = {}
    tables = {}
    exclude = {}
    for uid, r in cat.items():
        if r["net"] != 0:
            exclude[uid] = "ion"
        elif len(r["z"]) < 2 or not set(r["z"]) <= set(net.elements):
            exclude[uid] = "element_or_size"
        else:
            try:
                mol = mapped_mol(r["smiles"])
            except (RuntimeError, ValueError):
                exclude[uid] = "graph"
                continue
            reason = census.domain(mol)
            if reason:
                exclude[uid] = reason
                continue
            require(
                [a["atomic_number"] for a in mol.atoms] == r["z"] and key(mol) == r["key"],
                "Mapped atom identity",
            )
            graphs[uid] = charges.topology(mol)
            tables[uid] = dict(types=vdw.assign(mol).tolist())
    outputs = charges.encode(net, graphs.values(), states=False)
    for k, y in zip(graphs, outputs, strict=True):
        tables[k]["q"] = y[:, 0].tolist()
    return tables, exclude


def inventory(root, data, splinter, weights):
    require(digest(root / "evidence/spec.md") == SPEC, "Wrong fit protocol")
    cat, panels = census_pairs(data, splinter)
    tables, excluded = parameterize(cat, charges.load(weights))
    groups = {}
    support = Counter()
    fit = set()
    rejected = Counter()
    total = Counter()
    kept = Counter()
    for rows in panels.values():
        for r in rows:
            a, b = r["left"], r["right"]
            split = r["split"]
            require(
                groups.setdefault(r["pair"], split) == split or split == "overlap",
                "Pair leakage",
            )
            total[split] += r["n"]
            if a not in tables or b not in tables:
                rejected[split + "." + excluded.get(a, excluded.get(b))] += r["n"]
                continue
            kept[split] += r["n"]
            if split == "fit":
                fit.update([cat[a]["key"], cat[b]["key"]])
                support.update(set(tables[a]["types"] + tables[b]["types"]))
    stats = {}
    for name, rows in panels.items():
        for r in rows:
            r["novel"] = any(cat[r[x]]["key"] not in fit for x in ("left", "right"))
        for split in sorted({r["split"] for r in rows}):
            eligible = [
                r
                for r in rows
                if r["split"] == split and all(r[x] in tables for x in ("left", "right"))
            ]
            stats[split] = dict(
                all=total[split],
                frames=kept[split],
                records=len(eligible),
                pairs=len({r["pair"] for r in eligible}),
                novel=len({r["pair"] for r in eligible if r["novel"]}),
            )
    require(
        sum(total.values()) == sum(rejected.values()) + sum(kept.values()) == 446910, "Coverage"
    )
    stats.update(rejections=rejected, support={k: support[i] for i, k in enumerate(vdw.NAMES)})
    print(stats)
    print(
        save(
            root / "records/domain.json",
            dict(
                spec=SPEC,
                prior=charges.INDEX,
                program=digest(__file__),
                charges=digest(charges.__file__),
                types=digest(vdw.__file__),
                panels=PANEL,
                stats=stats,
                tables=tables,
                excluded=excluded,
                groups=panels,
            ),
        )
    )


def radial(x, a, b):
    n = len(a["q"])
    i = np.asarray(a["types"])[:, None]
    j = np.asarray(b["types"])[None, :]
    r = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x[:, :n], x[:, n:])
    require(np.min(r) > 0.30 and np.isfinite(r).all(), "Invalid contact")
    qq = vdw.COULOMB * np.outer(a["q"], b["q"])
    elec = (qq / r).sum((1, 2))
    ids = LOOKUP[i, j]
    unique, order = np.unique(ids, return_inverse=True)
    at = (order.reshape(1, -1) + len(unique) * np.arange(len(x))[:, None]).ravel()
    ratio = (REF[ids] / r) ** 6
    coeff = 4 * np.sqrt(vdw.INITIAL[i, 1] * vdw.INITIAL[j, 1])

    def sums(z):
        return np.bincount(at, (coeff * z).ravel()).reshape(len(x), -1)

    return (
        np.r_[unique, unique + len(I)],
        np.column_stack([sums(ratio**2), -sums(ratio)]),
        elec,
        r.min((1, 2)),
    )


def dataset(root, data, stamp, wanted):
    receipt = root / "records/domain.json"
    book = read(receipt, stamp)
    code = sources_for(receipt)
    require(
        book["program"] == code(__file__)
        and book["charges"] == code(charges.__file__)
        and book["types"] == code(vdw.__file__)
        and book["panels"] == PANEL,
        "Inputs changed",
    )
    if wanted in ("test", "fig"):
        lock = read(root / "records/lock.json")
        require(
            lock["domain"] == stamp and lock["model"] == digest(root / "records/table.json"),
            "Model changed",
        )
    else:
        require(wanted in ("fit", "dev"), "Incorrect split")
    name = "fig" if wanted == "fig" else "des"
    spec = read(data / (name + ".json"), PANEL[name])
    f = data / (name + ".npz")
    require(digest(f) == spec["arrays"], "Damaged pair data")
    with np.load(f, allow_pickle=False) as d:
        x = d["coords"]
        target = d["total"]
    tables = book["tables"]
    info = []
    lengths = []
    indices = []
    values = []
    vectors = []
    controls = []
    for r in book["groups"][name]:
        if r["split"] != wanted or r["left"] not in tables or r["right"] not in tables:
            continue
        a, b = tables[r["left"]], tables[r["right"]]
        n, m = r["n"], len(a["q"]) + len(b["q"])
        u = r["atom"]
        coords = x[u : u + n * m].reshape(n, m, 3)
        k, v, q, near = radial(coords, a, b)
        y = target[r["start"] : r["start"] + n]
        lengths.append(np.full(n, len(k)))
        indices.append(np.tile(k, n))
        values.append(v.ravel())
        vectors.append(np.column_stack([q, y, near]))
        if len(info) % 37 == 0:
            controls.append((len(info), coords[:4], a, b))
        info.append(r)
    ns = np.concatenate(lengths)
    A = sparse.csr_matrix(
        (np.concatenate(values), np.concatenate(indices), np.r_[0, np.cumsum(ns)]),
        shape=(len(ns), 2 * len(I)),
    )
    v = np.concatenate(vectors)
    require(
        A.shape[0] == book["stats"][wanted]["frames"]
        and np.isfinite(A.data).all()
        and np.isfinite(v).all(),
        "Geometry coverage",
    )
    ptr = np.r_[0, np.cumsum([r["n"] for r in info])]
    return A, v, ptr, info, controls


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "data", "splinter", "weights"):
        p.add_argument(arg, type=Path)
    inventory(**vars(p.parse_args()))
