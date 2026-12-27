"""Verify both domain rosters and pack their contact lookups with the same R1 representation.

Reads only approved training/development inputs. New quantum outputs are
joined separately. No test identifiers are passed to the optimizer.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cross_domain import context
from cross_domain.freeze import B8M, OUT, PROJECTION, require
from generalization import channels
from generalization.contacts import sources
from medium.shards import load
from nonbonded.baseline import tables
from nonbonded.identity import digest, parse, read, save
from nonbonded.packing import MANIFEST
from nonbonded.polar_cache import BASE
from reference import ELEMENTS

CONTACTS = "3ae48c484d2fd2b5c99f0499acb6b917c3d4c510c06e423d6f3c5d4545296bf2"
FRAME = ("atoms", "n", "cp", "pol", "rep0", "disp0", "dev")


def pull(folder, tag, stamp):
    item = read(folder / (tag + ".json"), stamp)
    src = folder / (tag + ".npz")
    if digest(src) != item["arrays"]:
        raise ValueError("Changed input tensors")
    with np.load(src, allow_pickle=False) as f:
        data = dict(f)
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite inputs")
    return item, data


def inputs(root, des):
    meta, data = pull(des / "cache", "fitting", MANIFEST)
    base = read(des / "records/baseline.json", BASE)
    valid = set(meta["records"])
    roster = [r for r in base["pairs"] if r["pair"] in valid]
    slugs = sorted({r[k] for r in roster for k in ("left", "right")})
    more, geom = pull(root / "cache", "contacts", CONTACTS)
    bundle, catalog = sources(root)
    new = [dict(p, n=3) for p in bundle["records"] if p["split"] in ("fit", "dev")]
    return [(meta, data, roster, slugs, tables(des)), (more, geom, new, more["ids"], catalog)]


def audit_roster(meta, data, roster, slugs, catalog):
    if (
        [x["pair"] for x in roster] != meta["records"]
        or any(x["split"] not in ("fit", "dev") for x in roster)
        or sorted({r[k] for r in roster for k in ("left", "right")}) != slugs
    ):
        raise ValueError("Unapproved pair or monomer")
    counts = np.array([r["n"] for r in roster])
    np.testing.assert_array_equal(np.repeat(np.arange(len(roster)), counts), data["pair"])
    np.testing.assert_array_equal(
        np.repeat([r["split"] == "dev" for r in roster], counts), data["dev"]
    )
    first = 0
    ranges = {}
    keys = {}
    for k in slugs:
        n = len(catalog[k]["z"])
        ranges[k] = np.arange(first, first + n, dtype=np.int32)
        keys[k] = parse(catalog[k]["smiles"])["key"]
        first += n
    starts = np.cumsum(data["n"], dtype=np.int64) - data["n"]
    i = 0
    pairs = []
    for r in roster:
        left, right = r["left"], r["right"]
        pairs.append(tuple(sorted((keys[left], keys[right]))))
        a, b = ranges[left], ranges[right]
        n, m = len(a), len(b)
        j = i + r["n"]
        if not ((data["n"][i:j] == n * m).all() and (data["atoms"][i:j] == n + m).all()):
            raise ValueError("Missing atoms or contacts")
        contact = slice(starts[i], starts[j - 1] + n * m)
        shape = (j - i, n, m)
        if not (
            (data["l"][contact].reshape(shape) == a[None, :, None]).all()
            and (data["u"][contact].reshape(shape) == b[None, None, :]).all()
        ):
            raise ValueError("Monomer or site ordering")
        i = j
    if (
        i != len(data["atoms"])
        or len(set(pairs)) != len(pairs)
        or starts[-1] + data["n"][-1] != len(data["r"])
    ):
        raise ValueError("Duplicate or missing entries")
    return set(pairs), keys


def descriptors(domains, model, transform, weights):
    blocks = []
    categories = []
    priors = []
    train_keys = []
    pairs = set()
    info = []
    err = 0.0
    for meta, data, roster, slugs, catalog in domains:
        unique, keys = audit_roster(meta, data, roster, slugs, catalog)
        if pairs & unique:
            raise ValueError("Canonical pair overlap")
        pairs.update(unique)
        used = {r[k] for r in roster if r["split"] == "fit" for k in ("left", "right")}
        train_keys.append({keys[k] for k in used})
        original = []
        hist = np.zeros(channels.NC, dtype=np.int64)
        for uid in slugs:
            row = catalog[uid]
            t, x = context.hidden(row, model)
            err = max(
                err,
                *(
                    float(np.max(abs(np.asarray(t[k]) - row[k])))
                    for k in ("q", "core", "grid", "effective", "pop", "k")
                ),
            )
            c, block, prior = channels.basis(row, x, transform)
            if uid in used:
                hist += np.bincount(c, minlength=channels.NC)
            categories.append(c)
            # Check all original table outputs, including classes with no
            # partners in this panel, before compacting the catalogue.
            coarse, old = context.parameters(row, x, transform, weights)
            np.testing.assert_array_equal(channels.PARENT[c], coarse)
            obs = prior[:, None, :] * np.exp(
                np.tanh(block[:, :, : channels.COARSE] @ weights) * data["limits"]
            )
            np.testing.assert_allclose(obs, old[:, channels.PARENT, :], atol=1e-12, rtol=1e-13)
            blocks.append(block)
            priors.append(prior)
            original.append((block[:, 0, :64], prior))
        h, p = (np.concatenate(v) for v in zip(*original, strict=True))
        np.testing.assert_allclose(h, data["features"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(p, data["prior"], atol=1e-12, rtol=0)
        info.append(
            dict(
                pairs=len(unique),
                graphs=len(slugs),
                train_graphs=len(used),
                unique_train_graphs=len(train_keys[-1]),
                sites=len(p),
                train_categories=hist.tolist(),
            )
        )
    if err > 1e-10:
        raise ValueError("Different frozen encoder")
    return (
        np.concatenate(categories),
        np.concatenate(blocks),
        np.concatenate(priors),
        dict(
            max_forward_error=err,
            classes=channels.CLASSES,
            domains=info,
            train_graph_overlap=len(set.intersection(*train_keys)),
            train_graphs=len(set.union(*train_keys)),
        ),
    )


def compact(atom, other, category):
    return channels.NC * atom + category[other]


def prepare(root, production, des, prev):
    torch.set_num_threads(1)
    domains = inputs(root, des)
    weights, transform = require(prev, "mutual")
    model, _ = load(production / "shards/b8m", ELEMENTS, "joint", expected_hash=B8M)
    cats, full, prior, stats = descriptors(domains, model, transform, weights)
    old, add = [d[1] for d in domains]
    n_sites = len(old["features"])
    np.testing.assert_array_equal(old["limits"], add["limits"])
    data = {k: np.concatenate((old[k], add[k])) for k in (*FRAME, "r")}
    data["domain"] = np.arange(len(data["n"])) >= len(old["n"])
    data["pair"] = np.concatenate((old["pair"], add["pair"] + len(domains[0][2])))
    # Do not synthesize SAPT terms for a DFT-only reference.
    data["sapt"] = np.r_[old["sapt"], np.zeros(len(add["dev"]), bool)]
    data["dispersion"] = np.r_[old["dispersion"], np.zeros(len(add["dev"]))]
    data["limits"] = old["limits"]
    a, b = [np.concatenate((old[k], add[k] + n_sites)) for k in ("l", "u")]
    left, right = compact(a, b, cats), compact(b, a, cats)
    live = np.zeros(channels.NC * len(cats), bool)
    live[left] = True
    live[right] = True
    used = np.flatnonzero(live)
    inverse = np.full(len(live), -1, np.int32)
    inverse[used] = np.arange(len(used), dtype=np.int32)
    data["l"], data["u"] = inverse[left], inverse[right]
    np.testing.assert_array_equal(used[data["l"]], left)
    np.testing.assert_array_equal(used[data["u"]], right)
    data["features"] = full.reshape(-1, channels.WIDTH)[used]
    data["prior"] = prior[used // channels.NC]
    data["kind"] = cats
    data["lookup"] = used
    stats.update(
        sites=len(cats),
        catalogue=len(live),
        active=len(used),
        contacts=len(a),
        fit=int((~data["dev"]).sum()),
        dev=int(data["dev"].sum()),
    )
    ids = domains[0][0]["records"] + domains[1][0]["records"]
    if len(ids) != len(set(ids)) or not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Contaminated geometry cache")
    folder = root / "cache"
    dst = folder / "geometry.npz"
    np.savez(dst, **data)
    np.savez(folder / "projection.npz", **transform)
    if digest(folder / "projection.npz") != PROJECTION:
        raise ValueError("Projection changed")
    print(stats, flush=True)
    print(
        save(
            dst.with_suffix(".json"),
            dict(
                records=ids,
                info=stats,
                projection=PROJECTION,
                des=MANIFEST,
                organic=CONTACTS,
                previous=OUT,
                encoder=B8M,
                arrays=digest(dst),
                code=[digest(Path(__file__)), digest(Path(channels.__file__))],
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "production", "base", "previous"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    prepare(a.root, a.production, a.base, a.previous)
