"""Stage packed cross distances and immutable graph descriptors, with no held-out labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from spherical import cross_distances

from nonbonded.baseline import R1, tables
from nonbonded.descriptors import LIMITS, graph_features, interaction
from nonbonded.identity import digest, read, save
from nonbonded.polar_cache import BASE
from nonbonded.sources import PRIMARY, SPLIT, groups

POLAR = "a8c304c822780260093fda416053e7fdda8d6a625d84f7c381b0c63abdbb87d5"


def pull(root, tag, stamp):
    folder = root / "records"
    m = read(folder / (tag + ".json"), stamp)
    path = folder / (tag + ".npz")
    if digest(path) != m["arrays"]:
        raise ValueError(tag)
    with np.load(path) as f:
        a = {k: f[k] for k in f.files}
    return m, a


def prep(root):
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    tbl = tables(root)
    inds = {}
    inputs = []
    offset = 0
    base, b = pull(root, "baseline", BASE)
    _, p = pull(root, "induction", POLAR)
    keys = sorted(
        {
            entry[k]
            for i, entry in enumerate(base["pairs"])
            if not b["mono"][np.searchsorted(b["id"], i)]
            for k in ("left", "right")
        }
    )
    for key in keys:
        r = tbl[key]
        h, a = graph_features(r)
        inputs.append((h, a))
        inds[key] = np.arange(offset, offset + len(h), dtype=np.int32)
        offset += len(h)
    features, prior = (np.concatenate(c) for c in zip(*inputs, strict=True))
    data = {
        k: []
        for k in (
            "r",
            "l",
            "u",
            "n",
            "atoms",
            "pair",
            "dev",
            "y",
            "cp",
            "pol",
            "dispersion",
            "sapt",
            "rep0",
            "disp0",
        )
    }
    records = []
    num = 0
    start = 0
    for row, x, lab in groups(root, "des", choose=PRIMARY, labels=True):
        kl, ku = row["left"], row["right"]
        if kl not in tbl or ku not in tbl:
            continue
        if row != base["pairs"][num]:
            raise ValueError("Missing group")
        s = slice(start, start + len(x))
        np.testing.assert_array_equal(b["id"][s], num)
        np.testing.assert_array_equal(b["total"][s], lab["total"])
        start += len(x)
        num += 1
        if b["mono"][s].any():
            if not b["mono"][s].all():
                raise ValueError("Identity changed")
            continue
        l, u = inds[kl], inds[ku]
        n, m = len(l), len(u)
        d = cross_distances(x, n)
        np.testing.assert_array_equal(d.min((1, 2)), b["nearest"][s])
        rep, disp = interaction(prior[l], prior[u], d)
        content = dict(
            r=d.reshape(-1),
            l=np.broadcast_to(l[None, :, None], d.shape).ravel(),
            u=np.broadcast_to(u[None, None, :], d.shape).ravel(),
            n=np.full(len(x), n * m, dtype=np.int32),
            atoms=np.full(len(x), n + m, dtype=np.int32),
            pair=np.full(len(x), len(records), dtype=np.int32),
            dev=b["dev"][s],
            y=b["total"][s],
            cp=b["cp"][s],
            pol=p["element"][s, 0],
            dispersion=b["disp"][s],
            sapt=b["sapt_valid"][s],
            rep0=rep.sum((1, 2)),
            disp0=disp.sum((1, 2)),
        )
        for k, v in content.items():
            data[k].append(v)
        records.append(row["pair"])
    if start != len(b["id"]) or len(set(records)) != len(records):
        raise ValueError("Dropped or duplicate record")
    arrays = {k: np.concatenate(v) for k, v in data.items()}
    if not all(np.isfinite(v).all() for v in arrays.values()) or sum(
        arrays["n"].astype(np.int64)
    ) != len(arrays["r"]):
        raise ValueError("Incomplete data")
    arrays.update(features=features, prior=prior, limits=np.asarray(LIMITS))
    path = cache / "fitting.npz"
    np.savez(path, **arrays)
    stats = {}
    for name, mask in (("fit", ~arrays["dev"]), ("dev", arrays["dev"])):
        n = arrays["n"][mask]
        atom = arrays["atoms"][mask]
        y = arrays["y"][mask]
        ref = (arrays["cp"] + arrays["rep0"] + arrays["disp0"])[mask] - y
        dist = arrays["r"][np.repeat(mask, arrays["n"])]
        stats[name] = dict(
            pairs=len(np.unique(arrays["pair"][mask])),
            frames=int(mask.sum()),
            contacts=int(n.sum()),
            min_size=int(atom.min()),
            max_size=int(atom.max()),
            max_pairs=int(n.max()),
            scale_A=[float(dist.min()), float(dist.max())],
            target_kcal_mol=[float(y.min()), float(y.max())],
            initial_mae=[float(np.mean(abs(a))) for a in (ref, ref + arrays["pol"][mask])],
            sapt=int(arrays["sapt"][mask].sum()),
        )
    print(stats, flush=True)
    source = {
        k: digest(Path(__file__).with_name(k + ".py"))
        for k in (
            "precompute",
            "descriptors",
            "baseline",
            "split",
            "induction",
            "polar_cache",
            "panel_des",
            "sources",
            "identity",
            "tables",
        )
    }
    print(
        save(
            cache / "fitting.json",
            dict(
                split=SPLIT,
                labels=BASE,
                polar=POLAR,
                code=source,
                r1=R1,
                records=records,
                sites=offset,
                stats=stats,
                arrays=digest(path),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    prep(p.parse_args().root)
