"""Select fresh, single-site NH2 scaffolds without opening any electronic labels."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
import torch

import scaffold_registry as registry
from field_response import common as c
from production.quantum import PANELS
from pyramidal import catalog, geometry
from pyramidal import chemistry_n as cn

SPEC = "2ad659595bf44342552712b445984274457c806627c91a40b84b6617befe3abd"
PINS = {
    6: [
        "80bdfe365a8a5e46c5c14ce376db9a3300beecbf4696e6b1fe59df2625f602d8",
        "424a51a9deb84cf9bdb252b55d54eb1d212a4faf9f47130841dae0d2a7c9cd89",
    ],
    7: [
        "0953810a95767c5a23ada3e1e121d38e453601ff82acccee613c62756233ae9d",
        "1b82ef0a2a320dc1bb0aefa5680ead41b83d369cc7dea6553897aaee2a1e2ee7",
    ],
}
SUPPORTED = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17}
CAP = 20
PAIRS = 12


def prior(old, original):
    blocked = set()
    for i in range(6):
        catalog.metadata(old, i)
        blocked.update(r[1] for r in catalog.lines(old, i))
    for name, digest in PANELS.items():
        entries = c.read(original / name / "panel.json", digest)["records"]
        blocked.update(r["group"] for r in entries)
    return registry.project(blocked)


def metadata(data, i):
    d = data / str(i)
    src = c.read(d / "source.json", PINS[i][0])
    book = c.read(d / "manifest.json", PINS[i][1])
    file = d / src["hdf5"]
    c.require(
        src["revision"] == catalog.VERSION
        and book["shard"] == i
        and registry.original_census(book)
        and not book["rejected"]
        and book["index"] == c.digest(d / "index.csv") == src["index_sha256"]
        and book["files"] == c.digest(d / "census.tsv")
        and c.digest(file) == src["hdf5_sha256"],
        "Wrong dataset",
    )
    return src, file


def safe(x, site):
    ids = [site.h1, site.h2]
    other = np.delete(x, [site.nitrogen, *ids], axis=0)
    return mp.Box(mp.core.Cell.undefined()).pairwise_distances(x[ids], other).min() >= 1.35


def invert(x, site):
    """Reflect the two N-H bonds, leaving every other atom and the origin unchanged."""
    parts = geometry.directions(torch.as_tensor(x, dtype=torch.double), [site])
    n = parts.normal[0].numpy()
    t = parts.projection.item()
    y = x.copy()
    ids = [site.h1, site.h2]
    y[ids] = mp.op.reflect_points(x[ids], n, x[site.nitrogen])
    mask = [site.nitrogen, site.heavy, *ids]

    def local(r):
        return mp.Box(mp.core.Cell.undefined()).pairwise_distances(r[mask], r[mask])

    np.testing.assert_allclose(local(y), local(x), rtol=0, atol=1.0e-11)
    other = geometry.directions(torch.from_numpy(y), [site])
    np.testing.assert_allclose(other.normal, parts.normal, rtol=0.0, atol=1.0e-11)
    np.testing.assert_allclose(other.vector, -parts.vector, rtol=0.0, atol=1.0e-11)
    return y, t, n


def order(r):
    return sha256(("pyramidal-118-v1|" + r["group"]).encode("ascii")).hexdigest()


def select(buckets):
    chosen = []
    for k in cn.FAMILIES:
        channels = []
        for heavy in (False, True):
            segment = sorted(buckets[k, heavy], key=order)[:CAP]
            chosen.extend(segment)
            channels.append([r for r in segment if abs(r["t"]) >= 0.1 and r["safe"]])
        pairs = [r for pair in zip_longest(*channels) for r in pair if r is not None][:PAIRS]
        for r in pairs:
            r["inverted"] = True
    return chosen


def run(a):
    c.require(c.digest(a.root / "evidence/spec.md") == SPEC, "Different design")
    blocked = prior(a.old, a.original)
    seen = set()
    buckets = defaultdict(list)
    counts = Counter()
    for i in (6, 7):
        src, file = metadata(a.data, i)
        pending = []
        with (a.data / str(i) / "index.csv").open() as f:
            for nrow, (r, row) in enumerate(
                zip(csv.DictReader(f), catalog.lines(a.data, i), strict=True), 1
            ):
                uid, key, status, q, n = row
                c.require(uid == r["uuid"], "Unmapped index")
                if q or n > 24 or status not in ("new_held", "known_held"):
                    continue
                native = registry.eligible(key, registry.HELD)
                if native is None or native in blocked:
                    continue
                c.require(int(key[:8], 16) / 2**32 >= 0.8, "Not held")
                counts["candidates"] += 1
                smi = r["mapped_isomeric_smiles"]
                if catalog.eligible(smi):
                    pending.append((uid, key, smi, n))
            c.require(nrow == src["nominations"], "Incomplete census")
        with h5py.File(file, "r") as f:
            for uid, key, smi, n in sorted(pending):
                if registry.native(key) in seen:
                    continue
                mol, g, sites = cn.parse(smi)
                if len(sites) != 1:
                    continue
                [site] = sites
                z = [a["atomic_number"] for a in mol.atoms]
                if not set(z) <= SUPPORTED:
                    continue
                c.require(
                    len(z) == n
                    and registry.matches(mol, key)
                    and sum(z) % 2 == 0
                    and f[uid]["atomic_numbers"][:, 0].tolist() == z,
                    "Atom map",
                )
                x = f[uid]["coords"][:].astype(float)
                c.require(x.shape == (n, 3) and np.isfinite(x).all(), "Nonfinite geometry")
                x, _ = mp.op.center_points(x)
                a1, a2 = g["pairs"].T
                length = mp.Box(mp.core.Cell.undefined()).distances(x[a1], x[a2])
                if length.min() <= 0.55 or length.max() >= 2.8:
                    counts["bad_geometry"] += 1
                    continue
                y, t, normal = invert(x, site)
                heavy = bool(set(z) & {5, 14})
                seen.add(registry.native(key))
                valid = bool(safe(x, site) and safe(y, site))
                buckets[site.family, heavy].append(
                    dict(
                        group=key,
                        uid=uid,
                        z=z,
                        x=x.tolist(),
                        smiles=smi,
                        shard=i,
                        heavy=heavy,
                        site=site,
                        normal=normal.tolist(),
                        t=t,
                        safe=valid,
                        inverted=False,
                    )
                )
        print(i, counts, {str(k): len(v) for k, v in buckets.items()})
    chosen = select(buckets)
    groups = Counter((r["site"].family, r["heavy"]) for r in chosen)
    inversions = Counter(r["site"].family for r in chosen if r["inverted"])
    c.require(
        len(chosen) == len({r["group"] for r in chosen})
        and len(chosen) == len({r["uid"] for r in chosen})
        and not blocked.intersection(seen)
        and set(inversions) == set(cn.FAMILIES),
        "Repeated or missing groups",
    )
    print("selected", groups, "pairs", inversions)
    print(
        c.save(
            a.root / "evidence/panel.json",
            dict(
                program=c.digest(__file__),
                selection=c.digest(catalog.__file__),
                spec=SPEC,
                excluded=len(blocked),
                counts=dict(counts),
                available={str(k): len(v) for k, v in buckets.items()},
                rows=chosen,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "old", "data", "original"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
