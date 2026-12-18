"""Record inverse CDFs of minimum fitted distances and audit the closest contact."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import molpy as mp
import numpy as np

from chemistry import mapped_mol
from contact_check import story
from contact_coverage import distances as ds
from contact_coverage import roster
from generalization import channels
from nonbonded.identity import digest, parse, read, save

FIT = "4ff25284b54a8315deb50799e0e3db99700d0e19432f2c9051e78d5b5e3e188b"


def point(req):
    molecules = req["molecules"]
    if len(molecules) != 2:
        raise ValueError("Dimer required")
    tables = []
    for r in molecules:
        s = r["smiles"]
        info = parse(s)
        table = channels.classify(mapped_mol(s))
        x = np.asarray(r["xyz"], float)
        if (
            x.shape != (len(table), 3)
            or not np.isfinite(x).all()
            or len(info["z"]) != len(table)
        ):
            raise ValueError("Invalid mapped coordinates")
        tables.append((info["z"], table, x))
    (a, ca, x), (b, cb, y) = tables
    matrix = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, y)
    i, j = map(int, np.unravel_index(matrix.argmin(), matrix.shape))
    radius = float(matrix[i, j])
    return dict(
        left=[int(a[i]), int(ca[i])],
        right=[int(b[j]), int(cb[j])],
        distance=radius,
        ties=int((matrix <= radius + ds.TOL).sum()),
        closest=[i, len(a) + j],
    )


def table(cases):
    groups = {}
    for case in cases:
        meta = point(case["request"])
        if (
            case["closest"] != meta["closest"]
            or abs(case["nearest"] - meta["distance"]) > 1e-10
            or [case["z"][i] for i in case["closest"]] != [meta["left"][0], meta["right"][0]]
        ):
            raise ValueError("Different contact")
        groups[case["number"]] = meta
    return groups


def make(r, f, p, keys, queries):
    order = np.argsort(keys, kind="stable")
    addresses = keys[order]
    cuts = np.r_[0, np.flatnonzero(np.diff(addresses)) + 1, len(r)]
    index = {}
    for start, end in zip(cuts[:-1], cuts[1:], strict=True):
        key = str(int(addresses[start]))
        take = order[start:end]
        d = r[take]
        frames = f[take]
        pairs = p[take]
        if np.any(np.diff(frames) < 0) or np.any(np.diff(pairs) < 0):
            raise ValueError("Contact order")
        starts = np.r_[0, np.flatnonzero(np.diff(pairs)) + 1]
        minima = np.minimum.reduceat(d, starts)
        group = dict(
            contacts=int(end - start),
            frames=1 + int(np.count_nonzero(np.diff(frames))),
            sorted_minima=np.sort(minima).tolist(),
        )
        index[key] = group
        if key not in queries:
            continue
        ids = pairs[starts]
        if not (len(ids) == len(np.unique(pairs)) and set(ids) == set(np.unique(pairs))):
            raise ValueError("Incomplete pair grouping")
        # Test all nearest-contact queries against raw contacts. A dimer counts
        # once if any of its frames or site pairs lies in the stated interval.
        sub = np.argsort(d)
        sorted_d = d[sub]
        sorted_p = pairs[sub]
        for target in queries[key]:
            value = ds.support(group, target)
            lo, hi = np.searchsorted(sorted_d, [target - 0.1 - ds.TOL, target + 0.1 + ds.TOL])
            value["near"] = int(np.unique(sorted_p[lo:hi]).size)
            if value["reach"] != int(np.unique(pairs[d <= target + ds.TOL]).size):
                raise ValueError("CDF mismatch")
            queries[key][target] = value
    for key in set(queries) - set(index):
        for target in queries[key]:
            queries[key][target] = dict(ds.support(None, target), near=0)
    return index


def addresses(cases, level):
    result = {}
    for n, r in cases.items():
        c = [ds.code(*r[k], level) for k in ("left", "right")]
        result[n] = ds.key(*c), r["distance"]
    return result


def run(a):
    record = read(a.root / "evidence/fit.json", FIT)
    if record["spec"] != roster.PLAN or digest(Path(roster.__file__)) != record["code"]:
        raise ValueError("Changed geometry source")
    cases = table(read(a.contacts / "records/full.json", story.PLAN)["records"])
    source = []
    for k in ("DES", "organic"):
        file = a.root / "records" / (k + ".npz")
        if digest(file) != record["files"][k]:
            raise ValueError("Training observations changed")
        with np.load(file, allow_pickle=False) as f:
            source.append(dict(f))
    lookup = {}
    for level in ds.LEVELS:
        find = addresses(cases, level)
        lookup[level] = {}
        for name, raw in zip(ds.SOURCES[:2], source, strict=True):
            q = defaultdict(dict)
            for address, d in find.values():
                q[address][d] = None
            idx = make(raw["distance"], raw["frame"], raw["pair"], raw[level], q)
            lookup[level][name] = idx
            if sum(v["contacts"] for v in idx.values()) != len(raw["distance"]):
                raise ValueError("Dropped contacts")
            for n, (address, d) in find.items():
                cases[n].setdefault(level, {})[name] = q[address][d]
        d, o = lookup[level]["DES"], lookup[level]["organic"]
        both = {}
        for key in sorted(set(d) | set(o)):
            parts = [x[key] for x in (d, o) if key in x]
            both[key] = dict(
                contacts=sum(p["contacts"] for p in parts),
                frames=sum(p["frames"] for p in parts),
                sorted_minima=sorted(u for p in parts for u in p["sorted_minima"]),
            )
        lookup[level]["all"] = both
        for n, (key, distance) in find.items():
            group = cases[n][level]
            total = ds.support(both.get(key), distance)
            total["near"] = group["DES"]["near"] + group["organic"]["near"]
            if any(
                total[k] != group["DES"][k] + group["organic"][k]
                for k in ("pairs", "reach", "contacts", "frames")
            ):
                raise ValueError("Domain aggregation mismatch")
            group["all"] = total
        print(level, len(both), cases[1325][level], flush=True)
    book = dict(
        spec=roster.PLAN,
        training=FIT,
        source=record["source"],
        classes=record["classes"],
        units="angstrom",
        tolerance=ds.TOL,
        groups=lookup,
    )
    for v in cases.values():
        for source in ds.SOURCES:
            for level in ds.LEVELS:
                expected = ds.lookup(book, v["right"], v["left"], v["distance"], source, level)
                if any(v[level][source][k] != value for k, value in expected.items()):
                    raise ValueError("Swapped lookup")
    print(
        save(
            a.root / "evidence/index.json",
            dict(
                code=digest(Path(__file__)),
                query=digest(Path(ds.__file__)),
                spec=roster.PLAN,
                lookup=save(a.root / "records/distances.json", book),
                panel=story.PLAN,
                cases=save(a.root / "records/coverage.json", cases),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("contacts", type=Path)
    run(p.parse_args())
