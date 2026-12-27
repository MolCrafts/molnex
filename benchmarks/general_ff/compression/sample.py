"""Count observed elements and form a label-free subset of actual R1 training inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from field_response.common import require
from nonbonded.identity import digest, read, save
from production.freeze import screened
from reference import ELEMENTS
from three_axis.coverage_check import MANIFEST

SPEC = "0e54c31c81b6098a60234cf6b0768d0022cdd10de7bf5b23807d2251f01cb7f0"
PLAN = "36dadc0483af35fdcf2991145fcad086e8fa586462d66e4baefed3eeacea8eff"
ATOM = ("z", "node", "formal", "equivalent")
BOND = ("pairs", "edge")
SEED = 126137


def fetch(source):
    folder = source / "resident"
    fields = read(folder / "manifest.json", MANIFEST)["fields"]
    table = {}
    for name in ("sizes", "train", "held", *ATOM, *BOND):
        path = folder / (name + ".bin")
        info = fields[name]
        require(
            path.stat().st_size == info["bytes"] and digest(path) == info["sha256"],
            "Changed training inputs " + name,
        )
        table[name] = np.memmap(path, dtype=info["dtype"], shape=tuple(info["shape"]), mode="r")
        print("verified", name, flush=True)
    active = screened(SimpleNamespace(**table), read(source / "evidence/dataset.json", PLAN))
    require(
        len(active) == 2438320 and not np.intersect1d(active, table["held"]).size, "Split mismatch"
    )
    return table, active


def exposure(z, n, index):
    offsets = np.r_[0, n.cumsum()]
    require(
        n.min() > 0 and offsets[-1] == len(z) and index.max() < len(n) and index.min() >= 0,
        "Truncated graph",
    )
    actual = {}
    counts = {}
    for species in ELEMENTS:
        per = np.add.reduceat(np.equal(z, species), offsets[:-1], dtype=np.int64)[index]
        counts[species] = np.flatnonzero(per > 0)
        actual[species] = dict(atoms=int(per.sum()), graphs=len(counts[species]))
    require(sum(v["atoms"] for v in actual.values()) == int(n[index].sum()), "Unknown atom")
    return actual, counts


def choose(active, counts):
    order = np.random.default_rng(SEED)
    # A plain representative sample remains disjoint from the extra rare-element calibration.
    hold = order.choice(len(active), 1024, replace=False)
    allowed = np.ones(len(active), bool)
    allowed[hold] = False
    base = order.choice(np.flatnonzero(allowed), 4096, replace=False)
    parts = [base]
    for z, idx in counts.items():
        pool = idx[allowed[idx]]
        if z not in (1, 6, 7, 8):
            parts.append(order.choice(pool, min(1024, len(pool)), replace=False))
    ids = np.unique(np.concatenate(parts))
    require(len(ids) <= 16384 and not np.intersect1d(ids, hold).size, "Overlapping calibration")
    return np.r_[active[order.permutation(ids)], active[hold]], len(ids)


def gather(lengths, graphs):
    u = np.r_[0, lengths.cumsum()]
    chosen = lengths[graphs]
    offsets = np.r_[0, chosen.cumsum()[:-1]]
    return np.repeat(u[graphs] - offsets, chosen) + np.arange(int(chosen.sum()))


def run(root, source):
    require(digest(root / "evidence/spec.md") == SPEC, "Different plan")
    d, active = fetch(source)
    n, e = d["sizes"].T
    stats, counts = exposure(d["z"][:-1], n, active)
    print("all", stats, flush=True)
    ix, nfit = choose(active, counts)
    i = gather(n, ix)
    j = gather(e, ix)
    out = dict(sizes=d["sizes"][ix], index=ix)
    out.update({k: d[k][i] for k in ATOM})
    out.update({k: d[k][j] for k in BOND})
    fit, _ = exposure(out["z"], out["sizes"][:, 0], np.arange(nfit))
    print("fit", nfit, fit)
    path = root / "records/sample.npz"
    np.savez(path, **out)
    print(
        save(
            root / "records/sample.json",
            dict(
                spec=SPEC,
                source=MANIFEST,
                plan=PLAN,
                program=digest(__file__),
                selection=digest(path),
                seed=SEED,
                training=len(active),
                exposure=stats,
                fit=nfit,
                count=fit,
                check=len(ix) - nfit,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    run(a.root, a.source)
