"""Commit the complete independent panel and the six diagnostic geometries."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

from generalization import placement
from nonbonded.identity import digest, save
from rank_validation import pool

SPEC = "d5017d00542770ad65883f6a1d0e6e07493401cb3f383d6341af1dd9491afd14"
COUNTS = ((20, 28, 36, 44), (54, 34, 30, 74), (54, 34, 30, 74))


def select(rows):
    chosen = []
    probes = []
    for i, counts in enumerate(COUNTS):
        for c, n in zip(("P", "S", "halogen", "light"), counts, strict=True):
            options = [r for r in rows if r["seen"] == i and r["category"] == c]
            subset = sorted(options, key=lambda r: r["key"])[:n]
            if len(subset) != n:
                raise ValueError("Not enough independent graph pairs")
            chosen.extend(subset)
        which = sorted(
            [r for r in chosen if r["seen"] == i], key=lambda r: (r["basis"], r["key"])
        )
        for q in (which[0], which[-1]):
            probes.append([q["key"], len(probes) % 3])
    return sorted(chosen, key=lambda r: r["key"]), probes


def build(dest, root, parent, earlier, atlas):
    if digest(dest / "evidence/spec.md") != SPEC:
        raise ValueError("Different plan")
    data, rows, count, deny = pool.eligible(root, parent, earlier, atlas)
    if (len(rows), count, deny) != (15463, 24, 22446):
        raise ValueError("Unexpected panel coverage")
    chosen, probes = select(rows)
    old = {r["pair"] for r in data["records"]}
    if (
        len(chosen) != 512
        or len({r["skeleton"] for r in chosen}) != 512
        or old.intersection(r["pair"] for r in chosen)
        or len({x[0] for x in probes}) != 6
    ):
        raise ValueError("Non-unique or overlapping graph pairs")
    far = 0.0
    orient = data["orientations"]
    for r in chosen:
        if not (len(r["poses"]) == 3 and r["basis"] <= 400):
            raise ValueError("Panel geometry")
        for p, (lo, hi) in zip(r["poses"], placement.RANGES, strict=True):
            a, b = orient[p["a"]], orient[p["b"]]
            x = np.concatenate(
                (
                    np.array(a["x"]),
                    mp.op.transform_points(np.asarray(b["x"], float), np.eye(3), p["shift"]),
                )
            )
            dist = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, x)
            inter = dist[: len(a["x"]), len(a["x"]) :]
            far = max(far, float(dist.max()))
            if (
                a["id"] != r["left"]
                or b["id"] != r["right"]
                or not np.isfinite(x).all()
                or not lo <= p["ratio"] < hi
                or abs(inter.min() - p["nearest"]) > 1e-9
                or dist.max() >= 14
                or dist[np.triu_indices(len(x), 1)].min() <= 0.45
            ):
                raise ValueError(("Unsupported contact", r["pair"]))
    dst = dest / "records/design.json"
    if dst.exists():
        raise FileExistsError(dst)
    hist = Counter(r["seen"] for r in chosen)
    entry = dict(
        spec=SPEC,
        source=pool.POSES,
        pool=digest(Path(pool.__file__)),
        selector=digest(Path(__file__)),
        orientation=digest(Path(placement.__file__)),
        reserved=count,
        candidates=len(rows),
        denied=deny,
        probes=probes,
        seen=dict(hist),
        records=chosen,
    )
    print(len(chosen), hist, far, flush=True)
    print(save(dst, entry))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dest", "root", "parent", "earlier", "atlas"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
