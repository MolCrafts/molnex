"""Offline DFT sampling. Build a deterministic graph-disjoint supplement and write rigid poses."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

import molpy as mp
import numpy as np

from cross_domain.reserve import skeleton_id
from generalization.organic import (
    FRAGMENTS,
    RADII,
    SEED,
    SHEF,
    choice,
    excluded,
    mono,
    prior_monomers,
    unit,
)
from nonbonded.identity import digest, hashtext, native_key, pair, save

CONFIG = "f063851715cc05962a4ac92bb293f497cf2173d57ad43163dcffb69548b84ceb"
AOS = {1: 9, 6: 37, 7: 37, 8: 40, 9: 40, 15: 43, 16: 46, 17: 46}
SAMPLING = {"P": 4, "S": 3, "halogen": 3, "light": 6}
RANGES = ((0.59, 0.74), (0.80, 0.96), (1.0, 1.24))


def species(z):
    return "P" if 15 in z else "S" if 16 in z else "halogen" if 9 in z or 17 in z else "light"


def roles(m, prior):
    role = dict.fromkeys(m, "fit")
    for cat in sorted({r["category"] for r in m.values()}):
        candidates = [
            k for k, v in m.items() if native_key(v["key"]) not in prior and v["category"] == cat
        ]
        ordered = sorted(candidates, key=lambda k: hashtext(SEED + "reserve|" + m[k]["key"]))
        if len(ordered) < 6:
            raise ValueError("Insufficient isolated monomers")
        for j, key in enumerate(ordered[:6]):
            role[key] = "confirm" if j < 3 else "dev"
    return role


def assign(m, prior, deny):
    role = roles(m, prior)
    groups = Counter()
    pool = {}
    for l, r in combinations_with_replacement(sorted(m), 2):
        parts = {role[l], role[r]} - {"fit"}
        if len(parts) > 1:
            continue
        z = m[l]["z"] + m[r]["z"]
        nao = sum(AOS[v] for v in z)
        if len(z) > 19 or nao > 400:
            continue
        name = pair(m[l]["key"], m[r]["key"])
        broad = skeleton_id(name)
        if broad in deny:
            continue
        cls = species(z)
        scope = next(iter(parts)) if parts else "fit"
        slug = hashtext(SEED + "dimer|" + name)
        pool.setdefault((scope, cls), []).append((slug, l, r, name, broad, nao))
    seen = set()
    out = []
    for scope, split, count in (
        ("confirm", "confirm", 16),
        ("dev", "dev", 16),
        ("fit", "confirm", 16),
        ("fit", "dev", 16),
        ("fit", "fit", 256),
    ):
        for tag, weight in SAMPLING.items():
            k = 0
            for uid, l, r, name, broad, nao in sorted(pool[scope, tag]):
                if broad in seen:
                    continue
                seen.add(broad)
                groups[scope, split, tag] += 1
                k += 1
                out.append(
                    dict(
                        key=uid,
                        pair=hashtext(name),
                        left=l,
                        right=r,
                        split=split,
                        category=tag,
                        scope=scope,
                        basis=nao,
                    )
                )
                if k == count * weight:
                    break
            if k < count * weight:
                raise ValueError(("Insufficient", scope, split, tag, k, count * weight))
    if len(seen) != 5120 or seen & deny:
        raise ValueError("Graph collision")
    return sorted(out, key=lambda v: v["key"]), role


def contacts(graph):
    z = graph["z"]
    x = graph["x"]
    topology = mp.Topology(len(z))
    topology.add_bonds(graph["bonds"])
    if topology.n_bonds != len(graph["bonds"]) or topology.n_components != 1:
        raise ValueError("Expected unique bonds in one molecule")
    positive = []
    negative = []
    surface = []
    for i, t in enumerate(z):
        neighbors = topology.neighbors(i)
        # Outward from this atom, along the extension of an incident bond.
        for j in neighbors:
            if t in (15, 16, 17):
                rank = (0 if t in (15, 17) else 1) + (2 if len(neighbors) > 3 else 0)
                priority = {9: 0, 8: 1, 7: 2, 17: 3, 6: 4, 1: 6}.get(z[j], 5)
                positive.append(((rank, priority), i, unit(x[i] - x[j])))
            if t == 1 and z[j] in (7, 8, 16, 15):
                positive.append(((4, 0), i, unit(x[i] - x[j])))
        if len(neighbors) == 1:
            surface.append((i, unit(x[i] - x[neighbors[0]])))
        lone = -sum(unit(x[j] - x[i]) for j in neighbors)
        if t in (7, 8, 9, 15, 16, 17) and mp.op.vector_lengths(lone) > 0.14:
            rank = {7: 0, 8: 0, 16: 1, 15: 1, 9: 2, 17: 2}[t] + (3 if len(neighbors) >= 4 else 0)
            negative.append(((rank, 0), i, unit(lone)))
    return positive, negative, surface


def orient(r, side, slot):
    rand = np.random.default_rng(choice(f"direction|{side}|{slot}|" + r["key"]))
    pos, neg, surface = contacts(r)
    targets = pos if side == 1 else neg
    if targets and slot < 2:
        priority = min(t[0] for t in targets)
        options = [t for t in targets if t[0] == priority] if slot == 0 else targets
        _, idx, axis = options[rand.integers(len(options))]
        flag = "donor" if side == 1 else "acceptor"
        noise = 0.06 if slot == 0 else 0.23
    elif surface and slot < 2:
        idx, axis = surface[rand.integers(len(surface))]
        flag = "edge"
        noise = 0.26
    else:
        flag = "random"
        axis = unit(rand.normal(size=3))
        idx = int(np.argmax(r["x"] @ axis))
        noise = 0.0
    u = side * unit(axis + rand.normal(size=3) * noise)
    rot = mp.op.orthonormal_frame(u, mp.op.cross_products(u, rand.normal(size=3)))
    centered = mp.op.transform_points(r["x"], np.eye(3), -r["x"][idx])
    coord = mp.op.transform_points(centered, rot.T, np.zeros(3))
    return dict(x=coord, site=int(idx), side=side, kind=flag, slot=slot)


def side_score(r):
    pos, neg, _ = contacts(r)
    return (5 - min(v[0][0] for v in pos) if pos else 0) - (
        2 - min(v[0][0] for v in neg) if neg else 0
    )


class NoIntersection(ValueError):
    """A valid approach ray misses the contact surface."""


def envelope(a, b, ra, rb, ratio, offset):
    scan = mp.builder.ContactScan(a, ra, b, rb)
    shift = scan.first_contact([1, 0, 0], scale=ratio, offset=np.r_[0.0, offset])
    if shift is None:
        raise NoIntersection("No ray intersection")
    moved = mp.op.transform_points(b, np.eye(3), shift)
    distances = mp.Box(mp.core.Cell.undefined()).pairwise_distances(a, moved)
    r = np.add.outer(ra, rb)
    if abs(np.min(distances / r) - ratio) > 1e-10 or np.min(distances) < 1.4:
        raise ValueError("Bad generated distance")
    return shift, float(np.min(distances))


def poses(record, m, cache):
    l, r = record["left"], record["right"]
    gen = np.random.default_rng(int(record["key"][:12], 16))
    if gen.random() < 0.76:
        swap = side_score(m[l]) < side_score(m[r])
    else:
        swap = gen.random() < 0.5
    if swap:
        l, r = r, l
    record.update(left=l, right=r)

    def use(k, side, slot):
        slug = k + ("l" if side == 1 else "r") + str(slot)
        if slug not in cache:
            cache[slug] = dict(id=k, **orient(m[k], side, slot))
        return slug

    ra, rb = [np.array([RADII[v] for v in m[s]["z"]]) for s in (l, r)]
    fields = []
    # First two poses share the orientation. The third can present a different face.
    slot = int(gen.choice(3, p=[0.56, 0.25, 0.19]))
    for j, (lo, hi) in enumerate(RANGES):
        if j == 2:
            slot = int(gen.integers(3))
        a, b = use(l, 1, slot), use(r, -1, slot)
        y = gen.uniform(lo, hi)
        offset = gen.uniform(-0.24, 0.24, size=2)
        shift, minimum = envelope(cache[a]["x"], cache[b]["x"], ra, rb, y, offset)
        fields.append(dict(a=a, b=b, shift=shift.tolist(), ratio=y, nearest=minimum))
    return fields


def stage(a):
    if digest(a.root / "evidence/quantum.md") != CONFIG:
        raise ValueError("Protocol changed")
    m = mono()
    held = excluded(a)
    pairs, role = assign(m, prior_monomers(a.parent), held)
    coords = {}
    for p in pairs:
        p["poses"] = poses(p, m, coords)
    for v in [*m.values(), *coords.values()]:
        v["x"] = v["x"].tolist()
    book = {k: {name: r[name] for name in ("smiles", "key", "z", "bonds")} for k, r in m.items()}
    for v in book.values():
        v.update(net=0, frames={})
    used = {
        k: {p[f] for p in pairs if p["split"] == k for f in ("left", "right")}
        for k in ("fit", "dev", "confirm")
    }
    print("counts", Counter(v["split"] for v in pairs), len(coords), len(m), flush=True)
    for k, s in used.items():
        rows = [p for p in pairs if p["split"] == k]
        print(
            k,
            len(s),
            Counter(len({p["left"], p["right"]} - used["fit"]) for p in rows),
            np.percentile([p["basis"] for p in rows], [0, 10, 25, 50, 75, 90, 100]),
            flush=True,
        )
        if k != "fit" and any(role[u] not in {"fit", k} for u in s):
            raise ValueError("Reserved graph leaked")
    dest = a.root / "data"
    target = save(dest / "graphs.json", book)
    print(
        save(
            dest / "poses.json",
            dict(
                protocol=CONFIG,
                shef=SHEF,
                molpy=mp.__version__,
                model_input=target,
                monomers=m,
                orientations=coords,
                role=role,
                records=pairs,
                source=FRAGMENTS,
                scripts=[
                    digest(Path(__file__).with_name(n + ".py")) for n in ("organic", "placement")
                ],
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "earlier", "atlas"):
        p.add_argument(name, type=Path)
    stage(p.parse_args())
