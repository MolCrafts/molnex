"""Separate the monomer pools and make nested, label-free, medium-size contact scans."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
import scaffold_registry as registry
from cross_domain.reserve import skeleton
from generalization import organic, placement
from geometry_audit import guard
from native_tables.schema import check_molecule
from nonbonded.identity import digest, hashtext, pair, read, save

SPEC = "e6840724e36021bbf8a64feba96ff1ea0f22a513739a5129243d3686b344bf7c"
CENSUS = "1470218c5de5c36dcfbc2ebba940450b0d9e5996c5b40ce9292b5a0349498a6a"
SEED = "general-ff-64|"
QUOTA = {"fit": (24, 56, 80, 160), "dev": (6, 12, 16, 30), "confirm": (10, 24, 32, 62)}
ELEMENTS = {"P": 8, "S": 8, "halogen": 16, "light": 32}
BLOCKS = {"fit": 40, "dev": 5, "confirm": 6}
RANGES = ((0.60, 0.74), (0.77, 0.94), (1.00, 1.32))


def native_candidate(row):
    """Translate a signed census entry and exclude ambiguous MBIS groups."""
    group = registry.eligible(row["group"], registry.FIT)
    if group is None:
        return None
    graph = mp.perceive.add_hydrogens(chemistry.read_graph(row["raw"]))
    key = organic.key(graph)
    broad = skeleton(key)
    z = chemistry.numbers(graph)
    if (
        chemistry.group_key(graph) != group
        or organic.key(chemistry.read_graph(row["key"])) != key
        or skeleton(row["skeleton"]) != broad
        or chemistry.net_charge(graph) != 0
        or len(z) != row["n"]
        or graph.n_heavy_atoms != row["heavy"]
        or placement.species(z) != row["category"]
        or sum(placement.AOS[k] for k in z) != row["basis"]
        or int(chemistry.distance_matrix(graph).max()) != row["diameter"]
    ):
        raise ValueError("Census molecule does not match its graph")
    return dict(row, source_group=row["group"], group=group, key=key, skeleton=broad)


def monomers(rows):
    seen = set()
    skeletons = set()
    attempted = set()
    rejected = {}
    out = {}
    for j, category in enumerate(ELEMENTS):
        order = sorted(
            (q for q in rows if q["category"] == category),
            key=lambda q: hashtext(SEED + "pool|" + q["uid"]),
        )
        for split in ("confirm", "dev", "fit"):
            n = QUOTA[split][j]
            count = 0
            small = [
                t
                for t in order
                if t["basis"] <= 315 and t["group"] not in seen and t["uid"] not in attempted
            ][: n // 3]
            for q in small + order:
                if q["group"] in seen or q["skeleton"] in skeletons or q["uid"] in attempted:
                    continue
                attempted.add(q["uid"])
                try:
                    m = guard.structure(q["raw"])
                    if m["relax"] != "MMFF94s":
                        raise ValueError("Missing MMFF94s")
                    check_molecule(m["smiles"], [m["x"].tolist()], single_point=True)
                except ValueError as exc:
                    rejected[q["uid"]] = str(exc)
                    continue
                if (
                    m["key"] != q["key"]
                    or skeleton(m["key"]) != q["skeleton"]
                    or len(m["z"]) != q["n"]
                    or sum(placement.AOS[z] for z in m["z"]) != q["basis"]
                ):
                    raise ValueError("Graph changed at embedding")
                tag = "m" + hashtext(q["key"])[:24]
                out[tag] = dict(q, **{k: v for k, v in m.items() if k not in q}, split=split)
                seen.add(q["group"])
                skeletons.add(q["skeleton"])
                count += 1
                if count == n:
                    break
            if count != n:
                raise ValueError((category, split, count))
    if not len(out) == len(seen) == len({q["skeleton"] for q in out.values()}) == 512:
        raise ValueError("Monomer leakage")
    return out, rejected


def side_face(r, side):
    # Expose the broad face by pointing a perturbed shortest principal axis at the other fragment.
    rng = np.random.default_rng(int(hashtext(SEED + "face|" + str(side) + r["key"])[:12], 16))
    x = mp.op.transform_points(r["x"], np.eye(3), -mp.op.centroid(r["x"]))
    _, axes = mp.op.principal_axes(x)
    u = axes[:, -1].copy()
    u *= 1 if u[np.argmax(np.abs(u))] > 0 else -1
    u = organic.unit(u * rng.choice([-1, 1]) + rng.normal(size=3) * 0.14)
    rot = mp.op.orthonormal_frame(u, mp.op.cross_products(u, rng.normal(size=3)))
    coord = mp.op.transform_points(x, rot.T, np.zeros(3))
    return dict(x=coord, side=side, slot=3, kind="face", site=int(np.argmax(side * coord[:, 0])))


def contacts(row, m, cache, face):
    rng = np.random.default_rng(int(row["key"][:12], 16))
    l, r = row["left"], row["right"]
    if rng.random() < 0.5 if face else placement.side_score(m[l]) < placement.side_score(m[r]):
        l, r = r, l
    row.update(left=l, right=r, face=face)

    def use(k, side):
        name = k + ("l" if side == 1 else "r") + ("f" if face else "d")
        if name not in cache:
            direction = side_face(m[k], side) if face else placement.orient(m[k], side, 0)
            cache[name] = dict(id=k, **direction)
        return name

    a, b = use(l, 1), use(r, -1)
    xa, xb = cache[a]["x"], cache[b]["x"]
    ra, rb = [np.array([organic.RADII[z] for z in m[k]["z"]]) for k in (l, r)]
    scale = 0.92 if face else 0.24
    off = rng.uniform(-scale, scale, size=2)
    fields = []
    for lo, hi in RANGES:
        ratio = rng.uniform(lo, hi)
        try:
            shift, d = placement.envelope(xa, xb, ra, rb, ratio, off)
        except placement.NoIntersection:
            return None
        moved = mp.op.transform_points(xb, np.eye(3), shift)
        cross = mp.Box(mp.core.Cell.undefined()).pairwise_distances(xa, moved)
        if cross.max() >= 16.0:
            return None
        count = int(np.sum(cross / (ra[:, None] + rb[None]) < 1.10))
        fields.append(dict(a=a, b=b, shift=shift.tolist(), nearest=d, ratio=ratio, contacts=count))
    return fields


def pairs(split, m, cache):
    ids = sorted(k for k, v in m.items() if v["split"] == split)
    pools = {k: [] for k in ELEMENTS}
    for l, r in combinations(ids, 2):
        a, b = m[l], m[r]
        nao = a["basis"] + b["basis"]
        if nao > 710:
            continue
        name = pair(a["key"], b["key"])
        k = hashtext(SEED + "pair|" + name)
        pools[placement.species(a["z"] + b["z"])].append((k, l, r, nao, hashtext(name)))
    for rows in pools.values():
        rows.sort()
    seen = set()
    usage = Counter()
    records = []
    for block in range(BLOCKS[split]):
        for cat, n in ELEMENTS.items():
            ranked = sorted(pools[cat], key=lambda q: usage[q[1]] + usage[q[2]])
            count = 0
            for uid, l, r, nao, name in ranked:
                if name in seen:
                    continue
                row = dict(
                    key=uid,
                    pair=name,
                    left=l,
                    right=r,
                    split=split,
                    block=block,
                    category=cat,
                    basis=nao,
                )
                poses = contacts(row, m, cache, count % 2 == 0)
                if not poses:
                    continue
                seen.add(name)
                records.append(dict(row, poses=poses))
                usage.update((l, r))
                count += 1
                if count == n:
                    break
            if count != n:
                raise ValueError((split, block, cat, count))
    print(split, len(records), len(usage), min(usage.values()), max(usage.values()), flush=True)
    return records


def probes(fit):
    sample = []
    for j, cat in enumerate(["P", "S", "halogen", "light", "halogen", "light"]):
        choices = [
            r
            for r in fit
            if r["split"] == "fit"
            and r["block"] < 8
            and r["category"] == cat
            and r["face"] == (j % 2 == 0)
        ]
        choices.sort(key=lambda r: (r["basis"], r["key"]))
        row = choices[int((len(choices) - 1) * [1, 0.85, 0.15, 0.70, 0.55, 0.1][j])]
        sample.append([row["key"], j % 3])
    if len({k for k, _ in sample}) != 6:
        raise ValueError("Duplicate pilots")
    return sample


def design(root):
    if (root / "records/design.json").exists():
        raise FileExistsError("Use a new directory for new geometries")
    census = read(root / "records/census-1.json", CENSUS)
    if digest(root / "evidence/spec.md") != SPEC or not registry.original(census):
        raise ValueError("Mismatched protocol or original census")
    rows = [v for r in census["records"] if (v := native_candidate(r)) is not None]
    m, failed = monomers(rows)
    print("Generated", len(m), len(failed), flush=True)
    cache = {}
    records = []
    for split in QUOTA:
        records += pairs(split, m, cache)
    use = {p[t] for row in records for p in row["poses"] for t in ("a", "b")}
    active = {k: v for k, v in cache.items() if k in use}
    for r in (*m.values(), *active.values()):
        if (
            not np.isfinite(r["x"]).all()
            or mp.Box(mp.core.Cell.undefined()).pairwise_distances(r["x"], r["x"]).max() >= 16
        ):
            raise ValueError("Invalid monomer")
        r["x"] = r["x"].tolist()
    if len({r["pair"] for r in records}) != len(records):
        raise ValueError("Pair overlap")
    chosen = probes(records)
    print(len(use), chosen, flush=True)
    return save(
        root / "records/design.json",
        dict(
            spec=SPEC,
            census=CENSUS,
            code=digest(Path(__file__)),
            molpy=mp.__version__,
            source_groups=registry.INDEX,
            ambiguous_roles=len(census["records"]) - len(rows),
            generators={
                Path(mod.__file__).name: digest(mod.__file__)
                for mod in (chemistry, organic, placement, guard)
            },
            requires_new_labels=True,
            monomers=m,
            orientations=active,
            failed=failed,
            records=records,
            probes=chosen,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(design(p.parse_args().root))
