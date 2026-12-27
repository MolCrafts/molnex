"""Select neutral, disjoint Br/I and P dimers without reading reference scores."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

from cross_domain.reserve import skeleton, skeleton_id
from generalization import audit, organic, shef
from nonbonded.identity import digest, hashtext, pair, read, save

SPEC = "8ae32aa82a6760d4f189d8aa3481fd3d5020252567f0b130754e43f907a7b02d"
MLR = "a0827eecbbf3563d9428ea90552bd0b5228aed07d8b14c6d60aafac96c269245"
DONORS = (
    "C",
    "CC",
    "C=C",
    "FC",
    "FC(F)",
    "FC(F)(F)",
    "C1CC1",
    "COC",
    "CC(F)",
    "N#CC",
    "C=CC",
    "C#CC",
)
HALOGENS = {"Br": 35, "I": 53}
ACCEPTORS = ("CP", "C=CP", "CCP", "CPC")
REGISTRY = {1, 6, 7, 8, 9, 15, 35, 53}
RANGES = (2.50, 2.90, 3.30, 3.90, 5.00)
ANGLES = (180, 130)
ROLES = ("fit", "dev", "fit", "confirm", "fit", "dev", "fit", "confirm")


def excluded(a):
    d = read(a.base / "data/poses.json", audit.POSES)
    book = read(a.base / "records/shef.json", organic.SHEF)
    if d["shef"] != organic.SHEF:
        raise ValueError("Changed exclusion")
    absent = book["summary"]["unsupported"]
    if (
        len(book["labels"]) != 621
        or len(book["records"]) + sum(absent.values()) != 1552
        or any(not (set(k.split()) - {"C", "H", "N", "O", "F", "P", "Br", "I"}) for k in absent)
    ):
        raise ValueError("Unaccounted SHEF entries")
    previous = shef.prior(a.des, a.splinter, a.atlas)
    deny = {skeleton_id(s) for s in previous | set(book["labels"].values())}
    prior_graphs = {skeleton(s) for p in previous for s in p.split("\n")}
    data = read(a.long / "records/reserve.json", MLR)
    graphs = read(a.long / "records/graphs.json", data["graphs"])["table"]
    if len(data["records"]) != 5050 or any(
        not (set(g["unsupported"]) - REGISTRY) for g in graphs.values() if "graph" not in g
    ):
        raise ValueError("Incomplete MolLR audit")
    count = 0
    for r in data["records"]:
        l, rgt = (graphs[r[k]] for k in ("left", "right"))
        if "graph" in l and "graph" in rgt:
            name = pair(l["graph"]["key"], rgt["graph"]["key"])
            if hashtext(name) != r["pair"]:
                raise ValueError("MolLR correspondence")
            deny.add(skeleton_id(name))
            prior_graphs.update(skeleton(s) for s in name.split("\n"))
            count += 1
    m = d["monomers"]
    for r in d["records"]:
        name = pair(m[r["left"]]["key"], m[r["right"]]["key"])
        if hashtext(name) != r["pair"]:
            raise ValueError("Organic correspondence")
        deny.add(skeleton_id(name))
    banned = {skeleton(m[k]["key"]) for k, v in d["role"].items() if v != "fit"}
    accepted = {m[k]["key"] for k, v in d["role"].items() if v == "fit"}
    prior_graphs.update(skeleton(s) for s in accepted)
    print("exclusions", len(previous), len(deny), len(banned), count)
    return deny, prior_graphs, banned, accepted


def monomer(raw):
    m = organic.structure(raw)
    if m["relax"] != "MMFF94s" or set(m["z"]) - REGISTRY or sum(m["z"]) % 2:
        raise ValueError("Incompatible graph")
    m["x"] = m["x"].tolist()
    return m


def oriented(m, z):
    if m["z"].count(z) != 1:
        raise ValueError("Unique site required")
    i = m["z"].index(z)
    x = np.array(m["x"])
    x = mp.op.transform_points(x, np.eye(3), -x[i])
    topology = mp.Topology(len(x))
    topology.add_bonds(m["bonds"])
    if topology.n_bonds != len(m["bonds"]):
        raise ValueError("Duplicate bond")
    nbr = sorted(topology.neighbors(i))
    if len(nbr) != (3 if z == 15 else 1) or (z != 15 and m["z"][nbr[0]] != 6):
        raise ValueError("Unexpected contact site")
    axis = -organic.unit(sum(organic.unit(x[j]) for j in nbr))
    normal = mp.op.vector_lengths(mp.op.cross_products(axis, x))
    if not np.any(normal > 1e-6):
        raise ValueError("No independent contact direction")
    lateral = x[np.argmax(normal > 1e-6)]
    rotation = mp.op.orthonormal_frame(axis, lateral).T
    if z == 15:
        rotation = np.diag([-1.0, 1.0, -1.0]) @ rotation
    out = mp.op.transform_points(x, rotation, np.zeros(3))
    if audit.rigid(x, out) > 1e-8:
        raise ValueError("Invalid rigid transform")
    return out, i, nbr


def pose(l, r, z, angle, distance):
    a, i, (c,) = oriented(l, z)
    b, j, nb = oriented(r, 15)
    t = np.deg2rad(180 - angle)
    rot = mp.op.axis_angle([0.0, 0.0, 1.0], t)
    a = mp.op.transform_points(a, rot, np.zeros(3))
    b = mp.op.transform_points(b, np.eye(3), [distance, 0.0, 0.0])
    matrix = mp.Box(mp.core.Cell.undefined()).pairwise_distances(a, b)
    u, v = np.unravel_index(matrix.argmin(), matrix.shape)
    line = organic.unit(b[j] - a[i])
    actual = organic.unit(a[c] - a[i]) @ line
    lone = -organic.unit(sum(organic.unit(b[k] - b[j]) for k in nb))
    if (
        abs(actual - np.cos(np.deg2rad(angle))) > 1e-10
        or np.linalg.norm(line + lone) > 1e-10
        or abs(matrix[i, j] - distance) > 1e-10
        or matrix.min() < 1.4
        or max(audit.rigid(np.asarray(m["x"]), y) for m, y in ((l, a), (r, b))) > 1e-8
    ):
        raise ValueError("Invalid contact")
    return dict(
        x=np.vstack([a, b]).tolist(),
        distance=distance,
        angle=angle,
        nearest=float(matrix[u, v]),
        closest=[int(u), int(v)],
        sites=[i, j],
        matched=bool(i == u and j == v),
    )


def pair_id(l, r):
    return skeleton_id(pair(l["key"], r["key"]))


def design(a):
    if digest(a.root / "evidence/spec.md") != SPEC:
        raise ValueError("Wrong protocol")
    deny, previous, banned, accepted = excluded(a)
    m = {f"p{j}": monomer(s) for j, s in enumerate(ACCEPTORS, 1)}
    if any(r["key"] not in accepted or skeleton(r["key"]) in banned for r in m.values()):
        raise ValueError("Reserved P graph")
    phosphorus = list(m)
    families = []
    skipped = {}
    for raw in DONORS:
        group = {el: monomer(raw + el) for el in HALOGENS}
        collisions = [
            (el, k)
            for el, g in group.items()
            for k in phosphorus
            if pair_id(g, m[k]) in deny or skeleton(g["key"]) in banned
        ]
        if collisions:
            skipped[raw] = collisions
            continue
        families.append(raw)
        for el, g in group.items():
            m[f"{el}{len(families)}"] = g
        if len(families) == 8:
            break
    print("families", families, "skipped", skipped)
    if len(m) != 20 or len({skeleton(t["key"]) for t in m.values()}) != 20:
        raise ValueError("Insufficient distinct families")
    records = []
    for n, role in enumerate(ROLES, 1):
        for el, z in HALOGENS.items():
            left = f"{el}{n}"
            for right in phosphorus:
                l, r = m[left], m[right]
                key = pair_id(l, r)
                if key in deny:
                    raise ValueError("Dimer leak")
                deny.add(key)
                coords = [pose(l, r, z, angle, dist) for angle in ANGLES for dist in RANGES]
                records.append(
                    dict(
                        key=left + "-" + right,
                        identity=key,
                        role=role,
                        family=n,
                        element=el,
                        left=left,
                        right=right,
                        z=l["z"] + r["z"],
                        n=len(l["z"]),
                        poses=coords,
                        pilot=(n, right) in {(1, "p1"), (7, "p4")},
                    )
                )
    found = Counter(r["role"] for r in records)
    if found != {"fit": 32, "dev": 16, "confirm": 16}:
        raise ValueError("Allocation")
    prior = sorted(k for k, v in m.items() if skeleton(v["key"]) in previous)
    print(found, prior, "off-nearest", sum(not x["matched"] for r in records for x in r["poses"]))
    print(
        save(
            a.root / "records/design.json",
            dict(
                spec=SPEC,
                code=digest(Path(__file__)),
                molpy=mp.__version__,
                monomers=m,
                records=records,
                previous=prior,
                skipped=skipped,
                families=families,
                contacts=organic.SHEF,
                organic=audit.POSES,
                long=MLR,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "des", "splinter", "atlas", "long"):
        p.add_argument(k, type=Path)
    design(p.parse_args())
