"""Independent, label-free coverage and coordinate checks for the larger dimers."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
import scaffold_registry as registry
from chemistry import mapped_mol
from cluster_transfer import data
from cross_domain.reserve import skeleton
from generalization import organic, placement
from medium_contacts import census, design
from nonbonded.identity import adj, digest, hashtext, key, pair, read, save
from rank_cluster import export

DESIGN = "3a6f82bb9fca49a5bc1118465d5c9bd9156568ec3d4c6db2b7ef86ee561888d4"


# The frozen draw was prepared before the MolPy migration. Its source
# digest remains part of DESIGN. Pin the replay code independently.
DRAW_SOURCE = "8e09471401b7a831cb6657d65da1b111e069e786a227d546020f9f734557455b"
REPLAY_SOURCE = "b60d5a5d2d0f88e3621f78254fa688ed2cb006d2974145c76e167543117fb643"
CENSUS_SOURCE = "c5b8e751d22feebc2262ba496c838dcfdb4b06a0bffeeee31bef45eff228228b"
RESERVED = "ef25018bbf0f4cb47a65e10c35fc56d418ce6c4af5aac1195cbab8b9c067efce"


def inputs(root):
    d = read(root / "records/design.json", DESIGN)
    if (
        d["spec"] != design.SPEC
        or digest(root / "evidence/spec.md") != design.SPEC
        or d["code"] != DRAW_SOURCE
        or digest(Path(design.__file__)) != REPLAY_SOURCE
        or d["census"] != design.CENSUS
    ):
        raise ValueError("Different sampling definition")
    return d


def selected(doc, split, count):
    if (
        split not in design.BLOCKS
        or type(count) is not int
        or count % 64
        or not 64 <= count <= 64 * design.BLOCKS[split]
    ):
        raise ValueError("Need a registered partition and full 64-pair blocks")
    rows = [
        (i, r)
        for i, r in enumerate(doc["records"])
        if r["split"] == split and r["block"] < count // 64
    ]
    if len(rows) != count or len({r["pair"] for _, r in rows}) != count:
        raise ValueError("Wrong or repeated geometry")
    for j in range(0, count, 64):
        expected = Counter(
            {(c, v): n // 2 for c, n in design.ELEMENTS.items() for v in (True, False)}
        )
        block = rows[j : j + 64]
        if Counter((r["category"], r["face"]) for i, r in block) != expected or any(
            r["block"] != j // 64 for i, r in block
        ):
            raise ValueError("Unbalanced prefix")
    return rows


def cartesian(doc, row, verify=False):
    templates = doc["monomers"]
    coords = doc["orientations"]
    u, v = row["left"], row["right"]
    a, b = templates[u], templates[v]
    name = pair(a["key"], b["key"])
    if (
        u == v
        or a["split"] != row["split"]
        or b["split"] != row["split"]
        or row["category"] != placement.species(a["z"] + b["z"])
        or row["basis"] != a["basis"] + b["basis"]
        or row["basis"] > 710
        or row["pair"] != hashtext(name)
        or row["key"] != hashtext(design.SEED + "pair|" + name)
        or len({(r["a"], r["b"]) for r in row["poses"]}) != 1
    ):
        raise ValueError("Changed membership or orientation")
    radii = [np.array([organic.RADII[j] for j in m["z"]]) for m in (a, b)]
    frames = []
    for (lo, hi), p in zip(design.RANGES, row["poses"], strict=True):
        l, r = coords[p["a"]], coords[p["b"]]
        if (
            (l["id"], r["id"]) != (u, v)
            or (l["side"], r["side"]) != (1, -1)
            or any((e["kind"] == "face") != row["face"] for e in (l, r))
        ):
            raise ValueError("Invalid pose association")
        x = np.array(l["x"])
        y = mp.op.transform_points(np.asarray(r["x"]), np.eye(3), p["shift"])
        full = np.concatenate((x, y))
        if verify:
            d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, y)
            ratio = d / (radii[0][:, None] + radii[1][None, :])
            if (
                not lo <= ratio.min() < hi
                or abs(ratio.min() - p["ratio"]) > 1e-10
                or abs(d.min() - p["nearest"]) > 1e-10
                or int((ratio < 1.10).sum()) != p["contacts"]
                or not d.min() >= 1.4
                or d.max() >= 16
            ):
                raise ValueError("Distance mismatch")
        frames.append(full)
    shifts = np.asarray([r["shift"] for r in row["poses"]])
    if (
        shifts.shape != (3, 3)
        or not np.all(np.diff(shifts[:, 0]) > 0)
        or np.ptp(shifts[:, 1:], axis=0).any()
    ):
        raise ValueError("Not a translation scan")
    return np.stack(frames)


def pair_data(doc, i, num):
    r = doc["records"][i]
    a, b = (doc["monomers"][r[t]] for t in ("left", "right"))
    x = cartesian(doc, r)
    return dict(
        **r,
        index=i,
        number=num,
        n=len(a["z"]),
        x=x,
        diameter=max(a["diameter"], b["diameter"]),
        molecules=(a["smiles"], b["smiles"]),
        nearest=[p["nearest"] for p in r["poses"]],
        profile="gas16",
    )


def native_inputs(root, stamp):
    doc = read(root / "records/design.json", stamp)
    if (
        digest(root / "evidence/spec.md") != design.SPEC
        or doc["spec"] != design.SPEC
        or doc["census"] != design.CENSUS
        or doc["source_groups"] != registry.INDEX
        or doc["code"] != digest(design.__file__)
        or doc["molpy"] != mp.__version__
        or doc["requires_new_labels"] is not True
        or doc["generators"]
        != {
            Path(mod.__file__).name: digest(mod.__file__)
            for mod in (chemistry, organic, placement, design.guard)
        }
    ):
        raise ValueError("Different MolPy design or input")
    return doc


def check_monomers(doc, roster, excluded, *, historical):
    by_id = {r["uid"]: r for r in roster["records"]}
    m = doc["monomers"]
    groups = set()
    ids = set()
    roles = defaultdict(set)
    collisions = []
    if not historical and doc["ambiguous_roles"] != sum(
        not registry.separate(r["group"], registry.FIT) for r in roster["records"]
    ):
        raise ValueError("Changed excluded group count")
    for tag, item in m.items():
        src = by_id[item["uid"]]
        t = src if historical else design.native_candidate(src)
        mol = mapped_mol(item["smiles"])
        actual = key(mol)
        broad = skeleton(actual)
        group = chemistry.group_key(mol)
        if (
            t is None
            or any(t[k] != item[k] for k in t)
            or tag != "m" + hashtext(item["key"])[:24]
            or group != registry.native(src["group"])
            or t["group"] in groups
            or actual != key(chemistry.read_graph(t["key"]))
            or actual != key(chemistry.read_graph(t["raw"]))
            or broad != skeleton(t["skeleton"])
            or broad in excluded
            or broad in ids
            or chemistry.numbers(mol) != item["z"]
            or adj(mol.topology().bonds().tolist()) != adj(item["bonds"])
            or item["relax"] != "MMFF94s"
            or t["n"] != len(item["z"])
            or t["basis"] != sum(placement.AOS[z] for z in item["z"])
        ):
            raise ValueError(("Graph identity or isolation", tag))
        if not registry.separate(src["group"], registry.FIT):
            collisions.append(item["uid"])
        roles[group].add(item["split"])
        groups.add(t["group"])
        ids.add(broad)
    if len(groups) != len(ids) or len(ids) != 512:
        raise ValueError("Unexpected pool")
    mixed = {k: sorted(v) for k, v in roles.items() if len(v) > 1}
    if not historical and (mixed or collisions or len(roles) != 512):
        raise ValueError("Native scaffold leakage")
    return dict(
        groups=len(groups),
        native_groups=len(roles),
        overlap=mixed,
        mixed_mbis=sorted(collisions),
        historical=historical,
    )


def validate(a):
    historical = a.design_sha256 == DESIGN
    doc = inputs(a.root) if historical else native_inputs(a.root, a.design_sha256)
    roster = read(a.root / "records/census-1.json", design.CENSUS)
    if (
        not registry.original(roster)
        or roster["code"] != CENSUS_SOURCE
        or roster["excluded"] != RESERVED
    ):
        raise ValueError("Changed enumeration or reservation")
    parents = (a.fit, a.old, a.atlas, a.organic, a.halogen)
    if a.signed_census:
        if any(parents):
            raise ValueError("Use either the signed census or all five source catalogues")
        excluded = set()
    else:
        if not all(parents):
            raise ValueError(
                "Supply five catalogues, or --signed-census to audit only the frozen draw"
            )
        excluded = census.excluded(a)
        if len(excluded) != roster["blocked"]:
            raise ValueError("Changed reservation count")
    m = doc["monomers"]
    audit = check_monomers(doc, roster, excluded, historical=historical)
    errors = []
    for orientation in doc["orientations"].values():
        x = np.array(m[orientation["id"]]["x"])
        y = np.array(orientation["x"])
        pose = mp.op.superpose(x, y)
        transformed = mp.op.transform_points(x, pose.rotation, pose.translation)
        errors.append(float(abs(transformed - y).max()))
    if max(errors) > 1.0e-9:
        raise ValueError("Non-rigid transformation")
    report = {}
    for split, blocks in design.BLOCKS.items():
        rows = selected(doc, split, 64 * blocks)
        active = Counter(r[k] for i, r in rows for k in ("left", "right"))
        if (
            set(active) != {k for k, x in m.items() if x["split"] == split}
            or tuple(Counter(m[t]["category"] for t in active)[c] for c in design.ELEMENTS)
            != design.QUOTA[split]
        ):
            raise ValueError("Missing identities")
        n = []
        counts = {True: [], False: []}
        high = 0.0
        for num, (i, r) in enumerate(rows):
            xyz = cartesian(doc, r, True)
            item = pair_data(doc, i, num)
            n.append(xyz.shape[1])
            counts[r["face"]].append([p["contacts"] for p in r["poses"]])
            for j, x in enumerate(xyz):
                _, atoms, _ = export.decode(data.request(item, "p60r2", j))
                np.testing.assert_array_equal(
                    np.concatenate([p[0] for _, p in atoms.values()]), x
                )
                diameter = mp.Box(mp.core.Cell.undefined()).pair_distance_bounds(x)[1]
                high = max(high, float(diameter))

        def fmt(x):
            return np.percentile(x, [0, 25, 50, 75, 100]).tolist()

        out = dict(
            pairs=len(rows),
            graphs=len(active),
            size=fmt(n),
            uses=fmt(list(active.values())),
            basis=fmt([r["basis"] for i, r in rows]),
            maximum_distance=high,
            face=np.mean(counts[True], axis=0).tolist(),
            end=np.mean(counts[False], axis=0).tolist(),
        )
        print(split, out, flush=True)
        report[split] = out
    if len({r["pair"] for r in doc["records"]}) != 3264:
        raise ValueError("Pair leakage")
    output = a.output or a.root / "records/geometry.json"
    if output.exists():
        raise FileExistsError(output)
    return save(
        output,
        dict(
            source=a.design_sha256,
            code=digest(Path(__file__)),
            rot=max(errors),
            **audit,
            partitions=report,
            rejected=len(doc["failed"]),
            reserved=roster["blocked"],
            census=design.CENSUS,
            exclusions=RESERVED,
            checked_parent_catalogues=not a.signed_census,
            native_exclusions=hashtext("\n".join(sorted(excluded))) if excluded else None,
            orientations=len(errors),
            frames=sum(v["pairs"] for v in report.values()) * len(design.RANGES),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("fit", "old", "atlas", "organic", "halogen"):
        p.add_argument(k, type=Path, nargs="?")
    p.add_argument(
        "--signed-census",
        action="store_true",
        help="Check against the authenticated census without re-reading parent catalogues",
    )
    p.add_argument("--design-sha256", default=DESIGN)
    p.add_argument("--output", type=Path)
    print(validate(p.parse_args()))
