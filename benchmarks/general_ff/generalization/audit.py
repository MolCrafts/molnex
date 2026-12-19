"""Fail before any reference calculation on incorrect identities, graphs or contact placements."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

from cross_domain.reserve import skeleton_id
from generalization.organic import RADII, SHEF, excluded, prior_monomers
from generalization.placement import AOS, CONFIG, RANGES, assign
from nonbonded.descriptors import graph_features
from nonbonded.identity import digest, read, save, verify_graph
from nonbonded.tables import predict

POSES = "6f70472e006c7cf78fe26f100002ceeb428de383ffa6b9ffa5d7fd405bc341ba"


def rigid(a, b):
    delta, _ = mp.op.center_points(a)
    target, _ = mp.op.center_points(b)

    # A best-fit rotation is numerically underdetermined for nearly linear
    # fragments. Compare all lengths and signed volumes directly instead.
    def invariants(x):
        dist = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, x)
        crossed = mp.op.cross_products(x[:, None, :], x[None, :, :])
        triple = np.einsum("ijk,lk->ijl", crossed, x)
        return dist, triple

    return max(
        float(abs(l - r).max()) for l, r in zip(invariants(delta), invariants(target), strict=True)
    )


def main(a):
    root = a.root
    data = read(root / "data/poses.json", POSES)
    if data["protocol"] != CONFIG or digest(root / "evidence/quantum.md") != CONFIG:
        raise ValueError("Wrong protocol")
    graphs = read(root / "data/graphs.json", data["model_input"])
    m = data["monomers"]
    r = data["orientations"]
    deny = excluded(a)
    if set(graphs) != set(m):
        raise ValueError("Molecular identity")
    for k, row in graphs.items():
        verify_graph(row)
        if any(row[name] != m[k][name] for name in ("smiles", "key", "bonds", "z")):
            raise ValueError("Roster and molecular graph disagree")
    top = 0.0
    for t in r.values():
        x = np.asarray(t["x"])
        ref = np.array(m[t["id"]]["x"])
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite coordinates")
        top = max(top, rigid(ref, x))
    if top > 1e-10:
        raise ValueError("Internal distortion")
    check, roles = assign(m, prior_monomers(a.parent), deny)
    splits = Counter()
    scopes = Counter()
    keys = set()
    tags = set()
    gaps = []
    err = 0.0
    for q, record in zip(check, data["records"], strict=True):
        if any(record[k] != v for k, v in q.items() if k not in ("left", "right")) or {
            record["left"],
            record["right"],
        } != {q["left"], q["right"]}:
            raise ValueError("Pair consistency")
        splits[record["split"]] += 1
        scopes[record["scope"]] += 1
        l, u = [m[record[k]] for k in ("left", "right")]
        rank = sum(AOS[z] for z in l["z"] + u["z"])
        if rank != record["basis"] or rank > 400:
            raise ValueError("Wrong AO count")
        for (lo, hi), pose in zip(RANGES, record["poses"], strict=True):
            v, w = r[pose["a"]], r[pose["b"]]
            if v["id"] != record["left"] or w["id"] != record["right"]:
                raise ValueError("Missing conformer")
            x, y = np.array(v["x"]), np.array(w["x"]) + pose["shift"]
            d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, y)
            rad = np.array([[RADII[i] + RADII[j] for j in u["z"]] for i in l["z"]])
            e = float((d / rad).min())
            err = max(err, abs(e - pose["ratio"]), abs(float(d.min()) - pose["nearest"]))
            if not lo <= e < hi or not np.isfinite(e):
                raise ValueError("Nearest contact")
            gaps.append(float(d.min()))
            tags.update((pose["a"], pose["b"]))
        keys.add(record["pair"])
    if (
        len(keys) != 5120
        or err > 1e-10
        or set(r) != tags
        or data["role"] != roles
        or splits != dict(fit=4096, dev=512, confirm=512)
        or scopes != dict(fit=4608, dev=256, confirm=256)
    ):
        raise ValueError("Coverage")
    hold = read(root / "records/shef.json", SHEF)
    if any(skeleton_id(k) not in deny for k in hold["labels"].values()):
        raise ValueError("Missing reservation")
    catalog = read(root / "records/catalog.json", hold["catalog"])
    supported = {
        p[k] for p in data["records"] if p["split"] == "confirm" for k in ("left", "right")
    }
    for k, v in graphs.items():
        if k in supported and catalog.setdefault(k, v) != v:
            raise ValueError("Changed graph")
    ref = save(root / "records/panel.json", catalog)
    all_graphs = {**catalog, **graphs}
    table = predict(a, all_graphs)
    for k, row in table["tables"].items():
        if row.get("smiles") != all_graphs[k]["smiles"]:
            raise ValueError((k, row))
        graph_features(row)
    own = save(root / "records/r1.json", table)
    report = dict(
        identity=POSES,
        spec=CONFIG,
        rigid=top,
        distance_error=err,
        minimum=min(gaps),
        n_frames=len(gaps),
        r1=own,
        split=splits,
        scope=scopes,
        panel=ref,
        n_external=len(catalog),
        program=digest(Path(__file__)),
    )
    print(report, save(root / "evidence/audit.json", report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "earlier", "atlas", "model"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
