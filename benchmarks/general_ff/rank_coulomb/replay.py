"""Reproduce each development winner from graphs, scalar local frames and discrete clouds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from spherical import cross_distances

from cloud_fit import sites
from fixed_fit import selection as audit
from fixed_fit.contract import digest, read, require, save
from generalization.history import electrostatic
from medium_contacts import panel
from native_rank import reference
from nonbonded.induction import ELECTRIC
from rank_coulomb import cache, control, geometry, kernel, selection, training
from reference import DEBYE


def score(item):
    expected = training.criterion(
        item["errors"], item["moment"], item["reference"], item["baseline"]
    )
    require(item == expected, "Wrong dipole constraint, ratio or score")
    return expected["score"]


def choose(root):
    picked, sources = audit.audit(root, kernel.ARMS, kernel.TOTAL, kernel.REPORT, (256, 2), score)
    for key, item in picked.items():
        if "_k_" in key:
            require(np.count_nonzero(item["weights"][:, 0]) == 0, "Inactive charge column")
        require(item["score"] == score(item["metrics"]), "Wrong metric")
    return picked, sources


def winners(picked):
    choices = {}
    for rank in range(3):
        for region in ("old", "joint"):
            candidates = []
            for kind in ("k", "qk"):
                arm = f"r{rank}_{kind}_{region}"
                item = picked[arm]
                if item["metrics"]["eligible"]:
                    candidates.append((item["score"], item["step"], kind != "k", arm))
            require(candidates, "No eligible arm")
            choices[selection.branch(rank, region)] = min(candidates)[-1]
    return choices


def predictions(site, h, f, trained):
    result = []
    for name, (rank, _, _) in zip(kernel.ARMS, kernel.ORDERS, strict=True):
        q, k = sites.correct(h, f, trained[name]["weights"], False)
        result.append(control.trim(site, rank, q, k))
    return result


def pair(a, b, left, right, x):
    # Evaluate the full permanent energy at the NEW q, subtract only the new
    # point charges and add exact grid penetration. Never call the fitted
    # angular cache. The scalar axes are shared by all twelve tables.
    n, m = len(a["z"]), len(b["z"])
    d = cross_distances(x, n)
    y = torch.as_tensor(x, dtype=torch.double)
    i = torch.arange(n).repeat_interleave(m)
    j = torch.arange(n, n + m).repeat(n)
    mu, quad = reference.moments({"a": a, "b": b}, y, True)
    only = torch.zeros_like(quad)
    distance = y[:, i] - y[:, j]
    r = distance.norm(dim=2)
    out = []
    for (rank, _, _), l, u in zip(kernel.ORDERS, left, right, strict=True):
        v = electrostatic(l, u, d)
        if rank:
            q = y.new_tensor(l["q"] + u["q"])
            scalar = reference.permanent(y, q, mu, quad if rank == 2 else only, i, j)
            v = v + (scalar - (q[i] * q[j] / r).sum(1)).numpy() * ELECTRIC
        out.append(v)
    return np.column_stack(out)


def build(a, trained):
    geom, z = geometry.pull(
        a.root,
        "fitting",
        a.stamp,
        (
            "mu",
            "y",
            "valid",
            "dev",
            "pair",
            "domain",
            "mono",
            "delta",
            "anchor",
            "count",
            "xyz",
            "features",
            "fields",
        ),
    )
    prior = read(a.root / "cache/geometry.json", cache.GEOMETRY)
    require(
        geom["geom"] == cache.GEOMETRY and geom["protocol"] == geometry.SPEC, "Different data entry"
    )
    names, x, _, more, _, rows, doc, entries = geometry.raw(a)
    source, tables, atom, book = geometry.sitebook(a, names, x, more, rows, doc, entries)
    require(
        book["ids"] == prior["book"]["ids"]
        and book["orientations"] == prior["book"]["orientations"],
        "Graph or orientation order",
    )
    for k in ("anchor", "count", "xyz"):
        np.testing.assert_array_equal(z[k], source[k])
    mlp = 0.0
    for k in ("features", "fields"):
        mlp = max(mlp, float(abs(z[k] - source[k]).max()))
    require(mlp < 1.0e-10, "Feature parity")
    network = {}
    positions = {k: j for j, k in enumerate(book["ids"])}

    def params(k):
        j = positions[k]
        if k not in network:
            sl = slice(atom[j], atom[j + 1])
            network[k] = predictions(
                tables[j], source["features"][sl], source["fields"][sl], trained
            )
        return tables[j], network[k]

    valid = np.flatnonzero(z["valid"] & z["dev"])
    order = z["pair"][valid]
    groups = [(r, xyz) for _, r, xyz, *_ in rows] + [
        (r, panel.cartesian(doc, r, True)) for _, r in entries
    ]
    require(
        len(groups) == len(geom["records"])
        and len(valid) == 23246
        and np.unique(order).size == 1057,
        "Dev panel",
    )
    residual = np.full((len(valid), len(kernel.ARMS)), np.nan)
    for j, k in enumerate(np.unique(order)):
        record, xyz = groups[k]
        require(
            record["pair"] == geom["records"][k] and record["split"] == "dev", "Reordered graph"
        )
        i = valid[order == k]
        full = np.flatnonzero(z["pair"] == k)
        require(len(full) == len(xyz), "Geometry count")
        poses = xyz[np.searchsorted(full, i)]
        u, left = params(record["left"])
        v, right = params(record["right"])
        residual[order == k] = pair(u, v, left, right, poses) - z["y"][i, None]
        if not j % 128:
            print("replay", j + 1, flush=True)
    moment = np.zeros((len(tables), len(kernel.ARMS)))
    for j in np.flatnonzero(z["anchor"] == 2):
        _, profiles = params(book["ids"][j])
        d = z["xyz"][atom[j] : atom[j + 1]] / DEBYE
        moment[j] = [np.linalg.norm(control.moment(p, d) - z["mu"][j]) for p in profiles]
    measured, dip = training.measure(z, valid, residual, moment)
    raw = read(a.root / "evidence/readiness.json")["checks"]
    base = raw["metrics"]
    original = raw["moments"]
    peak = 0.0
    for j, arm in enumerate(kernel.ARMS):
        rank = int(training.RANK[j])
        actual = training.criterion(measured[j], dip[j], base[rank], original[rank])
        expected = trained[arm]["metrics"]
        for name in actual:
            if isinstance(actual[name], bool):
                require(actual[name] == expected[name], "Decision changed")
            else:
                peak = max(peak, float(np.max(np.abs(np.array(actual[name]) - expected[name]))))
    require(np.isfinite([peak, mlp]).all() and peak < 1.0e-7, ("Wrong deployment selection", peak))
    return dict(features=mlp, summary=peak, graphs=len(network)), dict(
        ids=valid, error=residual, moment=moment[z["anchor"] == 2]
    )


def run(a):
    torch.set_num_threads(1)
    trained, sources = choose(a.root)
    ready = a.root / "evidence/readiness.json"
    require(read(ready)["inputs"] == sources["data"] == a.stamp, "Wrong approved input")
    parity, arrays = build(a, trained)
    key = winners(trained)
    scores = {k: {col: v[col] for col in ("step", "score", "metrics")} for k, v in trained.items()}
    out = a.root / "results/development.npz"
    np.savez(out, **arrays)
    report = dict(
        provenance=selection.origin(),
        protocol=geometry.SPEC,
        sources=sources,
        readiness=digest(ready),
        program=digest(Path(__file__)),
        arrays=digest(out),
        choice=key,
        scores=scores,
        parity=parity,
    )
    print(key, parity, save(a.root / "results/replay.json", report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root cloud rank large contacts base des weights".split():
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    run(p.parse_args())
