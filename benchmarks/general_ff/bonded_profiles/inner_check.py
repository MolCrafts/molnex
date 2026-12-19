"""Frozen short-range checks with a separate Atlas census and paired error intervals."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import molpy as mp
import numpy as np
import torch

from bonded_profiles import (
    charges,
    contact,
    graph,
    inner_wall,
    pair_fit,
    pairs,
    vdw,
    wall_fit,
)
from bonded_profiles import (
    repulsion as wall,
)
from cross_domain import reserve
from field_response.common import digest, read, require, save
from nonbonded.identity import hashtext, pair
from recorded_sources import sources_for


def readout(data, base, new, masks):
    require(np.isfinite(new).all(), "Nonfinite change")
    result = {}
    for k, m in masks.items():
        if not m.any():
            continue
        old, x = contact.per_domain(data, base, m)
        candidate, y = contact.per_domain(data, new, m)
        z = y - x
        rng = np.random.default_rng(147)
        samples = np.concatenate(
            [z[rng.integers(len(x), size=(64, len(x)))].mean(1) for _ in range(64)]
        )
        lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)

        def summarize(a):
            return dict(
                mae=a["pair_mae"],
                rmse=a["pair_rmse"],
                tail=a["p95_pair_rmse"],
                maximum=a["whole"]["max"],
                pooled=a["whole"]["rmse"],
            )

        ratio = y.mean(0) / x.mean(0)
        result[k] = dict(
            pairs=len(x),
            frames=int(m.sum()),
            original=summarize(old),
            candidate=summarize(candidate),
            ci=np.stack([lo, hi], axis=1).tolist(),
            ratio=ratio.tolist(),
            delta=z.mean(0).tolist(),
        )
    tests = {
        k: bool(max(result[k]["ratio"]) < (1.03 if k == "contact" else 1))
        for k in ("all", "repulsive", "contact")
        if k in result
    }
    print(
        {k: [round(result[k]["candidate"][m], 5) for m in ("mae", "rmse")] for k in tests},
        tests,
        flush=True,
    )
    return dict(summary=result, tests=tests)


def atlas(a, settings):
    base = a.atlas / "records"
    book = read(base / "atlas.json", reserve.ATLAS)
    require(digest(base / "atlas.npz") == book["arrays"], "Inconsistent Atlas")
    with np.load(base / "atlas.npz", allow_pickle=False) as inputs:
        coords, cc = inputs["coords"], inputs["cc"]
    fit = read(a.lj / "records/domain.json", pair_fit.DOMAIN)
    previous = {r["pair"] for rows in fit["groups"].values() for r in rows}
    cat = book["catalog"]
    available, skip = pairs.parameterize(cat, charges.load(a.weights))
    info = read(a.lj / "records/contact.json", graph.LJ_DIGEST)
    lj = vdw.decode(info["tables"]["arithmetic"])
    failed = Counter()
    groups = {}
    for index, r in enumerate(book["records"]):
        akey, bkey = r["left"], r["right"]
        require(hashtext(pair(cat[akey]["key"], cat[bkey]["key"])) == r["pair"], "Wrong pair")
        if r["pair"] in previous:
            failed["seen_pair"] += 1
        elif akey not in available or bkey not in available:
            failed[skip.get(akey) or skip[bkey]] += 1
        else:
            groups.setdefault(r["pair"], []).append((index, r))
    errors = []
    ptr = [0]
    labels = []
    unsupported = []
    for rows in groups.values():
        for idx, r in rows:
            mol, guest = available[r["left"]], available[r["right"]]
            n = r["n"]
            require(len(mol["q"]) == n and n + len(guest["q"]) == r["atoms"], "Fragment order")
            pos = r["start"]
            x = coords[pos : pos + r["atoms"]]
            dist = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x[:n], x[n:])
            u, v = np.asarray(mol["types"])[:, None], np.asarray(guest["types"])[None, :]
            sigma = (lj[u, 0] + lj[v, 0]) / 2
            eps = np.sqrt(lj[u, 1] * lj[v, 1])
            kind = wall.HYDROGEN[u] + wall.HYDROGEN[v]
            electrostatic = vdw.COULOMB * np.outer(mol["q"], guest["q"]) / dist
            initial = (eps * wall.lj(dist / sigma)[0] + electrostatic).sum()
            final = (wall.evaluate(dist, sigma, eps, kind, settings)[0] + electrostatic).sum()
            errors.append([initial - cc[idx], final - cc[idx], cc[idx]])
            labels.append(r["label"])
            unsupported.append(
                any(not info["support"][vdw.NAMES[t]] for t in mol["types"] + guest["types"])
            )
        ptr.append(len(errors))
    require(
        len(errors) + sum(failed.values()) == book["summary"]["kept"], "Incomplete coverage"
    )
    y, z, ref = np.array(errors).T
    masks = dict(
        all=np.ones(len(y), bool),
        repulsive=ref > 20,
        contact=ref <= 5,
        untrained=np.array(unsupported),
    )
    masks.update({k: np.array(labels) == k for k in sorted(set(labels))})
    print("atlas", len(groups), len(y), failed, flush=True)
    result = readout(SimpleNamespace(ptr=np.array(ptr)), y, z, masks)
    return dict(
        **result,
        exclusions=dict(failed),
        earlier=book["summary"]["excluded"],
        census=reserve.ATLAS,
    )


def run(a):
    torch.set_num_threads(1)
    record = a.root / "records/lock.json"
    proof = read(record)
    sources = inner_wall.sources(a)
    sources["program"] = sources_for(record)(inner_wall.__file__)
    require(all(proof[k] == v for k, v in sources.items()), "Changed fit")
    settings = proof["rules"]
    result = {}
    for split in ("test", "fig"):
        d = wall_fit.Set(a.lj, a.data, split)
        y = d.result(settings)
        print(split, flush=True)
        result[split] = readout(d, d.y, y, d.masks)
    result["atlas"] = atlas(a, settings)
    print(
        save(
            a.root / "records/assessment.json",
            dict(lock=digest(record), program=digest(__file__), results=result),
        )
    )


if __name__ == "__main__":
    p = inner_wall.arguments(__doc__)
    p.add_argument("atlas", type=Path)
    p.add_argument("weights", type=Path)
    run(p.parse_args())
