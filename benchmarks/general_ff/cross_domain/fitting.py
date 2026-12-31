"""Training and selection data for the partner-dependent short-range readout."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cross_domain import context
from cross_domain.atlas_tables import RESERVE
from medium.shards import load
from nonbonded.baseline import tables
from nonbonded.identity import digest, read, save
from nonbonded.packing import MANIFEST
from nonbonded.polar_cache import BASE
from nonbonded.tables import MANIFEST as B8M
from nonbonded.tables import R1
from reference import ELEMENTS


def blocks(root, production, data, meta):
    base = read(root / "records/baseline.json", BASE)
    tbl = tables(root)
    valid = set(meta["records"])
    roster = [p for p in base["pairs"] if p["pair"] in valid]
    if [r["pair"] for r in roster] != meta["records"] or any(
        r["split"] not in ("fit", "dev") for r in roster
    ):
        raise ValueError("Different calibration records")
    for k, r in enumerate(roster):
        use = data["pair"] == k
        if use.sum() != r["n"] or not (data["dev"][use] == (r["split"] == "dev")).all():
            raise ValueError("Changed pair count")
    slugs = sorted({r[q] for r in roster for q in ("left", "right")})
    train = {r[q] for r in roster if r["split"] == "fit" for q in ("left", "right")}
    model, h = load(production / "shards/b8m", ELEMENTS, "joint", expected_hash=B8M)
    if h["source"] != R1:
        raise ValueError("Different frozen encoder")
    descriptors = []
    err = 0.0
    flat = []
    cats = []
    training = []
    for uid in slugs:
        s = tbl[uid]
        inferred, x = context.hidden(s, model)
        for key in ("q", "core", "grid", "effective", "k", "pop"):
            err = max(err, float(np.max(np.abs(np.asarray(inferred[key]) - s[key]))))
        c, vals = context.symmetrize(s, x)
        if uid in train:
            training.append(vals)
        descriptors.append((s, vals))
        cats.append(c)
    if err > 1e-10:
        raise ValueError(err)
    original = np.concatenate(training)
    transform = context.projection(original)
    for s, x in descriptors:
        f, a = context.basis(s, x, transform)
        flat.append((f, a))
    features = np.concatenate([v[0] for v in flat])
    category = np.concatenate(cats)
    prior = np.concatenate([v[1] for v in flat])
    np.testing.assert_allclose(data["features"], features[:, 0, :64], rtol=0, atol=1e-13)
    np.testing.assert_allclose(data["prior"], prior, rtol=0, atol=1e-13)
    # Dispatch each directed site by the category of the OTHER atom. All
    # partner states are represented once in the immutable catalogue.
    n = context.NC
    l, r = data["l"], data["u"]
    ll, rr = n * l + category[r], n * r + category[l]
    if not (
        np.array_equal(ll // n, l)
        and np.array_equal(rr // n, r)
        and np.array_equal(ll % n, category[r])
        and np.array_equal(rr % n, category[l])
    ):
        raise ValueError("Invalid pair indices")
    data.update(
        l=ll, u=rr, features=features.reshape(-1, context.WIDTH), prior=np.repeat(prior, n, axis=0)
    )
    trainrows = ~data["dev"]
    group = data["pair"][trainrows]
    counts = np.bincount(group)
    # 50:50 mixture of uniform frame and uniform pair weights, with 2x weight
    # on positive contacts above 10. Renormalize on fit data only.
    ratio = (counts[group] / len(group)) * np.count_nonzero(counts)
    mult = (0.5 + 0.5 * ratio) * (1.0 + (data["y"][trainrows] > 10.0).astype(float))
    raw = mult / (counts[group] * np.count_nonzero(counts))
    mult /= raw.sum()
    weights = np.ones(len(data["y"]))
    weights[trainrows] = mult
    data["scale"] = weights
    data["kind"] = category
    stats = dict(
        train_graphs=len(train),
        graphs=len(slugs),
        training_sites=len(original),
        max_forward_error=err,
        fraction=float(transform["fraction"]),
        categories=np.bincount(category, minlength=n).tolist(),
        width=context.WIDTH,
        train_min_weight=float(mult.min()),
        train_max_weight=float(mult.max()),
        mass_positive_above_10=float(raw[data["y"][trainrows] > 10].sum() / raw.sum()),
    )
    return stats, transform


def stage(root, base, model):
    torch.set_num_threads(1)
    reserved = read(root / "records/reserve.json", RESERVE)
    meta = read(base / "cache/fitting.json", MANIFEST)
    if any(reserved["splits"].get(k) == "independent" for k in meta["records"]):
        raise ValueError("Reserved pair")
    src = base / "cache/fitting.npz"
    if digest(src) != meta["arrays"]:
        raise ValueError("Different training split")
    with np.load(src) as f:
        data = {k: f[k] for k in f.files}
    stats, proj = blocks(base, model, data, meta)
    folder = root / "cache"
    folder.mkdir(exist_ok=True)
    np.savez(folder / "projection.npz", **proj)
    np.savez(folder / "fitting.npz", **data)
    source = dict(
        schema=2,
        roster=RESERVE,
        previous=MANIFEST,
        model=R1,
        config=B8M,
        records=meta["records"],
        stats=meta["stats"],
        context=stats,
        projection=digest(folder / "projection.npz"),
        arrays=digest(folder / "fitting.npz"),
        code=[digest(Path(__file__)), digest(Path(context.__file__))],
    )
    print(stats, save(folder / "fitting.json", source))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "model"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.root, a.base, a.model)
