"""Reproduce the pair-weighted Splinter transfer report using only NumPy."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from splinter_prepare import KINDS, TEMPLATES, digest, load, save
from splinter_score import AUDIT, DTYPE, MODELS, checked, pair_info, scalar

CONTRASTS = [(a, b) for a in MODELS for b in ("b5x_body", "b5all_direct") if a != b] + [
    ("b7e", "b7s"),
    ("b7e", "b5all_body"),
    ("b7s", "b5all_body"),
]
PRIMARY = 1608792


def inputs(folder):
    result = folder / "analysis"
    book = load(result / "manifest.json")
    if book["audit"] != AUDIT or tuple(book["methods"]) != MODELS or len(book["archives"]) != 10:
        raise ValueError("Wrong interaction protocol")
    audit = load(folder / "audit.json", AUDIT)
    mols = load(folder / "templates.json", TEMPLATES)["monomers"]
    q = load(result / "charges.json", book["charges"])
    if len(set(q["weights"].values())) != 4 or q["source"] != TEMPLATES:
        raise ValueError("Wrong models")
    fragments = []
    pairs = []
    worst = {}
    counts = []
    maximum = 0.0
    examples = 0
    start = 0
    for i, signature in enumerate(book["archives"]):
        path = result / "energies" / str(i)
        part = load(path.with_suffix(".json"), signature)
        if part["table"] != book["charges"] or part["audit"] != AUDIT:
            raise ValueError("Wrong tables")
        if digest(path.with_suffix(".npz")) != part["file"]:
            raise ValueError("Changed results")
        with np.load(path.with_suffix(".npz")) as f:
            r = f["rows"]
        if (
            r.dtype != DTYPE
            or len(r) != part["records"]
            or (np.diff(r["index"]) <= 0).any()
            or not np.isin(r["kind"], [0, 1, 2]).all()
            or (r["min_r"] <= 0).any()
            or not all(np.isfinite(r[k]).all() for k in ("aug", "jun", "min_r", "energy"))
        ):
            raise ValueError("Invalid energy rows")
        n = np.array([v["n"] for v in part["pairs"]])
        np.testing.assert_array_equal(r["pair"], np.repeat(np.arange(len(n)), n))
        for d in part["pairs"]:
            a, b = mols["prot"][d["left"]], mols["lig"][d["right"]]
            info = pair_info(a, b)
            if any(v != d[k] for k, v in info.items()):
                raise ValueError("Changed pair")
        for ex in part["examples"]:
            sample = r[ex["offset"]]
            d = part["pairs"][int(sample["pair"])]
            a, b = mols["prot"][d["left"]], mols["lig"][d["right"]]
            left = checked(q["tables"]["prot"][d["left"]], a).tolist()
            right = checked(q["tables"]["lig"][d["right"]], b).tolist()
            dist, values = scalar(ex["xyz"], left, right)
            error = max(abs(dist - sample["min_r"]), float(np.max(abs(sample["energy"] - values))))
            maximum = max(maximum, error, part["error"])
            examples += 1
        worst.update({int(k) + start: v for k, v in part["worst_names"].items()})
        r["pair"] += len(pairs)
        start += len(r)
        fragments.append(r)
        counts.append(len(r))
        pairs.extend([dict(archive=i, **p) for p in part["pairs"]])
    if (
        len(pairs) != audit["pairs"]
        or start != audit["eligible"]
        or len({(r["left"], r["right"]) for r in pairs}) != len(pairs)
        or maximum > 1e-9
        or examples != 320
    ):
        raise ValueError("Missing or repeated samples, or inconsistent energies")
    data = np.concatenate(fragments)
    return (
        data,
        pairs,
        worst,
        dict(
            max_scalar_error=float(maximum),
            examples=examples,
            counts=counts,
            weights=q["weights"],
            manifest=digest(result / "manifest.json"),
        ),
    )


def masks(rows, pairs):
    ids = rows["pair"]
    fixed = np.array([p["single"] for p in pairs])[ids]
    base = ~fixed
    yield "main", base
    yield "fixed_ion", fixed
    yield "all", np.ones(len(rows), bool)
    charges = np.array([p["charge"] for p in pairs])
    for label in ("neutral", "one", "like", "opposite"):
        yield label, base & (charges == label)[ids]
    distances = rows["min_r"]
    bins = np.searchsorted([2, 3, 4], distances, side="right")
    for i, name in enumerate(("lt2", "2to3", "3to4", "ge4")):
        yield name, base & (bins == i)
    trained = np.array([p["trained"] for p in pairs])[ids]
    for i in range(3):
        yield f"seen_{i}", base & (trained == i)
    for j, kind in enumerate(KINDS):
        yield kind, base & (rows["kind"] == j)
    for charge in ("neutral", "one", "like", "opposite"):
        for i, name in enumerate(("lt2", "2to3", "3to4", "ge4")):
            yield charge + "_" + name, base & (charges == charge)[ids] & (bins == i)
    for i in range(3):
        for charge in ("neutral", "one", "like", "opposite"):
            yield f"seen_{i}_" + charge, base & (charges == charge)[ids] & (trained == i)


def by_pair(x, idx, n):
    count = np.bincount(idx, minlength=n)
    used = count > 0
    sums = np.column_stack([np.bincount(idx, weights=v, minlength=n) for v in x.T])
    return sums[used] / count[used, None], used


def contrast(values):
    result = {}
    for a, b in CONTRASTS:
        diff = values[:, MODELS.index(a)] - values[:, MODELS.index(b)]
        result[a + "-minus-" + b] = dict(
            pair_delta=float(diff.mean()),
            better_fraction=float((diff < 0).mean()),
            median_delta=float(np.median(diff)),
        )
    return result


def describe(rows, pairs, mask):
    idx = rows["pair"][mask]
    y = rows["aug"][mask]
    errors = rows["energy"][mask] - y[:, None]
    absolute = abs(errors)
    values, used = by_pair(absolute, idx, len(pairs))
    stats = dict(
        pair_mae=values.mean(0),
        mae=absolute.mean(0),
        rmse=np.sqrt(np.mean(errors**2, 0)),
        bias=errors.mean(0),
        p90=np.quantile(absolute, 0.90, axis=0),
        maximum=absolute.max(0),
    )
    return dict(
        n=len(y),
        pairs=int(used.sum()),
        reference_mean_abs=float(abs(y).mean()),
        aug_vs_jun_mae=float(abs(y - rows["jun"][mask]).mean()),
        stats={k: {name: float(v[j]) for name, v in stats.items()} for j, k in enumerate(MODELS)},
        contrast=contrast(values),
    )


def pair_table(rows, pairs, path):
    idx = rows["pair"]
    errors = rows["energy"] - rows["aug"][:, None]
    mae, used = by_pair(abs(errors), idx, len(pairs))
    if not used.all():
        raise ValueError("Empty pair")
    bias, _ = by_pair(errors, idx, len(pairs))
    with path.open("w", newline="") as f:
        out = csv.writer(f, delimiter="\t")
        cols = ["archive", "block", "left", "right", "n", "single", "charge", "trained"]
        out.writerow([*cols, *[k + "_mae" for k in MODELS], *[k + "_bias" for k in MODELS]])
        for j, p in enumerate(pairs):
            out.writerow([*[p[k] for k in cols], *mae[j], *bias[j]])
    # Independent pooled equal-pair check via a direct mean on each contiguous block.
    boundaries = np.cumsum([d["n"] for d in pairs])
    means = np.stack([np.abs(v).mean(0) for v in np.split(errors, boundaries[:-1])])
    np.testing.assert_allclose(means, mae, rtol=0, atol=1e-10)
    keep = np.array([not p["single"] for p in pairs])
    return means[keep].mean(0)


def run(folder):
    rows, pairs, worst, meta = inputs(folder)
    result = folder / "analysis"
    pair_mean = pair_table(rows, pairs, result / "pair_summary.tsv")
    groups = {}
    for label, mask in masks(rows, pairs):
        if mask.any():
            groups[label] = describe(rows, pairs, mask)
    main = groups["main"]
    if main["n"] != PRIMARY or main["pairs"] != 8793:
        raise ValueError("Incorrect primary group")
    for partition in [
        ("neutral", "one", "like", "opposite"),
        ("lt2", "2to3", "3to4", "ge4"),
        ("seen_0", "seen_1", "seen_2"),
        KINDS,
    ]:
        if sum(groups[k]["n"] for k in partition) != PRIMARY:
            raise ValueError("Incomplete stratification")
    np.testing.assert_allclose(
        [main["stats"][k]["pair_mae"] for k in MODELS], pair_mean, rtol=0, atol=1e-10
    )
    extremes = {}
    mask = np.array([not p["single"] for p in pairs])[rows["pair"]]
    for j, k in enumerate(MODELS):
        delta = np.abs(rows["energy"][:, j] - rows["aug"])
        i = int(np.argmax(np.where(mask, delta, -1)))
        row = rows[i]
        p = pairs[int(row["pair"])]
        extremes[k] = dict(
            pair=p,
            archive_index=int(row["index"]),
            filename=worst[i],
            kind=KINDS[row["kind"]],
            distance=float(row["min_r"]),
            aug=float(row["aug"]),
            predicted=float(row["energy"][j]),
        )
    save(
        dict(meta=meta, groups=groups, extremes=extremes, methods=MODELS),
        result / "interactions.json",
    )
    for label in ("main", "seen_0", "neutral", "one", "like", "opposite", "lt2", "ge4"):
        stats = groups[label]
        print(label, stats["n"], [round(stats["stats"][k]["pair_mae"], 5) for k in MODELS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
