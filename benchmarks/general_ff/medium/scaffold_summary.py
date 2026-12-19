"""Descriptive source-only audit giving each held scaffold one vote."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from medium.validate_reference import checked, digest, panels, read
from train import save_json

DIAGNOSTIC = "7c3a603476a91c67b87c55c63e6371667caccd77475050b790d10196b9dce268"
COMPARISONS = (("b8m", "b7s"), ("b8m_full", "b5all_full"))
SYMBOLS = ("H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I")


def unique_index(labels):
    if labels.ndim != 1 or not len(labels):
        raise ValueError("Expect at least one scaffold")
    _, idx, count = np.unique(labels, return_inverse=True, return_counts=True)
    return idx.reshape(-1), count


def collapsed(values, index, count):
    if (
        values.shape != (len(index), 2)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not (count > 0).all()
        or not np.array_equal(count, np.bincount(index))
    ):
        raise ValueError("Scores or scaffold multiplicities are invalid")
    return np.column_stack([np.bincount(index, weights=v) / count for v in values.T])


def describe(a, b):
    delta = a - b
    return dict(
        candidate=a.mean(0).tolist(),
        baseline=b.mean(0).tolist(),
        mean_delta=delta.mean(0).tolist(),
        fraction_improved=(delta < 0).mean(0).tolist(),
        both_improved=float((delta < 0).all(1).mean()),
        both_worse=float((delta > 0).all(1).mean()),
        candidate_p99=np.quantile(a, 0.99, axis=0).tolist(),
        baseline_p99=np.quantile(b, 0.99, axis=0).tolist(),
    )


def analyze(groups, arms):
    index, count = unique_index(groups)
    data = {}
    for a, b in COMPARISONS:
        x, y = arms[a], arms[b]
        cx, cy = collapsed(x, index, count), collapsed(y, index, count)
        data[a + "-minus-" + b] = dict(molecule=describe(x, y), scaffold=describe(cx, cy))
    return dict(
        molecules=len(groups),
        scaffolds=len(count),
        largest_scaffold=int(count.max()),
        comparison=data,
    )


def masks(base):
    chem = base["elements"].astype(np.int64)
    hcno = sum(1 << SYMBOLS.index(k) for k in ("H", "C", "N", "O"))
    if not np.all((chem > 0) & (chem < 1 << len(SYMBOLS))):
        raise ValueError("Unknown element bit mask")
    yield "all", np.ones(len(base), dtype=bool)
    yield "hcno_only", (chem & ~hcno) == 0
    yield "beyond_hcno", (chem & ~hcno) != 0
    yield "multivalent", abs(base["net"]) > 1
    for j, s in enumerate(SYMBOLS):
        yield "with_" + s, (chem & (1 << j)) != 0


def split(base, tags, previous, current):
    # Remove every occurrence, not just the previously sampled row of a scaffold.
    groups = base["group"]
    historic = base["tag"] == tags.index("historic")
    if historic.sum() != 14450:
        raise ValueError("Training validation labels changed")
    old = set(groups[historic | base["qm"]]) | previous
    if not (old | current) <= set(groups) or current & old:
        raise ValueError("Independent panel isolation failure")
    return ~np.isin(groups, np.array(sorted(old | current), dtype=groups.dtype))


def run(root, scale, route, challenge):
    from coverage_report import read_all

    from medium.broad import METHODS, OLD, ROUTE, part, verify_records

    path = root / "coverage"
    report = read(path / "report.json")
    meta = read(checked(path / "manifest.json", report["manifest"]))
    ctrl = read(checked(route / "analysis/coverage/manifest.json", ROUTE))
    checked(scale / "analysis/coverage/manifest.json", OLD)
    if meta["model"] != read(root / "analysis/frozen.json")["source"] or meta["methods"] != list(
        METHODS
    ):
        raise ValueError("Model provenance changed")
    inventory, base = read_all(scale)

    def merge(path, m):
        return np.concatenate([part(path, i, m["parts"][str(i)]) for i in range(8)])

    medium = merge(path, meta)
    older = merge(route / "analysis/coverage", ctrl)
    verify_records(medium, base, older)
    arms = {
        "b8m": medium["scores"][:, METHODS.index("b8m"), :2],
        "b8m_full": medium["scores"][:, METHODS.index("b8m_full"), :2],
        "b7s": older["scores"][:, ctrl["methods"].index("b7s"), :2],
        "b5all_full": base["scores"][:, inventory["fields"].index("b5all_full"), :2],
    }
    source = read(checked(scale / "diagnostic.json", DIAGNOSTIC))
    old = {r[3].encode() for r in source["records"]}
    books = panels(root, route, challenge)
    old.update(r["group"].encode() for name in ("legacy", "challenge") for r in books[name][1])
    fresh = {r["group"].encode() for r in books["primary"][1]}
    if len(fresh) != 736:
        raise ValueError("Wrong independent panel")
    clean = split(base, inventory["tags"], old, fresh)
    sections = {}
    for prefix, part_mask in [("whole", np.ones(len(base), bool)), ("excluding_panels", clean)]:
        for name, mask in masks(base):
            idx = mask & part_mask
            if idx.any():
                result = analyze(base["group"][idx], {k: v[idx] for k, v in arms.items()})
                sections[prefix + "/" + name] = result
        all_items = sections[prefix + "/all"]
        if all_items["molecules"] != part_mask.sum() or all_items["molecules"] != sum(
            sections[prefix + "/" + n]["molecules"] for n in ("hcno_only", "beyond_hcno")
        ):
            raise ValueError("Broken chemical coverage")
        print(
            prefix,
            all_items["molecules"],
            all_items["scaffolds"],
            [(k, v["scaffold"]["mean_delta"]) for k, v in all_items["comparison"].items()],
        )
    for k, v in arms.items():
        np.testing.assert_allclose(
            v.mean(0), report["groups"]["all"]["statistics"][k]["mean"][:2], rtol=0, atol=1e-10
        )
    data = dict(
        report=digest(path / "report.json"),
        columns=meta["columns"][:2],
        overlap_new_with_prior=0,
        excluded_molecules=int((~clean).sum()),
        groups=sections,
    )
    save_json(data, path / "scaffolds.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "scale", "route", "challenge"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.root, a.scale, a.route, a.challenge)
