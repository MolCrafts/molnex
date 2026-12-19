"""Decompose the development Coulomb residual before changing any parameters."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from spherical import COULOMB, cross_distances, evaluate, valence_delta

from generalization.contacts import cartesian, sources
from generalization.geometry import CONTACTS, pull
from generalization.references import extract
from nonbonded.identity import digest, save

SPEC = "061602060a0392c94f8936771363109f742b59af962ac80b122b02376039c160"
DEV = "dcb5b648b20c6361ca595bad468b6304b0404bab3bf136d6b8690be63c41d646"
NAMES = ("monopole", "point", "all_shells", "valence", "current", "effective_cloud")


def combine(left, right, x):
    r = cross_distances(x, len(left["z"]))
    raw = evaluate(r, dict(left, b7s=left["effective"]), dict(right, b7s=right["effective"]))

    def part(row, side):
        shape = (-1, 1) if side else (1, -1)
        q, core, k = [np.asarray(row[z]).reshape(shape) for z in ("effective", "core", "grid")]
        if not (core > q).all():
            raise ValueError("Invalid population")
        return q, (core, core - q, k)

    qa, sa = part(left, True)
    qb, sb = part(right, False)
    alt = (COULOMB * (qa * qb + valence_delta(r, sa, sb)) / r).sum((1, 2))
    return np.column_stack([raw, alt])


def stats(ref, est, mask):
    e = est[mask] - ref[mask, None]
    return dict(
        frames=int(mask.sum()),
        bias=e.mean(0).tolist(),
        mae=np.mean(abs(e), axis=0).tolist(),
        rms=np.sqrt(np.mean(e**2, 0)).tolist(),
        p90=np.percentile(abs(e), 90, axis=0).tolist(),
        mean_absolute_change=np.mean(abs(e - e[:, 4, None]), 0).tolist(),
    )


def run(root, work):
    if digest(work / "evidence/acceptance.md") != SPEC:
        raise ValueError("Different question")
    r = extract(root, "dev", DEV)
    items, tables = sources(root)
    values = []
    cats = []
    for i, p in enumerate(items["records"]):
        if p["split"] != "dev":
            continue
        x = cartesian(items["orientations"], p)
        y = combine(tables[p["left"]], tables[p["right"]], x)
        cats.extend([p["category"]] * len(x))
        values.append(y)
        if not (r["original"][(len(values) - 1) * 3 : 3 * len(values)] == i).all():
            raise ValueError("Mismatched index")
    a = np.concatenate(values)
    ref = r["coulomb"]
    _, c = pull(root / "cache", "contacts", CONTACTS)
    np.testing.assert_allclose(a[:, 4], c["cp"][c["dev"]], atol=1e-9, rtol=0)
    np.testing.assert_allclose(a[:, 1], c["point"][c["dev"]], atol=1e-9, rtol=0)
    cats = np.array(cats)
    masks = {"all": np.ones(len(cats), bool)}
    masks.update({k: cats == k for k in sorted(set(cats))})
    results = {}
    for k, mask in masks.items():
        out = {"all": stats(ref, a, mask)}
        for j, name in enumerate(("short", "medium", "long")):
            out[name] = stats(ref, a, mask & (np.arange(len(cats)) % 3 == j))
        print(k, np.round(out["all"]["mae"], 5), np.round(out["short"]["bias"], 4))
        results[k] = out
    report = dict(
        partition=DEV, source=digest(Path(__file__)), methods=NAMES, spec=SPEC, results=results
    )
    print(save(work / "evidence/diagnostic.json", report))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("work", type=Path)
    run(**vars(ap.parse_args()))
