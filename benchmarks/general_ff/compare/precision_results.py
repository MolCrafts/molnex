"""Primary comparison in the dtype of the public validation script, without overwriting FP64."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from compare.contact_stats import group, inputs, subsets
from nonbonded.identity import digest, read, save
from nonbonded.legacy_stats import crossed, load
from nonbonded.results import DRAWS, SEED, load_set, measure, original, panel

AUDITS = {
    "splinter": "c4694928dda39dcdfd7afdebeb2b10e9025ef1cb475298828eea869593b1a0a2",
    "fig": "ef2732f097a43c8cc7852698b6c8864fa822c210213545586d055878fed6dc26",
    "des": "9949874c53dda2ccc4ef012f6d9653b9145b28aae2e784d26fc9c7e45e10cb52",
    "scan": "ac28fa15e478b941a90c0bdfdfdf21801e2ce3ee51b09e50e8c00af1e31aeb39",
}
NAMES = ("pol_total", "pol", "pol_ind", "pol_disp", "pol_rep", "pol_ct")
SCRIPT = "6a7f270592715efc2f2f6a02d7a5d788f12ff536dc7caa4b0908580a2cb7c969"


def proxy(root, name, d, n):
    p = root / "precision"
    item = read(p / (name + ".json"), AUDITS[name])
    file = p / (name + ".npz")
    if (
        item["program"] != SCRIPT
        or digest(file) != item["file"]
        or item["columns"]
        != ["pol_total", "ELEC", "POLARIZATION", "DISP", "PAULI", "CHARGE_TRANSFER"]
    ):
        raise ValueError("Source changed")
    with np.load(file) as f:
        values = f["values"]
        np.testing.assert_array_equal(f["counts"], n)
    good = np.isfinite(d["pol_total"])
    np.testing.assert_array_equal(np.isfinite(values), np.broadcast_to(good[:, None], values.shape))
    np.testing.assert_allclose(values[good, 0], values[good, 1:].sum(1), atol=1e-3, rtol=0)
    change = values[good, 0] - d["pol_total"][good]
    d.update(dict(zip(NAMES, values.T, strict=True)))
    return dict(
        fp64_delta=float(abs(change).mean()),
        fp64_max=float(abs(change).max()),
        file=AUDITS[name],
        probes=item["probes"],
        stats=item["stats"],
    )


def official(root, name):
    d = load_set(root, name)
    _, n = np.unique(d["record"], return_counts=True)
    report = proxy(root, name, d, n)
    if name == "fig":
        report.update(direct=original(root, d))
        # Compare directly to the unmodified 100-cluster batches, including
        # the original FP32 reduction, instead of comparing to the reconstruction.
        d["pol_total"] = np.load(root / "external/direct.npy")[:, 1]
    return d, report


def boot_mean(d, mask):
    """Geometry-weighted difference, resampled by unordered pair (ratio bootstrap)."""
    diff = np.abs(d["mutual"] - d["total"]) - np.abs(d["pol_total"] - d["total"])
    ids = d["pid"][mask]
    counts = np.bincount(ids)
    sums = np.bincount(ids, diff[mask])
    good = counts > 0
    v = np.stack([sums[good], counts[good]], axis=1)
    g = np.random.default_rng(SEED)
    draws = np.concatenate(
        [v[g.integers(0, len(v), (64, len(v)))].sum(1) for _ in range(DRAWS // 64)]
    )
    if not np.isfinite(draws).all() or np.any(draws[:, 1] == 0):
        raise ValueError("Empty resample")
    return dict(
        delta=float(diff[mask].mean()),
        interval=np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5]).tolist(),
    )


def attribution(d):
    full = d["good"] & ~d["mono"] & np.isfinite(d["pol_total"])
    n = np.bincount(d["pid"][full])
    inv = np.zeros_like(n, float)
    inv[n > 0] = 1.0 / (n[n > 0] * np.sum(n > 0))
    a = np.abs(d["mutual"] - d["total"])
    b = np.abs(d["pol_total"] - d["total"])
    y = d["total"]
    masks = {
        "attractive": y <= 0,
        "weak": (y > 0) & (y <= 10),
        "repulsive": (y > 10) & (y <= 100),
        "above": y > 100,
    }
    split = np.zeros_like(full, dtype=int)
    out = {}
    for k, m in masks.items():
        q = full & m
        split += q
        if q.any():
            out[k] = dict(
                rows=int(q.sum()),
                ours=float(a[q].mean()),
                official=float(b[q].mean()),
                contribution=float((inv[d["pid"][q]] * (a[q] - b[q])).sum()),
                mean_signed=float((d["mutual"][q] - d["total"][q]).mean()),
            )
    np.testing.assert_array_equal(split, full.astype(int))
    return out


def small(root, name):
    d, meta = official(root, name)
    result = panel(d)
    if name == "fig":
        paper = d["total"] <= 100.0
        result["paper_original"] = measure(d, paper, names=("pol_total",))
        joint = paper & d["good"] & ~d["mono"]
        p = measure(d, joint, bootstrap=True)
        p["pooled_gap"] = boot_mean(d, joint)
        result["paper"] = p
        result["paper_excess"] = measure(d, d["good"] & ~paper)
        if not round(result["paper_original"]["metrics"]["pol_total"]["pooled_mae"], 2) == 0.36:
            raise ValueError("Failed to reproduce reported figure")
    meta["gap"] = attribution(d)
    expected = result["common"]["paired"]["mutual-pol_total"]["delta"][0]
    if abs(sum(v["contribution"] for v in meta["gap"].values()) - expected) > 1e-10:
        raise ValueError("Attribution does not close")
    return result, meta


def large(root, base):
    x, ids, desc = inputs(base, scan=True)
    scan = proxy(root, "scan", x, [v["n"] for v in desc])
    scan["analysis"] = group(x, ids, desc, x["pol_ok"], ci=True)
    del x
    d, x, desc = load(root, base)
    meta = proxy(root, "splinter", x, [v["n"] for v in desc])
    d["pol_total"] = x["pol_total"]
    out, contacts = {}, {}
    for name, mask in subsets(x).items():
        row = measure(d, mask)
        if name in ("all", "common", "ge2", "lt2", "opt_raw", "neutral", "opposite"):
            row = crossed(d, desc, mask, row)
        out[name] = row
        if name in ("all", "common", "opt_raw", "ge2", "lt2"):
            contacts[name] = group(x, d["pid"], desc, mask, ci=True)
    meta.update(scan=scan, contacts=contacts)
    return out, meta


def report(root, base, name):
    summary, source = large(root, base) if name == "splinter" else small(root, name)
    result = dict(
        groups=summary,
        source=source,
        script=digest(Path(__file__)),
        seed=SEED,
        draws=DRAWS,
        columns=["pair_mae", "mean_pair_rmse"],
    )
    print(name, save(root / "precision" / (name + "-results.json"), result), flush=True)
    for k in ("common", "ge2", "lt2", "paper", "paper_original"):
        if k in summary:
            g = summary[k]
            print(
                k,
                g["rows"],
                g["pairs"],
                {
                    m: np.round(v["pair_mae"], 5)
                    for m, v in g["metrics"].items()
                    if m in ("mutual", "static", "pol_total", "ff_total")
                },
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("panels", nargs="+", choices=("fig", "des", "splinter"))
    a = p.parse_args()
    for k in a.panels:
        report(a.root, a.base, k)
