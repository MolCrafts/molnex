"""Recompute pair-weighted errors, signed component differences and paired intervals."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

INDEX = "f40acc75a89f62e2b8607bf429ec0cb78acab41b4d56600f6c748d3c8a5071bd"
ELECTRO = ("b7s", "b8m", "r1", "r1_direct", "b8m_cloud", "r1_cloud", "ff", "pol_q", "pol")
FULL = (
    "ff_total",
    "pol_total",
    "gaff_ff",
    "gaff_b8m",
    "gaff_r1",
    "gaff_r1_direct",
    "gaff_b8m_cloud",
    "gaff_r1_cloud",
    "ff_r1",
    "ff_r1_cloud",
)
PRIMARY = (
    ("r1", "ff"),
    ("r1_cloud", "ff"),
    ("r1_cloud", "pol"),
    ("r1", "pol"),
    ("r1_direct", "ff"),
)
TOTAL = (
    ("gaff_r1", "gaff_ff"),
    ("gaff_r1_cloud", "gaff_ff"),
    ("ff_r1", "ff_total"),
    ("ff_r1_cloud", "ff_total"),
    ("gaff_r1_cloud", "ff_total"),
    ("gaff_r1_cloud", "pol_total"),
    ("gaff_r1", "pol_total"),
    ("gaff_r1_cloud", "gaff_r1"),
)
STATS = ("pair_mae", "mean_pair_rmse", "pair_bias")


def read(path, h):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != h:
            raise ValueError(str(path))
    return json.loads(path.read_bytes()) if path.suffix == ".json" else None


def inputs(root, scan=False):
    index = read(root / "energies/index.json", INDEX)
    pairs = read(root / "records/pairs.json", index["inputs"])["pairs"]
    desc = [r for r in pairs if (r["index"] == -1) == scan]
    rows = {}
    for i in [-1] if scan else range(9):
        path = root / "energies" / ("scan.npz" if i < 0 else f"{i}.npz")
        part = index["archives"][str(i)]
        read(path, part["hash"])
        with np.load(path) as f:
            for k in f.files:
                rows.setdefault(k, []).append(f[k])
    x = {k: np.concatenate(a) for k, a in rows.items()}
    n = np.asarray([p["n"] for p in desc])
    ids = np.repeat(np.arange(len(n)), n)
    np.testing.assert_array_equal(x["pair"], np.repeat([p["j"] for p in desc], n))
    np.testing.assert_array_equal(x["pol_ok"], np.repeat([p["pol"] for p in desc], n))
    if not scan:
        for method in ("b8m", "r1", "r1_direct", "r1_cloud", "b8m_cloud", "ff"):
            x["gaff_" + method] = x["gaff_lj"] + x[method]
        for method in ("r1", "r1_cloud"):
            x["ff_" + method] = x["ff_lj"] + x[method]
        x["matching"] = np.repeat(
            [p["index"] == 3 and p["block"] in (476, 508, 562) for p in desc], n
        )
        if sum(x["matching"]) != 440:
            raise ValueError("Control mismatch")
        x["ions"] = np.repeat(np.count_nonzero([p["net"] for p in desc], axis=1), n)
        x["charge_product"] = np.repeat(np.prod([p["net"] for p in desc], axis=1), n)
        np.testing.assert_allclose(
            x["reference"],
            x["es_reference"] + x["exchange"] + x["induction"] + x["dispersion"],
            rtol=0,
            atol=1e-7,
        )
    return x, ids, desc


def pair_columns(errors, ids):
    if (
        len(ids) < 1
        or errors.ndim != 1
        or len(ids) != len(errors)
        or (np.diff(ids) < 0).any()
        or not np.isfinite(errors).all()
    ):
        raise ValueError("Invalid residual block")
    start = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    n = np.diff(np.r_[start, len(ids)])
    mae = np.add.reduceat(abs(errors), start) / n
    rmse = np.sqrt(np.add.reduceat(errors**2, start) / n)
    bias = np.add.reduceat(errors, start) / n
    return np.column_stack([mae, rmse, bias])


def stats(err, data):
    a = np.abs(err)
    q = np.quantile(a, [0.5, 0.9, 0.99, 0.999])
    tail = max(1, int(np.ceil(0.01 * len(a))))
    denom = a.sum()
    return dict(
        **dict(zip(STATS, data.mean(0).tolist(), strict=True)),
        mae=float(np.mean(a)),
        rmse=float(np.sqrt(np.mean(err**2))),
        bias=float(np.mean(err)),
        p50=float(q[0]),
        p90=float(q[1]),
        p99=float(q[2]),
        p999=float(q[3]),
        maximum=float(max(a)),
        worst_one_percent_share=float(np.partition(a, -tail)[-tail:].sum() / denom)
        if denom
        else 0.0,
    )


def intervals(mat, templates):
    """Ordinary pair and crossed monomer resampling. Same draws across methods."""
    rng = np.random.default_rng(137)
    n = len(mat)
    if not n or len(templates) != n or not np.isfinite(mat).all():
        raise ValueError("Missing pair")
    out = []
    for i in range(0, 4096, 32):
        take = rng.integers(0, n, (32, n))
        w = np.bincount((take + np.arange(32)[:, None] * n).ravel(), minlength=32 * n).reshape(
            32, n
        )
        out.append((w @ mat) / n)
    ci = {"pairs": np.quantile(np.concatenate(out), [0.025, 0.975], axis=0)}
    if templates[0]["index"] < 0:
        return ci
    # Repeated fragments couple pair scores. Sample left and right identities
    # separately, retain only existing combinations, and normalize each draw.
    rng = np.random.default_rng(137)
    counts = []
    for k in ("left", "right"):
        names, u = np.unique([v[k] for v in templates], return_inverse=True)
        count = rng.multinomial(len(names), np.full(len(names), 1.0 / len(names)), size=4096)
        counts.append((count, u))
    crossed = []
    (left, a), (right, b) = counts
    for j in range(0, 4096, 32):
        weights = left[j : j + 32, a] * right[j : j + 32, b]
        if (weights.sum(1) == 0).any():
            raise ValueError("Empty resample")
        crossed.append((weights @ mat) / weights.sum(1)[:, None])
    ci["fragments"] = np.quantile(np.concatenate(crossed), [0.025, 0.975], axis=0)
    return ci


def group(x, ids, desc, mask, *, total=False, ci=False):
    keys = FULL if total else ELECTRO
    target = x["reference" if total else "es_reference"][mask]
    rows = ids[mask]
    retained = np.unique(rows)
    metrics = {}
    by_pair = {}
    for name in keys:
        z = x[name][mask]
        if not np.isfinite(z).all():
            if name.startswith("pol") and not x["pol_ok"][mask].all():
                continue
            raise ValueError(name)
        v = z - target
        by_pair[name] = pair_columns(v, rows)
        metrics[name] = stats(v, by_pair[name])
    paired = {}
    if ci:
        contrasts = TOTAL if total else PRIMARY
        pairs = [(a, b) for a, b in contrasts if a in by_pair and b in by_pair]
        d = np.stack([by_pair[a][:, :2] - by_pair[b][:, :2] for a, b in pairs], axis=1)
        bounds = intervals(d.reshape(len(d), -1), [desc[k] for k in retained])
        for j, (a, b) in enumerate(pairs):
            paired[a + "-minus-" + b] = dict(
                delta=d[:, j].mean(0).tolist(),
                better=(d[:, j] < 0).mean(0).tolist(),
                **{k: t[:, j * 2 : j * 2 + 2].tolist() for k, t in bounds.items()},
            )
    return dict(n=len(rows), pairs=len(retained), metrics=metrics, paired=paired)


def dissect(x, ids, mask):
    """Signed accounting identities, not a claim of unique physical equivalence."""
    part = {}
    for label, values in (
        ("gaff_r1", ("r1", "gaff_lj", None)),
        ("gaff_r1_cloud", ("r1_cloud", "gaff_lj", None)),
        ("ff_total", ("ff", "ff_lj", None)),
        ("pol_total", ("pol", "pol_rep", "pol_ind")),
    ):
        q, short, ind = values
        a = x[q][mask] - x["es_reference"][mask]
        b = x[short][mask] - x["exchange"][mask] - x["dispersion"][mask]
        c = -x["induction"][mask]
        if ind is not None:
            b += x["pol_disp"][mask]
            c += x[ind][mask] + x["pol_ct"][mask]
        total = x[label][mask] - x["reference"][mask]
        gap = abs(a + b + c - total)
        if gap.max() > 1e-6:
            raise ValueError("Different component sum")
        item = {}
        for k, e in (
            ("electrostatic", a),
            ("repulsion_dispersion", b),
            ("induction_ct", c),
            ("total", total),
        ):
            values = pair_columns(e, ids[mask]).mean(0)
            item[k] = dict(zip(STATS, values.tolist(), strict=True))
        part[label] = dict(**item, max_sum_error=float(gap.max()))
    return part


def subsets(x):
    ok = x["pol_ok"]
    result = {
        "all": np.ones(len(ok), bool),
        "common": ok,
        "matched": x["matching"] & ok,
        "lt2": ok & (x["min_r"] < 2),
        "ge2": ok & (x["min_r"] >= 2),
        "nonpositive": ok & (x["reference"] <= 0),
        "positive": ok & (x["reference"] > 0),
        "neutral": ok & (x["ions"] == 0),
        "one_ion": ok & (x["ions"] == 1),
        "like": ok & (x["charge_product"] > 0),
        "opposite": ok & (x["charge_product"] < 0),
    }
    for i, name in enumerate(("random", "opt_raw", "opt_perturb")):
        result[name] = ok & (x["kind"] == i)
    return result


def main(root):
    x, ids, desc = inputs(root, scan=True)
    scan = group(x, ids, desc, x["pol_ok"], ci=True)
    x, ids, desc = inputs(root)
    if not (len(ids) == 1608792 and len(desc) == 8793 and x["pol_ok"].sum() == 1605726):
        raise ValueError("Unregistered count")
    out = {}
    for name, mask in subsets(x).items():
        ci = name in ("all", "common", "opt_raw", "ge2")
        out[name] = dict(
            electrostatic=group(x, ids, desc, mask, ci=ci),
            total=group(x, ids, desc, mask, total=True, ci=ci),
        )
        if name != "all":
            out[name]["components"] = dissect(x, ids, mask)
        g = out[name]["total"]
        print(
            name,
            g["n"],
            g["pairs"],
            [round(v["pair_mae"], 5) for v in g["metrics"].values()],
            flush=True,
        )
    result = dict(index=INDEX, scan=scan, groups=out, columns=list(STATS[:2]), draws=4096, seed=137)
    (root / "contacts.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
