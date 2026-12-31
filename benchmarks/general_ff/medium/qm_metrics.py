"""Scaffold-paired decisions and an independent NumPy molecular ESP calculation."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from report import paired, summarize

COLUMNS = ("esp_1.6", "dipole_D", "esp_1.0", "esp_1.2", "esp_2.0")
REGISTERED = (("b8m", "b7s"), ("b8m_full", "b5all_full"))
DIAGNOSTIC = (
    ("b8m_direct", "b5all_direct"),
    ("b8m_cloud", "b5all_cloud"),
    ("b8m", "b7e"),
    ("b8m", "b8m_direct"),
    ("b8m_cloud", "b8m_direct"),
    ("b8m_full", "b8m_cloud"),
)


def numpy_scores(x, points, charges, params, ref):
    """Evaluate the electronic density by accumulating individual spherical shells."""
    dip = charges @ x
    if params is not None:
        dip = dip + params["dipole"].sum(0)
    error = np.linalg.norm(dip - ref["dipole"]) * 4.803204712570263
    out = []
    for scale in ("1.6", "1.0", "1.2", "2.0"):
        delta = points[scale][:, None] - x[None]
        d = np.sqrt(np.einsum("pij,pij->pi", delta, delta))
        if params is None:
            value = charges / d
        else:
            mu, theta = params["dipole"], params["quadrupole"]
            value = params["core"] / d
            for n, k in zip(
                params["shell_population"].T, params["shell_inverse_width"].T, strict=True
            ):
                radial = d * k
                value -= (1 - np.exp(-radial) * (1 + 0.5 * radial)) * n / d
            value += np.einsum("pij,ij->pi", delta, mu) / d**3
            value += np.einsum("pij,ijk,pik->pi", delta, theta, delta) / d**5
        residual = 332.0637132991921 * value.sum(1) - ref[scale]
        out.append(float(np.linalg.norm(residual) / np.sqrt(len(residual))))
    return np.array([out[0], error, *out[1:]])


def partitions(rows):
    groups = defaultdict(list)
    for r in rows:
        name = r["subset"]
        groups[name].append(r)
        if name in {"primary", "stress", "challenge"}:
            groups[f"{name}/{r['band']}"].append(r)
            groups[f"{name}/q={r['net']}"].append(r)
            which = "homo_positive" if r["positive_homo"] else "homo_nonpositive"
            groups[f"{name}/{which}"].append(r)
            if name != "challenge":
                groups[f"{name}/" + r["band"].split("_")[0]].append(r)
    return groups


def key(a, b):
    return f"{a}-minus-{b}"


def direct_interval(v, ids):
    """Second implementation, valid here because each group has one molecule."""
    if len(set(ids)) != len(ids):
        raise ValueError("Multiple molecules with a common scaffold")
    v = v[np.argsort(ids)]
    rng = np.random.default_rng(137)
    rows = []
    for _ in range(64):
        idx = rng.integers(0, len(ids), (64, len(ids)))
        rows.append(v[idx].mean(1))
    return np.quantile(np.concatenate(rows), [0.025, 0.975], axis=0)


def aggregate(rows, main=False):
    if not rows:
        raise ValueError("Empty group")
    labels = [r["group"] for r in rows]
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate scaffold in inference")
    methods = rows[0]["scores"].keys()
    if any(r["scores"].keys() != methods for r in rows):
        raise ValueError("Inconsistent output profiles")
    data = {k: np.array([r["scores"][k] for r in rows]) for k in methods}
    if not all(
        v.shape == (len(rows), len(COLUMNS)) and np.isfinite(v).all() for v in data.values()
    ):
        raise ValueError("Invalid metric matrix")
    pairs = {}
    for a, b in REGISTERED + DIAGNOSTIC:
        delta = (data[a] - data[b])[:, :2]
        item = paired(delta, labels, replicates=4096)
        if main and (a, b) in REGISTERED:
            ci = direct_interval(delta, labels)
            np.testing.assert_allclose([item["lower"], item["upper"]], ci, rtol=0, atol=1e-12)
        pairs[key(a, b)] = item
    worst = {k: [rows[int(np.argmax(v[:, i]))]["key"] for i in range(2)] for k, v in data.items()}
    return dict(
        molecules=len(rows),
        metrics={k: summarize(v) for k, v in data.items()},
        paired=pairs,
        worst=worst,
    )


def decisions(groups):
    if groups["primary"]["molecules"] != 576 or groups["stress"]["molecules"] != 160:
        raise ValueError("Primary and stress panels must remain separate")
    results = {}
    for a, b in REGISTERED:
        record = groups["primary"]["paired"][key(a, b)]
        upper = record["upper"]
        if record["replicates"] != 4096 or len(upper) != 2 or not np.isfinite(upper).all():
            raise ValueError("Wrong registered interval")
        results[key(a, b)] = dict(esp=upper[0] < 0, dipole=upper[1] < 0, both=max(upper) < 0)
    return results
