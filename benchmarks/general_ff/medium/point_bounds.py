"""Post hoc least-squares bounds on point charges using the test targets themselves.

No fitted charge vector is returned to the network, saved, or exported. ESP and
dipole bounds solve different problems. They cannot be treated as one table.
"""

from __future__ import annotations

import molpy as mp
import numpy as np

from medium.validate_reference import arguments, checked, digest, panels, read
from train import load_weights, save_json


def constraints(labels):
    """Orthonormal basis for charge variations at fixed net, constant within groups."""
    _, idx, count = np.unique(labels, return_inverse=True, return_counts=True)
    if not len(count):
        raise ValueError("Empty molecule")
    eq = np.eye(len(count))[idx.reshape(-1)] / np.sqrt(count)
    q, _ = np.linalg.qr(np.sqrt(count)[:, None], mode="complete")
    return eq @ q[:, 1:]


def lower_bound(a, y, net, basis):
    """One exact null-space least-squares fit, with no charge or radius priors."""
    a = np.asarray(a, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = a.shape[1]
    initial = np.full(n, net / n)
    projected = a @ basis
    factor = np.linalg.lstsq(projected, y - a @ initial, rcond=None)[0]
    q = initial + basis @ factor
    residual = a @ q - y
    if (
        not abs(q.sum() - net) < 1e-8
        or not np.isfinite(residual).all()
        or np.max(abs(projected.T @ residual), initial=0.0) > 1e-7
    ):
        raise ValueError("Inaccurate least-squares solution")
    return float(residual @ residual), float(np.max(abs(q)))


def frame(x, grids, ref):
    x = np.array(x)
    points = grids["1.6"]
    norm = np.sqrt(len(points))
    a = mp.ff.charge.EspGrid(points, x, coulomb=332.0637132991921).charge_design
    return dict(
        esp=(a / norm, ref["1.6"] / norm),
        dipole=(4.803204712570263 * x.T, 4.803204712570263 * ref["dipole"]),
    )


def combine(systems, metric):
    a, b = zip(*(s[metric] for s in systems), strict=True)
    scale = np.sqrt(len(systems))
    return np.concatenate(a) / scale, np.concatenate(b) / scale


def decompose(systems, labels, net, predictions, metric):
    free = constraints(np.arange(len(labels)))
    equal = constraints(labels)
    a, y = combine(systems, metric)
    unrestricted = np.mean([lower_bound(*s[metric], net, free)[0] for s in systems])
    tied = np.mean([lower_bound(*s[metric], net, equal)[0] for s in systems])
    same, max_abs = lower_bound(a, y, net, equal)
    values = {k: float(np.sum((a @ q - y) ** 2)) for k, q in predictions.items()}
    if (
        not unrestricted <= tied + 1e-8
        or not tied <= same + 1e-8
        or not same <= min(values.values()) + 1e-8
    ):
        raise ValueError("Nested model bound violated")
    return dict(free=float(unrestricted), tied=float(tied), static=same, peak=max_abs, **values)


def statistics(block):
    data = {k: np.array([row[k] for row in block]) for k in block[0]}
    denom = data["b8m"].sum()
    response = dict(
        molecules=len(block),
        mean_error={k: float(np.sqrt(v).mean()) for k, v in data.items() if k != "peak"},
        mean_squared={k: float(v.mean()) for k, v in data.items() if k != "peak"},
        max_abs_fit_e=dict(
            median=float(np.median(data["peak"])),
            p90=float(np.quantile(data["peak"], 0.90)),
            maximum=float(data["peak"].max()),
        ),
    )
    fractions = {}
    if denom > 1e-20:
        for k, v in (
            ("monopole", data["free"]),
            ("equivalence", data["tied"] - data["free"]),
            ("reuse", data["static"] - data["tied"]),
            ("above_bound", data["b8m"] - data["static"]),
        ):
            fractions[k] = float(v.sum() / denom)
        np.testing.assert_allclose(sum(fractions.values()), 1.0, rtol=0, atol=1e-10)
    response["fraction_b8m_squared"] = fractions
    return response


def run(root, route, challenge):
    results = root / "analysis"
    summary = read(results / "molecular.json")
    scores = read(checked(results / "molecular-records.json", summary["individual"]))
    by_key = {row["key"]: row for row in scores}
    metadata = read(checked(results / "references.json", summary["references"]))
    ledgers = {
        k: load_weights(checked(results / (k + ".pt"), h), "cpu")
        for k, h in summary["tables"].items()
    }
    out = {}
    for _, (folder, records) in panels(root, route, challenge).items():
        with np.load(folder / "points.npz") as grid:
            for r in records:
                uid = r["uid"]
                baseline = ledgers["baselines"][uid]
                predictions = dict(
                    b7s=baseline["b7s"].numpy(),
                    b7e=baseline["b7e"].numpy(),
                    b8m=ledgers["selected"][uid]["effective"].numpy(),
                )
                systems = []
                for kind in ("base", "alt"):
                    if kind == "alt" and not r["alt"]:
                        continue
                    key = uid + "_" + kind
                    result = by_key[key]
                    entry = metadata["references"][key]
                    with np.load(checked(folder / (key + ".npz"), entry["sha256"])) as ref:
                        x = r["x"] if kind == "base" else r[kind]["x"]
                        systems.append(frame(x, {"1.6": grid[key + "_1.6"]}, ref))
                    for model, charges in predictions.items():
                        pair = [np.linalg.norm(a @ charges - y) for a, y in systems[-1].values()]
                        np.testing.assert_allclose(
                            pair, result["scores"][model][:2], rtol=0, atol=1e-9
                        )
                for label, selected in [(by_key[uid + "_base"]["subset"], systems[:1])] + (
                    [("two_conformers", systems)] if len(systems) > 1 else []
                ):
                    part = out.setdefault(label, {"esp": [], "dipole": []})
                    for metric in part:
                        part[metric].append(
                            decompose(
                                selected, r["graph"]["equivalent"], r["net"], predictions, metric
                            )
                        )
    expected = {
        "primary": 576,
        "stress": 160,
        "legacy": 288,
        "two_conformers": 96,
        "challenge": 160,
    }
    if {k: len(v["esp"]) for k, v in out.items()} != expected:
        raise ValueError("Incomplete diagnostic")
    data = {k: {metric: statistics(block) for metric, block in v.items()} for k, v in out.items()}
    save_json(
        dict(report=digest(results / "molecular.json"), groups=data), results / "point_bounds.json"
    )
    for name, v in data.items():
        print(
            name,
            {k: [round(x, 5) for x in r["fraction_b8m_squared"].values()] for k, r in v.items()},
        )


if __name__ == "__main__":
    p = arguments()
    a = p.parse_args()
    run(a.root, a.route, a.challenge)
