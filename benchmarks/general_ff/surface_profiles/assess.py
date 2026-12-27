"""Same-order surface comparisons with matched charge strata and paired uncertainty."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from compression import measure
from deformation_check import score, supplement
from field_response.common import require
from nonbonded.identity import digest, read, save
from recorded_sources import sources_for
from surface_profiles import predict_profiles as src
from surface_profiles import profiles as p

NEW = "a5f0a40ebdbec1f3f8aebbd58e5a5bfb50862bb65c5fe83904b61b8bd7fed40a"
HISTORICAL = "2aaf715e8806fc73bf8380a41c72ccf750832694fe91ee0fe0693c72e4820e9a"
MOLPY_NEW = "ffb8143ad04a1e125c2937c227889a1e96f8fe3bf11a8847f93627a0e6705dd5"
MOLPY_HISTORICAL = "8ae070739a27fdce9186b9aad5f77ade0d182c469c8d943ab115073e665d41bc"
SEED = 136
REPS = 4096
KEYS = ("esp_1.6", "esp_2.0", "dipole_D")
INDEX = {k: i for i, k in enumerate(p.METHODS)}
COMPARISONS = (
    [("prior_" + kind, "r1_" + kind) for kind in p.TYPES]
    + [
        (k + "_shape_" + kind, "r1_shape_" + kind)
        for k in ("shared", "physical")
        for kind in p.SHIFTED
    ]
    + [
        (t + "_" + k, t + "_" + ref)
        for t in ("r1", "prior")
        for k, ref in (
            ("point", "effective"),
            ("dipole", "point"),
            ("quad", "dipole"),
            ("density", "quad"),
            ("quad", "effective"),
        )
    ]
    + [
        (k + "_shape_" + kind, ref + "_" + kind)
        for k, ref in (("shared", "prior"), ("physical", "prior"), ("r1", "r1"))
        for kind in p.SHIFTED
    ]
    + [
        (k + "_shape_" + kind, k + "_shape_" + ref)
        for k in ("r1", "shared", "physical")
        for kind, ref in (("density", "quad"), ("quad", "dipole"))
    ]
)


def targets(a):
    if a.side == "new":
        require(a.primary, "Complete the separate preregistered analysis first")
        path = a.panel / "records"
        result = read(path / "scores.json", a.primary)
        require(
            result["lock"] == supplement.PARENT and result["program"] == digest(score.__file__),
            "Primary analysis",
        )
        receipt = read(path / "qm.json", result["labels"])
        info, rows, panel = score.inputs(a.panel)
        with np.load(path / "scores.npz", allow_pickle=False) as f:
            require(result["arrays"] == digest(path / "scores.npz"), "Score file")
            pairs = f["values"]
        for i, (r, t) in enumerate(zip(rows, receipt["checks"], strict=True)):
            file = a.panel / "qm" / (r["uid"] + "_base.npz")
            require(t["file"] == digest(file), "Label altered")
            with np.load(file, allow_pickle=False) as f:
                target = f["dipole"] * p.DEBYE
                grids = {k: f[k] for k in p.RADII}
            j = i % 2
            old = {
                k: pairs[i // 2, info["methods"].index(m), [5 + j, 7 + j, j]]
                for k, m in (
                    ("r1_density", "r1"),
                    ("prior_density", "prior"),
                    ("r1_shape_density", "all"),
                )
            }
            yield panel[i // 2], j, target, grids, old
    else:
        items, frames = measure.study(a.history)
        with np.load(a.history / "records/panel.npz", allow_pickle=False) as f:
            grids = {k: f[k] for k in p.RADII}
        for r in items:
            for j, idx in enumerate(r["poses"]):
                t = frames[idx]
                spots = {k: grids[k][slice(*t[k]), 3] for k in p.RADII}
                old = {
                    k: np.asarray(t["old"][m])[[0, 4, 1]]
                    for k, m in (
                        ("r1_point", "r1_direct"),
                        ("r1_effective", "r1"),
                        ("r1_density", "r1_full"),
                    )
                }
                yield r, j, np.array(t["target_D"]), spots, old


def paired(y, net):
    n = len(y)
    changes = np.stack([y[:, INDEX[a]] - y[:, INDEX[b]] for a, b in COMPARISONS], axis=1)
    draws = []
    rng = np.random.default_rng(SEED)
    for i in range(0, REPS, 128):
        count = min(REPS - i, 128)
        weights = np.zeros((count, n))
        for k in sorted(set(net.tolist())):
            ids = np.flatnonzero(net == k)
            np.add.at(
                weights, (np.arange(count)[:, None], rng.choice(ids, size=(count, len(ids)))), 1.0
            )
        require(np.all(weights.sum(1) == n), "Wrong frame resampling")
        draws.append(
            (weights @ changes.reshape(n, -1) / n).reshape(count, len(COMPARISONS), len(KEYS))
        )
    low, high = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return {
        a + "_vs_" + b: {
            key: dict(
                delta=float(changes[:, i, j].mean()),
                ci95=[float(low[i, j]), float(high[i, j])],
                improved=int((changes[:, i, j] < 0).sum()),
                increase_05=int((changes[:, i, j] > 0.5).sum()),
                reduction_05=int((changes[:, i, j] < -0.5).sum()),
            )
            for j, key in enumerate(KEYS)
        }
        for i, (a, b) in enumerate(COMPARISONS)
    }


def overview(v):
    require(len(v) > 0 and np.isfinite(v).all(), "Empty scores")
    mean = v.mean(0)
    worst = v.max(0)
    p95 = np.quantile(v, 0.95, axis=0)
    methods = {
        name: {
            k: dict(mean=float(mean[i, j]), p95=float(p95[i, j]), worst=float(worst[i, j]))
            for j, k in enumerate(KEYS)
        }
        for i, name in enumerate(p.METHODS)
    }
    return dict(n=len(v), methods=methods)


def signed_forecast(root, side):
    receipt = root / "records" / (side + ".json")
    token = digest(receipt)
    allowed = {"new": (NEW, MOLPY_NEW), "historical": (HISTORICAL, MOLPY_HISTORICAL)}
    require(token in allowed[side], "Unregistered surface forecast")
    info = read(receipt, token)
    code = sources_for(receipt)
    path = receipt.with_suffix(".npz")
    require(
        info["profiles"] == code(p.__file__)
        and info["program"] == digest(src.__file__)
        and info["operators"] == digest(src.bridge.__file__)
        and info["spec"] == src.SPEC == digest(root / "evidence/spec.md")
        and info["source"] == (supplement.PARENT if side == "new" else measure.PANEL)
        and info["methods"] == list(p.METHODS)
        and info["arrays"] == digest(path)
        and info["side"] == side,
        "Different predictions",
    )
    return token, info, path


def run(a):
    base = a.root / "records"
    token, info, path = signed_forecast(a.root, a.side)
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    tags = [(r, j) for r in info["cases"] for j in range(r["frames"])]
    values = []
    peak = 0.0
    for i, ((row, j), (r, k, mu, ref, controls)) in enumerate(zip(tags, targets(a), strict=True)):
        require(
            row["first"] + j == i
            and j == k
            and row["group"] == r["group"]
            and row["net"] == r["net"],
            "Grid alignment",
        )
        blocks = []
        for s in p.RADII:
            lo, hi = data["index" + s][i : i + 2]
            require(hi - lo == len(ref[s]), "Truncated grid")
            blocks.append(np.sqrt(((data[s][lo:hi] - ref[s][:, None]) ** 2).mean(0)))
        blocks.append(np.linalg.norm(data["moments_D"][i] - mu, axis=-1))
        v = np.column_stack(blocks)
        for label, old in controls.items():
            peak = max(peak, float(abs(v[INDEX[label]] - old).max()))
        values.append(v)
    require(peak < 1.0e-8, f"Inconsistent controls {peak}")
    scores = np.stack(values)
    net = np.array([r["net"] for r, j in tags])
    eligible = np.array([r["status"] == "eligible" for r, j in tags])
    fold = np.array([j for r, j in tags])
    out = {}
    comparisons = {}
    for j, label in enumerate(("first", "second")):
        subset = fold == j
        out[label] = overview(scores[subset])
        comparisons[label] = paired(scores[subset], net[subset])
        for k, mask in (
            ("eligible", eligible),
            ("-1", net == -1),
            ("0", net == 0),
            ("1", net == 1),
        ):
            sel = subset & mask
            if sel.any():
                out[label + "_" + k] = overview(scores[sel])
    for name, i in INDEX.items():
        print(name, *[scores[fold == j, i].mean(0).round(4) for j in range(2)])
    target = base / (a.side + "_scores.npz")
    np.savez(target, scores=scores, net=net, eligible=eligible, fold=fold)
    print(
        save(
            target.with_suffix(".json"),
            dict(
                side=a.side,
                program=digest(__file__),
                forecast=token,
                primary=a.primary,
                arrays=digest(target),
                groups=out,
                paired=comparisons,
                methods=p.METHODS,
                columns=KEYS,
                peak=peak,
                seed=SEED,
                reps=REPS,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "history", "panel"):
        parser.add_argument(k, type=Path)
    parser.add_argument("side", choices=("new", "historical"))
    parser.add_argument("--primary")
    run(parser.parse_args())
