"""NumPy summaries and cross-checks of totals, electrostatics and cancellation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from splinter_prepare import digest, load, save

from matched_source import MATCHED

ARMS = ("original", "point", "cloud", "b7s", "b7e")
UNIT = 332.06371 / 1.0000346111527092


def groups(ref, r, kind):
    return dict(
        all=np.ones(len(r), bool),
        lt2=r < 2.0,
        two_three=(r >= 2) & (r < 3),
        three_four=(r >= 3) & (r < 4),
        ge4=r >= 4,
        attractive=ref < 0,
        repulsive=ref >= 0,
        random=kind == 0,
        opt_raw=kind == 1,
        opt_perturb=kind == 2,
    )


def describe(y, elec, ref):
    err = y - ref[:, 0]
    el = elec - ref[:, 1]
    other = err - el
    cancelled = abs(el) + abs(other) - abs(err)
    return dict(
        mae=float(abs(err).mean()),
        median=float(np.median(abs(err))),
        bias=float(err.mean()),
        p90=float(np.quantile(abs(err), 0.9)),
        rmse=float(np.sqrt(np.mean(err**2))),
        maximum=float(abs(err).max()),
        electrostatic=float(abs(el).mean()),
        remaining=float(abs(other).mean()),
        opposite=float(np.mean(el * other < 0)),
        cancellation=float(cancelled.mean()),
    )


def check_history(root, k, data):
    maps = load(root / "source/history/sources.json")
    gap = {}
    for group, columns in [
        ("interactions", {"point": 1, "b7s": 4, "b7e": 5}),
        ("penetration", {"cloud": 4}),
    ]:
        with np.load(root / f"source/history/{group}.npz") as h:
            a = h["rows"]
            rows = a[a["pair"] == maps[group]["blocks"][str(k)]]
            np.testing.assert_array_equal(rows["index"], data["index"])
            np.testing.assert_array_equal(
                rows["aug" if group == "interactions" else "reference"], data["reference"][:, 2, 1]
            )
            for key, j in columns.items():
                older = rows["energy"][:, j] * UNIT / 332.0637132991921
                gap[key] = float(abs(older - data[key + "_elec"]).max())
                if gap[key] > (1e-6 if group == "penetration" else 1e-9):
                    raise ValueError("Flux between parameterizations")
    return gap


def lj_terms(root, k, x):
    a, b, _ = MATCHED[k]
    meta = load(root / "analysis/mapping.json")
    left = meta["prot"][a]["atoms"]
    right = meta["lig"][b]["atoms"]
    n = len(left)
    r = np.linalg.norm(x[:, :n, None, :] - x[:, None, n:, :], axis=-1)
    terms = np.zeros_like(r)
    point = {arm: np.zeros_like(r) for arm in ARMS}
    for i, u in enumerate(left):
        for j, v in enumerate(right):
            sig = (u["sigma"] + v["sigma"]) * 0.5
            eps = (u["epsilon"] * v["epsilon"]) ** 0.5
            t6 = sig**6
            d = np.minimum(10.0, r[:, i, j])
            terms[:, i, j] = 4.0 * eps * (t6**2 * (d**-12 - 1e-12) - t6 * (d**-6 - 1e-6))
            for arm in ARMS:
                point[arm][:, i, j] = UNIT * u[arm] * v[arm] / r[:, i, j]
    return left, right, r, terms, point


def group_stats(data, kinds):
    ref = data["reference"]
    masks = groups(ref[:, 2, 0], data["minimum"], kinds)
    output = {}
    for key, g in masks.items():
        opts = {}
        if g.any():
            for arm in ARMS:
                y = data[arm][g]
                el = data[arm + "_elec"][g]
                opts[arm] = dict(
                    **describe(y, el, ref[g, 2]),
                    scaled_mae=float(abs(y - ref[g, 3, 0]).mean()),
                    jun_mae=float(abs(y - ref[g, 0, 0]).mean()),
                )
        output[key] = dict(count=int(g.sum()), models=opts)
    return output


def summarize(results):
    out = {}
    for key in next(iter(results.values()))["groups"]:
        valid = {b: v["groups"][key] for b, v in results.items() if v["groups"][key]["count"] > 0}
        means = {}
        if valid:
            for arm in ARMS:
                scores = [d["models"][arm] for d in valid.values()]
                means[arm] = {
                    k: float(np.mean([s[k] for s in scores]))
                    for k in (
                        "mae",
                        "bias",
                        "electrostatic",
                        "median",
                        "scaled_mae",
                        "jun_mae",
                        "remaining",
                        "cancellation",
                    )
                }
        out[key] = dict(
            pairs=len(valid), count=sum(v["count"] for v in valid.values()), means=means
        )
    return out


def report(root):
    info = load(root / "analysis/records.json")
    checks = load(root / "native/checks.json")
    if checks["cases"] != 15 or checks["frames"] != 2200:
        raise ValueError("Incomplete native records")
    labels = load(root / "source/box/sites.json")["types"]
    samples = {}
    for row in info:
        k = row["block"]
        if digest(root / f"analysis/{k}.npz") != row["sha256"]:
            raise ValueError("Changed evaluation")
        with (
            np.load(root / f"analysis/{k}.npz") as f,
            np.load(root / f"source/blocks/{k}.npz") as source,
        ):
            data = {key: f[key] for key in f}
            left, right, r, terms, point = lj_terms(root, k, source["coords"])
            np.testing.assert_allclose(terms.sum((1, 2)), data["lj"], rtol=0, atol=1e-9)
            np.testing.assert_allclose(r.min((1, 2)), data["minimum"], rtol=0, atol=1e-12)
            for arm in ARMS:
                el = point[arm].sum((1, 2))
                if arm == "cloud":
                    el += data["correction"]
                np.testing.assert_allclose(el, data[arm + "_elec"], rtol=0, atol=1e-9)
                np.testing.assert_allclose(el + data["lj"], data[arm], rtol=0, atol=1e-9)
                q = root / f"native/{k}/{arm}/native.npz"
                (hit,) = [v for v in checks["records"] if v["block"] == k and v["model"] == arm]
                if digest(q) != hit["observed"]:
                    raise ValueError("Changed native record")
                with np.load(q) as native:
                    np.testing.assert_allclose(native["energy"], data[arm], rtol=0, atol=1e-5)
                    np.testing.assert_allclose(
                        native["force"], data[arm + "_force"], rtol=0, atol=1e-4
                    )
            ref = data["reference"][:, 2]
            mask = source["meta"][:, 1]
            stats = group_stats(data, mask)
            peak = int(abs(data["cloud"] - ref[:, 0]).argmax())
            i, j = np.unravel_index(terms[peak].argmax(), terms[peak].shape)
            label = [labels[str(s["type"])]["label"] for s in [left[i], right[j]]]
            worst = dict(
                index=peak,
                source=source["names"][peak].decode(),
                sapt=ref[peak].tolist(),
                lj=float(data["lj"][peak]),
                cloud=float(data["cloud"][peak]),
                atoms=[int(i + 1), int(j + len(left) + 1)],
                types=label,
                distance=float(r[peak, i, j]),
                largest_lj=float(terms[peak, i, j]),
            )
            samples[k] = dict(groups=stats, history_error=check_history(root, k, data), worst=worst)
    summary = summarize(samples)
    for key, v in summary.items():
        print(key, v["count"], *[f"{s['mae']:.5f}" for s in v["means"].values()])
    return dict(pairs=samples, pair_means=summary, native=checks["maxima"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    save(report(args.root), args.out)
