"""Paired, scaffold-balanced contrasts in D and kcal/mol/e, on complete sealed pairs only."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from deformation_check import forecast, labels
from field_response.common import require
from nonbonded.identity import digest, save
from paired_response.pairs import rotation
from reference import DEBYE

# labels.load authenticates the complete pre-label lock. Its producer predates
# the graph migration, and cannot be identified by hashing today's reader.
RESPONSE = "23ae406d176889904570f2034681a6c8c25019f36ee5f557776d0c32fa14ae14"
FORECAST = "36e3ccdb2770ebf2bac147271f37aa1e2f017407f69aacb08d6a9836f3d5a195"
SEED = 128
REPS = 4096
DISTANCES = ("first_D", "other_D", "motion_D", "all_atoms_D")
SURFACES = tuple(view + "_" + str(k) for k in forecast.RADII for view in ("first", "other"))
METRICS = (*DISTANCES, "opposite", *SURFACES)


def inputs(root):
    info, rows = labels.load(root)
    panel = forecast.panel(root)
    require(
        info["program"] == FORECAST
        and info["panel"] == forecast.PANEL
        and info["response"] == RESPONSE
        and info["static"] == digest(root / "predictions/static.npz")
        and info["methods"] == list(forecast.METHODS)
        and info["cases"] == 2 * len(panel),
        "Forecast code or order",
    )
    require(
        {f.stem for f in (root / "qm").glob("*.npz")} == {r["uid"] + "_base" for r in rows},
        "Partial or extra QM references",
    )
    return info, rows, panel


def frame(root, info, r, t, j):
    label = ("original", "alternate")[j]
    require(
        r["parent"] == t["uid"]
        and r["uid"] == t["uid"] + "_" + label
        and r["group"] == t["group"]
        and r["net"] == t["net"]
        and r["z"] == t["z"]
        and r["view"] == label
        and r["x"] == t[("x", "alternate")[j]],
        "Changed pose",
    )
    file = root / "qm" / (r["uid"] + "_base.npz")
    proof = labels.verify(file, r, info)
    with np.load(file, allow_pickle=False) as d:
        mu = d["dipole"] * DEBYE
        pred = np.asarray(r["dipoles"]) * DEBYE
        errors = {}
        for radius in forecast.RADII:
            data = np.asarray(r["potentials"][str(radius)])
            errors[str(radius)] = np.sqrt(np.mean((data - d[str(radius)]) ** 2, axis=-1))
        proof.update(homo=float(d["homo"]))
        return mu, pred, errors, proof


def errors(x, z, y, p, esp):
    """Rotate only for vector differences. Absolute errors are in the input coordinates."""
    require(
        y.shape == (2, 3) and p.ndim == 3 and p.shape[0] == 2 and p.shape[-1] == 3,
        "Moment arrays",
    )
    err = p - y[:, None, :]
    out = dict(zip(DISTANCES[:2], np.linalg.norm(err, axis=-1), strict=True))
    for mask, k in ((z > 1, "motion_D"), (np.ones(len(z), bool), "all_atoms_D")):
        op, _ = rotation(x[0], x[1], mask)
        dy = y[1] @ op - y[0]
        dp = p[1] @ op - p[0]
        out[k] = np.linalg.norm(dp - dy, axis=-1)
        common = (err[1] @ op + err[0]) / 2
        np.testing.assert_allclose(
            (err**2).sum(-1).mean(0),
            np.square(common).sum(-1) + out[k] ** 2 / 4,
            rtol=1e-11,
            atol=1e-11,
        )
        if k == "motion_D":
            out["opposite"] = (dp @ dy < 0).astype(float)
    for j, view in enumerate(("first", "other")):
        for s in forecast.RADII:
            out[view + "_" + str(s)] = esp[j][str(s)]
    values = np.stack([out[k] for k in METRICS], axis=-1)
    require(np.isfinite(values).all(), "Nonfinite predictions")
    return values


def draws(net, reps=REPS):
    rng = np.random.default_rng(SEED)
    n = len(net)
    weights = np.zeros((reps, n), int)
    require(n > 0 and np.isin(net, (-1, 0, 1)).all(), "Unknown charge")
    for k in (-1, 0, 1):
        ids = np.flatnonzero(net == k)
        if not len(ids):
            continue
        a = rng.choice(ids, size=(reps, len(ids)))
        np.add.at(weights, (np.arange(reps)[:, None], a), 1)
    require(np.all(weights.sum(1) == n), "Unbalanced bootstrap")
    return weights / n


def summary(data, net, methods):
    require(
        data.shape == (len(net), len(methods), len(METRICS))
        and methods[0] == "r1"
        and np.isfinite(data).all(),
        "Measure dimensions",
    )
    n = len(net)
    diffs = data - data[:, :1]
    samples = (draws(net) @ diffs.reshape(n, -1)).reshape(REPS, *data.shape[1:])
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    result = {}
    for j, name in enumerate(methods):
        metrics = {}
        for k, m in enumerate(METRICS):
            y = data[:, j, k]
            d = diffs[:, j, k]
            value = dict(
                mean=float(y.mean()),
                delta=float(d.mean()),
                ci95=[float(low[j, k]), float(high[j, k])],
            )
            if m == "opposite":
                value["count"] = int(y.sum())
            else:
                value.update(
                    p95=float(np.quantile(y, 0.95)),
                    worst=float(y.max()),
                    largest_increase=float(d.max()),
                    improved=int((d < 0).sum()),
                )
                if m in DISTANCES:
                    value.update(worse_05=int((d > 0.5).sum()), better_05=int((d < -0.5).sum()))
            metrics[m] = value
        result[name] = metrics
    return dict(n=n, methods=result)


def report(y, net, methods):
    overall = summary(y, net, methods)
    per = {str(k): summary(y[net == k], net[net == k], methods) for k in (-1, 0, 1)}
    return dict(overall=overall, by_charge=per)


def run(root):
    info, rows, panel = inputs(root)
    result = []
    checks = []
    net = np.asarray([r["net"] for r in panel])
    counts = Counter(net.tolist())
    require(
        len(counts) == 3 and min(counts.values()) == max(counts.values()) >= 32,
        "Net charge imbalance",
    )
    for idx, t in enumerate(panel):
        y, p, esp, v = zip(
            *(frame(root, info, rows[2 * idx + j], t, j) for j in range(2)), strict=True
        )
        x = np.array((t["x"], t["alternate"]))
        result.append(errors(x, np.array(t["z"]), np.array(y), np.array(p), esp))
        checks.extend(v)
    results = np.stack(result)
    desc = report(results, net, info["methods"])
    d = root / "records"
    token = save(
        d / "qm.json",
        dict(lock=labels.PREDICTIONS, program=digest(labels.__file__), checks=checks),
    )
    np.savez(d / "scores.npz", values=results, net=net)
    cost = np.array([r["elapsed"] for r in checks])
    verified = dict(
        seconds=float(cost.sum()),
        median_s=float(np.median(cost)),
        scf_fallback=sum(r["newton"] for r in checks),
        electron_error=max(r["electrons_error"] for r in checks),
        nonnegative_homo=sum(r["homo"] >= 0 for r in checks),
    )
    for k, v in desc["overall"]["methods"].items():
        print(k, *[round(v[s]["mean"], 5) for s in METRICS], v["motion_D"]["ci95"])
    print(
        save(
            d / "scores.json",
            dict(
                **desc,
                verified=verified,
                reps=REPS,
                seed=SEED,
                columns=METRICS,
                methods=info["methods"],
                program=digest(__file__),
                labels=token,
                arrays=digest(d / "scores.npz"),
                lock=labels.PREDICTIONS,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
