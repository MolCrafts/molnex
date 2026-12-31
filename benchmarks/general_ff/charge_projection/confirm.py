"""Open references only after a complete, hashed forecast. Summarize across whole scaffolds."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from charge_projection import cache, calibrate, forecast, transfer
from deformation import basis, dataset
from field_response.common import require
from nonbonded.identity import digest, read, save
from response_population import evaluate

SEED = 135
REPS = 4096
METHODS = forecast.METHODS
COMPARE = (
    ("shared_calibrated", "shared_all"),
    ("r1_calibrated", "r1_all"),
    ("shared_calibrated", "r1_calibrated"),
    ("shared_all", "r1_all"),
    ("shared_calibrated", "r1"),
    ("shared_calibrated", "prior"),
)
KEYS = (*calibrate.COLUMNS, "all_atoms_D")


def one(p, y, x, z, peaks):
    diff = p - y[:, None]
    e = np.linalg.norm(diff, axis=2)
    rot = basis.align(x, z > 1)
    shift = p[1:] @ rot[1:] - p[0]
    target = basis.differences(y, rot)
    motion = np.linalg.norm(shift - target[:, None, :], axis=2)
    all_atoms = basis.align(x, np.ones(len(z), bool))
    other = np.linalg.norm(diff[1:] @ all_atoms[1:] - diff[0], axis=2)
    opposite = (np.einsum("fmi,fi->fm", shift, target) < 0).sum(0)
    scale = {k + "_calibrated": v for k, v in zip(transfer.BASES, peaks, strict=True)}
    result = np.column_stack(
        (
            e.mean(0),
            motion.mean(0),
            e[0],
            e[1:].mean(0),
            opposite,
            [scale.get(k, 0) for k in METHODS],
            e.max(0),
            other.mean(0),
        )
    )
    require(
        result.shape == (len(METHODS), len(KEYS)) and np.isfinite(result).all(),
        "Unexpected score array",
    )
    return result


def bootstrap(raw, labels):
    pairs = [(METHODS.index(k), METHODS.index(j)) for k, j in COMPARE]
    n = len(raw)
    require(
        n and labels.shape == (n,) and raw.shape == (n, len(METHODS), len(KEYS)),
        "Invalid population",
    )
    diff = np.stack([raw[:, i, :4] - raw[:, j, :4] for i, j in pairs], axis=1)
    rng = np.random.default_rng(SEED)
    results = []
    for start in range(0, REPS, 64):
        reps = min(REPS - start, 64)
        selection = np.zeros((reps, n))
        for v in sorted(set(labels.tolist())):
            ix = np.flatnonzero(labels == v)
            np.add.at(selection, (np.arange(reps)[:, None], rng.choice(ix, (reps, len(ix)))), 1.0)
        require(np.all(selection.sum(1) == n), "Resampling error")
        results.append((selection @ diff.reshape(n, -1) / n).reshape(reps, len(pairs), 4))
    lo, hi = np.quantile(np.concatenate(results), [0.025, 0.975], axis=0)
    detail = {}
    for k, (i, j) in enumerate(pairs):
        block = calibrate.delta(raw[:, i], raw[:, j])
        for q, name in enumerate(KEYS[:4]):
            block[name]["ci95"] = [float(lo[k, q]), float(hi[k, q])]
        detail[METHODS[i] + "_vs_" + METHODS[j]] = block
    return detail


def overview(data):
    return {
        k: dict(**calibrate.summarize(data[:, i, :7]), all_atoms_D=float(data[:, i, -1].mean()))
        for i, k in enumerate(METHODS)
    }


def verify_inputs(a):
    path = a.root / "records" / (a.side + ".npz")
    info = read(path.with_suffix(".json"), a.token)
    require(
        info["program"] == digest(forecast.__file__)
        and info["side"] == a.side
        and info["arrays"] == digest(path)
        and info["methods"] == list(METHODS)
        and info["slots"] == list(transfer.BASES)
        and info["peak"] < 1.0e-9,
        "Changed forecast",
    )
    name, _ = forecast.weights(a.root, info["readout"])
    require(name == info["name"], "Unrecognized readout")
    with np.load(path, allow_pickle=False) as f:
        pred = f["values"]
        peak = f["peak"]
        charges = f["charges"]
    require(
        pred.shape == (info["frames"], len(METHODS), 3)
        and peak.shape == (len(info["cases"]), 2)
        and np.isfinite(charges).all()
        and np.max(abs(charges)) <= transfer.LIMIT + 1.0e-12,
        "Invalid tables",
    )
    return info, pred, peak, charges


def run(a):
    info, pred, peaks, charges = verify_inputs(a)
    if a.side == "confirmation":
        require(
            info["source"] == cache.CENSUS and digest(a.source) == forecast.pack.SOURCE,
            "Changed confirmation",
        )
        rows = read(a.root / "records/roster.json", cache.CENSUS)["confirmation"]
        source = h5py.File(a.source, "r")
    else:
        require(info["source"] == forecast.HISTORY, "Changed historical panel")
        entries, file = evaluate.data(a.source)
        source = np.load(file, allow_pickle=False)
        old = read(a.source / "records/predictions.json", forecast.HISTORY)
        require(
            digest(a.source / "records/predictions.npy") == old["arrays"], "Earlier predictions"
        )
        positions = source["coords"]
        targets = source["dipoles"]
        previous = np.load(a.source / "records/predictions.npy", allow_pickle=False)
        names = ["r1", "prior", "r1_all", "shared_all"]
        rows = [r for r in entries if r["primary"]]
    values = []
    keep = []
    labels = []
    frames = 0
    sites = 0
    gap = 0.0
    with source:
        for v, (r, t) in enumerate(zip(rows, info["cases"], strict=True)):
            n, i, k = len(r["z"]), t["start"], r["frames"]
            require(
                t["index"] == v
                and t["group"] == r["group"]
                and i == frames
                and t["frames"] == k
                and t["net"] == r["net"],
                "Different frame ordering",
            )
            frames += k
            p = pred[i : i + k]
            require(np.max(abs(charges[sites : sites + n].sum(0))) < 1e-9, "Molecular charge drift")
            sites += n
            if a.side == "confirmation":
                x, y, qa = dataset.inspect(source[r["uid"]], r)
                flags = qa["geometry"]
            else:
                x, y = cache.poses(r, positions, targets)
                flags = r["geometry"]
                for label in names:
                    q = previous[r["start"] : r["start"] + k, old["methods"].index(label)]
                    gap = max(gap, float(abs(p[:, METHODS.index(label)] - q).max()))
            require(flags == t["flags"], "Geometry screening mismatch")
            keep.append(not flags["frames"])
            labels.append(r["net"])
            values.append(one(p, y, x, np.asarray(r["z"]), peaks[v]))
    require(gap < 1e-9 and frames == len(pred) and sites == len(charges), "Incomplete scoring")
    all_values = np.stack(values)
    keep = np.array(keep)
    labels = np.array(labels)
    data = all_values[keep]
    groups = {"primary": overview(data), "all": overview(all_values)}
    for k in np.unique(labels[keep]):
        groups[str(int(k))] = overview(all_values[keep & (labels == k)])
    if not keep.all():
        groups["flagged"] = overview(all_values[~keep])
    paired = bootstrap(data, labels[keep])
    frames = sum(t["frames"] for t, ok in zip(info["cases"], keep, strict=True) if ok)
    out = a.root / "records" / (a.side + "_scores.npz")
    require(not out.exists(), "Already evaluated")
    np.savez(out, values=all_values, primary=keep, labels=labels)
    for k, v in groups["primary"].items():
        print(k, v["mean_D"]["mean"], v["mean_D"]["above_2"], v["motion_D"]["mean"], v["capped"])
    print(
        save(
            out.with_suffix(".json"),
            dict(
                program=digest(__file__),
                forecast=a.token,
                side=a.side,
                choice=info["name"],
                arrays=digest(out),
                methods=METHODS,
                columns=KEYS,
                paired=paired,
                groups=groups,
                n=int(keep.sum()),
                frames=frames,
                previous_gap=gap,
                reps=REPS,
                seed=SEED,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("side", choices=("confirmation", "historical"))
    p.add_argument("token")
    run(p.parse_args())
