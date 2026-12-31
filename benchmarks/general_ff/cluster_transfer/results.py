"""Matched post-hoc comparisons of static and mutual tables with selectable multipoles."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from cluster_transfer import data
from nonbonded.identity import digest, read, save

TRIAL_MD = "f95d1360f61727fec937c4c1db75213141d36793b803277c438cc52e33f1c3f0"
RESAMPLES = 4096
SEED = 137


def boot(a, b, counts):
    diff = a - b
    q = np.percentile(counts @ diff / len(a), [2.5, 97.5], axis=0)
    return dict(
        delta=diff.mean(axis=0).tolist(),
        better=(diff < 0).mean(axis=0).tolist(),
        pairs=dict(lower=q[0].tolist(), upper=q[1].tolist(), both=bool((q[1] < 0).all())),
    )


def comparisons():
    pairs = []
    for name in data.BRANCHES:
        pairs.extend((name, k) for k in ("ff", "pol"))
        if name[-1] != "0":
            pairs.append((name, name[:-1] + "0"))
        if name.startswith("p"):
            pairs.append((name, "s" + name[1:]))
        if name[1:3] == "30":
            pairs.append((name, name.replace("30", "27")))
    return pairs


def scores(errors, pair_mask, pose_mask):
    if not pair_mask.any() or not pose_mask.any():
        raise ValueError("Empty stratum")
    n = int(pair_mask.sum())
    counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
    metrics, arrays = {}, {}
    for name, all_rows in errors.items():
        y = all_rows[pair_mask][:, pose_mask]
        if y.shape != (n, int(pose_mask.sum())) or not np.isfinite(y).all():
            raise ValueError("Missing pose")
        a = np.stack((abs(y).mean(1), np.sqrt(np.mean(y * y, axis=1))), axis=1)
        arrays[name] = a
        metrics[name] = dict(
            pair_mae=float(a[:, 0].mean()),
            mean_pair_rmse=float(a[:, 1].mean()),
            maximum=float(np.max(abs(y))),
            p95=float(np.percentile(abs(y), 95)),
        )
    paired = {a + "-" + b: boot(arrays[a], arrays[b], counts) for a, b in comparisons()}
    return dict(metrics=metrics, paired=paired, pairs=n, rows=n * int(pose_mask.sum()))


def panel(rows, native, values):
    expected = np.repeat(np.arange(512), 3)
    np.testing.assert_array_equal(expected, values["pid"])
    np.testing.assert_array_equal(np.tile(np.arange(3), 512), values["pose"])
    all_pairs = np.ones(512, dtype=bool)
    all_poses = np.ones(3, dtype=bool)
    sets = {"all": (all_pairs, all_poses)}
    for i, name in enumerate(("inner", "middle", "outer")):
        sets[name] = (all_pairs, np.arange(3) == i)
        sets[f"seen_{i}"] = (np.array([r["seen"] == i for r in rows]), all_poses)
    for c in sorted({r["category"] for r in rows}):
        sets["category_" + c] = (np.array([r["category"] == c for r in rows]), all_poses)
    report = {}
    for field, prefix in [("energy", ""), ("force", "f_")]:
        target = values["total" if not prefix else "force"]
        errors = {}
        for name in (*data.BRANCHES, "ff", "pol"):
            y = (native if name in data.BRANCHES else values)[prefix + name]
            if target.shape != y.shape or y.shape != ((1536, 3) if prefix else (1536,)):
                raise ValueError("Metric shapes")
            diff = y - target
            if prefix:
                diff = np.linalg.norm(diff, axis=1)
            errors[name] = diff.reshape(512, 3)
        report[field] = {g: scores(errors, *mask) for g, mask in sets.items()}
    return report


def rerun(previous, current):
    count = 0
    maxima = np.zeros(3)
    for w in range(8):
        old = previous.parent / f"{previous.name}-{w}"
        new = current.parent / f"{current.name}-{w}"
        for record in sorted(old.glob("*/result.json")):
            row = read(record)
            same = read(new / record.parent.name / "result.json")
            if not all(same[k] == row[k] for k in ("number", "branch", "pair", "frames")):
                raise ValueError("Different input after recovery")
            files = [folder / record.parent.name / "observed.npz" for folder in (old, new)]
            if any(digest(q) != r["arrays"] for q, r in zip(files, (row, same), strict=True)):
                raise ValueError("Changed result")
            with np.load(files[0]) as a, np.load(files[1]) as b:
                maxima = np.maximum(
                    maxima, [float(np.max(abs(a[k] - b[k]))) for k in ("x", "energy", "force")]
                )
            count += 1
    if count != 926 or not (maxima <= [1e-10, 1e-5, 1e-4]).all():
        raise ValueError(("Different observations", count, maxima))
    return dict(n=count, maxima=maxima.tolist())


def projected(current):
    n = 0
    molecules = set()
    errors = {"model_energy": 0.0, "net": 0.0, "torque": 0.0}
    largest = 0.0
    for w in range(8):
        base = current.parent / f"{current.name}-{w}"
        for rec in sorted(base.glob("*r2-*/result.json")):
            header = read(rec)
            folder = rec.parent / "first"
            info = read(folder / "inference.json", header["first"])
            deck = read(folder / "deck.json", info["deck"])
            params = read(folder / "parameters.json", deck["parameters"])
            for item in params["molecules"].values():
                for f in item["frames"]:
                    if "projection" not in f:
                        continue
                    n += 1
                    molecules.add(item["smiles"])
                    value = f["projection"]["quadrupole_error"]
                    if not 0 <= value <= 1e-7:
                        raise ValueError("Excessive projection")
                    largest = max(largest, value)
                    for k in errors:
                        errors[k] = max(errors[k], header["maximum"][k])
    if molecules != {"[O:1]=[C:2]=[O:3]", "[S:1]=[C:2]=[S:3]"}:
        raise ValueError("Unexpected axial projection")
    return dict(occurrences=n, smiles=sorted(molecules), tensor=largest, maximum=errors)


def run(root, base, trial, current, previous, stamp):
    rows, values = data.inputs(base)
    index = read(root / "evidence/verified.json", stamp)
    md = read(trial / "index.json", TRIAL_MD)
    if (
        index["snapshots"] != 18432
        or index["numbers"] != list(range(512))
        or not index["passed"]
        or index["source"] != md["source"]
        or index["source"]["recovery"] != data.RECOVERY
        or digest(root / "records/native.npz") != index["arrays"]
        or [digest(current.parent / f"{current.name}-{i}" / "index.json") for i in range(8)]
        != index["shards"]
    ):
        raise ValueError("Incomplete or altered audit")
    with np.load(root / "records/native.npz", allow_pickle=False) as z:
        report = panel(rows, dict(z), values)
    out = root / "records/metrics.csv"
    with out.open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(
            [
                "measure",
                "group",
                "model",
                "pairs",
                "frames",
                "mean_pair_mae",
                "mean_pair_rmse",
                "p95",
                "maximum",
            ]
        )
        for field, groups in report.items():
            for group, v in groups.items():
                for name, m in v["metrics"].items():
                    w.writerow(
                        [
                            field,
                            group,
                            name,
                            v["pairs"],
                            v["rows"],
                            m["pair_mae"],
                            m["mean_pair_rmse"],
                            m["p95"],
                            m["maximum"],
                        ]
                    )
    print(
        save(
            root / "evidence/results.json",
            dict(
                audit=stamp,
                md=TRIAL_MD,
                baseline=data.OLD,
                repeat=rerun(previous, current),
                projected=projected(current),
                results=report,
                seed=SEED,
                replicates=RESAMPLES,
                metrics=digest(out),
                script=digest(Path(__file__)),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "trial", "current", "previous"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    run(**vars(p.parse_args()))
