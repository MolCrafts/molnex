"""Verify candidate choice against every recorded step before using the readouts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save

OPTIONS = ("static", "mutual")


def choose(root):
    src = root / "results"
    selected = read(src / "selected.json")
    history = read(src / "history.json", selected["history"])
    key = read(root / "evidence/approval.json")["key"]
    reports = history["history"]
    if (
        selected["key"] != key
        or history["key"] != key
        or [r["step"] for r in reports] != list(range(128, 4097, 128))
    ):
        raise ValueError("Incomplete experiment")
    result = {}
    for name in OPTIONS:
        item = selected["candidates"][name]
        best = min(reports, key=lambda r: r["validation"][name]["score"])
        valid = best["validation"][name]
        if (
            item["step"] != best["step"]
            or item["score"] != valid["score"]
            or valid["score"] != valid["mae"] + 0.5 * valid["rmse"]
        ):
            raise ValueError("Different selection")
        weights = np.asarray(item["weights"])
        if weights.shape != (64, 4) or not np.isfinite(weights).all():
            raise ValueError("Bad coefficients")
        result[name] = dict(**item, metrics=valid)
    return result


def verify_weights(root, chosen):
    import torch

    path = root / "results"
    last = read(path / "latest.json")
    if last["step"] != 4096 or digest(path / last["file"]) != last["digest"]:
        raise ValueError("Bad last checkpoint")
    for i, name in enumerate(OPTIONS):
        v = chosen[name]
        state = torch.load(path / f"state-{v['step']}.pt", weights_only=True, map_location="cpu")
        if (
            state["step"] != v["step"]
            or state["key"] != read(root / "evidence/approval.json")["key"]
        ):
            raise ValueError("Bad checkpoint")
        np.testing.assert_array_equal(v["weights"], state["state"][0][:, i, :].numpy())


def replay_dev(root, chosen):
    from nonbonded.packing import Samples

    data = Samples(root, "cpu")
    a = data.arr
    ids = data.dev
    lengths = a["n"][ids]
    starts = data.starts[ids]
    offset = np.cumsum(lengths, dtype=np.int64) - lengths
    idx = np.arange(lengths.astype(np.int64).sum()) + np.repeat(starts - offset, lengths)
    groups = a["pair"][ids]
    d = a["r"][idx]
    counts = np.bincount(groups)
    seen = counts > 0
    results = {}
    for name, v in chosen.items():
        sites = a["prior"] * np.exp(np.tanh(a["features"] @ np.asarray(v["weights"])) * a["limits"])
        ai, bi, ci, di = sites[a["l"][idx]].T
        aj, bj, cj, dj = sites[a["u"][idx]].T
        arg = d * np.sqrt(bi * bj)
        short = ai * aj * (1.0 + arg + arg * arg / 3.0) * np.exp(-arg) - ci * cj / (
            d**6 + (di + dj) ** 6
        )
        residual = np.add.reduceat(short, offset) + a["cp"][ids] - a["y"][ids]
        if name == "mutual":
            residual += a["pol"][ids]
        mae = np.bincount(groups, abs(residual))[seen] / counts[seen]
        rmse = np.sqrt(np.bincount(groups, residual**2)[seen] / counts[seen])
        results[name] = dict(
            mae=float(mae.mean()),
            rmse=float(rmse.mean()),
            pooled_mae=float(abs(residual).mean()),
            pooled_max=float(abs(residual).max()),
            p95=float(np.percentile(abs(residual), 95)),
        )
        for k, val in results[name].items():
            np.testing.assert_allclose(val, v["metrics"][k], rtol=0, atol=1.0e-9)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    chosen = choose(a.root)
    verify_weights(a.root, chosen)
    results = replay_dev(a.root, chosen)
    print(results)
    print(
        save(
            a.root / "results/replay.json",
            dict(
                dev=results,
                selection=digest(a.root / "results/selected.json"),
                program=digest(Path(__file__)),
            ),
        )
    )
