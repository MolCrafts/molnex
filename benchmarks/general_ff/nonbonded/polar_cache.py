"""Fixed, off-line induced energies on the fitting/development side only."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nonbonded.baseline import tables
from nonbonded.identity import digest, read, save
from nonbonded.induction import ORIGIN, PROFILES, solve
from nonbonded.sources import PRIMARY, groups

BASE = "27eb650e0038a191d57a91a84ae9f065abd9505d645707b5329118bcfb9ddd68"


def case(job):
    a, b, x = job
    return {p: solve(a, b, x, p, True) for p in PROFILES}


def tasks(root, base):
    j = 0
    tbl = tables(root)
    for r, x, _ in groups(root, "des", choose=PRIMARY):
        l, u = r["left"], r["right"]
        if l not in tbl or u not in tbl:
            continue
        if r != base["pairs"][j]:
            raise ValueError("Order changed")
        j += 1
        yield tbl[l], tbl[u], x
    if j != len(base["pairs"]):
        raise ValueError("Dropped frames")


def run(root, alpha, jobs):
    if digest(alpha) != ORIGIN:
        raise ValueError(alpha)
    import torch

    st = torch.load(alpha, map_location="cpu", weights_only=True)
    vals = 0.03 + 3.97 * torch.sigmoid(st["weights"]["bias"])
    np.testing.assert_allclose(
        vals.numpy(), [PROFILES["element"][z] for z in (1, 6, 7, 8, 16, 17)], rtol=1e-14, atol=0
    )
    start = time.monotonic()
    meta = read(root / "records/baseline.json", BASE)
    path = root / "records/baseline.npz"
    if digest(path) != meta["arrays"]:
        raise ValueError("Baseline")
    with np.load(path) as f:
        labels = {
            k: f[k]
            for k in (
                "ind",
                "dev",
                "sapt_valid",
                "ions",
                "mono",
                "ex",
                "disp",
                "cp",
                "total",
                "nearest",
            )
        }
    blocks = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, output in enumerate(pool.map(case, tasks(root, meta), chunksize=12), 1):
            blocks.append(output)
            if not i % 400:
                print(i, round(time.monotonic() - start, 1), flush=True)
    result = {k: np.concatenate([v[k] for v in blocks]) for k in PROFILES}
    if any(v.shape != (len(labels["ind"]), 5) for v in result.values()):
        raise ValueError("Incomplete results")
    target = root / "records/induction.npz"
    np.savez(target, **result)
    for k, y in result.items():
        print(k, "pivot residual", y[:, 3].min(), y[:, 4].max())
        good = ~labels["dev"] & labels["sapt_valid"] & ~labels["mono"]
        for name, s in (
            ("all", good),
            ("ions", good & (labels["ions"] > 0)),
            ("normal", good & (labels["nearest"] >= 2.0)),
        ):
            for ref, target_energy in (
                ("ind", labels["ind"]),
                ("residual", labels["total"] - labels["cp"] - labels["ex"] - labels["disp"]),
            ):
                d = np.column_stack((np.zeros(s.sum()), y[s, :3])) - target_energy[s, None]
                print(k, name, ref, len(d), np.mean(abs(d), axis=0).round(5).tolist())
    print(
        save(
            target.with_suffix(".json"),
            dict(
                arrays=digest(target),
                program=digest(Path(__file__).with_name("induction.py")),
                baseline=BASE,
                source=ORIGIN,
                profiles=PROFILES,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("alpha", type=Path)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    run(a.root, a.alpha, a.workers)
