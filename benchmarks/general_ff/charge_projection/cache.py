"""Cache calibration sufficient statistics and development observations only. No test labels."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from charge_projection import bridge, population, preflight, transfer
from charge_projection import operators as op
from field_response.common import require
from nonbonded.identity import digest, read, save

PILOT = "027c19a69e0951d34886fb9bb85ed10ab2bb4ca95982238bd1fab49318eccc58"
CENSUS = "db4f4519c75200d5746378a138859c3fb8b6d39a97b3f9513a3231bc8ef8c7b4"
DATA = "c4ded3efcc0b1d3e644189ae59a0110b6daec7309052b09ecff56aad422e335a"


def data(root):
    d = root / "records"
    h = read(d / "pilot.json", PILOT)
    info = read(d / "calibration.json", DATA)
    p = d / "calibration.npz"
    require(
        h["spec"] == population.SPEC == digest(root / "evidence/spec.md")
        and h["program"] == digest(preflight.__file__)
        and h["features"] == digest(bridge.__file__)
        and h["operators"] == digest(op.__file__)
        and h["transfer"] == digest(transfer.__file__)
        and info["program"] == digest(population.__file__)
        and info["roster"] == CENSUS == digest(d / "roster.json")
        and info["arrays"] == digest(p)
        and info["kind"] == "calibration"
        and h["graphs"] == 36
        and h["peak_pack"] < 1e-9
        and h["torch"] == str(torch.__version__)
        and h["numpy"] == np.__version__
        and torch.get_num_threads() == 1,
        "Preflight mismatch",
    )
    return info["graphs"], p


def poses(r, coords, target):
    n, j, k, i = len(r["z"]), r["offset"], r["frames"], r["start"]
    return coords[j : j + n * k].reshape(k, n, 3), target[i : i + k]


def fitting(r):
    if r["pool"] not in {"extra_fit", "old_fit", "extra_dev", "old_dev"}:
        raise ValueError("Not calibration")
    return r["pool"].endswith("_fit")


class Capture:
    def __init__(self, path, rows):
        n = sum(len(r["z"]) for r in rows)
        self.path = path
        self.design = np.lib.format.open_memmap(
            path.with_suffix(".npy"), mode="w+", dtype=np.float64, shape=(n, transfer.SIZE)
        )
        self.start = 0
        self.dev = []
        self.g = {k: np.zeros((transfer.SIZE + 1,) * 2) for k in op.WEIGHT}
        self.counts = Counter()

    def update(self, row, obs):
        n = len(obs.design)
        self.design[self.start : self.start + n] = obs.design
        self.start += n
        if fitting(row):
            key = row["net"]
            self.g[key] += op.measure(obs)
            self.counts[key] += 1
        else:
            self.dev.append(obs)

    def close(self):
        gram = sum(op.WEIGHT[k] * v / self.counts[k] for k, v in self.g.items())
        require(
            self.start == len(self.design)
            and np.isfinite(gram).all()
            and np.isfinite(self.design).all()
            and np.allclose(gram, gram.T, rtol=0, atol=1e-10),
            "Invalid design",
        )
        self.design.flush()
        p = self.path.with_suffix(".npz")
        np.savez(
            p,
            gram=gram,
            sens=np.concatenate([r.sens.ravel() for r in self.dev]),
            neutral=np.concatenate([r.neutral for r in self.dev]),
            target=np.concatenate([r.target for r in self.dev]),
            rot=np.concatenate([r.rot for r in self.dev]),
        )
        return dict(
            atoms=len(self.design),
            train={str(k): v for k, v in self.counts.items()},
            dev=len(self.dev),
            design=digest(self.path.with_suffix(".npy")),
            arrays=digest(p),
        )


@torch.inference_mode()
def run(a):
    rows, src = data(a.root)
    with np.load(src, allow_pickle=False) as f:
        x, y = f["coords"], f["dipoles"]
    dst = a.root / "cache"
    dst.mkdir()
    models = bridge.load(a)
    captured = {k: Capture(dst / k, rows) for k in transfer.BASES}
    order = []
    peek = []
    start = perf_counter()
    for i, states in bridge.sections(models, rows):
        r = rows[i]
        u, t = poses(r, x, y)
        for key, g in states.items():
            w = models[2][key]
            obs = op.make(g, w, u, t)
            if i % 512 == 0:
                peek.append(op.verify(obs, g, w, u, 135 + i))
            captured[key].update(r, obs)
        order.append(i)
        if i % 256 == 0:
            print(i, len(rows), round(perf_counter() - start, 2), flush=True)
    require(order == list(range(len(rows))) and len(rows) == 10872, "Calibration rows")
    results = {key: s.close() for key, s in captured.items()}
    print(results, flush=True)
    print(
        save(
            a.root / "records/cache.json",
            dict(
                spec=population.SPEC,
                data=DATA,
                pilot=PILOT,
                program=digest(__file__),
                arrays=results,
                checks={k: max(t[k] for t in peek) for k in peek[0]},
                seconds=perf_counter() - start,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "dev", "student", "compact"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
