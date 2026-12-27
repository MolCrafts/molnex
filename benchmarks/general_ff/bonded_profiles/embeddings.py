"""One frozen prior pass. Cache q and two graph states temporarily for CPU calibration."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from bonded_profiles import charges, targets
from chemistry import mapped_mol
from field_response.common import digest, read, require, save


def cache(root, base, weights):
    torch.set_num_threads(1)
    net = charges.load(weights)
    for split in ("fit", "dev"):
        start = perf_counter()
        rows = targets.roster(root, split)
        count = sum(len(r["z"]) for r in rows)
        series = (charges.topology(mapped_mol(r["smiles"])) for r in rows)
        path = base / split / "states.npy"
        require(not path.exists(), "Existing scratch file")
        i = 0
        worst = 0
        for idx, (r, y) in enumerate(
            zip(rows, charges.encode(net, series, capacity=1024), strict=True)
        ):
            require(len(y) == len(r["z"]), "Graph offsets")
            if not i:
                dst = np.lib.format.open_memmap(
                    path, mode="w+", dtype="f8", shape=(count, y.shape[1])
                )
            worst = max(worst, abs(y[:, 0].sum()))
            dst[i : i + len(y)] = y
            i += len(y)
            if not idx % 1024:
                print(split, idx, i, y.shape, round(perf_counter() - start, 2))
        dst.flush()
        require(i == count and abs(dst[:, 0]).max() < 3 and worst < 1e-10, "Unphysical charge")
        token = save(
            root / "records" / (split + "-states.json"),
            dict(
                census=targets.CENSUS,
                net=charges.INDEX,
                charge_source=digest(charges.__file__),
                program=digest(__file__),
                arrays=digest(path),
                shape=dst.shape,
                charge_max=float(abs(dst[:, 0]).max()),
                net_error=float(worst),
                seconds=perf_counter() - start,
            ),
        )
        print(split, dst.shape, token)


def load(root, base, split):
    path = base / split / "states.npy"
    r = read(root / "records" / (split + "-states.json"))
    require(
        r["program"] == digest(__file__)
        and r["arrays"] == digest(path)
        and r["census"] == targets.CENSUS
        and r["net"] == charges.INDEX
        and r["charge_source"] == digest(charges.__file__),
        "States changed",
    )
    return np.load(path, mmap_mode="r", allow_pickle=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "base", "weights"):
        p.add_argument(name, type=Path)
    cache(**vars(p.parse_args()))
