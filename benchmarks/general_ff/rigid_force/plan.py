"""Bind a calibrated and explicitly budgeted gradient job to the 27 labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rigid_force.references import certify, digest, ordered, pilot_ids, poses, read, settings, write


def plan(base, root, stamp, protocol, fit):
    status = read(root / "evidence/speed.json", stamp)
    gpu, checks = certify(root, status["pilot"])
    keys = settings(base, status["qm"])
    rows = poses(base)["records"]
    folder = root / "src/rigid_force"
    if (
        len(protocol) != 64
        or digest(root / "evidence/labels.md") != protocol
        or status["validation"] != checks
        or status["code"] != digest(folder / "electronic.py")
        or keys["status"] != gpu["provenance"]
        or status["panels"] != pilot_ids(rows)
        or [t["workers"] for t in status["trials"]] != [1, 2]
    ):
        raise ValueError("Different job profile")
    rates = []
    for trial in status["trials"]:
        if (
            trial["count"] != 24
            or trial["peak"] * trial["workers"] > 60 * 2**30
            or trial["repeat"] > 1.0e-4
            or trial["net"] > 0.002
            or trial["energy"] > 0.001
            or [r["index"] for r in trial["rows"]] != status["panels"]
            or not np.isclose(trial["frames_s"] * trial["seconds"], 24, atol=1.0e-10, rtol=0)
        ):
            raise ValueError("Unverified trial")
        rates.append(trial["frames_s"])
    j = int(rates[1] > rates[0] * 1.03)
    counts = dict(confirm=512, dev=512, fit=fit)
    info = dict(
        gpu=status["pilot"],
        speed=stamp,
        protocol=protocol,
        qm=status["qm"],
        counts=counts,
        limits=dict(energy=0.001, net=0.002),
        workers=j + 1,
        seconds=3 * sum(counts.values()) / rates[j],
        labeler=digest(folder / "labels.py"),
        references=digest(folder / "references.py"),
        indices={k: ordered(rows, k, n) for k, n in counts.items()},
    )
    print("workers", j + 1, "seconds", info["seconds"], "counts", counts, flush=True)
    print(write(root / "evidence/label-plan.json", info))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    p.add_argument("protocol")
    p.add_argument("fit", type=int, choices=(512, 1024, 1536, 2048, 2560, 3072, 3584, 4096))
    plan(**vars(p.parse_args()))
