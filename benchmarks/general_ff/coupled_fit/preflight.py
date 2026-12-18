"""Reconstruct and compare all paired inputs after the CPU fit, before calibration."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from coupled_fit import cache, fields, kernel
from fixed_fit import stage
from fixed_fit.contract import digest, files, read, require, save
from medium_fit import preflight as paired


def audit(root, previous, large, contacts, static, stamp):
    torch.set_num_threads(1)
    path = root / "evidence/task.json"
    task = read(path)
    meta = read(root / "cache/fitting.json", stamp)
    code = Path(__file__).resolve().parents[1]
    require(
        len(stamp) == 64
        and task["inputs"] == stamp
        and task["module"] == "coupled_fit"
        and task["name"] == kernel.NAME
        and task["protocol"] == fields.SPEC
        and task["stage"] == digest(Path(stage.__file__))
        and task["files"] == files(root / "src")
        and all(digest(code / k) == v for k, v in task["files"].items()),
        "Unregistered trainer",
    )
    expected, arrays = cache.inputs(
        root,
        previous,
        large,
        contacts,
        static,
        meta["compare"],
        meta["static"]["weights"],
        meta["joint"],
        meta["native"],
    )
    p = root / "cache/fitting.npz"
    require(
        meta == dict(expected, arrays=digest(p)), "Changed control, calibration, labels or readouts"
    )
    with np.load(p, allow_pickle=False) as f:
        require(set(arrays) == set(f), "Different columns")
        for k in arrays:
            paired.same(k, arrays[k], f[k])
    return dict(
        inputs=stamp,
        task=digest(path),
        protocol=fields.SPEC,
        program=digest(Path(__file__)),
        compare=meta["compare"],
        static=meta["static"],
        native=meta["native"],
        checks=meta["checks"],
        labels=meta["labels"],
        reference=meta["reference"],
        parent=meta["parent"],
        joint=meta["joint"],
    )


def verify(root, previous, large, contacts, static, stamp):
    proof = audit(root, previous, large, contacts, static, stamp)
    return paired.cpu(root, proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in cache.ARGS:
        p.add_argument(name, type=Path)
    p.add_argument("stamp")
    a = p.parse_args()
    proof = verify(**vars(a))
    print(save(a.root / "evidence/readiness.json", proof))
    print(proof)
