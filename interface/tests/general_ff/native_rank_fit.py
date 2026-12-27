"""Cross-check the fixed rank-two part of the 60A warm start in LAMMPS via MolPy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_transfer_panel as panel
from cluster_transfer import data as previous
from native_rank import selection
from nonbonded.identity import digest, read, save
from rank_fit import data


def run(a):
    data.verify(a.root)
    if digest(a.binary) != previous.ENGINE:
        raise ValueError("Mismatch with the original 56 executable")
    torch.set_num_threads(1)
    rows = data.development(a.base)
    nums = data.pilot(rows)
    for i in nums:
        if rows[i]["farthest"] >= 14:
            rows[i]["profile"] = "gas16"
    elements = sorted(
        {z for i in nums for s in rows[i]["molecules"] for z in selection.parse(s)["z"]}
    )
    records = {}
    for branch in ("s27r2", "p27r2"):
        info = selection.plan(a.weights, previous.setting(branch), elements)
        model = selection.load(a.weights, info)
        for k in nums:
            tag = f"{branch}-{k:04d}"
            folder = a.dest / tag
            records[tag] = panel.measure(a, rows[k], branch, folder, model, info, {}, repeat=True)
            print(tag, records[tag]["maximum"]["force"], flush=True)
        del model
    print(
        save(
            a.dest / "checks.json",
            dict(
                records=records,
                numbers=nums,
                engine=previous.ENGINE,
                protocol=data.PROTOCOL,
                reader=panel.source(),
                source=digest(Path(__file__)),
            ),
        )
    )


def compare(a):
    data.verify(a.root)
    index = read(a.dest / "checks.json", a.compare)
    rows = data.development(a.base)
    nums = data.pilot(rows)
    if (
        index["source"] != digest(Path(__file__))
        or index["reader"] != panel.source()
        or index["numbers"] != nums
        or index["protocol"] != data.PROTOCOL
        or index["engine"] != previous.ENGINE
        or previous.ENGINE != digest(a.binary)
    ):
        raise ValueError("Stale native validation")
    init = read(a.root / "evidence/initial.json")
    path = a.root / "evidence/initial.npz"
    if init["arrays"] != digest(path) or init["inputs"] != digest(a.root / "cache/fitting.json"):
        raise ValueError("Unverified step zero")
    result = {}
    with np.load(path, allow_pickle=False) as src:
        for tag, m in (("s27r2", "static"), ("p27r2", "mutual")):
            energy = src[m][src["domain"]]
            force = src["f_" + m][src["domain"]]
            errors = [0.0, 0.0]
            if energy.shape != (1536,) or force.shape != (1536, 3):
                raise ValueError("Incomplete force coverage")
            for j in nums:
                k = f"{tag}-{j:04d}"
                key = index["records"][k]
                path = a.dest / k / "observed.npz"
                if (
                    digest(path) != key["arrays"]
                    or key["pair"] != rows[j]["pair"]
                    or key["branch"] != tag
                    or key["number"] != j
                    or init["records"][-512 + j] != key["pair"]
                ):
                    raise ValueError("Changed geometry or branch")
                sl = slice(j * 3, j * 3 + 3)
                with np.load(path, allow_pickle=False) as out:
                    np.testing.assert_allclose(rows[j]["x"], out["x"], atol=1.0e-10, rtol=0)
                    errors = np.maximum(
                        errors,
                        [
                            np.max(abs(out["energy"] - energy[sl])),
                            np.max(abs(out["translation"] - force[sl])),
                        ],
                    )
            if not (errors <= [1.0e-5, 1.0e-4]).all():
                raise ValueError((tag, errors))
            result[m] = errors.tolist()
    print(
        result,
        save(
            a.root / "evidence/native.json",
            dict(
                index=a.compare,
                errors=result,
                step0=digest(a.root / "evidence/initial.json"),
                protocol=data.PROTOCOL,
                tables=2 * len(nums),
                frames=6 * len(nums),
                source=digest(Path(__file__)),
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "weights", "binary", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--compare")
    args = p.parse_args()
    (compare if args.compare else run)(args)
