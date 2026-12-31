"""Run each isolated finite input in the official LAMMPS and audit the forces."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_angle_release
from native_rank import validation as atom
from native_short_range import frames
from nonbonded.identity import digest, read, save
from rank_cluster import validation as cluster


def verify(source, token, binary, dest):
    torch.set_num_threads(1)
    if digest(binary) != "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910":
        raise ValueError("Unexpected engine")
    index = read(source / "index.json", token)
    dest.mkdir()
    records = {}
    for key, info in index["records"].items():
        if info["target"] != "cluster" and key != "cloud-energy":
            continue
        src = source / key / "isolated"
        if info["outputs"] != {p.name: digest(p) for p in src.iterdir()}:
            raise ValueError("Modified CLI output")
        deck = read(src / "deck.json")
        params = read(src / "parameters.json", deck["parameters"])
        steps = deck["steps"]
        if deck["network_calls_per_step"] or steps not in (0, 128):
            raise ValueError("Unexpected native settings")
        work = dest / key
        log, outputs = native_angle_release.engine_case(binary, src, work, deck["files"], steps + 1)
        x, f, t = frames(work / "frames.dump", log, len(params["initial"]), steps, deck["amoeba"])
        np.testing.assert_allclose(x[0], params["initial"], atol=1e-10, rtol=0)
        oracle = cluster if info["target"] == "cluster" else atom
        result = oracle.compare(params, x, f, t, steps)
        if result["checked"] != steps // 8 + 1 or not np.isfinite(t).all():
            raise ValueError("Incomplete trajectory")
        records[key] = dict(report=result, checksums=outputs)
        print(key, result["maximum"]["energy"], result["maximum"]["force"])
    if len(records) != 5:
        raise ValueError("Missing tests")
    print(
        save(
            dest / "index.json",
            dict(
                check=token, driver=digest(Path(__file__)), engine=digest(binary), records=records
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("token")
    p.add_argument("binary", type=Path)
    p.add_argument("dest", type=Path)
    verify(**vars(p.parse_args()))
