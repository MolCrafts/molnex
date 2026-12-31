"""Call LAMMPS rerun on rigid snapshots, with no integration or network in the loop."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from native_scans import table
from native_shef import SERIAL
from native_short_range import frames
from native_switches import run_engine
from nonbonded.identity import digest, read
from rank_cluster import export


def run(path, program, sha):
    src = path / "scan"
    dest = path / "engine"
    plan = read(src / "scan.json", sha)
    if (
        digest(program) != SERIAL
        or plan["spec"] != table.SPEC
        or plan["network_calls_per_frame"]
        or any(digest(src / k) != h for k, h in plan["files"].items())
    ):
        raise ValueError("Incorrect scan or engine")
    dest.mkdir()
    text = run_engine(src, dest, list(plan["files"]), program, "")
    return reload(path, plan, text)


def reload(path, plan, text):
    root = path / "first"
    info = read(root / "inference.json", plan["source"])
    deck = read(root / "deck.json", info["deck"])
    params = read(root / "parameters.json", deck["parameters"])
    if params["interaction"] != plan["interaction"]:
        raise ValueError("Changed energy zero")
    lines = text.splitlines()
    (i,) = [
        j
        for j, s in enumerate(lines)
        if s.startswith("   Step") and s.split()[-1] == "v_interaction"
    ]
    n = plan["frames"]
    a = np.loadtxt(lines[i + 1 : i + 1 + n], ndmin=2)
    energy = a[:, -1]
    np.testing.assert_allclose(
        energy, a[:, 1] - plan["interaction"]["reference_pe"], atol=1e-10, rtol=0
    )
    slim = (
        lines[:i]
        + [lines[i].rsplit(None, 1)[0]]
        + [s.rsplit(None, 1)[0] for s in lines[i + 1 : i + 1 + n]]
        + lines[i + 1 + n :]
    )
    x, f, t = frames(
        path / "engine/frames.dump", "\n".join(slim), len(params["initial"]), n - 1, plan["amoeba"]
    )
    return params, x, f, t, energy


def probe(root, folder, weights, binary, mode):
    if digest(binary) != SERIAL:
        raise ValueError("Unexpected engine")
    torch.set_num_threads(1)
    book = read(root / "records/design.json", table.DESIGN)
    (r,) = [
        v for v in book["records"] if v["key"] == "Br1-p1" and v["pilot"] and v["role"] == "fit"
    ]
    req = table.request(book, r, mode, 0)
    xyz = np.array([p["x"] for p in r["poses"]])
    folder.mkdir()
    export.execute(weights, req, folder / "first")
    h = table.prepare(folder / "first", folder / "scan", xyz)
    params, x, f, t, energy = run(folder, binary, h)
    np.testing.assert_allclose(x, xyz, rtol=0, atol=1.0e-10)
    print(params["settings"], energy.tolist(), float(abs(f).max()), t.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "weights", "binary"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=table.MODES)
    probe(**vars(p.parse_args()))
