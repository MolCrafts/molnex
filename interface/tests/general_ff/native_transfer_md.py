"""Check full and system-specific weights on the same rigid-cluster LAMMPS input."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

import native_angle_release
import native_transfer_panel
from cluster_transfer import data
from native_short_range import frames
from nonbonded.identity import digest, read, save
from rank_cluster import export, panel, validation


def check(weights, dest, binary, branch):
    req = dict(**data.setting(branch), steps=128, molecules=panel.sample())
    source = dest / "input"
    record = export.execute(weights, req, source)
    if record["elements"] != [1, 6, 8] or record["graphs"] != 2 or record["graph_calls_per_step"]:
        raise ValueError("Unexpected graph accounting")
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        subset = Path(temp) / "weights"
        target = Path(temp) / "sub"
        small = export.execute(weights, req, subset, slice_only=True)
        if small != export.execute(weights, req) or set(small["files"]) != set(record["files"]):
            raise ValueError("Incorrect plan")
        again = export.execute(subset, req, target)
        if again != record or {p.name: digest(p) for p in target.iterdir()} != {
            p.name: digest(p) for p in source.iterdir()
        }:
            raise ValueError("Sliced weights changed the native input")
        other = dict(req, polarization=not req["polarization"])
        try:
            export.execute(subset, other, Path(temp) / "unsupported")
        except (FileNotFoundError, ValueError):
            pass
        else:
            raise ValueError("Missing readout was silently restored")
    deck = read(source / "deck.json", record["deck"])
    params = read(source / "parameters.json", deck["parameters"])
    text, outputs = native_angle_release.engine_case(
        binary, source, dest / "engine", deck["files"], 129
    )
    x, f, t = frames(dest / "engine/frames.dump", text, len(params["initial"]), 128, deck["amoeba"])
    np.testing.assert_allclose(x[0], params["initial"], atol=1e-10, rtol=0)
    checks = validation.compare(params, x, f, t, 128)
    if checks["checked"] != 17 or not np.isfinite(t).all():
        raise ValueError("Incomplete native trajectory")
    np.savez_compressed(dest / "trace.npz", x=x, f=f, thermo=t)
    return dict(
        inference=digest(source / "inference.json"),
        outputs=outputs,
        trace=digest(dest / "trace.npz"),
        checks=checks,
        retained=record["retained_r1_parameters"],
        files=record["files"],
        drift=float(np.abs(t[:, 6] - t[0, 6]).max()),
        start=float(t[0, 1]),
        end=float(t[-1, 1]),
    )


def run(a):
    if digest(a.root / "evidence/protocol.md") != data.SPEC or digest(a.binary) != data.ENGINE:
        raise ValueError("Wrong protocol or binary")
    torch.set_num_threads(1)
    a.dest.mkdir()
    records = {}
    for b in data.BRANCHES:
        r = check(a.weights, a.dest / b, a.binary, b)
        print(b, r["drift"], r["checks"]["maximum"]["force"], flush=True)
        records[b] = r
    print(
        save(
            a.dest / "index.json",
            dict(
                spec=data.SPEC,
                engine=data.ENGINE,
                records=records,
                runner=digest(Path(__file__)),
                source=native_transfer_panel.source(),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "weights", "binary", "dest"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
