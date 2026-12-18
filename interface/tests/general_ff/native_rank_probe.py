"""Run native LAMMPS, reload text input and collect independent atom snapshots."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from native_rank import export, selection
from native_release.examples import casebook
from native_shef import SERIAL
from native_short_range import frames
from native_switches import run_engine
from nonbonded.identity import digest, read, save


def engine(src, record, binary, sha, lib=""):
    report = read(src / "inference.json", sha)
    spec = read(src / "deck.json", report["deck"])
    params = read(src / "parameters.json", spec["parameters"])
    req = read(src / "request.json", report["request"])
    files = spec["files"]
    if (
        report["spec"] != selection.SPEC
        or report["settings"] != selection.flags(req)
        or report["graph_calls_per_step"]
        or spec["network_calls_per_step"]
        or spec["steps"] != req["steps"]
        or spec["amoeba"] != export.use_amoeba(req)
        or report["base"] != selection.R1
        or any(digest(src / k) != v for k, v in files.items())
    ):
        raise ValueError("Mismatched input")
    record.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        try:
            text = run_engine(src, folder, list(files), binary, lib)
        finally:
            for name in ("log.lammps", "frames.dump"):
                if (folder / name).exists():
                    shutil.copyfile(folder / name, record / name)
    xyz, force, values = frames(
        record / "frames.dump", text, len(params["initial"]), spec["steps"], spec["amoeba"]
    )
    np.testing.assert_allclose(xyz[0], params["initial"], rtol=0, atol=1e-10)
    print(src.name, values[0].tolist(), values[-1, 1], "frames", len(xyz), flush=True)
    return params, xyz, force, values


def run(a):
    if digest(a.binary) != SERIAL or digest(a.root / "evidence/protocol.md") != selection.SPEC:
        raise ValueError("Invalid protocol")
    torch.set_num_threads(1)
    probes = [
        (2, True, True, "27A"),
        (2, True, False, "27A"),
        (1, False, False, "off"),
        (2, False, True, "off"),
        (0, True, False, "off"),
        (0, False, False, "off"),
    ]
    records = {}
    for i, (rank, cp, pol, form) in enumerate(probes):
        molecules = casebook()["ionic-static"]["molecules"]
        req = dict(
            permanent_rank=rank,
            penetration=cp,
            polarization=pol,
            short_range=form,
            molecules=molecules,
            steps=128 if form == "27A" else 0,
        )
        name = f"trial{i}"
        deck = a.root / "examples" / a.tag / name
        export.execute(a.weights, req, deck)
        sha = digest(deck / "inference.json")
        record = a.root / "trial" / a.tag / name
        try:
            engine(deck, record, a.binary, sha)
        except (ValueError, AssertionError) as exc:
            records[name] = dict(passed=False, why=str(exc)[-700:])
            print("failed", name, records[name]["why"], flush=True)
        else:
            records[name] = dict(
                passed=True,
                source=sha,
                log=digest(record / "log.lammps"),
                snapshot=digest(record / "frames.dump"),
            )
    print(save(a.root / "records" / (a.tag + ".json"), records))
    if not all(v["passed"] for v in records.values()):
        raise ValueError("Probe failure")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "binary"):
        p.add_argument(name, type=Path)
    p.add_argument("tag")
    run(p.parse_args())
