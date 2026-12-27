"""Replay the isolated S0 water and mixture tables with LAMMPS and direct Ewald sums."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import torch

from native_shef import SERIAL
from native_switches import run_engine
from native_table_molecular import assess
from nonbonded.identity import digest, read, save


def verify(source, binary, token, dest):
    torch.set_num_threads(1)
    if digest(binary) != SERIAL:
        raise ValueError("Unexpected engine")
    index = read(source / "index.json", token)
    dest.mkdir()
    records = {}
    for case in ("water", "box"):
        key = case + "-30A-static"
        original = source / key / "isolated"
        info = index["records"][key]
        if info["outputs"] != {p.name: digest(p) for p in original.iterdir()}:
            raise ValueError("Changed CLI output")
        spec = read(original / "deck.json")
        if spec["steps"] != 16 or spec["solver"] != "ewald":
            raise ValueError("Expected the 16-step Ewald fixture")
        folder = dest / case / "input"
        shutil.copytree(original, folder)
        with tempfile.TemporaryDirectory() as tmp:
            log = run_engine(folder, Path(tmp), spec["files"], binary, "")
            report, _ = assess(folder, Path(tmp), log)
            if not report["passed"] or report["independent"]["total_checks"] != 9:
                raise ValueError("Ewald check failed")
            (dest / case / "reference.log").write_text(log)
            (folder / "audit.npz").replace(dest / case / "audit.npz")
        records[key] = report
    print(
        save(
            dest / "index.json",
            dict(check=token, driver=digest(Path(__file__)), engine=SERIAL, records=records),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("token")
    p.add_argument("dest", type=Path)
    verify(**vars(p.parse_args()))
