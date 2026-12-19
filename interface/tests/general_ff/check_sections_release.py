"""Check the released converter in isolation and reproduce all three native trajectories."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import native_sections_bench as engine
from native_sections.package import FIXTURES, PARENT
from nonbonded.identity import digest, read, save


def run(a):
    if len(a.stamp) != 64 or digest(a.archive) != a.stamp or digest(a.lmp) != engine.ENGINE:
        raise ValueError("Incorrect archive or LAMMPS")
    dest = a.work / "package"
    archive = read(a.root / "records/cases.json", PARENT)
    dest.mkdir(parents=True)
    with ZipFile(a.archive) as zipfile:
        if any(Path(v).is_absolute() or ".." in Path(v).parts for v in zipfile.namelist()):
            raise ValueError("Invalid path")
        zipfile.extractall(dest)
    paths = set()
    for line in (dest / "SHA256SUMS").read_text().splitlines():
        stamp, file = line.split("  ")
        if digest(dest / file) != stamp or file in paths:
            raise ValueError("Corrupt archive")
        paths.add(file)
    if paths | {"SHA256SUMS"} != {
        f.relative_to(dest).as_posix() for f in dest.rglob("*") if f.is_file()
    }:
        raise ValueError("Unexpected files")
    summary = {}
    for tag in FIXTURES:
        source = dest / "examples" / tag
        target = a.work / (tag + "-compiled")
        cmd = [sys.executable, "-I", "-S", str(dest / "tables.py"), str(source), str(target)]
        subprocess.run(cmd, check=True)
        subprocess.run([*cmd, "--mode", "verify"], check=True)
        original = read(source / "deck.json")
        transformed = read(target / "sections.json")
        prior = read(a.root / "cases" / (tag + ".json"), archive["cases"][tag])
        if digest(source / "deck.json") != prior["parent"]:
            raise ValueError("Wrong input")
        one, v = engine.native(a, source, a.work / (tag + "-original"), original)
        two, w = engine.native(a, target, a.work / (tag + "-both"), transformed)
        if one["dump"] != two["dump"] or any(one["dump"] != r["dump"] for r in prior["entries"]):
            raise ValueError("Different coordinates or forces")
        np.testing.assert_array_equal(v, w)
        summary[tag] = dict(original=one, compiled=two, thermal=0.0, steps=original["steps"])
        print(tag, one["frames"], one["dump"], flush=True)
    print(
        save(
            a.root / "records/release.json",
            dict(
                stamp=a.stamp, cases=summary, engine=engine.ENGINE, program=digest(Path(__file__))
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "archive", "lmp"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    run(p.parse_args())
