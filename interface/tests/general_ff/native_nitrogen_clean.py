"""Replay the frozen frame suite in a clean source build through MolPy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_nitrogen_axis as audit
from field_response import common as c

REPLAY = "b86423966bad678c976e6303e2d5d6927995abe6a9bc5ee91da16c94b504020d"
WORK = "b21107e7d2abd2ef3a1eef0e9c11b0e70d12f0b0f31826d77fd61de9394d4f6f"
CLEAN = "fedec50e77b0a21254a768647df86c800ced1a57004a1c4922b2ad8cf75cee09"


def cases(base, work):
    records = c.read(base / "record.json", REPLAY)
    series = c.read(work / "record.json", WORK)
    c.require(
        len(records["results"]) == 336 and not records["partial"] and series["frames"] == 1510,
        "Partial suite",
    )
    for name, d in records["results"].items():
        yield base, name, d["inputs"], d["stamp"], 1
    for name, d in series["records"].items():
        ctrl = d["amplitude"]
        yield work, name, d["files"], d["proof"], d["n"] - int(ctrl is not None)
        if ctrl:
            v = ctrl["control"]
            yield work, name + "-control", v["files"], v["proof"], 1


def thermo(path):
    runs = audit.runner.mp.io.read_lammps_log(path).runs
    c.require(len(runs) == 1 and runs[0].thermo is not None, "Unexpected thermo")
    return np.asarray(runs[0].thermo.rows)


def run(a):
    torch.set_num_threads(1)
    audit.engine(a.build)
    expected = c.read(a.build / "build.json", audit.BUILD)["overlay"]
    exe = a.clean / "build/lmp"
    c.require(
        c.digest(exe) == CLEAN
        and all(c.digest(a.clean / "overlay" / k) == v for k, v in expected.items()),
        "Unrecognized fresh build",
    )
    a.dest.mkdir()
    records = {}
    for src, name, files, old, n in cases(a.replay, a.series):
        parent = src / name
        before = parent / "output"
        after = a.dest / src.name / name
        c.require(
            c.digest(before / "log.lammps") == old["log"]
            and c.digest(before / "frames.dump") == old["dump"],
            "Invalid control",
        )
        _, proof = audit.runner.engine_case(exe, parent / "input", after, files, n)
        np.testing.assert_array_equal(thermo(before / "log.lammps"), thermo(after / "log.lammps"))
        c.require(proof["dump"] == old["dump"], ("Different force stream", src, name))
        records[src.name + "/" + name] = dict(n=n, proof=proof)
        if len(records) % 100 == 0:
            print(len(records))
    count = sum(r["n"] for r in records.values())
    c.require(count == 1846 and len(records) == 350, "Incomplete independent build check")
    print(len(records), count)
    print(
        c.save(
            a.dest / "record.json",
            dict(
                program=c.digest(__file__),
                binary=CLEAN,
                previous=audit.BINARY,
                ordered_thermo_equal=True,
                byte_equal=True,
                frames=count,
                records=records,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "clean", "replay", "series", "dest"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
