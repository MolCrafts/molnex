"""Verify old inputs, malformed tables and a clean CPU rebuild of the THREE_C2 path."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

import native_nitrogen_axis as engine
import native_nitrogen_clean as clean
import native_nitrogen_legacy as legacy
import native_three_work as audit
from field_response import common as c
from three_axis import export, fixtures

CLEAN = "f67986c2954ca3a0d2c5d4d1e14b18d245d869864d5434758d6a5ba451771978"
NEW = "7126cc7f24100d383e8ce3ede8620c8eaadc6f10c0547282394a41e44fb7d497"
PRIOR = "a58af5c6840a1d930ea12f9fc126aeac05cca2c1bd6f7371593cd491e5e78fd1"


def compare(exe, folder, files, old, n, path):
    before = folder / "output"
    c.require(
        c.digest(before / "log.lammps") == old["log"]
        and c.digest(before / "frames.dump") == old["dump"],
        "Missing reference",
    )
    _, proof = engine.runner.engine_case(exe, folder / "input", path, files, n)
    c.require(proof["dump"] == old["dump"], "Changed dump")
    np.testing.assert_array_equal(
        clean.thermo(before / "log.lammps"), clean.thermo(path / "log.lammps")
    )
    return dict(n=n, proof=proof)


def refuse(a):
    top, params, _ = audit.load(a.tables, 2)
    names = ("NH3", "H2O")
    rows = [params["tables"][top.refs[n]] for n in names]
    files = export.native(top, rows, fixtures.pair(names, 0.0), "graph")
    tag = "multipole-mnx-three-c2"
    guard = "THREE_C2 needs nonperiodic serial AMOEBA"
    invalid = "Invalid graph-frame references or forbidden multipole components"
    tests = [
        ("stock", a.original, "prm", None, None, "has invalid format"),
        ("previous", a.prev, "prm", None, None, "has invalid format"),
        (
            "old_singularity",
            a.binary,
            "prm",
            tag,
            "multipole-mnx-three",
            "Singular AMOEBA graph frame",
        ),
        ("polar", a.binary, "in", "mpole/rspace bond", "mpole/rspace polar/rspace bond", guard),
        ("periodic", a.binary, "in", "boundary f f f", "boundary p p p", guard),
        ("duplicate", a.binary, "prm", tag + " 1 2 3 4", tag + " 1 2 3 3", invalid),
        (
            "foreign",
            a.binary,
            "prm",
            tag + " 1 2 3 4",
            tag + " 1 2 3 5",
            "Pair amoeba: 1 multipole settings missing",
        ),
        (
            "element",
            a.binary,
            "prm",
            'H "Site 2" 1',
            'F "Site 2" 9',
            "Wrong THREE_C2 atom or references",
        ),
        ("singular", a.binary, "data", None, None, "Singular AMOEBA graph frame"),
    ]
    results = {}
    for name, exe, suffix, old, new, needle in tests:
        variant = dict(files)
        key = "system." + suffix
        if old:
            c.require(variant[key].count(old) == 1, "Changed negative test")
            variant[key] = variant[key].replace(old, new)
        if name == "singular":
            variant[key] = legacy.alter_xyz(variant[key])
        folder = a.work / ("failure-" + name)
        folder.mkdir()
        stamps = engine.write(folder / "src", variant)
        try:
            engine.runner.engine_case(exe, folder / "src", folder / "out", stamps, 1)
        except Exception as exc:
            log = folder / "out/log.lammps"
            text = log.read_text()
            msg = [v for v in text.splitlines() if v.startswith("ERROR")]
            c.require(
                len(msg) == 1 and needle in msg[0] and "Loop time" not in text,
                (name, msg, type(exc).__name__),
            )
            results[name] = dict(message=msg[0], log=c.digest(log), files=stamps)
        else:
            raise ValueError(("Undefined input was accepted", name))
    return results


def run(a):
    torch.set_num_threads(1)
    audit.engine(a.build)
    a.binary = a.clean / "build/lmp"
    a.prev = a.prev / "lmp"
    receipt = c.read(a.build / "build.json", audit.BUILD)
    c.require(
        c.digest(a.binary) == CLEAN
        and c.digest(a.prev) == engine.BINARY
        and c.digest(a.original) == engine.audit.BINARY
        and all(c.digest(a.clean / "overlay" / k) == v for k, v in receipt["overlay"].items()),
        "Wrong binaries",
    )
    a.work.mkdir()
    rejected = refuse(a)
    print("rejected", len(rejected))
    new = c.read(a.series / "record.json", NEW)
    main = {}
    for name, d in new["records"].items():
        main[name] = compare(
            a.binary, a.series / name, d["files"], d["proof"], d["frames"], a.work / "new" / name
        )
    c.require(sum(v["n"] for v in main.values()) == new["frames"] == 5166, "Missing frames")
    print("new", len(main), new["frames"])
    previous = c.read(a.older / "records/legacy.json", PRIOR)
    old = {}
    base = a.older / "evidence"
    with tempfile.TemporaryDirectory(dir=a.work) as tmp:
        for folder, name, files, stamp, n in clean.cases(base / "replay1", base / "work1"):
            old[folder.name + "/" + name] = compare(
                a.binary, folder / name, files, stamp, n, Path(tmp) / folder.name / name
            )
    c.require(len(old) == 350 and sum(v["n"] for v in old.values()) == 1846, "Missing NH2 frames")
    print("NH2", len(old))
    ordinary = legacy.ordinary(a)
    c.require(previous["standard"] == ordinary, "Different standard force dump")
    graph = legacy.prior_frames(a)
    c.require(graph == previous["prior"], "Prior branch failed")
    print(len(ordinary), len(graph))
    print(
        c.save(
            a.work / "record.json",
            dict(
                program=c.digest(__file__),
                clean=CLEAN,
                base=audit.BINARY,
                results=main,
                prior=PRIOR,
                source=NEW,
                old=old,
                rejected=rejected,
                ordinary=len(ordinary),
                graph=len(graph),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "build",
        "clean",
        "original",
        "prev",
        "tables",
        "series",
        "older",
        "study",
        "previous",
        "parent",
        "suite",
        "ref",
        "work",
    ):
        p.add_argument(k, type=Path)
    run(p.parse_args())
