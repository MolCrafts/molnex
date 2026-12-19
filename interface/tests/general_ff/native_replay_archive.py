"""Reproduce all thermodynamic records from the unpacked native LAMMPS archive."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from native_release.package import NATIVE
from native_rigid_cost import BINARY, LIBRARY
from native_switches import run_engine
from nonbonded.identity import digest, read, save


def extract(log):
    lines = log.splitlines()
    (start,) = (i for i, v in enumerate(lines) if v.split()[:2] == ["Step", "PotEng"])
    (end,) = (i for i, v in enumerate(lines) if v.startswith("Loop time of "))
    terms = lines[start].split()
    values = np.asarray([list(map(float, row.split())) for row in lines[start + 1 : end]])
    if (
        values.shape != (end - start - 1, len(terms))
        or len(values) < 2
        or values[0, 0] != 0
        or not np.all(np.diff(values[:, 0]) > 0)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid thermo series")
    return terms, values


def check(a):
    if digest(a.lmp) != BINARY or digest(a.lmp.parent / "liblammps.so") != LIBRARY:
        raise ValueError("Changed native binaries")
    proof = read(a.folder / "proof" / a.version / "engine.json", a.pin)
    if not a.pin or not proof["passed"] or proof["binary"] != BINARY:
        raise ValueError("Unsigned engine comparison")
    measurements = {}
    for name in NATIVE:
        src = a.folder / a.version / name
        report = proof["cases"][name]
        deck = read(src / "deck.json", report["deck"])
        fixed = {"system.in", "system.data", "system.table"}
        if name.endswith("-mutual"):
            fixed.update(("system.key", "system.prm"))
        log = src / "reference.log"
        if (
            read(src / "report.json") != report
            or set(deck["files"]) != fixed
            or digest(log) != report["log"]
            or any(digest(src / k) != v for k, v in deck["files"].items())
        ):
            raise ValueError(f"Changed native input or reference for {name}")
        expected, t = extract(log.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            output = run_engine(src, work, sorted(fixed), a.lmp, a.lib)
            terms, y = extract(output)
            if terms != expected or t.shape != y.shape or not (work / "frames.dump").is_file():
                raise ValueError(f"Unexpected native output for {name}")
            np.testing.assert_array_equal(t[:, 0], y[:, 0])
            np.testing.assert_allclose(t, y, rtol=0.0, atol=1e-10)
            measurements[name] = dict(
                steps=int(y[-1, 0]),
                samples=len(y),
                max_thermo_delta=float(abs(t - y).max()),
                files=sorted(fixed),
                runtime_log=digest(work / "log.lammps"),
            )
            print(name, measurements[name], flush=True)
    return dict(
        engine=BINARY,
        library=LIBRARY,
        proof=a.pin,
        measurements=measurements,
        program=digest(Path(__file__)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "lmp", "out"):
        p.add_argument(key, type=Path)
    for key in ("lib", "version", "pin"):
        p.add_argument(key)
    args = p.parse_args()
    print(save(args.out, check(args)))
