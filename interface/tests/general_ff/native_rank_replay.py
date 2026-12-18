"""Replay a verified extracted native pack, directly without MolPy as launcher."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from native_shef import SERIAL
from native_switches import run_engine
from nonbonded.identity import digest, read, save
from run_with_molpy import inputs, thermo, trajectory


def replay(path, work, binary):
    deck = inputs(path)
    record = read(path / "report.json")
    work.mkdir()
    run_engine(path, work, list(deck["files"]), binary, "")
    _, reference = thermo(path / "reference.log")
    ver, table = thermo(work / "log.lammps")
    np.testing.assert_array_equal(reference.rows, table.rows)
    if not (
        table.columns == reference.columns
        and table["Step"][-1] == deck["steps"]
        and digest(work / "frames.dump") == record["trajectory"]
        and deck["network_calls_per_step"] == 0
    ):
        raise ValueError("Native replay differs")
    natom = trajectory(work / "frames.dump", table["Step"])
    return dict(
        engine=ver,
        atoms=natom,
        steps=deck["steps"],
        frames=len(table),
        dump=record["trajectory"],
        thermo_equal=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "dest", "engine"):
        p.add_argument(key, type=Path)
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    if digest(a.engine) != SERIAL or len(set(a.names)) != len(a.names):
        raise ValueError("Unexpected engine or repeated case")
    a.dest.mkdir()
    reports = {}
    for name in a.names:
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("Invalid case name")
        print(name, flush=True)
        reports[name] = replay(a.source / name, a.dest / name, a.engine)
        print(reports[name], flush=True)
    print(save(a.dest / "results.json", reports))
