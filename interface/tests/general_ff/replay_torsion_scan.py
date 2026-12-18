"""Re-run the unpacked gas torsion decks through MolPy and compare every measured frame."""

from __future__ import annotations

import argparse
from pathlib import Path

import native_torsion_scan as runner
from torsion_scan import common as c
from torsion_scan import deck


def samples(path):
    return [
        r
        for r in (path / "log.lammps").read_bytes().splitlines()
        if len(r.split()) == 12 and r.split()[0].isdigit()
    ]


def replay(a):
    record = c.read(a.root / "records" / (a.kit + ".json"), a.token)
    files = record["files"]
    c.require(
        files == {str(p.relative_to(a.src)): c.digest(p) for p in a.src.rglob("*") if p.is_file()},
        "Unpacked kit differs from signed archive",
    )
    cases = c.read(a.src / "evidence/summary.json")
    c.require(
        cases["driver"] == c.digest(runner.__file__)
        and cases["source"] == c.digest(deck.__file__)
        and len(cases["records"]) == 24,
        "Unverified sources",
    )
    proof = {}
    count = 0
    for label, stamp in cases["records"].items():
        src = a.src / "native" / label
        previous = a.src / "reference" / label
        work = a.out / label
        status = c.read(previous / "status.json", stamp)
        token = runner.run(src, work, a.engine)
        checked = c.read(work / "status.json", token)
        data = samples(work)
        c.require(
            checked["case"] == status["case"]
            and checked["engine"] == status["engine"]
            and status["outputs"]["frames.dump"]
            == checked["outputs"]["frames.dump"]
            == c.digest(previous / "frames.dump")
            and status["outputs"]["log.lammps"] == c.digest(previous / "log.lammps")
            and data == samples(previous)
            and len(data) == c.read(src / "case.json")["frames"],
            "Changed forces, positions or native energies",
        )
        count += len(data)
        proof[label] = token
    c.require(count == 780, "Missing cases")
    print(
        count,
        c.save(
            a.root / "records" / (a.out.name + ".json"),
            dict(archive=a.token, frames=count, cases=proof, driver=c.digest(__file__)),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "src", "out", "engine"):
        p.add_argument(k, type=Path)
    p.add_argument("kit")
    p.add_argument("token")
    replay(p.parse_args())
