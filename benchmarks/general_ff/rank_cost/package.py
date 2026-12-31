"""Bundle one seed of native 729-water inputs and evidence for all three timing runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from medium.bundle import Bundle
from nonbonded.identity import digest, read
from rank_cost import decks

INPUTS = "7cfdaed41f196bbb03706b5658e0d06b080086676587c79d33e2f635625f98a9"
PROBE = "01a8cd587fde499a8ba1e1657ad7ef5d9bb77a101b92fcf9293aa3f0855cce4a"


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def package(a):
    stage = read(a.source / "index.json", INPUTS)
    timing = read(a.root / "evidence/stats1.json", a.final)
    pilot = read(a.root / "evidence/check1.json", PROBE)
    runs = read(a.measured / "index.json", timing["results"])
    if not (
        timing["source"] == pilot["source"] == runs["source"] == INPUTS
        and timing["passed"]
        and pilot["passed"]
        and timing["stage"] == runs["stage"] == "time"
        and timing["spec"] == pilot["spec"] == stage["spec"] == decks.SPEC
        and len(runs["records"]) == len(timing["records"]) == 18
        and set(timing["checked"]) == set(pilot["checked"]) == set(decks.MODES)
    ):
        raise ValueError("Unrecognized study")
    archive = Bundle()
    archive.add("LICENSE", Path(__file__).resolve().parents[3] / "LICENSE")
    archive.add("README.md", Path(__file__).with_name("RESULTS.md"))
    archive.add("protocol.md", a.root / "evidence/spec.md", decks.SPEC)
    archive.add("run_with_molpy.py", a.interface / "run_with_molpy.py")
    archive.add("evidence/derivatives.json", a.root / "evidence/check1.json", PROBE)
    archive.add("evidence/timings.json", a.root / "evidence/stats1.json", a.final)
    archive.add("evidence/runs.json", a.measured / "index.json", timing["results"])
    archive.add("evidence/inputs.json", a.source / "index.json", INPUTS)
    modes = set()
    for row in stage["stages"]["time"]:
        name = row["tag"]
        key = row["mode"]
        observed = runs["records"][name]
        folder = a.measured / name
        if (
            not observed["passed"]
            or row["network_calls_per_step"]
            or row["steps"] != 64
            or timing["records"][name]["frames"] != 5
            or digest(folder / "frames.dump") != observed["dump"]
            or digest(folder / "log.lammps") != observed["log"]
            or any(digest(folder / f) != h for f, h in row["files"].items())
            or any(digest(a.source / name / f) != h for f, h in row["files"].items())
        ):
            raise ValueError(name)
        if row["seed"] != 137:
            archive.add("evidence/" + name + ".log", folder / "log.lammps", observed["log"])
            continue
        modes.add(key)
        for f, h in row["files"].items():
            archive.add(key + "/" + f, folder / f, h)
        data = encode(row)
        archive.add(key + "/deck.json", data)
        archive.add(key + "/reference.log", folder / "log.lammps", observed["log"])
        archive.add(
            key + "/report.json",
            encode(
                dict(
                    deck=hashlib.sha256(data).hexdigest(),
                    log=observed["log"],
                    trajectory=observed["dump"],
                )
            ),
        )
    if modes != set(decks.MODES):
        raise ValueError("Missing native option")
    archive.write(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "measured", "interface", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("final")
    package(p.parse_args())
