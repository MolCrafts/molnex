"""Re-execute each published gas single point with the stock LAMMPS binary."""

from __future__ import annotations

import argparse
from pathlib import Path

from contact_check import check_output
from native_rigid_cost import BINARY, LIBRARY
from native_switches import run_engine
from nonbonded.identity import digest, read, save


def run(a):
    if digest(a.binary) != BINARY or digest(a.binary.parent / "liblammps.so") != LIBRARY:
        raise ValueError("Expected the standard LAMMPS 22 Jul 2025 Update 4 build")
    if digest(a.root / "check_output.py") != digest(Path(check_output.__file__)):
        raise ValueError("Different output verifier")
    if digest(a.root / "all-native.json") != a.sha:
        raise ValueError("Different source")
    a.target.mkdir()
    cases = {}
    for folder in sorted((a.root / "cases").iterdir()):
        report = read(folder / "inference.json")
        deck = read(folder / "deck.json", report["deck"])
        if (
            read(folder / "request.json", report["request"])["profile"] != "gas14"
            or read(folder / "parameters.json", deck["parameters"])["profile"] != "gas14"
            or (deck["taper"], deck["cut"]) != (14.0, 17.0)
            or deck["steps"] != 0
            or deck["network_calls_per_step"]
            or report["graph_calls_per_step"]
            or any(Path(k).name != k or digest(folder / k) != h for k, h in deck["files"].items())
        ):
            raise ValueError(folder.name)
        out = a.target / folder.name
        out.mkdir()
        run_engine(folder, out, list(deck["files"]), a.binary, a.lib)
        cases[folder.name] = check_output.check(folder, out)
        print(folder.name, cases[folder.name]["replay_energy"], flush=True)
    if len(cases) != 22:
        raise ValueError("Need all 11 cases on both branches")
    maxima = {
        k: max(v[k] for v in cases.values())
        for k in ("replay_energy", "replay_force", "replay_parts")
    }
    print(maxima)
    print(
        save(
            a.target / "results.json",
            dict(
                cases=cases,
                maximum=maxima,
                source=a.sha,
                program=digest(Path(__file__)),
                binary=BINARY,
                library=LIBRARY,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "target", "binary"):
        p.add_argument(name, type=Path)
    p.add_argument("sha")
    p.add_argument("--lib", default="")
    run(p.parse_args())
