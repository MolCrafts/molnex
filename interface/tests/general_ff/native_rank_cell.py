"""Launch AMOEBA PME using LAMMPS directly or via MolPy, without user force callbacks."""

from __future__ import annotations

import argparse
from pathlib import Path

import run_with_molpy
from native_rigid_cost import BINARY, LIBRARY
from native_shef import SERIAL
from native_switches import run_engine
from nonbonded.identity import digest, read, save
from rank_box import fixtures
from rank_box.export import SPEC, cell


def run(a):
    fft = digest(a.binary) == SERIAL
    if not fft and (
        digest(a.binary) != BINARY or digest(a.binary.parent / "liblammps.so") != LIBRARY
    ):
        raise ValueError("Unexpected engine")
    path = a.root / "cases" / a.stage
    index = read(path / "index.json", a.sha)
    if index["modules"] != fixtures.modules() or index["spec"] != SPEC or not a.trial.isalnum():
        raise ValueError("Unexpected model")
    out = a.root / "records" / a.trial
    out.mkdir()
    runs = {}
    for name, stamp in index["cases"].items():
        src = path / name
        dest = out / name
        h = read(src / "inference.json", stamp)
        deck = read(src / "deck.json", h["deck"])
        req = read(src / "request.json", h["request"])
        if (
            set(deck["files"]) != set(cell.FILES)
            or deck["network_calls_per_step"]
            or h["graphs"] != len(req["templates"])
            or h["graph_calls_per_step"]
            or deck["parameters"] != digest(src / "parameters.json")
            or any(digest(src / f) != v for f, v in deck["files"].items())
        ):
            raise ValueError(("Invalid native files", name))
        try:
            if a.molpy:
                run_with_molpy.run(src, dest, str(a.binary))
            else:
                dest.mkdir()
                run_engine(src, dest, cell.FILES, a.binary, a.lib)
            if not all(digest(dest / f) == v for f, v in deck["files"].items()):
                raise ValueError("Modified during staging")
            runs[name] = dict(
                passed=True,
                source=stamp,
                log=digest(dest / "log.lammps"),
                dump=digest(dest / "frames.dump"),
                summary=digest(dest / "summary.json") if a.molpy else None,
            )
            print(name, "complete", flush=True)
        except (AssertionError, ValueError, RuntimeError) as exc:
            runs[name] = dict(passed=False, error=str(exc)[-1200:], source=stamp)
            print("FAILED", name, str(exc)[-220:], flush=True)
    print(
        save(
            out / "index.json",
            dict(
                program=digest(Path(__file__)),
                engine=digest(a.binary),
                molpy=a.molpy,
                wrapper=digest(Path(run_with_molpy.__file__)),
                stage=a.stage,
                source=a.sha,
                spec=SPEC,
                records=runs,
            ),
        )
    )
    if not all(v["passed"] for v in runs.values()):
        raise ValueError("Native engine failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("stage", "sha", "trial"):
        p.add_argument(k)
    p.add_argument("binary", type=Path)
    p.add_argument("--molpy", action="store_true")
    p.add_argument("--lib", default="")
    run(p.parse_args())
