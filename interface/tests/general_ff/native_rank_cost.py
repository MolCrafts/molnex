"""Use MolPy only as a launcher for the stock serial FFTW LAMMPS, one run at a time."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp

from nonbonded.identity import digest, read, save
from polar_liquid import cells
from rank_cost import decks


def run(a):
    h = read(a.source / "index.json", a.sha)
    if (
        digest(a.binary) != cells.BINARY
        or h["spec"] != decks.SPEC
        or h["program"] != digest(Path(decks.__file__))
        or not a.trial.isalnum()
    ):
        raise ValueError("Changed input source")
    if a.stage == "time":
        passed = read(a.root / "evidence" / (a.audit + ".json"), a.stamp)
        if (
            not passed["passed"]
            or passed["source"] != a.sha
            or passed["stage"] != "pilot"
            or not a.stamp
        ):
            raise ValueError("Require verified energy and force controls first")
    elif a.audit or a.stamp:
        raise ValueError("Unexpected pilot arguments")
    settings = dict(
        executable=str(a.binary), launcher=[], timeout=900, env_vars={"OMP_NUM_THREADS": "1"}
    )
    config = mp.config.load_config({"engine": {"lammps": settings}})
    engine = mp.engine.LammpsEngine(config=config)
    out = a.dest / a.trial
    out.mkdir()
    results = {}
    for row, (mode, shift, seed) in zip(h["stages"][a.stage], decks.series(a.stage), strict=True):
        if (
            (mode, shift, seed) != (row["mode"], row["shift"], row["seed"])
            or row["network_calls_per_step"]
            or row["source"] != h["base"][mode]
        ):
            raise ValueError("Unexpected execution order or source")
        name = mode + "-" + str(seed or shift)
        if name != row["tag"]:
            raise ValueError("Wrong trial")
        src = a.source / name
        dest = out / name
        files = row["files"]
        if any(Path(k).name != k or digest(src / k) != v for k, v in files.items()):
            raise ValueError("Modified input")
        paths = [src / "system.in"] + [src / k for k in sorted(files) if k != "system.in"]
        dest.mkdir()
        print("start", name, flush=True)
        try:
            engine.run(paths, workdir=dest, capture_output=True)
            log = (dest / "log.lammps").read_text()
            if (
                not log.startswith("LAMMPS (22 Jul 2025 - Update 4)")
                or "ERROR:" in log
                or "WARNING:" in log
                or log.count("Loop time of ") != 1
                or any(digest(dest / k) != v for k, v in files.items())
            ):
                raise ValueError("Check version, files or log")
            results[name] = dict(
                passed=True, log=digest(dest / "log.lammps"), dump=digest(dest / "frames.dump")
            )
            print("done", name, log.split("Loop time of ")[1].splitlines()[0], flush=True)
        except (RuntimeError, ValueError, OSError) as exc:
            results[name] = dict(passed=False, why=str(exc)[-950:])
            print("FAILED", name, str(exc)[-142:], flush=True)
            if a.stage == "time":
                break
    print(
        save(
            out / "index.json",
            dict(
                source=a.sha,
                stage=a.stage,
                spec=decks.SPEC,
                engine=cells.BINARY,
                program=digest(Path(__file__)),
                audit=a.stamp,
                molpy=mp.__version__,
                records=results,
            ),
        )
    )
    if not all(v["passed"] for v in results.values()):
        raise ValueError("Check failed runs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "binary", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("sha")
    p.add_argument("stage", choices=("pilot", "time"))
    p.add_argument("trial")
    p.add_argument("--audit", default="")
    p.add_argument("--stamp", default="")
    run(p.parse_args())
