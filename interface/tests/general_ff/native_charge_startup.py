"""Compare two static charge-loading paths in fresh, single-thread external processes."""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from bulk_md import digest, series
from native_conditioned import SOURCES, checked_deck
from native_medium import ENGINE, LIBRARY, checked_engine


def evaluate(folder, engine, libs):
    env = dict(PATH="/usr/bin:/bin", HOME=str(folder), OMP_NUM_THREADS="1")
    if libs:
        env["LD_LIBRARY_PATH"] = libs
    t = time.perf_counter()
    result = subprocess.run(
        [str(engine), "-in", "in.compare", "-echo", "none", "-log", "none"],
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    wall = time.perf_counter() - t
    text = result.stdout
    if (
        result.returncode != 0
        or "ERROR:" in text
        or "WARNING:" in text
        or result.stderr
        or not text.startswith("LAMMPS (22 Jul 2025 - Update 4)")
    ):
        raise ValueError((text + result.stderr)[-200:])
    (row,) = series(text, "Step Atoms PotEng E_coul E_long".split())
    if row.shape != (1, 5) or row[0, 1] != 7800:
        raise ValueError("Wrong atom count")
    return wall, row[0, 2:], digest(folder / "out.dump")


def compare(a):
    engine = a.engine.resolve()
    checked_engine(engine)
    study = a.root / "native"
    results = a.root / "results"
    table = results / "reference-box"
    include, marker = checked_deck(a.box, table)
    head = json.loads((results / "bound.json").read_bytes())
    if (
        head["source"] != SOURCES["system.data"]
        or head["output"] != digest(results / "system.data")
        or head["receipt"] != digest(table / "export.json")
        or head["output"] != digest(study / "rewritten/system.data")
    ):
        raise ValueError("Unexpected bound input")
    decks = {k: (study / k / "in.compare").read_text() for k in ("include", "direct")}
    if (
        decks["include"].replace("include charges.in\n", "") != decks["direct"]
        or decks["include"].count("include charges.in") != 1
    ):
        raise ValueError("Different settings")
    order = [["include", "direct"] if i % 2 == 0 else ["direct", "include"] for i in range(6)]
    times = {k: [] for k in decks}
    observed = None
    energies = None
    for pair in order:
        for mode in pair:
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                for name, d in SOURCES.items():
                    path = a.box / name
                    if name == "system.data" and mode == "direct":
                        path = results / name
                        d = head["output"]
                    shutil.copyfile(path, work / name)
                    if digest(work / name) != d:
                        raise ValueError("Unexpected input copy")
                if mode == "include":
                    shutil.copyfile(include, work / "charges.in")
                    if digest(work / "charges.in") != marker:
                        raise ValueError("Table changed")
                (work / "in.compare").write_text(decks[mode])
                wall, energy, sample = evaluate(work, engine, a.library_path)
                if observed is None:
                    observed = sample
                    energies = energy
                if observed != sample:
                    raise ValueError("Non-reproducible force, position or charge")
                np.testing.assert_allclose(energies, energy, atol=1e-8, rtol=0)
                times[mode].append(wall)
                print(mode, round(wall, 4), flush=True)
    medians = {m: statistics.median(v) for m, v in times.items()}
    proof = dict(
        engine=ENGINE,
        library=LIBRARY,
        table=head["receipt"],
        bound=head["output"],
        include=marker,
        steps=0,
        atoms=7800,
        order=order,
        dump=observed,
        energy=energies.tolist(),
        times_s=times,
        median_s=medians,
        ratio=medians["include"] / medians["direct"],
    )
    (results / "startup.json").write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")
    print(medians, proof["ratio"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "box", "engine"):
        p.add_argument(key, type=Path)
    p.add_argument("--library-path")
    compare(p.parse_args())
