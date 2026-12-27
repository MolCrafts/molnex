"""Minimal native inputs and checked energy references for the matched preflight."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from medium.bundle import Bundle
from native_scans import table
from nonbonded.identity import digest, read

NATIVE = "2d8907a3e594136c52bb0a1a87e44cc93315f8948dcdf2507b82e75dea9e1823"
EXTERNAL = "272a2a367fa4c34daf26c564d018d5ea99da82c72c7e09bc44003a2671b37ba7"


def package(root, base, trial, ff, driver, output):
    local = Path(__file__).resolve().parent
    hers = read(root / "evidence/pilot.json", NATIVE)
    control = read(root / "evidence/ff-pilot.json", EXTERNAL)
    pilot = read(trial / "index.json", hers["index"])
    book = read(base / "records/design.json", table.DESIGN)
    bundle = Bundle()
    bundle.add("README.md", local / "README.md")
    bundle.add("LICENSE", local.parents[2] / "LICENSE")
    bundle.add("run_molpy_scans.py", driver)
    result = io.StringIO(newline="")
    w = csv.writer(result)
    w.writerow(["case", "frame", "angle_deg", "distance_A", "interaction_kcal_mol"])
    count = 0
    for r in book["records"]:
        if not r["pilot"] or r["role"] != "fit":
            continue
        key = r["key"]
        for mode in (*table.MODES, "ff26"):
            name = key + "-" + mode
            folder = ff / key if mode == "ff26" else trial / name
            if mode == "ff26":
                source = folder / "input"
                checked = control["records"][key]["files"]
                files = {k: v for k, v in checked.items() if k not in ("log.lammps", "frames.dump")}
                zero = 0.0
                dump = checked["frames.dump"]
                path = folder / "engine/log.lammps"
                text = path.read_text().splitlines()
                if digest(path) != checked["log.lammps"]:
                    raise ValueError("Unverified reference")
                (i,) = [j for j, line in enumerate(text) if line.split()[:2] == ["Step", "PotEng"]]
                rows = np.loadtxt(text[i + 1 : i + 11])
                np.testing.assert_array_equal(rows[:, 0], np.arange(10))
                values = rows[:, 1].tolist()
            else:
                source = folder / "scan"
                entry = pilot["records"][name]
                plan = read(source / "scan.json", entry["scan"])
                files = plan["files"]
                zero = plan["interaction"]["reference_pe"]
                dump = entry["frames"]
                values = hers["values"][key][mode]
                if entry["values"] != values or plan["network_calls_per_frame"]:
                    raise ValueError("Different scan")
            if digest(folder / "engine/frames.dump") != dump:
                raise ValueError("Unverified forces")
            for k, v in files.items():
                bundle.add(name + "/" + k, source / k, v)
            meta = dict(
                name=name,
                n=r["n"],
                z=r["z"],
                files=files,
                forces_sha256=dump,
                isolated_kcal_mol=zero,
                network_calls_per_frame=0,
                native_kcal_mol=values,
            )
            bundle.add(name + "/case.json", json.dumps(meta, sort_keys=True, indent=2).encode())
            for i, (pose, energy) in enumerate(zip(r["poses"], values, strict=True)):
                w.writerow([name, i, pose["angle"], pose["distance"], energy])
                count += 1
    if count != 280:
        raise ValueError("Incomplete package")
    bundle.add("reference.csv", result.getvalue().encode())
    bundle.write(output / "general-ff-52-lammps.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "trial", "ff", "driver", "output"):
        p.add_argument(k, type=Path)
    package(**vars(p.parse_args()))
