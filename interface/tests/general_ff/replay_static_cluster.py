"""Run the internal gas16 examples with an external LAMMPS, then check energy and forces."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import molpy as mp
import numpy as np

ROOT = Path(__file__).resolve().parent


def require(good, message):
    if not good:
        raise ValueError(message)


def verify(root):
    listed = set()
    for row in (root / "SHA256SUMS").read_text().splitlines():
        token, name = row.split("  ", 1)
        path = root / name
        require(
            name not in listed
            and path.is_file()
            and path.resolve().is_relative_to(root)
            and hashlib.sha256(path.read_bytes()).hexdigest() == token,
            name,
        )
        listed.add(name)
    require("reference.json" in listed, "Missing reference")
    return listed


def forces(dump, mapping):
    n = sum(len(part["input_ids"]) for part in mapping)
    with mp.io.lammps.LammpsDumpReader(dump) as reader:
        require(len(reader) == 1 and n > 0, "Expected one zero-step dump")
        frame = reader[0]
        atoms = frame["atoms"]
        require(
            frame.meta["timestep"] == 0
            and atoms.n_rows == n
            and tuple(atoms.keys()) == ("id", "x", "y", "z", "fx", "fy", "fz")
            and np.array_equal(atoms["id"], np.arange(1, n + 1))
            and np.isfinite(frame.coords).all(),
            "Invalid atom count, order or positions",
        )
        engine = np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])
    require(np.isfinite(engine).all(), "Nonfinite force record")
    original = [None] * n
    used = set()
    for body in mapping:
        for j, key in enumerate(body["input_ids"]):
            idx = body["engine_first"] - 1 + j
            require(
                1 <= key <= n
                and original[key - 1] is None
                and 0 <= idx < n
                and idx not in used,
                "Invalid remap",
            )
            original[key - 1] = engine[idx].tolist()
            used.add(idx)
    return original


def run_one(label, ref, exe, dest, files):
    src = ROOT / label
    output = dest / label
    output.mkdir()
    for name in ("system.data", "system.prm", "system.key", "system.table", "system.in"):
        require(label + "/" + name in files, name)
        shutil.copyfile(src / name, output / name)
    proc = subprocess.run(
        [exe, "-in", "system.in", "-screen", "none"], cwd=output, capture_output=True, text=True
    )
    (output / "stdout").write_text(proc.stdout)
    (output / "stderr").write_text(proc.stderr)
    require(proc.returncode == 0, "LAMMPS failed in " + label)
    log = (output / "log.lammps").read_text()
    require(
        "ERROR:" not in log and "WARNING:" not in log and "Total wall time:" in log,
        "Review LAMMPS diagnostics for " + label,
    )
    (energy,) = [
        float(line.split()[-1])
        for line in log.splitlines()
        if line.startswith("Rigid interaction kcal/mol ")
    ]
    require(label + "/parameters.json" in files, "Missing parameter record")
    params = json.loads((src / "parameters.json").read_bytes())
    force = forces(output / "frames.dump", params["mapping"])
    error = max(
        abs(a - b)
        for row, expected in zip(force, ref["force"], strict=True)
        for a, b in zip(row, expected, strict=True)
    )
    delta = abs(energy - ref["interaction"])
    require(
        delta < 1.0e-5 and error < 1.0e-4, f"Mismatch in {label}, energy {delta}, force {error}"
    )
    record = dict(
        interaction=energy, force=force, max_energy_error=delta, max_force_error=error
    )
    (output / "checked.json").write_text(json.dumps(record, allow_nan=False) + "\n")
    return record


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    exe = shutil.which(args.lmp)
    require(exe is not None, "Pass --lmp /path/to/lmp")
    exe = str(Path(exe).resolve())
    files = verify(ROOT)
    catalog = json.loads((ROOT / "reference.json").read_bytes())["cases"]
    labels = args.case or sorted(catalog)
    require(
        len(set(labels)) == len(labels) and set(labels) <= set(catalog),
        "Unknown or repeated case",
    )
    require(not args.out.exists(), "Choose a new output directory")
    args.out.mkdir(parents=True)
    results = {}
    for name in labels:
        x = run_one(name, catalog[name], exe, args.out, files)
        results[name] = x
        print(
            name,
            format(x["interaction"], ".10f"),
            "force error",
            format(x["max_force_error"], ".3g"),
            flush=True,
        )
    for branch in ("J", "S", "P"):
        names = [branch + "-" + key for key in ("abc", "ab", "bc", "ca")]
        if set(names) <= set(results):
            energy = [results[name]["interaction"] for name in names]
            print(branch, "three-body kcal/mol", format(energy[0] - sum(energy[1:]), ".10f"))
    report = dict(
        cases=len(results),
        max_energy_error=max(x["max_energy_error"] for x in results.values()),
        max_force_error=max(x["max_force_error"] for x in results.values()),
    )
    (args.out / "summary.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    run()
