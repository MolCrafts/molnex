"""Replay optimized decks from the isolated offline exporter through MolPy and LAMMPS."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import run_export
import run_with_molpy as native


def validate(src, dest, expected, executable):
    before = {f.name: native.checksum(f) for f in src.iterdir() if f.is_file()}
    if expected != before:
        raise ValueError("Changed exported input")
    result = run_export.run(src, dest, str(executable))
    _, table = native.thermo(dest / "log.lammps")
    result["dump"] = native.checksum(dest / "frames.dump")
    result["thermo"] = hashlib.sha256(table.rows.tobytes()).hexdigest()
    return result


def run(a):
    index = a.inputs / "audit.json"
    if native.checksum(index) != a.token or a.dest.exists():
        raise ValueError("Changed audit receipt or previous run")
    data = json.loads(index.read_bytes())
    for leaf in ("run_export.py", "run_with_molpy.py"):
        if data["files"][leaf] != native.checksum(Path(__file__).with_name(leaf)):
            raise ValueError("Wrong MolPy launcher")
    result = {}
    for name, case in data["samples"].items():
        if "compact" in case["runs"]:
            keys = ("full", "compact")
        elif "quick" in case["runs"]:
            keys = ("quick",)
        elif name.startswith("sites-"):
            continue
        else:
            raise ValueError("Missing numerical option")
        source = a.inputs / name
        target = a.dest / name
        outputs = {
            k: validate(source / k, target / k, case["runs"][k]["files"], a.lmp) for k in keys
        }
        if "compact" in keys:
            if any(
                outputs["full"][k] != outputs["compact"][k]
                for k in ("steps", "frames", "dump", "thermo")
            ):
                raise ValueError("Curve partition changed trajectory or thermo")
        else:
            parent = case["runs"]["quick"]["donor"]
            if parent != native.checksum(source / "quick/inference.json"):
                raise ValueError("No original comparison")
            if case["target"] == "box":
                ref = a.periodic / "package2" / name
            elif case["target"] == "extended-box":
                ref = a.rigid / "kit1" / name
            elif case["target"] == "flexible":
                meta = json.loads((source / "quick/deck.json").read_bytes())
                ref = (a.torsions if "scale14" in meta else a.flexible) / "kit1/native" / name
            else:
                raise ValueError("Unknown target")
            if ref.exists():
                _, baseline = native.thermo(ref / "reference.log")
                _, tested = native.thermo(target / "quick/log.lammps")
                if tested.columns != baseline.columns or tested.rows.shape != baseline.rows.shape:
                    raise ValueError("Incompatible LAMMPS reference")
                peak = float(np.abs(tested.rows - baseline.rows).max())
                if peak > 1.0e-8:
                    raise ValueError("Inconsistent native replay")
                outputs["quick"]["max_abs_thermo"] = peak
            elif outputs["quick"]["steps"]:
                raise ValueError("Missing trajectory control")
        result[name] = outputs
        print("verified", name, flush=True)
    final = dict(
        source=a.token,
        driver=native.checksum(Path(__file__)),
        lmp=native.checksum(a.lmp),
        cases=result,
    )
    p = a.dest / "verified.json"
    p.write_text(json.dumps(final, sort_keys=True, allow_nan=False) + "\n")
    print(native.checksum(p))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "periodic", "rigid", "flexible", "torsions", "dest", "lmp"):
        p.add_argument(key, type=Path)
    p.add_argument("token")
    run(p.parse_args())
