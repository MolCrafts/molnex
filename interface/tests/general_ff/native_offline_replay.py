"""Re-run an extracted 57 native archive with isolated MolPy and LAMMPS installations."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path


def launch(work, *args):
    proc = subprocess.run(args, cwd=work, timeout=300, capture_output=True, text=True)
    if proc.returncode:
        raise ValueError((work, args, proc.stdout[-600:], proc.stderr[-1200:]))


def run(root, output, full, serial, modern):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    output.mkdir()
    launch(root, "sha256sum", "--quiet", "--check", "SHA256SUMS")
    py = [sys.executable, "-S", "-u"]
    audit = {}
    for deck in sorted(root.glob("*/*/deck.json")):
        src = deck.parent
        tag = src.relative_to(root).as_posix()
        target = output / tag
        binary = serial if tag.startswith("box/") else modern
        launch(root, *py, root / "run_with_molpy.py", src, target, "--lmp", binary)
        record = json.loads((target / "summary.json").read_text())
        if (
            not math.isfinite(record["thermo_max_abs_delta"])
            or record["thermo_max_abs_delta"] > 1e-6
            or record["frames"] < 1
        ):
            raise ValueError((tag, record))
        audit[tag] = record
        print(tag, record["frames"], record["thermo_max_abs_delta"])
    if len(audit) != 26:
        raise ValueError("Incorrect native count")
    for model in ("24A", "physical", "R1"):
        src = root / "charge" / model
        work = output / "charge" / model
        shutil.copytree(src / "inputs", work / "lammps")
        launch(work / "lammps", full, "-in", "system.in", "-screen", "none")
        for n in (0, 64):
            launch(
                work, *py, src / "run_inside_molpy.py", src / "inputs", f"mp{n}", "--steps", str(n)
            )
        launch(work, *py, src / "compare.py", "lammps", "mp0", "mp64", "current.json")
        result = json.loads((work / "current.json").read_text())
        if not result["passed"] or result != json.loads((src / "comparison.json").read_text()):
            raise ValueError((model, "Different comparison", result))
        audit["charge/" + model] = result
        print(model, "passed", result["steps"]["64"]["error"])
    (output / "report.json").write_text(json.dumps(audit, allow_nan=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "full", "serial", "modern"):
        p.add_argument(name, type=Path)
    run(**{k: v.resolve() for k, v in vars(p.parse_args()).items()})
