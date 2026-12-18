"""Verify the pinned MolPy r2 research delivery and optionally replay three LAMMPS cases.

This script can be copied next to the three directories. It uses only the
standard library for file verification. All simulator output is temporary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CLASSICAL = "general-ff-classical"
COMPACT = "general-ff-compact-v2"
RUNTIME = "molpy-runtime"
CHECKSUMS = {
    CLASSICAL: "7f5bb91affb4ae2a576ba894466bebb3bf4b6da37db4c9026897a45513f34116",
    COMPACT: "edabea3f57f22d072abff57e567b6f715d449c4178c2d22f910c4feb4d14b8b5",
    RUNTIME: "15a185fd88bc9aa925e80770599f986afed0b801c69c0b508fa9e224b6f0b89b",
}
# Recorded by the r2 distribution's CLI checks in delivery/cli.json.
ENERGIES = {
    "ethanol": 10.870704514400007,
    "mixture": -49.492411325648966,
    "point": -0.1588309511304189,
}


def verify(kit: Path) -> int:
    """Authenticate the checksum lists before following their local file names."""
    total = 0
    for name, stamp in CHECKSUMS.items():
        root = kit / name
        manifest = root / "SHA256SUMS"
        if root.is_symlink() or manifest.is_symlink():
            raise ValueError(f"Unexpected link in {name}")
        raw = manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != stamp:
            raise ValueError(f"Unknown checksum list in {name}")
        expected = {manifest}
        for line in raw.decode().splitlines():
            value, rel = line.split("  ", 1)
            path = root / rel
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError(f"Missing or linked file {name}/{rel}")
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != value:
                raise ValueError(f"Checksum mismatch in {name}/{rel}")
            expected.add(path)
        for path in root.rglob("*"):
            if path.is_symlink() or (not path.is_dir() and path not in expected):
                raise ValueError(f"Unexpected file {path}")
        total += len(expected)
    return total


def replay(kit: Path, lmp: str) -> dict[str, float]:
    """Build from SMILES and mapped poses, then run the independent charge example."""
    exe = shutil.which(lmp)
    if not exe:
        raise FileNotFoundError(lmp)
    classical = kit / CLASSICAL
    env = dict(
        os.environ,
        PYTHONPATH=str(kit / RUNTIME),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )

    def run(cwd, *args):
        proc = subprocess.run(
            args,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
        )
        if proc.returncode:
            raise RuntimeError(proc.stdout[-1500:])
        return proc.stdout

    result = {}
    with tempfile.TemporaryDirectory(prefix="general-ff-check-") as tmp:
        work = Path(tmp)
        command = (sys.executable, "-B", classical / "classical_ff.py")
        run(work, *command, "build", "--smiles", "CCO", "--example", "--out", "ethanol")
        run(
            work,
            *command,
            "build",
            "--topology",
            classical / "examples/topology.json",
            "--profile",
            "opls-aa",
            "--out",
            "table",
        )
        run(
            work,
            *command,
            "render",
            "--table",
            "table",
            "--poses",
            classical / "examples/poses.json",
            "--out",
            "mixture",
        )
        shutil.copytree(kit / COMPACT / "examples/effective-0-off/off", work / "point")
        for case, expected in ENERGIES.items():
            folder = work / case
            output = run(
                folder / "native" if case == "ethanol" else folder,
                Path(exe).resolve(),
                "-log",
                "none",
                "-in",
                "system.in",
            )
            lines = output.splitlines()
            values = [
                float(lines[i + 1].split()[1])
                for i, row in enumerate(lines)
                if row.split()[:2] == ["Step", "PotEng"]
            ]
            if len(values) != 1 or not math.isclose(values[0], expected, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"{case} expected {expected}, got {values}")
            result[case] = values[0]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--lmp", help="Rebuild and run three single points with this LAMMPS")
    args = parser.parse_args()
    root = args.kit.resolve(strict=True)
    report = {"release": "molpy-20261217-r2", "verified_files": verify(root)}
    if args.lmp:
        report["energies_kcal_mol"] = replay(root, args.lmp)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
