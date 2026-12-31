"""Check the extracted 55A archive with LAMMPS, including both clean scripts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def invoke(root, *cmd):
    p = subprocess.run(cmd, cwd=root, text=True, capture_output=True, check=False, timeout=240)
    if p.returncode:
        raise RuntimeError((cmd, p.stdout[-720:], p.stderr[-720:]))


def thermo(path, steps):
    text = path.read_text()
    if "WARNING:" in text or "ERROR:" in text or not text.startswith("LAMMPS (30 Sep 2026)"):
        raise ValueError("Invalid native engine")
    lines = text.splitlines()
    (start,) = [n for n, r in enumerate(lines) if r.split()[:2] == ["Step", "PotEng"]]
    return np.array([line.split() for line in lines[start + 1 : start + 1 + steps]], float)


def replay(root, expected, tables, binary, dest):
    if sha(binary) != "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910":
        raise ValueError("Unexpected engine")
    invoke(root, "sha256sum", "-c", "--quiet", "SHA256SUMS")
    dest.mkdir()
    records = {}
    py = [sys.executable, "-S", "-u"]
    for kind in ("scan", "nve"):
        logbook = json.loads((root / f"evidence/{kind}.json").read_bytes())
        for key, v in logbook["records"].items():
            label, mode = key.split("/")
            src = root / ("scans" if kind == "scan" else kind) / label
            frames = 39 if kind == "scan" else 129
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                job = Path(tmp)
                for f in src.iterdir():
                    if f.name.startswith("system.") or f.name in ("poses.dump", "baseline.in"):
                        shutil.copyfile(f, job / f.name)
                invoke(
                    job,
                    binary,
                    "-in",
                    "system.in" if mode == "55A" else "baseline.in",
                    "-screen",
                    "none",
                )
                prev = expected / (kind + "1") / key / "engine"
                h = sha(job / "frames.dump")
                if h != v["outputs"]["dump"] or sha(prev / "log.lammps") != v["outputs"]["log"]:
                    raise ValueError(("Different frames", key))
                x = thermo(job / "log.lammps", frames)
                y = thermo(prev / "log.lammps", frames)
                np.testing.assert_array_equal(x, y)
                records[f"{kind}/{key}"] = h
        print(kind, len(records))
    if len(records) != 64:
        raise ValueError("Incomplete archive")
    for label in ("Br4-p1", "I8-p4"):
        work = dest / label
        work.mkdir()
        req = root / "requests" / label / "nve.json"
        invoke(work, *py, tables / "ff.py", "cluster", req, "--out", "base")
        for mode in ("off", "55A"):
            invoke(work, *py, root / "attach55.py", "base", mode, "--mode", mode)
            for path in (work / mode).glob("system.*"):
                old = "baseline.in" if mode == "off" and path.name == "system.in" else path.name
                if sha(path) != sha(root / "nve" / label / old):
                    raise ValueError(("Different CLI output", path))
        invoke(
            work,
            *py,
            root / "run_with_molpy.py",
            root / "nve" / label,
            "trajectory",
            "--lmp",
            binary,
        )
        r = json.loads((work / "trajectory/summary.json").read_bytes())
        if r["thermo_max_abs_delta"] != 0 or r["frames"] != 129:
            raise ValueError("MolPy launch discrepancy")
        print(label, r["frames"])
    (dest / "verified.json").write_text(json.dumps(records, sort_keys=True) + "\n")
    print(sha(dest / "verified.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "expected", "tables", "binary", "dest"):
        p.add_argument(k, type=Path)
    replay(**{k: v.resolve() for k, v in vars(p.parse_args()).items()})
