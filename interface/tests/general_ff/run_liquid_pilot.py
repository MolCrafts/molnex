"""用 MolPy 从 38 的独立输入包运行 256 步 LAMMPS 预检。"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import molpy as mp
import numpy as np


def thermo(file):
    log = mp.io.read_lammps_log(file)
    if log.warnings or len(log.runs) != 1:
        raise ValueError("Expected a single warning-free LAMMPS run")
    table = log.runs[0].thermo
    if (
        table is None
        or not np.isfinite(table.rows).all()
        or list(table["Step"]) != [0, 64, 128, 192, 256]
    ):
        raise ValueError("Incomplete time series")
    return log.version, table


def run(root, out, executable):
    exe = shutil.which(executable)
    if not exe:
        raise FileNotFoundError(executable)
    paths = ("pilot.in", "system.data", "system.prm", "system.key", "system.table")
    checks = {
        k: h
        for h, k in (row.split("  ", 1) for row in (root / "SHA256SUMS").read_text().splitlines())
    }
    for name in (*paths, "reference/pilot.log"):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != checks[name]:
            raise ValueError("Changed file " + name)
    cfg = mp.config.load_config(
        {
            "engine": {
                "lammps": {
                    "executable": str(Path(exe).resolve()),
                    "launcher": [],
                    "timeout": 1800,
                    "env_vars": {"OMP_NUM_THREADS": "1"},
                }
            }
        }
    )
    out.mkdir(parents=True, exist_ok=False)
    mp.engine.LammpsEngine(config=cfg).run(
        [root / k for k in paths], workdir=out, capture_output=True
    )
    ver, actual = thermo(out / "log.lammps")
    _, expected = thermo(root / "reference/pilot.log")
    if actual.columns != expected.columns:
        raise ValueError("Changed columns")
    delta = np.max(np.abs(actual.rows - expected.rows), axis=0)
    report = dict(
        engine=ver,
        molpy=mp.__version__,
        steps=256,
        temperature_K=actual["Temp"].tolist(),
        potential_kcal_mol=actual["PotEng"].tolist(),
        max_abs_delta=dict(zip(actual.columns, delta.tolist(), strict=True)),
    )
    (out / "pilot.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--out", default=Path("trial-molpy"), type=Path)
    args = parser.parse_args()
    run(Path(__file__).resolve().parent, args.out, args.lmp)
