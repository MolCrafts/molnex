"""用 MolPy 启动 LAMMPS，读回体系轨迹，并在有参考日志时逐帧比较。

可运行带有 deck.json 的已核对刚体输入。先在解压目录下校验 SHA256SUMS。
示例  python run_with_molpy.py exported result --lmp /path/to/lmp
依赖  molcrafts-molpy 0.20.1、NumPy、LAMMPS。输出目录必须尚不存在。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import molpy as mp
import numpy as np


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(src):
    path = src / "deck.json"
    spec = json.loads(path.read_text())
    required = {"system.in", "system.data"}
    extras = set(spec["files"]) - required
    if (
        not required <= set(spec["files"])
        or extras
        not in (
            set(),
            {"system.table"},
            {"system.key", "system.prm"},
            {"system.table", "system.key", "system.prm"},
        )
        or spec.get("network_calls_per_step", 0) != 0
        or bool(extras & {"system.prm"}) != spec.get("amoeba", "system.prm" in extras)
        or bool(extras & {"system.table"}) != bool(spec.get("curves", "system.table" in extras))
    ):
        raise ValueError("Unexpected set of LAMMPS inputs")
    for name, h in spec["files"].items():
        if checksum(src / name) != h:
            raise ValueError(f"Changed input {name}")
    ref = src / "reference.log"
    if ref.is_file():
        report = json.loads((src / "report.json").read_text())
        if checksum(path) != report["deck"] or checksum(ref) != report["log"]:
            raise ValueError("The deck and its reference are inconsistent")
    return spec


def thermo(path):
    log = mp.io.read_lammps_log(path)
    if len(log.runs) != 1 or log.warnings:
        raise ValueError((path, "Expected one warning-free LAMMPS run"))
    table = log.runs[0].thermo
    if (
        table is None
        or len(table) == 0
        or table.columns[:2] != ["Step", "PotEng"]
        or not np.isfinite(table.rows).all()
        or table["Step"][0] != 0
        or np.any(np.diff(table["Step"]) <= 0)
    ):
        raise ValueError(f"Invalid thermo output in {path}")
    return log.version, table


def trajectory(path, steps):
    n = None
    with mp.io.lammps.LammpsDumpReader(path) as frames:
        for t, frame in zip(steps, frames, strict=True):
            atom = frame["atoms"]
            if n is None:
                n = len(atom["id"])
            if not n or frame.meta["timestep"] != t:
                raise ValueError("Timesteps disagree")
            np.testing.assert_array_equal(atom["id"], np.arange(1, n + 1))
            xyz = ("xu", "yu", "zu") if "xu" in atom.keys() else ("x", "y", "z")
            for k in (*xyz, "fx", "fy", "fz"):
                if not np.isfinite(atom[k]).all():
                    raise ValueError(f"Non-finite {k} at {t}")
    return n


def run(src, out, lmp):
    spec = inputs(src)
    settings = {"launcher": [], "timeout": 120, "env_vars": {"OMP_NUM_THREADS": "1"}}
    if lmp:
        settings["executable"] = lmp
    engine = mp.engine.LammpsEngine(config=mp.config.load_config({"engine": {"lammps": settings}}))
    paths = [src / "system.in"] + [src / f for f in sorted(spec["files"]) if f != "system.in"]
    out.mkdir(parents=True, exist_ok=False)
    engine.run(paths, workdir=out, capture_output=True)
    if any(checksum(out / f) != h for f, h in spec["files"].items()):
        raise ValueError("LAMMPS files were changed while staging")
    version, table = thermo(out / "log.lammps")
    if table["Step"][-1] != spec["steps"]:
        raise ValueError("Run stopped early")
    n = trajectory(out / "frames.dump", table["Step"])
    peak = None
    ref = src / "reference.log"
    if ref.is_file():
        _, old = thermo(ref)
        if table.columns != old.columns or table.rows.shape != old.rows.shape:
            raise ValueError("Thermo schema differs from reference")
        np.testing.assert_array_equal(table["Step"], old["Step"])
        peak = float(abs(table.rows - old.rows).max())
    result = dict(
        molpy=mp.__version__,
        engine=version,
        atoms=n,
        steps=int(table["Step"][-1]),
        frames=len(table),
        thermo_max_abs_delta=peak,
        inputs=spec["files"],
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--lmp", default=os.environ.get("LAMMPS_EXECUTABLE"))
    a = p.parse_args()
    run(a.src, a.out, a.lmp)
