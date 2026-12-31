"""用 MolPy 执行原有 7,800 原子的柔性体系，直接读取 R1 有效电荷输入。
示例  python run_r1_molpy.py effective/native result --lmp /path/to/lmp
依赖  general-ff-22-native.zip、molcrafts-molpy 0.20.1、NumPy、LAMMPS。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import molpy as mp
import numpy as np

INPUTS = {
    "in.dynamics": "5d8c2fc7963a4d1ae1ccddcdc7f8e7fd95b0096ed2c95152223de6ceda4678d2",
    "system.data": "a0060d8cc3e9662f7d9229934533023a4086d51f8c407d4d40c9fb0947d5c0b1",
    "system.in.init": "3c08b061a669c40e476b80cafb71079378b7a31b36cccbb8b21c65c60bfe754d",
    "system.in.settings": "58329bfb5e3fc0dc561e4ae6e22d3168a06c8e55e6f902a379c482b3d2e88ea6",
}
REFERENCE = "3069c91b5f0c54e0a4000493e1033981fa6a99b08094df64beabc7756fcc4770"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def valid(directory):
    for name, h in INPUTS.items():
        if digest(directory / name) != h:
            raise ValueError(f"Expected R1 effective/native input {name}")


def check(out):
    valid(out)
    log = mp.io.read_lammps_log(out / "log.lammps")
    if log.warnings or len(log.runs) < 2:
        raise ValueError("Check engine log for warnings or missing output")
    phases = log.runs[-2:]
    for run, start in zip(phases, [0, 4000], strict=True):
        t = run.thermo
        if not np.isfinite(t.rows).all():
            raise ValueError("Nonfinite thermo output")
        np.testing.assert_array_equal(t["Step"], np.arange(start, start + 4001, 10))
    dump = out / "trajectory.dump"
    with mp.io.lammps.LammpsDumpReader(dump) as stream:
        for t, frame in zip(range(0, 8001, 1000), stream, strict=True):
            a = frame["atoms"]
            np.testing.assert_array_equal(a["id"], np.arange(1, 7801))
            if frame.meta["timestep"] != t or any(
                not np.isfinite(a[k]).all() for k in ("charge", "xu", "yu", "zu")
            ):
                raise ValueError(("Trajectory mismatch", t))
            if t == 0:
                q = np.asarray(a["charge"]).copy()
            np.testing.assert_array_equal(q, a["charge"])
    final = phases[-1].thermo
    file = digest(dump)
    result = dict(
        engine=log.version,
        molpy=mp.__version__,
        atoms=7800,
        interval_fs=0.25,
        nvt_steps=4000,
        nve_steps=4000,
        nve_temperature_K=[float(min(final["Temp"])), float(max(final["Temp"]))],
        nve_max_abs_drift_kcal_mol_atom=float(
            np.max(abs(final["TotEng"] - final["TotEng"][0])) / 7800
        ),
        frames=9,
        constant_charges=True,
        trajectory=file,
        exact_reference=file == REFERENCE,
        inputs=INPUTS,
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))


def run(src, out, lmp):
    valid(src)
    exe = shutil.which(lmp)
    if not exe:
        raise FileNotFoundError(lmp)
    cfg = mp.config.load_config(
        {
            "engine": {
                "lammps": {
                    "executable": str(Path(exe).resolve()),
                    "launcher": [],
                    "timeout": 3600,
                    "env_vars": {"OMP_NUM_THREADS": "1"},
                }
            }
        }
    )
    out.mkdir(parents=True, exist_ok=False)
    mp.engine.LammpsEngine(config=cfg).run(
        [(src / k).resolve() for k in INPUTS], workdir=out, capture_output=True
    )
    check(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--lmp", default="lmp")
    run(**vars(p.parse_args()))
