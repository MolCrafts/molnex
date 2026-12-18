"""用 MolPy 调度可信输入，在 LAMMPS 中积分并核对刚体水的输出。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import molpy as mp
import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_log(file, steps):
    r = mp.io.read_lammps_log(file)
    if r.warnings or len(r.runs) != 1:
        raise ValueError((file, r.warnings))
    t = r.runs[0].thermo
    if t is None or not np.isfinite(t.rows).all() or len(t.columns) != 17:
        raise ValueError("热力学表错误")
    np.testing.assert_array_equal(t["Step"], np.arange(0, steps + 1, 64))
    return t


def execute(source, output, lmp=None, full=False, strict=False):
    meta = json.loads((source / "case.json").read_text(encoding="utf8"))
    if "pilot" not in meta and not full:
        raise ValueError("短程核验只适用于种子 137")
    name = "system.in" if full else "pilot.in"
    hashes = meta["files"].copy()
    if not full:
        hashes.pop("system.in")
        hashes["pilot.in"] = meta["pilot"]["program"]
    if set(hashes) not in ({name, "system.data"}, {name, "system.data", "system.table"}):
        raise ValueError("输入文件清单错误")
    if any(sha(source / k) != h for k, h in hashes.items()):
        raise ValueError("输入已修改")
    config = {
        "launcher": [],
        "timeout": 86400 if full else 1200,
        "env_vars": {"OMP_NUM_THREADS": "1"},
    }
    if lmp:
        config["executable"] = lmp
    engine = mp.engine.LammpsEngine(config=mp.config.load_config({"engine": {"lammps": config}}))
    output.mkdir(parents=True)
    engine.run(
        [source / name, *[source / k for k in sorted(hashes) if k != name]],
        workdir=output,
        capture_output=True,
    )
    if any(sha(output / k) != h for k, h in hashes.items()):
        raise ValueError("实际输入已修改")
    steps = 262144 if full else 1024
    t = read_log(output / "log.lammps", steps)
    with mp.io.lammps.LammpsDumpReader(output / "oxygen.dump") as parsed:
        for i, snap in zip(range(0, steps + 1, 256), parsed, strict=True):
            if snap.meta["timestep"] != i:
                raise ValueError("氧坐标时刻错误")
            ids = np.arange(1, 2188, 3)
            np.testing.assert_array_equal(snap["atoms"]["id"], ids)
            for coord in ("xu", "yu", "zu"):
                if not np.isfinite(snap["atoms"][coord]).all():
                    raise ValueError(coord)
    result = dict(name=source.name, steps=steps, thermo_rows=len(t), oxygen_frames=steps // 256 + 1)
    if not full:
        p = meta["pilot"]["outputs"]
        if sha(source / "reference.log") != p["log.lammps"]:
            raise ValueError("参考日志已修改")
        ref = read_log(source / "reference.log", steps)
        if t.columns != ref.columns:
            raise ValueError("比较字段不同")
        result["exact_thermo"] = bool(np.array_equal(t.rows, ref.rows))
        result["dumps"] = {k: sha(output / k) == p[k] for k in ("frames.dump", "oxygen.dump")}
        result["max_energy_difference"] = float(
            np.max(abs(np.asarray(t["PotEng"]) - ref["PotEng"]))
        )
        if strict and not (result["exact_thermo"] and all(result["dumps"].values())):
            raise ValueError(result)
    else:
        keep = np.asarray(t["Step"]) > 65536
        result["samples"] = int(keep.sum())
        for k in ("Temp", "Press", "v_pcom", "PotEng"):
            result[k] = float(np.mean(np.asarray(t[k])[keep]))
        result["hvap_estimate"] = 0.0019872067 * 298.15 - result["PotEng"] / 729
    print(json.dumps(result, allow_nan=False), flush=True)
    (output / "check.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--lmp")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--full", action="store_true", help="运行 262144 步，默认 1024 步")
    choice.add_argument(
        "--strict", action="store_true", help="短程重放时逐字节检查轨迹并逐项检查热力学"
    )
    execute(**vars(p.parse_args()))
