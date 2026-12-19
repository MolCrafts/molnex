"""用 MolPy 驱动 LAMMPS 的多构型能量和力核验。只读可信的原生输入。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import molpy as mp
import numpy as np


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def submit(source, output, binary):
    meta = json.loads((source / "case.json").read_text(encoding="utf8"))
    files = meta["files"]
    bare = {"system.data", "system.in", "poses.dump"}
    if set(files) not in (
        bare,
        bare | {"system.table"},
        bare | {"system.table", "system.prm", "system.key"},
    ):
        raise ValueError("输入文件清单无效")
    if any(sha(source / k) != v for k, v in files.items()) or meta["network_calls_per_frame"] != 0:
        raise ValueError("参数表已改变")
    output.mkdir(parents=True)
    opts = {"launcher": [], "timeout": 120, "env_vars": {"OMP_NUM_THREADS": "1"}}
    if binary:
        opts["executable"] = binary
    engine = mp.engine.LammpsEngine(config=mp.config.load_config({"engine": {"lammps": opts}}))
    paths = [source / "system.in", *[source / k for k in sorted(files) if k != "system.in"]]
    engine.run(paths, workdir=output, capture_output=True)
    if any(sha(output / k) != v for k, v in files.items()):
        raise ValueError("写入工作目录时文件发生改变")
    report = mp.io.read_lammps_log(output / "log.lammps")
    if len(report.runs) != 1 or report.warnings:
        raise ValueError("运行有异常")
    t = report.runs[0].thermo
    if t is None or len(t) != 10 or not np.isfinite(t.rows).all():
        raise ValueError("热力学数据不完整")
    np.testing.assert_array_equal(t["Step"], np.arange(10))
    energy = np.asarray(t["PotEng"]) - meta["isolated_kcal_mol"]
    if "v_interaction" in t.columns:
        np.testing.assert_allclose(t["v_interaction"], energy, atol=1e-9, rtol=0)
    error = float(abs(energy - np.array(meta["native_kcal_mol"])).max())
    if error > 1e-5:
        raise ValueError(("与原生参考能量不符", error))
    forces = []
    with mp.io.lammps.LammpsDumpReader(output / "frames.dump") as frames:
        for i, snapshot in zip(range(10), frames, strict=True):
            atom = snapshot["atoms"]
            if snapshot.meta["timestep"] != i:
                raise ValueError("帧顺序不同")
            np.testing.assert_array_equal(atom["id"], np.arange(1, len(meta["z"]) + 1))
            forces.append(np.stack([atom[k] for k in ("fx", "fy", "fz")], axis=-1))
    f = np.asarray(forces)
    if not np.isfinite(f).all() or not np.max(abs(f.sum(axis=1))) < 1e-5:
        raise ValueError("受力异常")
    info = dict(
        molpy=mp.__version__,
        engine=report.version,
        frames=len(t),
        energy=energy.tolist(),
        energy_error=error,
        identical_dump=sha(output / "frames.dump") == meta["forces_sha256"],
    )
    (output / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(source.name, len(t), error, info["identical_dump"])
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--lmp")
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    if a.all:
        items = sorted(q.parent for q in a.source.glob("*/case.json"))
        if not items:
            raise ValueError("没有找到输入")
        for path in items:
            submit(path, a.output / path.name, a.lmp)
    else:
        submit(a.source, a.output, a.lmp)
