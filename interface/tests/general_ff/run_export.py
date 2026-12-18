"""用 MolPy 运行已知来源的 LAMMPS 输入，支持分段曲线、标准刚体和柔性输入。

示例  python run_export.py exported trajectory --lmp /path/to/lmp
依赖  molcrafts-molpy 0.20.1、NumPy、LAMMPS。先校验压缩包中的 SHA256SUMS。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import molpy as mp

import run_with_molpy as native


def sections(src, deck):
    receipt = src / "sections.json"
    metadata = json.loads((src / "inference.json").read_bytes())
    if (
        native.checksum(src / "deck.json") != metadata["deck"]
        or metadata["graph_calls_per_step"] != 0
        or native.checksum(receipt) != deck["sections"]
        or deck["network_calls_per_step"] != 0
    ):
        raise ValueError("Unverified input or unexpected MD dependency")
    stats = json.loads(receipt.read_bytes())
    root = {"system.in", "system.data"}
    if deck.get("amoeba", "system.prm" in deck["files"]):
        root |= {"system.key", "system.prm"}
    curves = deck["curves"]
    if (
        stats["mode"] != "both"
        or stats["network_calls_per_step"] != 0
        or not 0 < curves == stats["curves"] <= len(deck["files"])
        or set(stats["original"]) != root | {"system.table"}
        or set(stats["files"]) != root | {f"curve_{i:04d}.table" for i in range(curves)}
        or stats["files"] != deck["files"]
        or any(native.checksum(src / k) != v for k, v in deck["files"].items())
    ):
        raise ValueError("Incomplete or modified compact export")
    return [src / "system.in", *(src / k for k in sorted(deck["files"]) if k != "system.in")]


def run(src, out, lmp):
    deck = json.loads((src / "deck.json").read_bytes())
    if "sections" not in deck:
        return native.run(src, out, lmp)
    paths = sections(src, deck)
    settings = {"launcher": [], "timeout": 120, "env_vars": {"OMP_NUM_THREADS": "1"}}
    if lmp:
        settings["executable"] = lmp
    engine = mp.engine.LammpsEngine(config=mp.config.load_config({"engine": {"lammps": settings}}))
    out.mkdir(parents=True)
    engine.run(paths, workdir=out, capture_output=True)
    if any(native.checksum(out / k) != v for k, v in deck["files"].items()):
        raise ValueError("LAMMPS files changed while staging")
    version, table = native.thermo(out / "log.lammps")
    if table["Step"][-1] != deck["steps"]:
        raise ValueError("Run stopped early")
    n = native.trajectory(out / "frames.dump", table["Step"])
    result = dict(
        molpy=mp.__version__,
        engine=version,
        atoms=n,
        steps=int(table["Step"][-1]),
        frames=len(table),
        thermo_max_abs_delta=None,
        inputs=deck["files"],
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
